"""Station 4 — score the articles of each briefing and pick the ones sent to the AI.

    score = relevance × importance × quality × freshness × junk × access

  access < 1 for "title only" articles (Google News links with no summary): we cannot
  read them, so the same story from a readable source should win.

Selection, in order:
  1. viewpoint quotas (briefings with required_regions): the best `region_quota`
     articles of each required region
  2. topic quotas: the best `topic_quota` articles of each topic of the brief
     (so a dominant topic, e.g. SpaceX, cannot take every place)
  3. the remaining best scores
  with, throughout: a minimum score, a cap per outlet, and no repeat of a story
  already chosen (except, for viewpoint briefings, the same story from a new region).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from .clean import title_tokens
from .keywords import KeywordMatcher
from .models import Article, Briefing, Config


@dataclass
class ScoreDetail:
    relevance: float
    importance: float
    quality: float
    freshness: float
    junk: float
    access: float
    title_hits: list[str]
    summary_hits: list[str]
    similar_articles: int        # other articles in the pool telling a similar story
    junk_words: list[str]

    @property
    def total(self) -> float:
        return (self.relevance * self.importance * self.quality * self.freshness
                * self.junk * self.access)


@dataclass
class Scored:
    article: Article
    detail: ScoreDetail
    reason: str = ""             # why it was selected or rejected

    @property
    def score(self) -> float:
        return self.detail.total


@dataclass
class Selection:
    briefing_id: str
    chosen: list[Scored]
    pool_size: int
    on_topic: int                          # articles with at least one keyword
    missing_regions: list[str] = field(default_factory=list)
    rejected: list[Scored] = field(default_factory=list)   # best rejected, for the report
    # topic name → (articles in the pool above min_score, articles chosen)
    topic_counts: dict[str, tuple[int, int]] = field(default_factory=dict)
    # stories left to another briefing: title → briefing that keeps it
    given_away: dict[str, str] = field(default_factory=dict)

    @property
    def empty_topics(self) -> list[str]:
        return [name for name, (_, chosen) in self.topic_counts.items() if chosen == 0]


def topic_matchers(briefing: Briefing) -> list[tuple[str, KeywordMatcher]]:
    return [(t.name, KeywordMatcher(t.keywords)) for t in briefing.topics]


def topics_of(article: Article, matchers: list[tuple[str, KeywordMatcher]]) -> list[str]:
    text = f"{article.title} {article.summary}"
    return [name for name, m in matchers if m.matches(text)]


def is_title_only(a: Article) -> bool:
    """We only have the headline: a Google News link (not downloadable) and no summary."""
    return "news.google.com" in a.url and not a.summary and not a.full_text


def story_tokens(title: str) -> frozenset[str]:
    """Title words with a light plural/verb normalisation ("attacks" → "attack")."""
    out = set()
    for t in title_tokens(title):
        if len(t) > 4 and t.endswith("ies"):
            t = t[:-3] + "y"
        elif len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.add(t)
    return frozenset(out)


class StoryIndex:
    """Decides whether two titles tell the same story.

    Words are weighted by rarity in the pool (IDF): sharing "Starlink" and
    "Iran" in the Space pool means a lot; sharing "says" or "new" means nothing.
    similarity = weight of shared words / weight of the shorter title.
    """

    def __init__(self, titles: list[str]):
        self.tokens = [story_tokens(t) for t in titles]
        n = max(len(titles), 1)
        df: dict[str, int] = {}
        for toks in self.tokens:
            for t in toks:
                df[t] = df.get(t, 0) + 1
        self.idf = {t: math.log((n + 1) / (c + 0.5)) for t, c in df.items()}

    def weight(self, toks: frozenset) -> float:
        return sum(self.idf.get(t, 1.0) for t in toks)

    def similarity(self, a: frozenset, b: frozenset) -> float:
        shared = a & b
        if len(shared) < 2:
            return 0.0
        smaller = min(self.weight(a), self.weight(b))
        return self.weight(shared) / smaller if smaller else 0.0


def score_pool(articles: list[Article], briefing: Briefing, cfg: Config,
               now: datetime | None = None) -> list[Scored]:
    rk = cfg.ranking
    now = now or datetime.now(timezone.utc)
    matcher = KeywordMatcher(briefing.keywords)
    junk = KeywordMatcher(cfg.settings.exclude_keywords + briefing.exclude)
    own_feeds = {f.id: f for f in briefing.feeds}
    stories = StoryIndex([a.title for a in articles])
    tokens = stories.tokens

    out = []
    for i, a in enumerate(articles):
        title_hits = matcher.hits(a.title)
        summary_hits = [k for k in matcher.hits(a.summary) if k not in title_hits]
        n_title = min(len(title_hits), rk.max_keyword_hits)
        n_summary = min(len(summary_hits), max(0, rk.max_keyword_hits - n_title))
        relevance = rk.title_keyword_weight * n_title + rk.summary_keyword_weight * n_summary
        feed = own_feeds.get(a.feed_id)
        if feed and feed.kind == "specialised":
            relevance += rk.specialised_feed_bonus
        if relevance == 0:
            relevance = rk.no_keyword_factor

        # Importance: outlets merged at dedupe + other similar stories in this pool
        similar = sum(1 for j, t in enumerate(tokens)
                      if j != i and stories.similarity(tokens[i], t) >= rk.similar_story_threshold)
        importance = 1 + math.log1p(len(a.also_covered_by) + similar)

        quality = rk.tier_weights[a.tier - 1]
        hours = max(0.0, (now - a.published).total_seconds() / 3600) if a.published else 48
        freshness = 0.5 + 0.5 * 0.5 ** (hours / rk.freshness_half_life_hours)
        junk_words = junk.hits(f"{a.title} {a.summary}")
        title_only = is_title_only(a)
        out.append(Scored(a, ScoreDetail(
            relevance=relevance, importance=importance, quality=quality, freshness=freshness,
            junk=rk.junk_factor if junk_words else 1.0,
            access=rk.title_only_factor if title_only else 1.0, title_hits=title_hits,
            summary_hits=summary_hits, similar_articles=similar, junk_words=junk_words,
        )))
    out.sort(key=lambda s: s.score, reverse=True)
    return out


def select(scored: list[Scored], briefing: Briefing, cfg: Config,
           blocked: dict[str, str] | None = None) -> Selection:
    """`blocked`: title → briefing id of stories kept by ANOTHER briefing (cross-briefing dedupe)."""
    rk, max_n, per_source_cap = cfg.ranking, cfg.settings.max_articles_per_briefing, cfg.settings.max_per_source
    viewpoints = bool(briefing.required_regions)
    stories = StoryIndex([s.article.title for s in scored])
    tokens_of = {id(s): t for s, t in zip(scored, stories.tokens)}
    blocked_tokens = [(story_tokens(t), home) for t, home in (blocked or {}).items()]
    chosen: list[Scored] = []
    chosen_ids: set[int] = set()
    chosen_tokens: list[tuple[frozenset, str]] = []   # (title tokens, region)
    per_source: dict[str, int] = {}
    rejected: list[Scored] = []

    def try_add(s: Scored, reason: str) -> bool:
        a = s.article
        if s.score < rk.min_score:
            s.reason = f"score < {rk.min_score}"
            return False
        if per_source.get(a.source, 0) >= per_source_cap:
            s.reason = f"plafond atteint pour {a.source}"
            return False
        toks = tokens_of[id(s)]
        home = next((h for bt, h in blocked_tokens if stories.similarity(toks, bt) >= rk.similar_story_threshold), None)
        if home:
            s.reason = f"sujet traité dans le thème « {home} »"
            return False
        same_story = [r for t, r in chosen_tokens
                      if stories.similarity(toks, t) >= rk.similar_story_threshold]
        if same_story and not (viewpoints and a.region not in same_story):
            s.reason = "même sujet qu'un article déjà retenu"
            return False
        s.reason = reason
        chosen.append(s)
        chosen_ids.add(id(s))
        chosen_tokens.append((toks, a.region))
        per_source[a.source] = per_source.get(a.source, 0) + 1
        return True

    # 1. Viewpoint quotas — only articles that actually match the topic
    for region in briefing.required_regions:
        taken = 0
        for s in scored:
            if taken >= rk.region_quota or len(chosen) >= max_n:
                break
            on_topic = s.detail.title_hits or s.detail.summary_hits
            if s.article.region == region and id(s) not in chosen_ids and on_topic:
                if try_add(s, f"quota point de vue « {region} »"):
                    taken += 1

    # 2. Topic quotas — each topic of the brief gets places if it has good articles
    matchers = topic_matchers(briefing)
    tags = {id(s): topics_of(s.article, matchers) for s in scored}
    for name, _ in matchers:
        taken = sum(1 for s in chosen if name in tags[id(s)])
        for s in scored:
            if taken >= rk.topic_quota or len(chosen) >= max_n:
                break
            if id(s) not in chosen_ids and name in tags[id(s)]:
                if try_add(s, f"quota sujet « {name} »"):
                    taken += 1

    # 3. Best remaining scores
    for s in scored:
        if len(chosen) >= max_n:
            break
        if id(s) in chosen_ids:
            continue
        if not try_add(s, "meilleur score"):
            if len(rejected) < 15 and s.score >= rk.min_score:
                rejected.append(s)

    # Order for the AI: best score first
    chosen.sort(key=lambda s: s.score, reverse=True)
    present = {s.article.region for s in chosen}
    counts = {name: (sum(1 for s in scored if name in tags[id(s)] and s.score >= rk.min_score),
                     sum(1 for s in chosen if name in tags[id(s)]))
              for name, _ in matchers}
    return Selection(
        briefing_id=briefing.id, chosen=chosen, pool_size=len(scored),
        on_topic=sum(1 for s in scored if s.detail.title_hits or s.detail.summary_hits),
        missing_regions=[r for r in briefing.required_regions if r not in present],
        rejected=rejected, topic_counts=counts,
    )


def rank_briefing(articles: list[Article], briefing: Briefing, cfg: Config,
                  now: datetime | None = None, blocked: dict[str, str] | None = None) -> Selection:
    pool = [a for a in articles if briefing.id in a.briefing_ids]
    return select(score_pool(pool, briefing, cfg, now), briefing, cfg, blocked)


def find_shared_stories(cfg: Config, selections: list[Selection]) -> list[list[tuple[str, Scored]]]:
    """Groups of chosen articles telling the same story in DIFFERENT briefings.
    Briefings with share_stories = true are left out (they may keep shared stories)."""
    entries = [(sel.briefing_id, s) for sel in selections
               if not cfg.briefing(sel.briefing_id).share_stories for s in sel.chosen]
    index = StoryIndex([s.article.title for _, s in entries])
    parent = list(range(len(entries)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            if entries[i][0] == entries[j][0]:
                continue
            same = (entries[i][1].article.id == entries[j][1].article.id or
                    index.similarity(index.tokens[i], index.tokens[j]) >= cfg.ranking.similar_story_threshold)
            if same:
                parent[root(i)] = root(j)
    groups: dict[int, list] = {}
    for i, e in enumerate(entries):
        groups.setdefault(root(i), []).append(e)
    return [g for g in groups.values() if len({bid for bid, _ in g}) > 1]


def resolve_shared_stories(cfg: Config, articles: list[Article], selections: list[Selection],
                           now: datetime | None = None, log=None) -> list[Selection]:
    """Keep each shared story only in the briefing it fits best (highest keyword relevance,
    then score); the other briefings are re-ranked without it and refill their places."""
    if not cfg.ranking.cross_briefing_dedupe:
        return selections
    blocked: dict[str, dict[str, str]] = {}
    for _ in range(3):                       # refilling can create a new overlap: a few passes
        groups = find_shared_stories(cfg, selections)
        if not groups:
            break
        for g in groups:
            home_bid, home = max(g, key=lambda e: (e[1].detail.relevance, e[1].score))
            for bid, s in g:
                if bid != home_bid:
                    blocked.setdefault(bid, {})[s.article.title] = home_bid
                    if log:
                        log(f"    doublon : « {s.article.title[:70]} » gardé dans {home_bid}, retiré de {bid}")
        by_id = {b.id: b for b in cfg.briefings}
        selections = [rank_briefing(articles, by_id[sel.briefing_id], cfg, now, blocked.get(sel.briefing_id))
                      if sel.briefing_id in blocked else sel for sel in selections]
    for sel in selections:
        sel.given_away = dict(blocked.get(sel.briefing_id, {}))
    return selections


# --------------------------------------------------------------------------
# Serialisation / report
# --------------------------------------------------------------------------
def selection_to_json(sel: Selection) -> dict:
    def row(s: Scored) -> dict:
        a = s.article
        return {
            "score": round(s.score, 2), "reason": s.reason,
            "detail": {k: (round(v, 2) if isinstance(v, float) else v)
                       for k, v in asdict(s.detail).items()},
            "id": a.id, "title": a.title, "source": a.source, "region": a.region,
            "affiliation": a.affiliation, "tier": a.tier, "url": a.url,
            "published": a.published.isoformat() if a.published else None,
            "also_covered_by": a.also_covered_by, "from_search": a.from_search,
            "full_text_words": len(a.full_text.split()),
        }
    return {
        "briefing_id": sel.briefing_id, "pool_size": sel.pool_size, "on_topic": sel.on_topic,
        "missing_regions": sel.missing_regions, "empty_topics": sel.empty_topics,
        "given_away": sel.given_away,
        "topic_counts": {k: {"candidates": v[0], "chosen": v[1]} for k, v in sel.topic_counts.items()},
        "chosen": [row(s) for s in sel.chosen], "best_rejected": [row(s) for s in sel.rejected],
    }


def topic_report(cfg: Config, selections: list[Selection]) -> str:
    """Coverage of the brief's topics: candidates (score ≥ min_score) and articles chosen."""
    L = ["# Couverture des sujets du cahier des charges\n",
         f"Candidats = articles du sujet avec un score ≥ {cfg.ranking.min_score} ; "
         f"retenus = envoyés à l'IA (quota garanti : {cfg.ranking.topic_quota} par sujet).\n",
         "| | Thème | Sujet | Candidats | Retenus |", "|---|---|---|---:|---:|"]
    for sel in selections:
        b = cfg.briefing(sel.briefing_id)
        for name, (cand, chosen) in sel.topic_counts.items():
            flag = "🔴" if chosen == 0 else ("🟡" if cand < 5 else "🟢")
            L.append(f"| {flag} | {b.emoji} {b.id} | {name} | {cand} | {chosen} |")
    return "\n".join(L) + "\n"


def append_topic_history(path, date: str, selections: list[Selection]) -> None:
    """One line per (date, briefing, topic) — to judge topics over several days, not one."""
    import csv
    new = not path.exists()
    rows = [r for r in (path.read_text(encoding="utf-8").splitlines()[1:] if not new else [])
            if not r.startswith(date + ",")]                    # re-running a day replaces its lines
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "briefing", "topic", "candidates", "chosen"])
        for r in rows:
            f.write(r + "\n")
        for sel in selections:
            for name, (cand, chosen) in sel.topic_counts.items():
                w.writerow([date, sel.briefing_id, name, cand, chosen])


def selection_report(cfg: Config, selections: list[Selection]) -> str:
    L = ["# Sélection des articles\n",
         "| Thème | Candidats | Avec mot-clé | Retenus | Points de vue absents |",
         "|---|---:|---:|---:|---|"]
    for sel in selections:
        b = cfg.briefing(sel.briefing_id)
        missing = ", ".join(sel.missing_regions) or ("—" if b.required_regions else "")
        L.append(f"| {b.emoji} {b.id} | {sel.pool_size} | {sel.on_topic} | {len(sel.chosen)} | {missing} |")
    L.append("")
    L.append("Score = pertinence × importance × qualité × fraîcheur × pénalité (mot exclu) × accès "
             "(titre seulement). Mots-clés du titre en **gras**. 📰 = titre seulement (Google).\n")
    for sel in selections:
        b = cfg.briefing(sel.briefing_id)
        L.append(f"## {b.emoji} {b.title}\n")
        L.append("| # | Score | P × I × Q × F × J × A | Média | Région | Titre |")
        L.append("|---:|---:|---|---|---|---|")
        for n, s in enumerate(sel.chosen, 1):
            d, a = s.detail, s.article
            parts = (f"{d.relevance:.1f} × {d.importance:.2f} × {d.quality:.1f} × {d.freshness:.2f}"
                     f" × {d.junk:g} × {d.access:g}")
            if d.access < 1:
                parts += " 📰"
            cov = f" (+{len(a.also_covered_by)})" if a.also_covered_by else ""
            kws = ", ".join([f"**{k}**" for k in d.title_hits] + d.summary_hits[:2])
            title = a.title.replace("|", "\\|")
            quota = " 🎯" if s.reason.startswith("quota") else ""
            L.append(f"| {n} | {s.score:.1f} | {parts} | {a.source}{cov} | {a.region}{quota} | "
                     f"{title} <br>_{kws or '∅'}_ |")
        if sel.given_away:
            L.append("\n**Sujets laissés à un autre thème (doublons) :**\n")
            for title, home in sel.given_away.items():
                L.append(f"- {title} → _{home}_")
        if sel.rejected:
            L.append("\n<details><summary>Meilleurs articles écartés</summary>\n")
            for s in sel.rejected[:8]:
                L.append(f"- {s.score:.1f} · {s.article.source} — {s.article.title} → _{s.reason}_")
            L.append("\n</details>")
        L.append("")
    return "\n".join(L) + "\n"
