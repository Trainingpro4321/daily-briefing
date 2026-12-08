"""Daily benchmark: do we cover what Google News puts at the top?

For each theme: Google News « top stories » sections (World, Business, Technology, Science,
Health; English and French editions) → the headlines that match the theme's keywords, in
Google's order (its prominence), minus market noise → the first TOP_N. Each one is then traced
through our pipeline, so a miss says WHERE it was lost:

  ✅ dans la synthèse          a cited article tells the same story
  🟡 retenu, pas écrit          among the articles sent to the AI, which did not use it
  🟠 collecté, non retenu       collected (this theme's pool, or routed elsewhere), ranked out
  🔵 dans un autre thème        kept (sent to the AI) by another theme
  ⏪ déjà envoyé                sent on a previous day or in an earlier edition (sent_history.csv)
  ❌ absent de nos sources      none of our feeds or searches had it

Measurement only: it changes nothing in the briefings. Full editions only (not updates).
Cost: ~10 small RSS downloads per run, no AI, done once for all themes. Never stops the run.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .keywords import KeywordMatcher
from .models import Article, Config

SECTIONS = ("WORLD", "BUSINESS", "TECHNOLOGY", "SCIENCE", "HEALTH")
EDITIONS = (("en-US", "US", "US:en"), ("fr", "FR", "FR:fr"))
URL = "https://news.google.com/rss/headlines/section/topic/{section}?hl={hl}&gl={gl}&ceid={ceid}"
TOP_N = 5
FILE = "benchmark.md"

STAGES = {
    "written": "✅ dans la synthèse",
    "chosen": "🟡 retenu, pas écrit",
    "pool": "🟠 collecté, non retenu",
    "other": "🔵 dans un autre thème",
    "sent": "⏪ déjà envoyé",
    "missing": "❌ absent de nos sources",
}


@dataclass
class Headline:
    title: str
    outlet: str
    section: str


@dataclass
class ThemeBenchmark:
    briefing_id: str
    rows: list[tuple[Headline, str, str]] = field(default_factory=list)   # (headline, stage, detail)

    @property
    def written(self) -> int:
        return sum(1 for _, st, _ in self.rows if st == "written")

    @property
    def score(self) -> str:
        return f"{self.written}/{len(self.rows)}" if self.rows else "—"


def fetch_headlines(settings, log=print) -> list[Headline]:
    """Google News top-story sections, in Google's order, without duplicates."""
    import feedparser

    from .collect import download
    out, seen = [], set()
    for hl, gl, ceid in EDITIONS:
        for section in SECTIONS:
            url = URL.format(section=section, hl=hl, gl=gl, ceid=ceid)
            try:
                got = download(url, settings, "application/rss+xml, application/xml")
                if got.status_code != 200:
                    log(f"    référence : {section}/{gl} HTTP {got.status_code}")
                    continue
                entries = feedparser.parse(got.content).entries
            except Exception as e:                       # network, size… : measurement only
                log(f"    référence : {section}/{gl} illisible ({type(e).__name__})")
                continue
            for e in entries:
                title, _, outlet = (e.get("title") or "").rpartition(" - ")
                title = (title or e.get("title") or "").strip()
                key = title.casefold()
                if title and key not in seen:
                    seen.add(key)
                    out.append(Headline(title, outlet.strip(), f"{section}/{gl}"))
    return out


BENCH_NOISE = ("stock", "stocks", "shares", "investors", "Bourse")    # market pieces are never « top news »

# A theme's « natural » Google sections: there one keyword is enough; elsewhere a headline needs
# two different keywords (otherwise « Galaxy S27 » counts for Espace, « launch » for a tariff plan…)
HOME_SECTIONS = {
    "geopolitique": ("WORLD",), "monde": ("WORLD",), "defense": ("WORLD",), "espace": ("SCIENCE",),
    "quantique": ("SCIENCE",), "sante": ("HEALTH", "SCIENCE"), "ia": ("TECHNOLOGY",),
    "developpement": ("WORLD", "BUSINESS"),
}


def top_for(cfg: Config, briefing, headlines: list[Headline], n: int = TOP_N) -> list[Headline]:
    """The first `n` headlines on this theme (theme keywords, no market noise, no theme exclude)."""
    topic = KeywordMatcher(briefing.keywords)
    noise = KeywordMatcher(tuple(cfg.settings.exclude_keywords) + tuple(briefing.exclude) + BENCH_NOISE)
    home = HOME_SECTIONS.get(briefing.id, ())
    out = []
    for h in headlines:
        hits = len(topic.hits(h.title))
        if noise.matches(h.title) or not hits:
            continue
        if hits >= 2 or h.section.split("/")[0] in home:
            out.append(h)
    return out[:n]


def _same_story(threshold: float):
    from .rank import StoryIndex

    def find(headline: str, titles: list[str]) -> int | None:
        if not titles:
            return None
        index = StoryIndex([headline] + titles)
        h = index.tokens[0]
        best, best_sim = None, 0.0
        for i, t in enumerate(index.tokens[1:]):
            sim = index.similarity(h, t)
            if sim >= threshold and sim > best_sim:
                best, best_sim = i, sim
        return best
    return find


def trace(cfg: Config, briefing, top: list[Headline], pool: list[Article], chosen: list[Article],
          cited: list[Article], sent_rows=(), other_chosen=()) -> ThemeBenchmark:
    """`other_chosen`: (theme id, article) sent to the AI by the OTHER themes of the run."""
    find = _same_story(cfg.ranking.similar_story_threshold)
    mine = [a for a in pool if briefing.id in a.briefing_ids]
    others = [a for a in pool if briefing.id not in a.briefing_ids]
    kept = [(bid, a) for bid, a in other_chosen if bid != briefing.id]
    res = ThemeBenchmark(briefing.id)
    for h in top:
        if (i := find(h.title, [a.title for a in cited])) is not None:
            res.rows.append((h, "written", cited[i].source))
        elif (i := find(h.title, [a.title for a in chosen])) is not None:
            res.rows.append((h, "chosen", f"{chosen[i].source} — « {chosen[i].title[:70]} »"))
        elif (i := find(h.title, [a.title for _, a in kept])) is not None:
            bid, a = kept[i]
            res.rows.append((h, "other", f"{bid} — {a.source}"))
        elif (i := find(h.title, [a.title for a in mine])) is not None:
            res.rows.append((h, "pool", f"{mine[i].source} — « {mine[i].title[:70]} »"))
        elif (i := find(h.title, [r.title for r in sent_rows])) is not None:
            r = sent_rows[i]
            res.rows.append((h, "sent", f"{r.date} ({r.briefing})"))
        elif (i := find(h.title, [a.title for a in others])) is not None:
            a = others[i]
            res.rows.append((h, "pool", f"routé vers {', '.join(a.briefing_ids) or 'aucun thème'} — {a.source}"))
        else:
            res.rows.append((h, "missing", ""))
    return res


def report(cfg: Config, results: list[ThemeBenchmark], n_headlines: int) -> str:
    L = ["# Référence : les sujets à la une de Google Actualités\n",
         f"{n_headlines} titres lus (rubriques {', '.join(SECTIONS)} ; éditions US et France). "
         f"Pour chaque thème, les {TOP_N} premiers titres qui contiennent ses mots-clés "
         "(sans les mouvements de Bourse), et où ils en sont chez nous.\n"]
    for r in results:
        b = cfg.briefing(r.briefing_id)
        L.append(f"## {b.emoji} {b.title} — {r.score} dans la synthèse\n")
        if not r.rows:
            L.append("_Aucun titre à la une sur ce thème aujourd'hui._\n")
            continue
        for h, stage, detail in r.rows:
            L.append(f"- {STAGES[stage]} — « {h.title} » ({h.outlet or '?'}, {h.section})"
                     + (f" → {detail}" if detail else ""))
        L.append("")
    return "\n".join(L) + "\n"


def run_benchmark(cfg: Config, briefings, pool: list[Article], log=print) -> list[ThemeBenchmark]:
    """Fetch once, trace every theme, save benchmark.md. Returns [] when nothing could be read."""
    from . import sent
    from .generate import generation_articles
    from .storage import OUTPUT, day_dir, today
    headlines = fetch_headlines(cfg.settings, log)
    if not headlines:
        log("    référence Google Actualités indisponible aujourd'hui")
        return []
    rows = sent.recent(sent.load(OUTPUT / sent.FILE), today(), cfg.ranking.repeat_window_days)
    results = []
    chosen_by = {b.id: generation_articles(b.id, pool, log=lambda *a: None) for b in cfg.briefings}
    other_chosen = [(bid, a) for bid, arts in chosen_by.items() for a in arts]
    for b in briefings:
        chosen = chosen_by[b.id]
        raw = day_dir() / b.id / "raw_response.txt"
        cited = sent.cited_articles(raw.read_text(encoding="utf-8"), chosen) if raw.exists() else []
        results.append(trace(cfg, b, top_for(cfg, b, headlines), pool, chosen, cited, rows, other_chosen))
    (day_dir() / FILE).write_text(report(cfg, results, len(headlines)), encoding="utf-8")
    return results
