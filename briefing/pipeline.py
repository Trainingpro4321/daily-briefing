"""Chains the stations together. Each function here is one command's worth of work."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .clean import CleanStats, OutletDirectory, dedupe, entries_to_articles
from .collect import FetchResult, fetch_feeds, fetch_searches
from .keywords import KeywordMatcher
from .models import Article, Briefing, Config
from .utils import log


@dataclass
class CollectResult:
    articles: list[Article]
    fetches: list[FetchResult]
    stats: CleanStats
    merged: int
    started: datetime
    briefing_ids: list[str] = field(default_factory=list)


def collect_articles(cfg: Config, briefings: list[Briefing]) -> CollectResult:
    started = datetime.now(timezone.utc)
    log("1/3 Téléchargement des flux et recherches…")
    fetches = fetch_feeds(cfg, briefings) + fetch_searches(cfg, briefings)
    ok = sum(1 for f in fetches if f.ok)
    log(f"    {ok}/{len(fetches)} sources ont répondu")
    for f in fetches:
        if not f.ok:
            log(f"    ✗ {'[' + f.briefing_id + '] ' if f.briefing_id else ''}{f.label[:70]} — {f.error}")

    log("2/3 Nettoyage, filtre de date, routage par thème…")
    matchers = {b.id: KeywordMatcher(b.keywords) for b in cfg.briefings}
    outlets = OutletDirectory(cfg.feeds, cfg.outlets)
    wanted = {b.id for b in briefings}
    total = CleanStats()
    articles: list[Article] = []
    for f in fetches:
        if not f.ok:
            continue
        arts, st = entries_to_articles(f, cfg, matchers, outlets, now=started)
        for a in arts:   # a feed may serve several briefings; keep only the requested ones
            a.briefing_ids = [b for b in a.briefing_ids if b in wanted]
        articles += [a for a in arts if a.briefing_ids]
        total.add(st)

    log("3/3 Suppression des doublons…")
    unique, merged = dedupe(articles)
    log(f"    {len(articles)} articles → {len(unique)} uniques ({merged} doublons fusionnés)")

    # Keyword hits computed on the FINAL (merged) article, for each briefing it belongs to.
    # A search result can be routed to a briefing yet contain none of its keywords: step 5
    # uses these hits to score relevance.
    for a in unique:
        text = f"{a.title} {a.summary}"
        a.keyword_hits = {bid: matchers[bid].hits(text) for bid in a.briefing_ids}
    return CollectResult(unique, fetches, total, merged, started, [b.id for b in briefings])


def rank_all(cfg: Config, briefings: list[Briefing], articles: list[Article], editions: dict | None = None) -> list:
    """Rank every briefing, then give each story shared by two briefings to the one it fits best.
    `editions` (briefing id → editions.Edition): an UPDATE only sees articles published since the
    theme's last edition, and today's earlier editions count as already sent."""
    from .rank import rank_briefing, resolve_shared_stories
    from . import sent
    from .storage import OUTPUT, today
    now = datetime.now(timezone.utc)
    editions = editions or {}
    # Never serve again what was already sent on a previous day or in an earlier edition today
    days = cfg.ranking.repeat_window_days
    before = min((e.slot.hour for e in editions.values()), default=None)
    rows = sent.recent(sent.load(OUTPUT / sent.FILE), today(), days, before, cfg.settings.delivery_hour_utc)
    articles, removed, marked = sent.apply(articles, rows, today())
    if rows:
        log(f"Déjà envoyés ({days} derniers jours et éditions précédentes du jour) : {removed} article(s) "
            f"écarté(s), {marked} sujet(s) déjà traité(s) pénalisé(s)")
    for bid, ed in editions.items():
        if ed.update and ed.since:
            old = 0
            for a in articles:
                if bid in a.briefing_ids and (a.published is None or a.published < ed.since):
                    a.briefing_ids = [x for x in a.briefing_ids if x != bid]
                    old += 1
            log(f"{bid} : mise à jour de {ed.slot.hour:02d}h — seulement les articles publiés depuis "
                f"{ed.since_label} UTC ({old} plus ancien(s) écarté(s))")
    articles = [a for a in articles if a.briefing_ids]
    selections = [rank_briefing(articles, b, cfg, now) for b in briefings]
    if len(selections) > 1:
        selections = resolve_shared_stories(cfg, articles, selections, now, log)
    return selections


def fulltext_targets(cfg: Config, selections: list) -> list[Article]:
    """Per briefing: the best-ranked chosen articles that have a downloadable URL."""
    from .enrich import is_google_news
    targets = []
    for sel in selections:
        downloadable = [s.article for s in sel.chosen
                        if not is_google_news(s.article.url) or s.article.feed_text or s.article.alternates]
        targets += downloadable[: cfg.settings.fulltext_top_n]
    return targets


def resolve_selected(cfg: Config, selections: list, pool: list[Article] | None = None):
    """Replace the Google News links of the chosen articles by real publisher URLs.
    `pool` = all of today's collected articles (free lookup before any network call)."""
    from itertools import chain, zip_longest
    from .resolve import resolve_google_links
    # Interleave by rank (#1 of every briefing, then every #2, …): if Google starts
    # refusing requests midway, each briefing has its most important articles resolved.
    ranked_lists = [[s.article for s in sel.chosen] for sel in selections]
    chosen = [a for a in chain.from_iterable(zip_longest(*ranked_lists)) if a is not None]
    n = len({a.id for a in chosen if "news.google.com" in a.url})
    if not n:
        return None
    log(f"Recherche de l'adresse réelle de {n} articles Google Actualités…")
    stats = resolve_google_links(chosen, cfg.settings, pool)
    note = " (Google a limité les requêtes : décodage arrêté)" if stats.google_blocked else ""
    log(f"    {stats.own_collection} déjà dans nos sources, {stats.decoded} décodés, "
        f"{stats.publisher_rss} trouvés chez l'éditeur (sitemap/RSS), {stats.bing} trouvés via Bing, "
        f"{stats.failed} restent en titre seul — {stats.elapsed_s:.0f} s{note}")
    return stats


TWIN_SIMILARITY = 0.55     # StoryIndex similarity for « the same story »
TWIN_MIN_SHARED = 3        # …and at least 3 shared title words (short titles match too easily)


def add_pool_twins(cfg: Config, selections: list, pool: list[Article]) -> int:
    """Give each chosen article the other readable copies of its story found in today's pool,
    to be used only if it cannot be read itself (paywall, bot block, Google link).
    Viewpoint briefings (geopolitics) only accept a twin from the SAME region."""
    from .clean import _readable, as_alternate
    from .rank import StoryIndex
    if not pool:
        return 0
    index = StoryIndex([a.title for a in pool])
    pos = {a.id: i for i, a in enumerate(pool)}
    chosen_ids = {s.article.id for sel in selections for s in sel.chosen}
    strict = {sel.briefing_id for sel in selections if cfg.briefing(sel.briefing_id).required_regions}
    in_strict = {s.article.id for sel in selections if sel.briefing_id in strict for s in sel.chosen}
    added = 0
    for sel in selections:
        for s in sel.chosen:
            a = s.article
            if a.feed_text or a.id not in pos:
                continue
            ta = index.tokens[pos[a.id]]
            seen = {a.url} | {x["url"] for x in a.alternates}
            found = []
            for j, b in enumerate(pool):
                if b.id in chosen_ids or b.source == a.source or b.url in seen or not _readable(b):
                    continue
                if a.id in in_strict and b.region != a.region:
                    continue
                tb = index.tokens[j]
                if len(ta & tb) >= TWIN_MIN_SHARED and index.similarity(ta, tb) >= TWIN_SIMILARITY:
                    # prefer the publisher's own feed text, then quality, then closeness
                    found.append((bool(b.feed_text), -b.tier, index.similarity(ta, tb), j))
            for *_, j in sorted(found, reverse=True)[:3]:
                a.alternates.append(as_alternate(pool[j]))
                seen.add(pool[j].url)
                added += 1
    return added


def enrich_selected(cfg: Config, selections: list, pool: list[Article] | None = None):
    from .enrich import enrich_articles
    add_pool_twins(cfg, selections, pool or [])
    targets = fulltext_targets(cfg, selections)
    log(f"Téléchargement du texte complet de {len({a.id for a in targets})} articles…")
    stats = enrich_articles(targets, cfg.settings)
    if cfg.settings.web_twin_search:
        web_twins(cfg, selections, targets, stats)
    log(f"    {stats.count('ok') + stats.count('rss') + stats.count('disguise') + stats.count('archive') + stats.count('twin')} textes complets "
        f"(dont {stats.count('rss')} lus dans le flux RSS, {stats.count('disguise')} déguisés, "
        f"{stats.count('archive')} via une archive, "
        f"{stats.count('twin')} chez un autre média "
        f"du même sujet), {stats.count('short')} trop courts (paywall ?), "
        f"{stats.count('http_error') + stats.count('error')} échecs — {stats.elapsed_s:.0f} s")
    return stats


def web_twins(cfg: Config, selections: list, targets: list[Article], stats) -> int:
    """Still unreadable after every other step (paywall not bypassed, Google headline only):
    search the web for the same story at a free outlet. Covers the downloaded targets that
    failed AND the best-ranked headline-only Google links, which were never downloadable."""
    from .clean import OutletDirectory
    from .enrich import EnrichOutcome
    from .twins import search_web_twins
    n = cfg.settings.fulltext_top_n
    unread = [a for a in targets if not a.full_text]
    target_ids = {a.id for a in targets}
    headlines = [s.article for sel in selections for s in sel.chosen[:n]
                 if s.article.id not in target_ids and not s.article.full_text and not s.article.summary]
    strict = {s.article.id for sel in selections if cfg.briefing(sel.briefing_id).required_regions
              for s in sel.chosen}
    outcomes = {o.article_id: o for o in stats.outcomes}
    rescued = search_web_twins(unread + headlines, cfg.settings, OutletDirectory(cfg.feeds, cfg.outlets),
                               strict, outcomes, log,
                               taken={s.article.url for sel in selections for s in sel.chosen})
    known = {o.article_id for o in stats.outcomes}
    stats.outcomes += [o for i, o in outcomes.items() if i not in known]
    return rescued


def enrich_report(cfg: Config, selections: list, stats, resolve_stats=None) -> str:
    from .enrich import is_google_news
    L = ["# Texte complet des articles\n"]
    if resolve_stats:
        r = resolve_stats
        L += ["## Liens Google Actualités\n",
              f"- déjà présents dans nos sources (même titre, même média) : {r.own_collection}",
              f"- décodés par Google : {r.decoded}",
              f"- retrouvés chez l'éditeur (sitemap ou flux RSS) : {r.publisher_rss}",
              f"- retrouvés via Bing Actualités (même titre, même média) : {r.bing}",
              f"- restés en titre seul : {r.failed}",
              f"- durée : {r.elapsed_s:.0f} s"]
        if r.google_blocked:
            L.append("- ⚠️ Google a répondu « trop de requêtes » (429) : décodage arrêté pour ce passage")
        for msg, n in sorted(r.errors.items(), key=lambda x: -x[1]):
            L.append(f"- erreur « {msg} » × {n}")
        L.append("\n## Texte complet\n")
    L += [
         f"Durée : {stats.elapsed_s:.0f} s · {stats.count('ok')} pages lues · {stats.count('rss')} textes "
         f"pris dans le flux RSS · {stats.count('disguise')} lus sous un déguisement (Googlebot…) · "
         f"{stats.count('archive')} lus dans une archive (Wayback, archive.today) · "
         f"{stats.count('twin')} remplacés par le même sujet chez un média lisible "
         f"(même région en géopolitique) · {stats.count('short')} trop courts · "
         f"{stats.count('http_error')} erreurs HTTP · {stats.count('error')} autres erreurs\n",
         "Ce que l'IA recevra pour chaque article retenu :\n",
         "| Thème | Retenus | Texte complet | Résumé RSS | Titre seul (lien réel) | Titre seul (lien Google) |",
         "|---|---:|---:|---:|---:|---:|"]
    for sel in selections:
        b = cfg.briefing(sel.briefing_id)
        arts = [s.article for s in sel.chosen]
        full = sum(1 for a in arts if a.full_text)
        summary = sum(1 for a in arts if not a.full_text and a.summary)
        title_google = sum(1 for a in arts if not a.full_text and not a.summary and is_google_news(a.url))
        title_real = len(arts) - full - summary - title_google
        L.append(f"| {b.emoji} {b.id} | {len(arts)} | {full} | {summary} | {title_real} | {title_google} |")
    twins = [o for o in stats.outcomes if o.status == "twin"]
    if twins:
        L.append("\n## Remplacés par un média lisible (même sujet ; même région en géopolitique)\n")
        L += [f"- {o.detail} — « {o.title[:70]} »" for o in twins]
    failed = [o for o in stats.outcomes if o.status not in ("ok", "rss", "disguise", "archive", "twin")]
    if failed:
        L.append("\n## Échecs\n")
        L.append("| Média | Problème | Titre |")
        L.append("|---|---|---|")
        for o in sorted(failed, key=lambda o: o.source):
            L.append(f"| {o.source} | {o.detail} | {o.title[:80]} |")
    return "\n".join(L) + "\n"


def collect_report(cfg: Config, res: CollectResult, sample: int = 12) -> str:
    """Markdown summary to eyeball what each briefing will work with."""
    s = res.stats
    L = [f"# Collecte — {res.started:%Y-%m-%d %H:%M} UTC\n",
         f"Fenêtre : {cfg.settings.lookback_hours} h · sources ayant répondu : "
         f"{sum(1 for f in res.fetches if f.ok)}/{len(res.fetches)}\n",
         "## Entonnoir\n",
         "| Étape | Nombre |", "|---|---:|",
         f"| Entrées lues | {s.entries} |",
         f"| − sans date | {s.undated} |",
         f"| − trop anciennes | {s.too_old} |",
         f"| − sans titre ou lien | {s.no_title_or_link} |",
         f"| − hors sujet (flux généralistes) | {s.off_topic} |",
         f"| − médias bloqués (recherche) | {s.blocked} |",
         f"| − au-delà du plafond par flux ({cfg.settings.max_items_per_feed}) | {s.capped} |",
         f"| = gardées | {s.kept} |",
         f"| − doublons fusionnés | {res.merged} |",
         f"| **= articles uniques** | **{len(res.articles)}** |\n",
         "## Par thème\n",
         "| Thème | Articles | dont avec mot-clé | Flux | Recherche | Médias distincts | Couverts par ≥ 2 médias |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    by_b = {bid: [a for a in res.articles if bid in a.briefing_ids] for bid in res.briefing_ids}
    for bid, arts in by_b.items():
        b = cfg.briefing(bid)
        L.append(f"| {b.emoji} {bid} | {len(arts)} | {sum(1 for a in arts if a.keyword_hits.get(bid))} | "
                 f"{sum(not a.from_search for a in arts)} | "
                 f"{sum(a.from_search for a in arts)} | {len({a.source for a in arts})} | "
                 f"{sum(1 for a in arts if a.also_covered_by)} |")

    for bid, arts in by_b.items():
        b = cfg.briefing(bid)
        if b.required_regions:
            on_topic = [a for a in arts if a.keyword_hits.get(bid)]
            regions = Counter(a.region for a in on_topic)
            L.append(f"\n## Points de vue — {bid} (articles avec mot-clé)\n")
            L.append("| Région | Articles | Médias |")
            L.append("|---|---:|---|")
            for r in (*b.required_regions, "other"):
                names = Counter(a.source for a in on_topic if a.region == r)
                top = ", ".join(n for n, _ in names.most_common(4)) if r != "other" else "…"
                L.append(f"| {r} | {regions.get(r, 0)} | {top} |")

    failed = [f for f in res.fetches if not f.ok]
    if failed:
        L.append("\n## ⚠️ Sources qui n'ont pas répondu\n")
        for f in failed:
            who = f"recherche [{f.briefing_id}] {f.label}" if f.query else f"flux `{f.label}`"
            L.append(f"- {who} — {f.error}")

    if s.unknown_outlets:
        L.append("\n## Médias inconnus les plus fréquents (recherche)\n")
        L.append("_À ajouter dans [[outlet]] si utile pour les points de vue._\n")
        for name, n in s.unknown_outlets.most_common(20):
            L.append(f"- {name} ({n})")

    L.append("\n## Échantillon par thème\n")
    L.append("_Avec mot-clé d'abord, puis couverts par plusieurs médias, puis les plus récents. "
             "Entre crochets : mots-clés trouvés. Le vrai classement arrive à l'étape 5._\n")
    for bid, arts in by_b.items():
        b = cfg.briefing(bid)
        L.append(f"### {b.emoji} {b.title}\n")
        top = sorted(arts, key=lambda a: (bool(a.keyword_hits.get(bid)), len(a.also_covered_by),
                                          a.published), reverse=True)[:sample]
        for a in top:
            extra = f" (+{len(a.also_covered_by)})" if a.also_covered_by else ""
            kws = ", ".join(a.keyword_hits.get(bid, [])[:4]) or "∅"
            L.append(f"- **{a.source}**{extra} · {a.region} · {a.published:%d/%m %H:%M} — "
                     f"{a.title}  `[{kws}]`")
        L.append("")
    return "\n".join(L) + "\n"


def save_selections(cfg: Config, selections: list, log=log, record_history: bool = True) -> None:
    import json
    from .rank import selection_report, selection_to_json
    from .storage import day_dir, save_text
    for sel in selections:
        d = day_dir() / sel.briefing_id
        d.mkdir(exist_ok=True)
        (d / "selected.json").write_text(
            json.dumps(selection_to_json(sel), ensure_ascii=False, indent=1), encoding="utf-8")
    report = selection_report(cfg, selections)
    path = save_text("selection.md", report)
    log(report.split("\nScore =")[0])
    log(f"Détail : {path}  (+ <thème>/selected.json)")
    from .rank import append_topic_history, topic_report
    from .storage import OUTPUT, today
    topics = topic_report(cfg, selections)
    log(f"Sujets : {save_text('topics.md', topics)}")
    if record_history and len(selections) == len(cfg.briefings):   # full runs only, so days are comparable
        append_topic_history(OUTPUT / "topic_history.csv", today(), selections)
    empty = [(sel.briefing_id, t) for sel in selections for t in sel.empty_topics]
    if empty:
        log("Sujets sans article retenu aujourd'hui : " + " ; ".join(f"{b} › {t}" for b, t in empty))


@dataclass
class PrepareResult:
    collect: CollectResult
    selections: list
    resolve_stats: object
    enrich_stats: object
    skipped: dict = field(default_factory=dict)   # briefing id → why no update is sent


def quiet_updates(cfg: Config, selections: list, editions: dict) -> dict:
    """Updates with too few new relevant articles: not worth a message (« rien de nouveau »)."""
    need = cfg.settings.min_new_articles
    return {sel.briefing_id: f"rien de nouveau : {len(sel.chosen)} article(s) nouveau(x) depuis "
                             f"{editions[sel.briefing_id].since_label} (minimum {need})"
            for sel in selections
            if sel.briefing_id in editions and editions[sel.briefing_id].update and len(sel.chosen) < need}


def prepare_day(cfg: Config, briefings: list[Briefing], partial: bool = False, log=log,
                editions: dict | None = None) -> PrepareResult:
    """Everything before the AI: fetch → clean → dedupe → rank → real links → full text → cache.
    partial=True (collect --only): the day's cache is UPDATED, never wiped."""
    from .storage import load_articles, merge_cache, save_articles, save_text
    res = collect_articles(cfg, briefings)
    if not partial:                       # full runs only, so that days are comparable
        from .health import record
        from .storage import OUTPUT, today
        record(OUTPUT / "source_health.csv", today(), res.fetches)
    report = collect_report(cfg, res)
    log("")
    log(report.split("## Points de vue")[0].split("## Échantillon")[0])
    log(f"Rapport complet : {save_text('collect.md', report)}")
    log("")
    selections = rank_all(cfg, briefings, res.articles, editions)
    skipped = quiet_updates(cfg, selections, editions or {})
    for bid, why in skipped.items():
        log(f"⏸ {bid} : {why} — pas d'envoi")
    selections = [sel for sel in selections if sel.briefing_id not in skipped]
    resolved = resolve_selected(cfg, selections, res.articles)
    stats = enrich_selected(cfg, selections, res.articles)
    to_save = res.articles
    if partial:
        try:
            to_save = merge_cache(load_articles(), res.articles, [b.id for b in briefings])
        except FileNotFoundError:
            pass
    log(f"Articles enregistrés : {save_articles(to_save)}")
    save_text("enrich.md", enrich_report(cfg, selections, stats, resolved))
    log("")
    save_selections(cfg, selections, log, record_history=not partial)
    return PrepareResult(res, selections, resolved, stats, skipped)
