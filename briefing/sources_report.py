"""`sources` command — health and coverage report for every feed and search.

Answers three questions:
  1. Is each feed alive, and does it publish recent articles?
  2. Do the Google News searches work from this machine?
  3. Does each briefing (and each geopolitical viewpoint) have enough live sources?
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from .collect import FetchResult, entry_datetime, fetch_feeds, fetch_searches
from .models import Briefing, Config


def _freshness(result: FetchResult, cutoff: datetime) -> tuple[int, int, float | None]:
    """(recent entries, undated entries, age in hours of the newest entry)."""
    now = datetime.now(timezone.utc)
    dates = [entry_datetime(e) for e in result.entries]
    recent = sum(1 for d in dates if d and d >= cutoff)
    undated = sum(1 for d in dates if d is None)
    known = [d for d in dates if d]
    newest_age = (now - max(known)).total_seconds() / 3600 if known else None
    return recent, undated, newest_age


def _status(result: FetchResult, recent: int) -> str:
    if not result.ok:
        return "❌"
    if recent == 0:
        return "⚠️"
    return "✅"


def _age(hours: float | None) -> str:
    if hours is None:
        return "?"
    hours = max(hours, 0.0)          # dates a few minutes in the future showed as « -0 h »
    return f"{hours:.0f} h" if hours < 72 else f"{hours / 24:.0f} j"


PLAN_B = {"fallback_url": "autre adresse", "google_site": "Google site:"}


def _problem(r) -> str:
    if r.ok and r.via != "primary":
        return f"🛟 sauvé par plan B ({PLAN_B.get(r.via, r.via)}) — adresse principale : {r.primary_error}"
    return r.error


def build_report(cfg: Config, briefings: list[Briefing]) -> tuple[str, bool]:
    """Fetch everything and return (markdown report, all_feeds_ok)."""
    cutoff = datetime.now(timezone.utc) - timedelta(hours=cfg.settings.lookback_hours)
    feed_results = fetch_feeds(cfg, briefings)
    search_results = fetch_searches(cfg, briefings)
    by_feed = {r.feed.id: r for r in feed_results}
    L: list[str] = []
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    L.append(f"# Rapport des sources — {stamp}\n")
    L.append(f"Fenêtre : {cfg.settings.lookback_hours} dernières heures.\n")
    L.append("✅ actif · ⚠️ répond mais rien de récent · ❌ en panne\n")

    # ---- 1. Feeds ---------------------------------------------------------
    L.append("## 1. Flux RSS\n")
    L.append("| | Flux | Région | Articles | Récents | Sans date | Plus récent | Temps | Problème |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---|")
    feed_stats = {}
    for r in sorted(feed_results, key=lambda r: (r.ok, r.feed.id)):
        recent, undated, newest = _freshness(r, cutoff)
        feed_stats[r.feed.id] = recent
        L.append(f"| {_status(r, recent)} | `{r.feed.id}` | {r.feed.region} | {len(r.entries)} | "
                 f"{recent} | {undated} | {_age(newest)} | {r.elapsed_s:.1f} s | {_problem(r)} |")
    dead = [r for r in feed_results if not r.ok]
    stale = [r for r in feed_results if r.ok and feed_stats[r.feed.id] == 0]
    L.append(f"\n**{len(feed_results) - len(dead) - len(stale)} actifs, {len(stale)} sans article récent, "
             f"{len(dead)} en panne** sur {len(feed_results)}.\n")

    # ---- 2. Searches ------------------------------------------------------
    L.append("## 2. Recherches (Google Actualités)\n")
    if not search_results:
        L.append("Recherches désactivées dans la configuration.\n")
    else:
        L.append("| | Thème | Recherche | Moteur | Articles | Récents | Problème |")
        L.append("|---|---|---|---|---:|---:|---|")
        for r in search_results:
            recent, _, _ = _freshness(r, cutoff)
            q = r.query.query if len(r.query.query) <= 60 else r.query.query[:57] + "…"
            q = q.replace("|", "\\|")
            L.append(f"| {_status(r, recent)} | {r.briefing_id} | [{r.query.edition}] {q} | "
                     f"{r.engine} | {len(r.entries)} | {recent} | {r.error} |")
        g = [r for r in search_results if r.engine == "google_news"]
        g_ok = sum(1 for r in g if r.ok)
        L.append(f"\n**Google Actualités : {g_ok}/{len(g)} recherches ont répondu.**")
        if g and g_ok == 0:
            L.append("\n> ⚠️ Google Actualités ne répond pas du tout depuis cette machine "
                     "(blocage probable). Les thèmes dépendront des flux RSS.")
        L.append("")

    # ---- 3. Coverage per briefing ------------------------------------------
    L.append("## 3. Couverture par thème\n")
    L.append("| Thème | Flux actifs | Articles récents (flux) | Articles récents (recherche) | Part recherche |")
    L.append("|---|---:|---:|---:|---:|")
    warnings = []
    for b in briefings:
        live = [f for f in b.feeds if f.id in by_feed and by_feed[f.id].ok and feed_stats.get(f.id, 0) > 0]
        from_feeds = sum(feed_stats.get(f.id, 0) for f in b.feeds)  # before keyword filtering
        from_search = sum(_freshness(r, cutoff)[0] for r in search_results if r.briefing_id == b.id)
        total = from_feeds + from_search
        share = f"{100 * from_search / total:.0f} %" if total else "-"
        L.append(f"| {b.emoji} {b.id} | {len(live)}/{len(b.feeds)} | {from_feeds} | {from_search} | {share} |")
        if len(live) < 3:
            warnings.append(f"**{b.id}** : seulement {len(live)} flux actif(s) avec des articles récents "
                            "(objectif : au moins 3).")
        if total and from_search / total > 0.6:
            warnings.append(f"**{b.id}** : dépend à plus de 60 % de la recherche Google.")
    L.append("\n_Note : les articles des flux généralistes ne sont pas encore filtrés par mots-clés._\n")

    # ---- 4. Viewpoints ----------------------------------------------------
    for b in briefings:
        if not b.required_regions:
            continue
        L.append(f"## 4. Points de vue — {b.id}\n")
        L.append("| Point de vue | Flux actifs | Articles récents |")
        L.append("|---|---|---:|")
        for region in b.required_regions:
            feeds = [f for f in b.feeds if f.region == region]
            live = [f.id for f in feeds if f.id in by_feed and by_feed[f.id].ok and feed_stats.get(f.id, 0) > 0]
            count = sum(feed_stats.get(f.id, 0) for f in feeds)
            mark = "✅" if len(live) >= 2 else ("⚠️" if live else "❌")
            L.append(f"| {mark} {region} | {', '.join(live) or '—'} | {count} |")
            if len(live) < 2:
                warnings.append(f"**{b.id} / {region}** : {len(live)} flux actif(s) (objectif : 2).")
        L.append("")

    # ---- 5. Summary of issues --------------------------------------------
    L.append("## 5. À corriger\n")
    for r in dead:
        L.append(f"- ❌ Flux `{r.feed.id}` en panne : {r.error} — {r.url}")
    for r in stale:
        L.append(f"- ⚠️ Flux `{r.feed.id}` : aucun article dans les {cfg.settings.lookback_hours} dernières heures")
    for w in warnings:
        L.append(f"- {w}")
    if not (dead or stale or warnings):
        L.append("Rien à signaler.")

    return "\n".join(L) + "\n", not dead


def run_sources(cfg: Config, briefings: list[Briefing], output_dir: Path) -> tuple[Path, str, bool]:
    report, ok = build_report(cfg, briefings)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"sources-{datetime.now(timezone.utc):%Y-%m-%d_%H%M}.md"
    path.write_text(report, encoding="utf-8")
    return path, report, ok
