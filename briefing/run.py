"""`run` — the whole daily chain in one command (this is what the scheduler will call).

    0. editions  per theme: full briefing, or short update since the last edition sent today
    1. prepare   collect → clean → rank → real links → full text   (pipeline.prepare_day)
                 an update with too few new articles stops here (« rien de nouveau », not sent)
    2. write + deliver, ONE THEME AT A TIME, each isolated (an error in one never stops the
                 others): as soon as a theme is written it goes to Telegram (only with --send; a
                 failed briefing → short notice), and run_summary.json is saved again.
                 So a run stopped by the time limit has still delivered every finished theme, and
                 the workflow leaves a marker for each one: the next hourly check only writes the
                 themes still missing (never the whole day again).
    3. render    briefing.md, checks.json, index.html
    4. summary   terminal table + run_summary.json + run_summary.md

Exit code: 0 if every briefing was produced (and delivered, when delivery is on), else 1 —
the scheduler turns a non-zero exit into a failure e-mail to the repository owner.
"""
from __future__ import annotations

import json
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from .models import Briefing, Config
from .storage import day_dir, today
from .utils import log as default_log


@dataclass
class BriefingOutcome:
    id: str
    title: str
    status: str = "pending"            # "ok" | "failed" | "skipped" (update with nothing new)
    model: str = ""
    words: int | None = None
    elapsed_s: float | None = None
    warnings: list[str] = field(default_factory=list)
    regenerated: bool = False
    condensed_from: int | None = None
    error: str = ""
    delivered: str = "skipped"         # "skipped" | "sent" | "notice" | "failed"
    benchmark: str = ""                # « 3/5 »: Google News top stories of the theme in the briefing
    edition_hour: int | None = None    # scheduled hour (UTC) of this edition
    update: bool = False               # a short update (an earlier edition was sent today)


@dataclass
class RunReport:
    date: str
    started: str
    mode: str                          # "normal" | "test"
    briefings: list[BriefingOutcome]
    sources_ok: int = 0
    sources_total: int = 0
    sources_failed: list[str] = field(default_factory=list)
    sources_rescued: list[str] = field(default_factory=list)    # saved by their plan B today
    sources_to_fix: list[str] = field(default_factory=list)     # failing several days in a row
    unique_articles: int = 0
    google_links: dict = field(default_factory=dict)
    fulltext: dict = field(default_factory=dict)
    empty_topics: list[str] = field(default_factory=list)
    duration_s: float = 0.0
    fatal: str = ""                    # the run could not even prepare the articles
    benchmark_notes: list[str] = field(default_factory=list)   # top stories we missed, and where
    index: str = ""

    @property
    def failed(self) -> list[BriefingOutcome]:
        return [b for b in self.briefings if b.status not in ("ok", "skipped") or b.delivered == "failed"]

    @property
    def exit_code(self) -> int:
        return 1 if self.fatal or self.failed else 0


def _short(e: BaseException) -> str:
    return f"{type(e).__name__}: {e}"[:300]


def run_daily(cfg: Config, briefings: list[Briefing], deliver: bool = False, log=default_log,
              slots: dict | None = None) -> RunReport:
    from . import sent as sent_memory
    from .editions import plan
    from .generate import generate_briefing, render_outputs
    from .pipeline import prepare_day
    from .storage import OUTPUT
    from .llm import reset_quota_state

    reset_quota_state()              # a new run starts with no "free quota used up" memory
    start = time.monotonic()
    rep = RunReport(date=today(), started=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    mode="normal" if deliver else "test",
                    briefings=[BriefingOutcome(b.id, f"{b.emoji} {b.title}") for b in briefings])
    # 0. editions — full briefing, or update since what was already sent today
    editions = plan(cfg, briefings, slots or {}, datetime.now(timezone.utc),
                    sent_memory.load(OUTPUT / sent_memory.FILE), rep.date)
    for out in rep.briefings:
        ed = editions[out.id]
        out.edition_hour, out.update = ed.slot.hour, ed.update
    # an update run must not count as the day's full collection (source health, topic history)
    partial = len(briefings) < len(cfg.briefings) or any(e.update for e in editions.values())

    # 1. prepare — if this fails, nothing can be written today: every briefing is a failure
    log(f"══ Veille du {rep.date} — {len(briefings)} thème(s) — mode {rep.mode}")
    for b in briefings:
        ed = editions[b.id]
        log(f"   {b.id} : édition de {ed.slot.hour:02d}h ({ed.slot.number}/{ed.slot.total}) — "
            + (f"mise à jour depuis {ed.since_label} UTC" if ed.update else "synthèse complète"))
    try:
        prep = prepare_day(cfg, briefings, partial=partial, log=log, editions=editions)
        for out in rep.briefings:
            if out.id in prep.skipped:
                out.status, out.error = "skipped", prep.skipped[out.id]
        c = prep.collect
        rep.sources_ok = sum(1 for f in c.fetches if f.ok)
        rep.sources_total = len(c.fetches)
        rep.sources_failed = [f"{f.label[:60]} — {f.error}" for f in c.fetches if not f.ok]
        rep.sources_rescued = [f"{f.label} (via {'autre adresse' if f.via == 'fallback_url' else 'Google site:'} ; "
                               f"principal : {f.primary_error})" for f in c.fetches if f.ok and f.via != "primary"]
        from .health import failing_streaks
        from .storage import OUTPUT
        rep.sources_to_fix = [f"{s.source} — en panne depuis {s.days} jours ({s.last_error[:120]})"
                              for s in failing_streaks(OUTPUT / "source_health.csv")]
        rep.unique_articles = len(c.articles)
        if prep.resolve_stats:
            r = prep.resolve_stats
            rep.google_links = {"decoded": r.decoded, "publisher": r.publisher_rss, "bing": r.bing,
                                "own_collection": r.own_collection, "title_only": r.failed,
                                "google_blocked": r.google_blocked}
        e = prep.enrich_stats
        rep.fulltext = {"ok": e.count("ok") + e.count("rss") + e.count("disguise") + e.count("archive") + e.count("twin"),
                        "rss": e.count("rss"), "disguise": e.count("disguise"), "archive": e.count("archive"),
                        "twin": e.count("twin"), "short": e.count("short"),
                        "errors": e.count("http_error") + e.count("error")}
        rep.empty_topics = [f"{s.briefing_id} › {t}" for s in prep.selections for t in s.empty_topics]
    except Exception as e:                       # network down, disk full, bug…
        rep.fatal = f"préparation impossible : {_short(e)}"
        log(f"❌ {rep.fatal}\n{traceback.format_exc(limit=3)}")
        for b in rep.briefings:
            b.status, b.error = "failed", rep.fatal

    _save(rep, start)              # themes not reached yet stay « pending » (no marker → retried)

    # 2. write + deliver — one theme at a time, each isolated
    articles = load_articles_safe() if not rep.fatal else []
    if deliver:
        log("Envoi Telegram : chaque thème part dès qu'il est écrit")
    for b, out in zip(briefings, rep.briefings):
        if not rep.fatal and out.status != "skipped":
            log(f"\n=== {b.emoji} {b.title}" + (f" — {editions[b.id].label}" if editions[b.id].update else ""))
            try:
                meta = generate_briefing(cfg, b, articles, log=log, edition=editions[b.id])
                out.status, out.model, out.words = "ok", meta.get("model", ""), meta.get("words")
                if editions[b.id].update and meta.get("quiet"):
                    out.status, out.error = "skipped", "rien de nouveau selon l'IA (avis de journée calme)"
                out.elapsed_s = meta.get("elapsed_s")
                out.regenerated = bool(meta.get("regenerated_after_failed_checks"))
                out.condensed_from = meta.get("condensed_from_words")
                out.warnings = [k for k, v in (meta.get("checks") or {}).items() if v == "warn"]
            except Exception as e:               # LLM failure, quality failure, or an unexpected bug
                out.status, out.error = "failed", _short(e)
                log(f"  ❌ {out.error}")
        if deliver:
            _deliver_one(cfg, b, out, articles, rep, log)
        _save(rep, start)

    # 3. render — even with failures (the page shows « synthèse indisponible »)
    try:
        rep.index = str(render_outputs(cfg, list(cfg.briefings), load_articles_safe(), log))
    except Exception as e:
        log(f"⚠️ rendu impossible : {_short(e)}")

    # 5. benchmark — after delivery, so it never delays sending; full briefings only
    if cfg.settings.benchmark and not rep.fatal:
        _benchmark(cfg, briefings, rep, log)

    _save(rep, start)
    log("\n" + summary_markdown(rep))
    return rep


def _deliver_one(cfg: Config, b: Briefing, out: BriefingOutcome, articles, rep: RunReport, log) -> None:
    """Send one theme right after it was written (a failed briefing → short notice). A skipped
    edition sends nothing, nor does a failed UPDATE (the reader already has the day's briefing)."""
    from .deliver import TelegramError, deliver_day
    if out.status == "skipped" or (out.update and out.status == "failed"):
        return
    try:
        res = deliver_day(cfg, [b], articles, log=log)
        r = res[0] if res else None
        out.delivered = r.status if r else "failed"
        if r and r.errors:
            out.error = (out.error + " ; " if out.error else "") + "envoi : " + r.errors[0]
    except TelegramError as e:
        log(f"  ❌ envoi impossible : {e}")
        out.delivered = "failed"
        out.error = (out.error + " ; " if out.error else "") + f"envoi : {e}"
    except Exception as e:                       # never let one theme's delivery stop the others
        log(f"  ❌ envoi impossible : {_short(e)}")
        out.delivered = "failed"
        out.error = (out.error + " ; " if out.error else "") + f"envoi : {_short(e)}"
    if out.delivered == "sent":
        _remember_sent(b, out, rep, articles, log)


def _remember_sent(b: Briefing, out: BriefingOutcome, rep: RunReport, articles, log) -> None:
    """Record the articles CITED by a briefing that reached Telegram (sent_history.csv), so that
    later editions and the next days do not serve them again. Never stops the run."""
    from . import sent
    from .generate import generation_articles
    from .storage import OUTPUT, day_dir
    try:
        raw = day_dir() / b.id / "raw_response.txt"
        if not raw.exists():
            return
        used = sent.cited_articles(raw.read_text(encoding="utf-8"), generation_articles(b.id, articles))
        edition = f"{out.edition_hour:02d}" if out.edition_hour is not None else ""
        n = sent.record(OUTPUT / sent.FILE, rep.date, b.id, used, edition, rep.started)
        log(f"  Mémoire des envois : {n} article(s) cité(s) enregistré(s) (ne seront pas resservis)")
    except Exception as e:
        log(f"  ⚠️ mémoire des envois non mise à jour : {_short(e)}")


def _benchmark(cfg: Config, briefings: list[Briefing], rep: RunReport, log) -> None:
    """Compare each full briefing with Google News top stories (benchmark.md). Never stops the run."""
    from .benchmark import STAGES, run_benchmark
    todo = [b for b, out in zip(briefings, rep.briefings) if out.status == "ok" and not out.update]
    if not todo:
        return
    log("\n══ Référence : sujets à la une de Google Actualités")
    try:
        results = {r.briefing_id: r for r in run_benchmark(cfg, todo, load_articles_safe(), log)}
    except Exception as e:
        log(f"⚠️ référence impossible : {_short(e)}")
        return
    for out in rep.briefings:
        r = results.get(out.id)
        if not r or not r.rows:
            continue
        out.benchmark = r.score
        log(f"  {out.title} : {r.score} sujets à la une dans la synthèse")
        for h, stage, _ in r.rows:
            if stage != "written":
                rep.benchmark_notes.append(f"{out.title} — {STAGES[stage]} : « {h.title[:90]} »")


def load_articles_safe():
    from .storage import load_articles
    try:
        return load_articles()
    except FileNotFoundError:
        return []


def summary_markdown(rep: RunReport) -> str:
    icon = lambda b: "⏸" if b.status == "skipped" else ("✅" if b.status == "ok" and b.delivered != "failed" else "❌")
    L = [f"## Veille du {rep.date} — {'✅ tout est passé' if not rep.exit_code else '❌ échec(s)'}", "",
         f"Mode : **{rep.mode}** · durée : {rep.duration_s / 60:.1f} min · sources : "
         f"{rep.sources_ok}/{rep.sources_total} · articles uniques : {rep.unique_articles}", ""]
    if rep.fatal:
        L += [f"**Erreur bloquante :** {rep.fatal}", ""]
    if rep.sources_to_fix:
        L += ["### 🔧 Sources à réparer", "",
              "En panne plusieurs jours de suite, plan B compris. Remplacer l'adresse dans config.toml, "
              "ajouter une adresse de secours (`fallback_urls`) ou mettre `enabled = false`.", ""]
        L += [f"- {s}" for s in rep.sources_to_fix] + [""]
    L += ["| | Thème | Modèle | Mots | Avertissements | Envoi | Problème |",
          "|---|---|---|---:|---|---|---|"]
    for b in rep.briefings:
        extra = []
        if b.regenerated:
            extra.append("réécrite")
        if b.condensed_from:
            extra.append(f"raccourcie ({b.condensed_from} →)")
        warn = ", ".join(b.warnings + extra) or "—"
        name = b.title + (f" — maj {b.edition_hour:02d}h" if b.update else "")
        L.append(f"| {icon(b)} | {name} | {b.model or '—'} | {b.words or '—'} | {warn} | "
                 f"{b.delivered} | {b.error[:120] if b.error else ''} |")
    if any(b.benchmark for b in rep.briefings):
        L += ["", "### 📏 Référence : sujets à la une de Google Actualités", "",
              " · ".join(f"{b.title} {b.benchmark}" for b in rep.briefings if b.benchmark)]
        if rep.benchmark_notes:
            L += ["", "Manqués (et où) :"] + [f"- {n}" for n in rep.benchmark_notes[:25]]
        L.append("Détail : benchmark.md")
    if rep.google_links:
        g = rep.google_links
        L += ["", f"Liens Google : {g['decoded']} décodés, {g['publisher']} retrouvés chez l'éditeur, "
                  f"{g.get('bing', 0)} via Bing, "
                  f"{g['title_only']} restés en titre seul"
              + (" — ⚠️ Google a limité les requêtes" if g.get("google_blocked") else "")]
    if rep.fulltext:
        f = rep.fulltext
        L.append(f"Texte complet : {f['ok']} réussis (dont {f.get('rss', 0)} pris dans le flux RSS, "
                 f"{f.get('disguise', 0)} déguisés, {f.get('archive', 0)} via une archive, "
                 f"{f.get('twin', 0)} chez un autre média du même sujet), {f['short']} trop courts, "
                 f"{f['errors']} échecs")
    if rep.sources_rescued:
        L += ["", f"Sources sauvées par leur plan B ({len(rep.sources_rescued)}) : "
              + " ; ".join(rep.sources_rescued[:10])]
    if rep.sources_failed:
        L += ["", f"Sources sans réponse ({len(rep.sources_failed)}) : "
              + " ; ".join(rep.sources_failed[:10])]
    if rep.empty_topics:
        L += ["", "Sujets sans article retenu : " + " ; ".join(rep.empty_topics)]
    if rep.index:
        L += ["", f"Page de lecture : {rep.index}"]
    return "\n".join(L) + "\n"


def _save(rep: RunReport, start: float | None = None) -> None:
    """Written after preparation, after EVERY theme and at the end: if the run is stopped (time
    limit), the workflow still knows which themes were delivered and leaves their markers."""
    if start is not None:
        rep.duration_s = round(time.monotonic() - start, 1)
    d = day_dir()
    data = asdict(rep)
    data["exit_code"] = rep.exit_code
    (d / "run_summary.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    (d / "run_summary.md").write_text(summary_markdown(rep), encoding="utf-8")
