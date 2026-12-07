"""`run` — the whole daily chain in one command (this is what the scheduler will call).

    1. prepare   collect → clean → rank → real links → full text   (pipeline.prepare_day)
    2. write     the briefings, EACH ISOLATED: an error in one (even a bug) never stops the others
    3. render    briefing.md, checks.json, index.html
    4. deliver   Telegram, only with --send (a failed briefing → short notice)
    5. summary   terminal table + run_summary.json + run_summary.md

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
    status: str = "pending"            # "ok" | "failed"
    model: str = ""
    words: int | None = None
    elapsed_s: float | None = None
    warnings: list[str] = field(default_factory=list)
    regenerated: bool = False
    condensed_from: int | None = None
    error: str = ""
    delivered: str = "skipped"         # "skipped" | "sent" | "notice" | "failed"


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
    index: str = ""

    @property
    def failed(self) -> list[BriefingOutcome]:
        return [b for b in self.briefings if b.status != "ok" or b.delivered == "failed"]

    @property
    def exit_code(self) -> int:
        return 1 if self.fatal or self.failed else 0


def _short(e: BaseException) -> str:
    return f"{type(e).__name__}: {e}"[:300]


def run_daily(cfg: Config, briefings: list[Briefing], deliver: bool = False, log=default_log) -> RunReport:
    from .generate import generate_briefing, render_outputs
    from .pipeline import prepare_day
    from .storage import load_articles

    start = time.monotonic()
    rep = RunReport(date=today(), started=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    mode="normal" if deliver else "test",
                    briefings=[BriefingOutcome(b.id, f"{b.emoji} {b.title}") for b in briefings])
    partial = len(briefings) < len(cfg.briefings)

    # 1. prepare — if this fails, nothing can be written today: every briefing is a failure
    log(f"══ Veille du {rep.date} — {len(briefings)} thème(s) — mode {rep.mode}")
    try:
        prep = prepare_day(cfg, briefings, partial=partial, log=log)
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

    # 2. write — one briefing at a time, each isolated
    if not rep.fatal:
        articles = load_articles()
        for b, out in zip(briefings, rep.briefings):
            log(f"\n=== {b.emoji} {b.title}")
            try:
                meta = generate_briefing(cfg, b, articles, log=log)
                out.status, out.model, out.words = "ok", meta.get("model", ""), meta.get("words")
                out.elapsed_s = meta.get("elapsed_s")
                out.regenerated = bool(meta.get("regenerated_after_failed_checks"))
                out.condensed_from = meta.get("condensed_from_words")
                out.warnings = [k for k, v in (meta.get("checks") or {}).items() if v == "warn"]
            except Exception as e:               # LLM failure, quality failure, or an unexpected bug
                out.status, out.error = "failed", _short(e)
                log(f"  ❌ {out.error}")

    # 3. render — even with failures (the page shows « synthèse indisponible »)
    try:
        rep.index = str(render_outputs(cfg, list(cfg.briefings), load_articles(), log))
    except Exception as e:
        log(f"⚠️ rendu impossible : {_short(e)}")

    # 4. deliver — every briefing produced, a short notice for each failed one
    if deliver:
        from .deliver import TelegramError, deliver_day
        log("\n══ Envoi Telegram")
        try:
            sent = {r.briefing_id: r for r in deliver_day(cfg, briefings, load_articles(), log=log)}
            for b in rep.briefings:
                r = sent.get(b.id)
                b.delivered = r.status if r else "failed"
                if r and r.errors:
                    b.error = (b.error + " ; " if b.error else "") + "envoi : " + r.errors[0]
        except TelegramError as e:
            log(f"❌ envoi impossible : {e}")
            for b in rep.briefings:
                b.delivered = "failed"
                b.error = (b.error + " ; " if b.error else "") + f"envoi : {e}"

        _remember_sent(cfg, briefings, rep, log)

    rep.duration_s = round(time.monotonic() - start, 1)
    _save(rep)
    log("\n" + summary_markdown(rep))
    return rep


def _remember_sent(cfg: Config, briefings: list[Briefing], rep: RunReport, log) -> None:
    """Record the articles CITED by every briefing that reached Telegram (sent_history.csv), so
    that the next days do not serve them again. Never stops the run."""
    from . import sent
    from .generate import generation_articles
    from .storage import OUTPUT, day_dir
    try:
        articles = load_articles_safe()
        total = 0
        for b, out in zip(briefings, rep.briefings):
            raw = day_dir() / b.id / "raw_response.txt"
            if out.delivered != "sent" or not raw.exists():
                continue
            used = sent.cited_articles(raw.read_text(encoding="utf-8"), generation_articles(b.id, articles))
            total += sent.record(OUTPUT / sent.FILE, rep.date, b.id, used)
        log(f"Mémoire des envois : {total} article(s) cité(s) enregistré(s) (ne seront pas resservis)")
    except Exception as e:
        log(f"⚠️ mémoire des envois non mise à jour : {_short(e)}")


def load_articles_safe():
    from .storage import load_articles
    try:
        return load_articles()
    except FileNotFoundError:
        return []


def summary_markdown(rep: RunReport) -> str:
    icon = lambda b: "✅" if b.status == "ok" and b.delivered != "failed" else "❌"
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
        L.append(f"| {icon(b)} | {b.title} | {b.model or '—'} | {b.words or '—'} | {warn} | "
                 f"{b.delivered} | {b.error[:120] if b.error else ''} |")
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


def _save(rep: RunReport) -> None:
    d = day_dir()
    data = asdict(rep)
    data["exit_code"] = rep.exit_code
    (d / "run_summary.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    (d / "run_summary.md").write_text(summary_markdown(rep), encoding="utf-8")
