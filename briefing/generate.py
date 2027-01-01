"""Generate one briefing from the saved selection, and save everything for review.

Reads output/<date>/<briefing>/selected.json (the ranked choice) + articles.json
(full texts, resolved URLs), so a generation can be repeated on identical input
while tuning the prompt.

Writes in output/<date>/<briefing>/:
  prompt.txt          exactly what was sent (system + user)
  raw_response.txt    exactly what the AI answered
  generation.json     model used, attempts, tokens, duration
and, via render_outputs() (also: `python -m briefing render`, no AI call):
  briefing.md         the briefing with [n] turned into outlet links + source list
  checks.json         automatic checks (validate.py)
  ../index.html       all briefings on one page, for reading and spot-checking
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone

from .llm import LLMError, generate
from .models import Article, Briefing, Config
from . import factcheck
from .prompts import arrange_articles, build_messages, content_level, estimate_tokens, french_date
from .storage import day_dir, load_snapshot, save_snapshot


def load_selection(briefing_id: str, articles: list[Article], date: str | None = None
                   ) -> tuple[list[Article], list[str]]:
    path = day_dir(date) / briefing_id / "selected.json"
    if not path.exists():
        raise FileNotFoundError(f"Pas de sélection pour « {briefing_id} » : lancez d'abord « collect ».")
    sel = json.loads(path.read_text(encoding="utf-8"))
    by_id = {a.id: a for a in articles}
    chosen = []
    for r in sel["chosen"]:
        if r["id"] in by_id:
            a = by_id[r["id"]]
            a.coverage = r.get("coverage", a.coverage)
            a.major = bool(r.get("major"))      # per briefing: the same article may be shared
            chosen.append(a)
    return chosen, sel.get("missing_regions", [])


CONDENSE_ABOVE = 1.0      # condense whenever longer than max_words (the brief: 600–1,500 words)

CONDENSE_PROMPT = """Tu es secrétaire de rédaction. Raccourcis la synthèse ci-dessous à environ {target} mots (jamais plus de {max_words}).

Règles impératives :
- Garde exactement la même structure : mêmes titres (## et ###), et dans chaque sujet les mêmes rubriques en gras (**Faits :**, **Analyse :**, **Monde / Afrique :** quand elles y sont), ainsi que les sections spéciales éventuelles.
- Supprime d'abord les répétitions, les détails secondaires et les phrases générales ; tu peux supprimer un sujet entier s'il est mineur.
- N'ajoute AUCUN fait, chiffre, nom ou citation. Garde les citations [n] telles quelles sur les phrases conservées.
- Réponds uniquement par la synthèse raccourcie.

SYNTHÈSE À RACCOURCIR :

{text}"""


def condense(cfg: Config, text: str, log=print) -> str | None:
    """Ask the AI to shorten its own briefing. Accepted only if it is shorter, keeps the
    sections, and cites nothing that was not already cited. Otherwise returns None."""
    from .validate import CITATION, cited_numbers, sections

    s = cfg.settings
    target = max(s.min_words, s.max_words - 200)
    log(f"  ✂️  {len(text.split())} mots : demande de version raccourcie (~{target} mots)")
    prompt = CONDENSE_PROMPT.format(target=target, max_words=s.max_words, text=text)
    try:
        res = generate([{"role": "user", "content": prompt}], side_models(cfg.models), log=log)
    except LLMError as e:
        log(f"  ✂️  échec du raccourcissement ({e}) : version longue conservée")
        return None
    short = res.text
    cites = lambda t: {n for g in CITATION.findall(t) for n in cited_numbers(g)}
    new_cites = cites(short) - cites(text)
    lost_sections = set(sections(text)) - set(sections(short))
    if len(short.split()) >= len(text.split()) or new_cites or lost_sections:
        log(f"  ✂️  version raccourcie refusée (mots {len(short.split())}, nouvelles citations {sorted(new_cites)}, "
            f"sections perdues {sorted(lost_sections)}) : version longue conservée")
        return None
    log(f"  ✂️  version raccourcie acceptée : {len(short.split())} mots ({res.model_id})")
    return short


class QualityError(LLMError):
    """The briefing failed a blocking check twice: it must not be delivered."""


# Failures of these checks block delivery (warnings never do)
BLOCKING_CHECKS = {"français", "structure", "longueur", "citations", "titres seuls", "attribution",
                   "points de vue"}
MIN_STORIES = 3
RESULT_FILES = ("raw_response.txt", "raw_response_long.txt", "raw_response_before_repair.txt",
                "raw_response_before_factcheck.txt",
                "raw_response_rejected_1.txt",
                "raw_response_rejected_2.txt", "briefing.md", "checks.json")


def edition_label(meta: dict) -> str:
    """« · mise à jour de 11h » for an update (from generation.json), else ""."""
    ed = meta.get("edition") or {}
    return f" · mise à jour de {ed['hour']:02d}h" if ed.get("update") else ""


def is_update(meta: dict) -> bool:
    return bool((meta.get("edition") or {}).get("update"))


def theme_config(cfg: Config, briefing: Briefing) -> Config:
    """A theme may have its own length ([[briefing]] min_words / max_words)."""
    if briefing.min_words is None and briefing.max_words is None:
        return cfg
    s = cfg.settings
    return replace(cfg, settings=replace(s, min_words=briefing.min_words or s.min_words,
                                         max_words=briefing.max_words or s.max_words))


def edition_config(cfg: Config, update: bool) -> Config:
    """An update (later edition of the day) has its own, shorter word limits."""
    if not update:
        return cfg
    s = cfg.settings
    return replace(cfg, settings=replace(s, min_words=s.update_min_words, max_words=s.update_max_words))


def trim_to_max(text: str, max_words: int, min_stories: int | None = None) -> str:
    """Last resort when condensing failed: drop whole stories from the END of the Analysis
    section (stories are ordered by importance) until the text fits — never below 3 stories.
    Only removes text, never rewrites it, so it cannot introduce an error.
    A closing « Sans actualité notable… » line of the Analysis section is kept."""
    import re
    min_stories = MIN_STORIES if min_stories is None else min_stories
    lines = text.splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith("## ") and "nalyse" in l), None)
    if start is None:      # an update: its stories sit under its one « ## » heading
        start = next((i for i, l in enumerate(lines) if l.startswith("## ")), None)
    if start is None:
        return text
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    stories = [i for i in range(start + 1, end) if lines[i].startswith("### ")]
    while len(" ".join(lines).split()) > max_words and len(stories) > min_stories:
        first = stories.pop()
        block = lines[first:end]
        keep = [l for l in block if re.match(r"\s*\**sans actualité notable", l, re.I)]
        lines[first:end] = keep + ([""] if keep else [])
        end = first + len(keep) + (1 if keep else 0)
    return "\n".join(lines)


def blocking_failures(checks) -> list:
    return [c for c in checks if c.status == "fail" and c.name in BLOCKING_CHECKS]


def side_models(models) -> list:
    """Models allowed for the cheap side steps (shortening, fact check): not the writing-only
    ones, so a paid backup is spent on writing briefings only."""
    return [m for m in models if not m.writing_only]


def models_after(models, used_id: str) -> list:
    """The enabled models in config order, starting AFTER the one that produced a bad briefing."""
    enabled = [m for m in models if m.enabled]
    i = next((k for k, m in enumerate(enabled) if m.id == used_id), -1)
    return enabled[i + 1:] + enabled[:i] if i >= 0 else enabled


def produce(cfg: Config, briefing: Briefing, chosen: list[Article], messages: list[dict],
            out, log=print, update: bool = False):
    """Generate → condense if too long → check. On a blocking failure, one more try with the
    next model; if that fails too, raise QualityError (the bad text is kept for review).
    Returns (text, LLMResult, checks, condensed_from_words, retried)."""
    from .validate import repair, validate

    models, retried, last_bad = list(cfg.models), False, None
    for attempt in (1, 2):
        res = generate(messages, models, log=log)
        text, condensed_from = res.text, None
        if len(text.split()) > cfg.settings.max_words * CONDENSE_ABOVE:
            (out / "raw_response_long.txt").write_text(text, encoding="utf-8")
            shorter = condense(cfg, text, log)
            if shorter:
                condensed_from, text = len(text.split()), shorter
        if len(text.split()) > cfg.settings.max_words:
            from .validate import story_range
            trimmed = trim_to_max(text, cfg.settings.max_words,
                                  1 if update else story_range(cfg.settings.max_words)[0])
            if trimmed != text:
                log(f"  ✂️  encore {len(text.split())} mots : derniers sujets retirés → {len(trimmed.split())} mots")
                condensed_from = condensed_from or len(text.split())
                text = trimmed
        repaired, fixes = repair(text, chosen)
        if fixes:
            (out / "raw_response_before_repair.txt").write_text(text, encoding="utf-8")
            log(f"  🔧 {fixes.detail} : " + " ; ".join(fixes.items[:4]))
            text = repaired
        verified = None
        if cfg.settings.fact_check:
            # an independent reader: the model after the writer (or the list again if it is alone)
            checker = (side_models(models_after(cfg.models, res.model_id))
                       or side_models(cfg.models))
            checked, verified = factcheck.fact_check(cfg, text, chosen, checker, log)
            if checked != text:
                (out / "raw_response_before_factcheck.txt").write_text(text, encoding="utf-8")
                text = checked
        checks = (validate(text, cfg, briefing, chosen, update=update) + ([fixes] if fixes else [])
                  + ([verified] if verified else []))
        bad = blocking_failures(checks)
        if not bad:
            return text, res, checks, condensed_from, retried
        last_bad = bad
        (out / f"raw_response_rejected_{attempt}.txt").write_text(text, encoding="utf-8")
        log(f"  ⛔ contrôles bloquants échoués ({res.model_id}) : "
            + "; ".join(f"{c.name} — {c.detail}" for c in bad))
        models = models_after(cfg.models, res.model_id)
        retried = True
        if attempt == 1 and models:
            log("  ↻ nouvelle rédaction avec le modèle suivant")
        else:
            break
    raise QualityError("contrôles qualité échoués : " + "; ".join(f"{c.name} ({c.detail})" for c in last_bad))


def load_empty_topics(briefing_id: str, date: str | None = None) -> list[str]:
    path = day_dir(date) / briefing_id / "selected.json"
    return json.loads(path.read_text(encoding="utf-8")).get("empty_topics", []) if path.exists() else []


def generate_briefing(cfg: Config, briefing: Briefing, articles: list[Article], log=print,
                      date: str | None = None, edition=None) -> dict:
    """`edition` (editions.Edition): an update gets the short format and its own word limits."""
    update = bool(edition and edition.update)
    cfg = edition_config(theme_config(cfg, briefing), update)
    chosen, missing = load_selection(briefing.id, articles, date)
    # Guardrail 1: articles with text first, few headline-only ones (the order is the numbering)
    chosen, dropped_titles = arrange_articles(chosen, cfg.settings.max_title_only, briefing)
    if dropped_titles:
        log(f"  {dropped_titles} article(s) dont on n'a que le titre écarté(s) (max {cfg.settings.max_title_only})")
    now = datetime.now(timezone.utc)
    empty = load_empty_topics(briefing.id, date)
    messages = build_messages(cfg, briefing, chosen, missing, now, empty_topics=empty,
                              update=edition if update else None)
    out = day_dir(date) / briefing.id
    (out / "prompt.txt").write_text(
        f"===== SYSTEM =====\n{messages[0]['content']}\n\n===== USER =====\n{messages[1]['content']}",
        encoding="utf-8")
    levels = {lvl: sum(1 for a in chosen if content_level(a) == lvl)
              for lvl in ("TEXTE COMPLET", "RÉSUMÉ", "TITRE SEUL")}
    log(f"  {len(chosen)} articles ({levels['TEXTE COMPLET']} complets, {levels['RÉSUMÉ']} résumés, "
        f"{levels['TITRE SEUL']} titres seuls) · ~{estimate_tokens(messages):,} jetons envoyés".replace(",", " "))

    # Snapshot of the articles THIS generation uses: [n] in the answer = sources.json[n-1],
    # whatever happens later to the shared cache (re-collection, re-ranking).
    save_snapshot(out / "sources.json", chosen)

    start = time.monotonic()
    meta = {"briefing_id": briefing.id, "date": now.isoformat(), "articles": len(chosen),
            "article_ids": [a.id for a in chosen],
            "content_levels": levels, "estimated_prompt_tokens": estimate_tokens(messages),
            "title_only_dropped": dropped_titles}
    if edition:
        meta["edition"] = {"hour": edition.slot.hour, "number": edition.slot.number,
                           "total": edition.slot.total, "update": update,
                           "since": edition.since.isoformat() if edition.since else None}
    # Never leave a previous run's results next to a new attempt: if this one fails, nobody must
    # open an old briefing.md / checks.json that looks valid.
    for stale in RESULT_FILES:
        (out / stale).unlink(missing_ok=True)
    try:
        text, res, checks, condensed_from, retried = produce(cfg, briefing, chosen, messages, out, log, update)
    except LLMError as e:
        meta.update(status="failed", error=str(e), elapsed_s=round(time.monotonic() - start, 1),
                    quality_failed=isinstance(e, QualityError))
        (out / "generation.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        raise
    if condensed_from:
        meta["condensed_from_words"] = condensed_from
    if retried:
        meta["regenerated_after_failed_checks"] = True
    meta["checks"] = {c.name: c.status for c in checks}
    meta["repairs"] = next((c.items for c in checks if c.name == "réparations"), [])
    fc = next((c for c in checks if c.name == "vérification IA"), None)
    if fc:
        meta["fact_check"] = asdict(fc)

    meta.update(status="ok", model=res.model_id, elapsed_s=round(time.monotonic() - start, 1),
                prompt_tokens=res.prompt_tokens, completion_tokens=res.completion_tokens,
                words=len(text.split()), attempts=[asdict(a) for a in res.attempts])
    from .validate import SLOW_DAY
    meta["quiet"] = bool(SLOW_DAY.search(text)) and len(text.split()) < cfg.settings.min_words
    (out / "raw_response.txt").write_text(text, encoding="utf-8")
    (out / "generation.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    log(f"  ✅ {res.model_id} · {meta['words']} mots · {meta['elapsed_s']} s · "
        f"jetons {res.prompt_tokens} → {res.completion_tokens}")
    return meta


def missing_article(article_id: str) -> Article:
    """Stand-in that keeps its POSITION when an article cannot be found: citation numbers
    must never shift onto the wrong source."""
    return Article(id=article_id, title="Article indisponible (absent des données enregistrées)", url="",
                   source="source indisponible", region="other", affiliation="independent",
                   language="", tier=3, published=None)


def generation_articles(briefing_id: str, articles: list[Article], date: str | None = None,
                        log=print) -> list[Article]:
    """The articles a generation used, in order ([n] = list[n-1]).
    1. sources.json snapshot (authoritative); URLs resolved later in the cache are picked up
    2. older runs without snapshot: frozen ids, with stand-ins for missing ones (never shift)
    3. no generation yet: the current selection"""
    d = day_dir(date) / briefing_id
    by_id = {a.id: a for a in articles}
    snap = d / "sources.json"
    if snap.exists():
        chosen = load_snapshot(snap)
        for a in chosen:                 # a Google link decoded after generation: use the real URL
            newer = by_id.get(a.id)
            if newer and "news.google.com" in a.url and "news.google.com" not in newer.url:
                a.url = newer.url
        return chosen
    gen = d / "generation.json"
    ids = json.loads(gen.read_text(encoding="utf-8")).get("article_ids") if gen.exists() else None
    if ids:
        missing = [n for n, i in enumerate(ids, 1) if i not in by_id]
        if missing:
            log(f"  ⚠️ {briefing_id} : articles {missing} introuvables dans le cache — "
                "affichés « source indisponible » (numérotation conservée)")
        return [by_id.get(i) or missing_article(i) for i in ids]
    try:
        return load_selection(briefing_id, articles, date)[0]
    except FileNotFoundError:
        return []


def render_outputs(cfg: Config, briefings: list[Briefing], articles: list[Article], log=print,
                   date: str | None = None):
    """For every briefing: briefing.md (links) + checks.json; then index.html with all of them.
    No AI call — can be re-run at any time."""
    from .render import PageSection, render_html_body, render_index, render_markdown
    from .validate import CheckResult, validate

    sections = []
    for b in briefings:
        d = day_dir(date) / b.id
        raw, gen = d / "raw_response.txt", d / "generation.json"
        meta = json.loads(gen.read_text(encoding="utf-8")) if gen.exists() else {}
        chosen = generation_articles(b.id, articles, date, log)
        if not raw.exists() or meta.get("status") == "failed":
            for stale in ("briefing.md", "checks.json"):     # nothing that looks like a valid result
                (d / stale).unlink(missing_ok=True)
            sections.append(PageSection(b.id, b.emoji, b.title, "", chosen, meta, [],
                                        error=meta.get("error", "pas encore générée")))
            continue
        text = raw.read_text(encoding="utf-8")
        when = datetime.fromisoformat(meta["date"]) if meta.get("date") else datetime.now(timezone.utc)
        md, stats = render_markdown(f"{b.emoji} {b.title}", french_date(when) + edition_label(meta), text, chosen)
        sources = "\n".join(f"{n}. **{a.source}** ({a.region}, {a.affiliation}) — {content_level(a)} — "
                            + (f"[{a.title}]({a.url})" if a.url else a.title) for n, a in enumerate(chosen, 1))
        (d / "briefing.md").write_text(md + f"\n## Sources\n\n{sources}\n", encoding="utf-8")
        body, _ = render_html_body(text, chosen)
        checks = validate(text, edition_config(theme_config(cfg, b), is_update(meta)), b, chosen,
                          update=is_update(meta))
        if meta.get("repairs"):     # done before the checks, at generation time
            checks.append(CheckResult("réparations", "warn",
                                      f"{len(meta['repairs'])} correction(s) automatique(s)", meta["repairs"]))
        if meta.get("fact_check"):
            checks.append(CheckResult(**meta["fact_check"]))
        (d / "checks.json").write_text(json.dumps([asdict(c) for c in checks], ensure_ascii=False, indent=1),
                                       encoding="utf-8")
        if stats.dropped_invalid or stats.removed_urls:
            log(f"  {b.id} : {stats.dropped_invalid} citation(s) invalide(s) retirée(s), "
                f"{stats.removed_urls} URL retirée(s)")
        sections.append(PageSection(b.id, b.emoji, b.title + edition_label(meta), body, chosen, meta, checks))

    label = french_date(datetime.now(timezone.utc) if not date else datetime.fromisoformat(date))
    index = day_dir(date) / "index.html"
    index.write_text(render_index(label, sections), encoding="utf-8")
    return index
