"""Guardrail 4 — a second AI reads every fact sentence next to the articles it cites.

The mechanical guardrails (validate.repair) catch figures and names that are not in the
sources. They cannot see a claim that uses the right words but says more than the source
(« X a signé » when the article says « X négocie »). This step asks another model, sentence by
sentence: do the cited articles say this? Sentences answered NON are removed — never rewritten.

Safety rules, so that a confused checker cannot damage a good briefing:
  - the checker is the model AFTER the writer in the config order (an independent reader);
  - an unreadable answer, or one rejecting more than MAX_REMOVED_SHARE of the sentences,
    changes nothing (reported as a warning);
  - any error (rate limit, no model) changes nothing: the briefing goes on without this step.

Cost: one extra call per briefing on the free models (≈ 30–90 s), no server involved.
"""
from __future__ import annotations

import re

from . import llm
from .models import Article, Config
from .prompts import content_level
from .validate import (CITATION, CheckResult, _SENTENCE_END, _body, cited_numbers, filter_sentences,
                       line_kinds)

MAX_REMOVED_SHARE = 0.35     # more NON than this = the checker is unreliable today: keep the text
MAX_CLAIMS = 80
SOURCE_WORDS = 600           # words of each cited article shown to the checker

PROMPT = """Tu es vérificateur de faits pour une revue de presse. Pour chaque AFFIRMATION ci-dessous, dis si les SOURCES qu'elle cite la soutiennent.

Réponds OUI si les sources citées disent bien cela. Une traduction, un arrondi, une reformulation fidèle ou un résumé de plusieurs sources citées comptent comme OUI.
Réponds NON si l'affirmation contient un fait, un chiffre, un nom, un lieu, une date ou une cause que les sources citées ne contiennent pas, ou si elle affirme plus que les sources (par exemple « a signé » quand la source dit « négocie »).
Pour une source marquée TITRE SEUL, seul le titre compte.

Format de réponse STRICT, une ligne par affirmation, rien d'autre :
A1: OUI
A2: NON — raison en quelques mots

SOURCES
{sources}

AFFIRMATIONS
{claims}"""


def claims_of(text: str, n_articles: int) -> list[tuple[str, list[int]]]:
    """Fact sentences carrying at least one valid citation, exactly as filter_sentences splits
    them (so a verdict can be mapped back to its sentence)."""
    out = []
    for line, kind in line_kinds(text):
        if kind != "fact":
            continue
        for sent in _SENTENCE_END.split(line):
            refs = sorted({n for g in CITATION.findall(sent) for n in cited_numbers(g) if 1 <= n <= n_articles})
            if refs and len(_body(sent).split()) >= 4:
                out.append((sent, refs))
    return out[:MAX_CLAIMS]


def _source(n: int, a: Article) -> str:
    level = content_level(a)
    body = a.full_text or a.summary
    body = " ".join(body.split()[:SOURCE_WORDS]) if body else ""
    return f"[{n}] {a.source} — {level}\nTitre : {a.title}" + (f"\nTexte : {body}" if body else "")


def build_prompt(claims: list[tuple[str, list[int]]], articles: list[Article]) -> str:
    cited = sorted({n for _, refs in claims for n in refs})
    sources = "\n\n".join(_source(n, articles[n - 1]) for n in cited)
    lines = "\n".join(f"A{i}: {' '.join(_body(s).split())} (sources {refs})"
                      for i, (s, refs) in enumerate(claims, 1))
    return PROMPT.format(sources=sources, claims=lines)


VERDICT = re.compile(r"^[^\w\n]*A[ \t]*(\d+)[ \t]*[:.)\-–][ \t]*\**[ \t]*(OUI|NON)\b\**[ \t]*[—–:\-]*[ \t]*(.*)$",
                     re.I | re.M)


def parse(answer: str) -> dict[int, tuple[bool, str]]:
    """{claim number: (supported, reason)} — the last verdict wins if a number repeats."""
    return {int(m.group(1)): (m.group(2).upper() == "OUI", m.group(3).strip()[:120])
            for m in VERDICT.finditer(answer)}


def fact_check(cfg: Config, text: str, articles: list[Article], models, log=print
               ) -> tuple[str, CheckResult | None]:
    """Returns the text (with unsupported sentences removed) and a « vérification IA » result."""
    claims = claims_of(text, len(articles))
    if not claims:
        return text, None
    prompt = build_prompt(claims, articles)
    try:
        res = llm.generate([{"role": "user", "content": prompt}], models, log=log)
    except llm.LLMError as e:
        log(f"  🔍 vérification IA non faite ({str(e)[:120]}) : texte conservé")
        return text, CheckResult("vérification IA", "warn", "non faite (aucun modèle disponible) : texte conservé")
    verdicts = parse(res.text)
    known = {i: v for i, v in verdicts.items() if 1 <= i <= len(claims)}
    if len(known) < 0.8 * len(claims):
        log(f"  🔍 réponse du vérificateur illisible ({len(known)}/{len(claims)} verdicts) : texte conservé")
        return text, CheckResult("vérification IA", "warn",
                                 f"réponse illisible ({len(known)}/{len(claims)} verdicts, {res.model_id}) : texte conservé")
    rejected = {i: why for i, (ok, why) in known.items() if not ok}
    items = [f"« {' '.join(_body(claims[i - 1][0]).split())[:110]} » — {why or 'non soutenu'}"
             for i, why in sorted(rejected.items())]
    if len(rejected) > MAX_REMOVED_SHARE * len(claims):
        log(f"  🔍 le vérificateur rejette {len(rejected)}/{len(claims)} phrases : jugé peu fiable, texte conservé")
        return text, CheckResult("vérification IA", "warn",
                                 f"{len(rejected)}/{len(claims)} phrases contestées par {res.model_id} — trop pour "
                                 "être fiable : rien retiré, à relire", items)
    if not rejected:
        return text, CheckResult("vérification IA", "ok",
                                 f"{len(claims)} phrases de faits vérifiées par {res.model_id} : toutes soutenues")
    bad = {claims[i - 1][0]: why for i, why in rejected.items()}
    new, notes = filter_sentences(text, lambda sent, kind, line: (
        f"non soutenu selon {res.model_id}" if kind == "fact" and sent in bad else None))
    log(f"  🔍 {len(rejected)}/{len(claims)} phrase(s) non soutenue(s) par leurs sources : retirée(s)")
    return new, CheckResult("vérification IA", "warn",
                            f"{len(rejected)} phrase(s) sur {len(claims)} retirée(s) : non soutenues par leurs sources "
                            f"({res.model_id})", items)
