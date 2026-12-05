"""Station 7 — check an AI briefing against the brief's requirements.

Every check returns a CheckResult (ok / warn / fail + detail). Nothing here
modifies the text: fixing (dropping invalid [n], links…) is the renderer's job.

Checks
  language        mostly French
  structure       L'essentiel / Analyse with 3–7 stories (Faits, Analyse, Monde / Afrique) / Signaux faibles
  length          min_words–max_words (a short text is fine if it says the day is slow)
  citations       every [n] exists; no raw URL; paragraphs with facts but no citation
  numbers         every number in a cited sentence appears in one of the cited articles
                  (catches invented figures; conversions/calculations show up as warnings to review)
  title_only      numbers supported only by "title only" articles
  viewpoints      (briefings with required_regions) cross-viewpoint section, ≥3 regions cited, state media flagged
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .models import Article, Briefing, Config
from .prompts import content_level

CITATION = re.compile(r"\[(\d+(?:\s*[,;–-]\s*\d+)*)\]")
URL = re.compile(r"https?://\S+|www\.\S+\.\w{2,}")
FRENCH_WORDS = set("""le la les un une des du de et est sont dans pour par sur avec qui que ne pas
plus cette ces son sa ses leur leurs aux au ou mais comme entre selon depuis vers lors""".split())
SLOW_DAY = re.compile(
    r"actualités? (du jour )?(est |reste |a été )?(trop |très |particulièrement |assez )?"
    r"(pauvre|calme|limitée|maigre|rare)|peu d['’]actualité|journée calme|aucune actualité notable", re.I)


@dataclass
class CheckResult:
    name: str
    status: str            # "ok" | "warn" | "fail"
    detail: str
    items: list[str] = field(default_factory=list)


def cited_numbers(group: str) -> list[int]:
    out = []
    for part in re.split(r"\s*[,;]\s*", group):
        if re.fullmatch(r"\d+\s*[–-]\s*\d+", part):
            a, b = (int(x) for x in re.split(r"\s*[–-]\s*", part))
            out += list(range(a, b + 1)) if 0 < b - a <= 10 else [a, b]
        elif part.strip().isdigit():
            out.append(int(part))
    return out


def sections(text: str) -> dict[str, str]:
    """'## ' headings → section text (keys lower-cased, emoji stripped)."""
    out, current = {}, "_avant"
    for line in text.splitlines():
        if line.startswith("## "):
            current = re.sub(r"[^\w\s'’/–-]", "", line[3:]).strip().lower()
            out[current] = ""
        else:
            out[current] = out.get(current, "") + line + "\n"
    return out


def _find(secs: dict[str, str], word: str) -> str | None:
    return next((k for k in secs if word in k), None)


def numbers_in(sentence: str, ignore: tuple[str, ...] = ()) -> list[str]:
    """Significant numbers in a sentence (ignores citation markers, years, 1-digit counts,
    and names in `ignore`, e.g. outlet names such as « France 24 »)."""
    s = CITATION.sub(" ", sentence)
    for name in ignore:
        s = s.replace(name, " ")
    # a space only joins digits in thousands groups ("11 000"), never "T3 2026"
    nums = re.findall(r"\d{1,3}(?:[\s  ]\d{3}(?!\d))+(?:[.,]\d+)?|\d+(?:[.,]\d+)*", s)
    out = []
    for n in nums:
        digits = re.sub(r"\D", "", n)
        if len(digits) < 2 or re.fullmatch(r"(19|20)\d\d", digits):
            continue
        out.append(n.strip())
    return out


def _norm_variants(num: str) -> set[str]:
    """'11 000' / '11,000' / '11000' / '6,5' / '6.5' → comparable forms."""
    compact = re.sub(r"[\s  ]", "", num)
    v = {compact, compact.replace(",", "."), compact.replace(".", ",")}
    # Remove separators only for a thousands grouping ('11,000' → '11000'), never for a
    # decimal: '6,5' must not become '65'
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", compact):
        v.add(re.sub(r"[.,]", "", compact))
    return v


NUMBER = re.compile(r"\d{1,3}(?:[\s  ]\d{3}(?!\d))+(?:[.,]\d+)?|\d+(?:[.,]\d+)*")


def _numbers_of(text: str) -> set[str]:
    """Every complete number of a text, in all its comparable forms."""
    out: set[str] = set()
    for n in NUMBER.findall(text):
        out |= _norm_variants(n)
    return out


def _number_in_text(num: str, text: str) -> bool:
    """True only if the SAME complete number is in the text: « 99 » is not in « 1999 »,
    but « 11 000 » is in « 11,000 » and « 6,5 » is in « 6.5 »."""
    return bool(_norm_variants(num) & _numbers_of(text))


FRENCH_CAPITALISED = set("""le la les un une des du de au aux en et ou mais selon pour dans sur avec par
ce cet cette ces son sa ses leur leurs il elle ils elles on nous vous si quand alors ainsi après avant
depuis lors pendant parallèlement enfin cependant toutefois aucun aucune faits analyse monde afrique
piste détails sans""".split())


def _fold(s: str) -> str:
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))


def proper_nouns(sentence: str) -> list[str]:
    """Capitalised words that are not the first word of the sentence nor common French words.
    All-caps acronyms (BCI, SLA, VIH…) are skipped: usually translations of the headline's terms."""
    s = CITATION.sub(" ", re.sub(r"\*\*[^*]+\*\*", " ", sentence))
    words = re.findall(r"(?<![\w’'])([A-ZÀ-Ý][\w’'-]{2,})", s)
    first = re.match(r"\s*[«\"(]?\s*([\w’'-]+)", s)
    out = []
    for w in words:
        if first and w == first.group(1):
            first = None                      # skip only the sentence's first word, once
            continue
        if w.isupper() and len(w) <= 5:
            continue
        if _fold(w) not in FRENCH_CAPITALISED:
            out.append(w)
    return out


# French names whose English form shares neither stem nor consonants (Inde/India, mer Noire/Black Sea…)
FR_EN = {"inde": "india", "indien": "india", "pekin": "beijing", "coree": "korea", "etats": "us",
         "royaume": "uk", "allemagne": "germany", "noire": "black", "rouge": "red", "japon": "japan",
         "arabie": "saudi", "egypte": "egypt", "emirats": "uae", "mediterranee": "mediterranean",
         "golfe": "gulf", "detroit": "strait", "nations": "un", "unies": "un", "ouest": "west",
         "nord": "north", "sud": "south", "est": "east", "maroc": "morocco", "algerie": "algeria"}


def parenthetical_numbers(sentence: str) -> set[str]:
    """Figures given in brackets right after another figure: « 1 Lakh (100 000) », « 280 miles
    (environ 450 km) » — conversions, which the prompt allows when the original is given."""
    out = set()
    for m in re.finditer(r"\d[^()]{0,25}\(\s*(?:environ|soit|≈|~|près de)?\s*(\d[\d\s  .,]*)", sentence):
        out.add(re.sub(r"[\s  .,]", "", m.group(1)))
    return out


def name_in_titles(name: str, titles: str) -> bool:
    """Accent- and language-tolerant: 'Chine' ~ 'China' (same 4-letter stem),
    'Téhéran' ~ 'Tehran' (same consonant skeleton t-h-r-n), 'Inde' ~ 'India' (small table)."""
    n, t = _fold(name), _fold(titles)
    if n in t or (n in FR_EN and FR_EN[n] in t):
        return True
    skeleton = lambda w: re.sub(r"[aeiouy]", "", w)
    stem, sk = n[:4], skeleton(n)
    for w in re.findall(r"\w+", t):
        if (len(stem) == 4 and w.startswith(stem)) or (len(sk) >= 3 and skeleton(w) == sk):
            return True
    return False


def split_sentences(text: str) -> list[str]:
    """Lines first (paragraphs, headings, bullets), then sentences within each line."""
    out = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-•*]\s+|\*\*[^*]+\*\*\s*)", "", line)   # bullet / "**Faits :**"
        out += [s for s in re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Ý«])", line) if s.strip()]
    return out


# ---- automatic repairs (run before the checks) ------------------------------------------
# Small, mechanical errors used to reject a whole briefing (3 Dec: a citation [30] out of 25
# articles; 5 Dec: one outlet name not matching its number). They are fixed here instead,
# only by removing text or by putting back the outlet the citation really points to, and every
# fix is listed in the « réparations » check so it can be reviewed.

# The AI's own « titre seul » remark, inside parentheses or as an aside. The prompt asks it to
# write « détails non disponibles » when details are missing: that part is kept.
_TITLE_ONLY_PAREN = re.compile(
    r"\s*\(\s*(?:titres? seuls?|résumé seul)\s*(?:[,;:–-]\s*(détails non disponibles)\s*)?\)", re.I)
_TITLE_ONLY_ASIDE = re.compile(r",\s*(?:dans|d['’]après|selon) (?:un|le|son|ce) (?:simple )?titre(?: seul)?\s*,\s*", re.I)
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+(?=[A-ZÀ-Ý«\"“*(\[])")
_LABEL = re.compile(r"^\s*(?:[-•*]\s+)?(?:\*\*[^*\n]{1,40}\*\*\s*)?")
_ONLY_MARKUP = re.compile(r"[\s\-–•*_:>]*(?:\*\*[^*\n]{0,40}\*\*)?[\s\-–•*_:]*")


def _strip_title_only_remarks(text: str) -> tuple[str, int]:
    n = 0
    def paren(m):
        return f" ({m.group(1)})" if m.group(1) else ""
    text, k = _TITLE_ONLY_PAREN.subn(paren, text); n += k
    text, k = _TITLE_ONLY_ASIDE.subn(" ", text); n += k
    return text, n


def _drop_invalid_citations(text: str, n_articles: int) -> tuple[str, list[str]]:
    """[a, b] with b out of range → [a]. A citation with NO valid number: its whole sentence is
    removed (an unsourced claim must not reach the reader), and the line if nothing is left."""
    notes, out_lines = [], []
    for line in text.splitlines():
        if not any(not 1 <= n <= n_articles for g in CITATION.findall(line) for n in cited_numbers(g)):
            out_lines.append(line)
            continue
        kept = []
        for sent in _SENTENCE_END.split(line):
            groups = CITATION.findall(sent)
            if any(groups) and not any(1 <= n <= n_articles for g in groups for n in cited_numbers(g)):
                notes.append(f"phrase retirée (citation inexistante) : {CITATION.sub('', sent).strip()[:100]}")
                label = _LABEL.match(sent).group(0) if not kept else ""
                if label.strip():
                    kept.append(label.rstrip())       # keep « - **Russe :** » / « **Faits :** »
                continue
            def fix(m):
                nums = cited_numbers(m.group(1))
                good = [n for n in nums if 1 <= n <= n_articles]
                if len(good) == len(nums):
                    return m.group(0)
                notes.append(f"numéro(s) inexistant(s) retiré(s) de {m.group(0)}")
                return "[" + ", ".join(str(n) for n in dict.fromkeys(good)) + "]"
            kept.append(CITATION.sub(fix, sent))
        new = " ".join(kept)
        if kept and not _ONLY_MARKUP.fullmatch(new):
            out_lines.append(new)
        elif re.fullmatch(r"\s*[-•*]\s+\*\*[^*\n]{1,40}\*\*", new):
            # a viewpoint line of the « Lecture croisée » left empty: the prompt's own wording
            out_lines.append(f"{new} absent des articles du jour.")
            notes.append(f"{new.strip()} → « absent des articles du jour »")
        else:
            notes.append("ligne vidée retirée")
    return "\n".join(out_lines), notes


def _fix_attribution(text: str, articles: list[Article]) -> tuple[str, list[str]]:
    """« Outlet [n] » where article n is from another outlet: write article n's real outlet.
    Same window as the attribution check (45 characters before the citation)."""
    names = sorted({a.source for a in articles}, key=len, reverse=True)
    edits, notes = [], []
    for m in CITATION.finditer(text):
        refs = [n for n in cited_numbers(m.group(1)) if 1 <= n <= len(articles)]
        start = max(0, m.start() - 45)
        before = text[start:m.start()]
        named = [(before.rfind(nm), nm) for nm in names if nm in before]
        if not named or not refs:
            continue
        pos, name = max(named)
        actual = {articles[n - 1].source for n in refs}
        if name in actual or len(actual) != 1:
            continue                         # correct, or ambiguous: left to the check
        real = actual.pop()
        edits.append((start + pos, start + pos + len(name), real))
        notes.append(f"« {name} » remplacé par « {real} » devant {m.group(0)}")
    for a, b, real in sorted(edits, reverse=True):
        text = text[:a] + real + text[b:]
    return text, notes


def repair(text: str, articles: list[Article]) -> tuple[str, CheckResult | None]:
    """Fix what can be fixed mechanically. Returns the text and a « réparations » warning
    listing every change (None when nothing was changed)."""
    text, n_remarks = _strip_title_only_remarks(text)
    text, cite_notes = _drop_invalid_citations(text, len(articles))
    text, attr_notes = _fix_attribution(text, articles)
    text = re.sub(r"(?<=\S)[ \t]{2,}(?=\S)", " ", text)     # inner spaces only (keeps indentation)
    text = re.sub(r"(?<=\S) +([.,)])", r"\1", text)         # « mot . » → « mot. » (keeps French « : »)
    notes = ([f"{n_remarks} mention(s) « titre seul » retirée(s)"] if n_remarks else []) + cite_notes + attr_notes
    if not notes:
        return text, None
    return text, CheckResult("réparations", "warn", f"{len(notes)} correction(s) automatique(s)", notes)


def validate(text: str, cfg: Config, briefing: Briefing, articles: list[Article]) -> list[CheckResult]:
    s = cfg.settings
    results: list[CheckResult] = []
    words = re.findall(r"[A-Za-zÀ-ÿ’']+", text.lower())
    n_words = len(text.split())

    # ---- language
    fr = sum(1 for w in words if w in FRENCH_WORDS) / max(len(words), 1)
    results.append(CheckResult("français", "ok" if fr > 0.15 else "fail",
                               f"{fr:.0%} de mots français courants"))

    # ---- structure
    secs = sections(text)
    missing = [name for name, key in (("L'essentiel", "essentiel"), ("Analyse", "analyse"),
                                      ("Signaux faibles", "signaux")) if not _find(secs, key)]
    analysis = secs.get(_find(secs, "analyse") or "", "")
    stories = re.split(r"^###\s*", analysis, flags=re.M)[1:]
    incomplete = [st.splitlines()[0][:60] for st in stories
                  if not all(re.search(p, st, re.I) for p in (r"faits\s*:", r"analyse\s*:", r"monde\s*/\s*afrique\s*:"))]
    weak = secs.get(_find(secs, "signaux") or "", "")
    n_weak = len(re.findall(r"^\s*[-•*]|\n\s*\d+\.", weak, flags=re.M)) or (1 if weak.strip() else 0)
    slow = bool(SLOW_DAY.search(text))
    # A short notice that the day is quiet is a VALID output (the brief: "say so in one or two
    # sentences instead of padding"; the prompt asks for it when there are no articles).
    quiet_notice = slow and n_words < s.min_words
    problems = []
    if missing and not quiet_notice:
        problems.append("sections manquantes : " + ", ".join(missing))
    if not slow and not 3 <= len(stories) <= 7:
        problems.append(f"{len(stories)} sujets (attendu 3 à 7)")
    if incomplete:
        problems.append(f"{len(incomplete)} sujet(s) sans Faits/Analyse/Monde-Afrique")
    if weak and not 1 <= n_weak <= 3:
        problems.append(f"{n_weak} signaux faibles (attendu 1 à 3)")
    if quiet_notice:
        results.append(CheckResult("structure", "ok", f"avis de journée calme ({n_words} mots)"))
    else:
        results.append(CheckResult("structure", "fail" if missing else ("warn" if problems else "ok"),
                                   "; ".join(problems) or f"{len(stories)} sujets, {n_weak} signal(aux) faible(s)",
                                   incomplete))

    # ---- length: the brief's 600–1,500 words is a hard limit above (the condensing step and,
    # as a last resort, trimming whole stories, run before this check)
    if s.min_words <= n_words <= s.max_words or quiet_notice:
        st, det = "ok", f"{n_words} mots"
    elif n_words > s.max_words:
        st, det = "fail", f"{n_words} mots (max {s.max_words})"
    else:
        st, det = "warn", f"{n_words} mots (min {s.min_words}) sans mention de journée calme"
    results.append(CheckResult("longueur", st, det))

    # ---- citations
    cited = [n for g in CITATION.findall(text) for n in cited_numbers(g)]
    invalid = sorted({n for n in cited if not 1 <= n <= len(articles)})
    urls = URL.findall(text)
    uncited = []
    for para in re.split(r"\n\s*\n", text):
        p = para.strip()
        if (p.startswith("**Faits") or p.startswith("- ")) and not CITATION.search(p):
            uncited.append(p[:80])
    det = f"{len(set(cited))} articles cités sur {len(articles)}"
    issues = []
    if invalid:
        issues.append(f"numéros inexistants : {invalid}")
    if urls:
        issues.append(f"{len(urls)} URL écrite(s) par l'IA")
    if uncited:
        issues.append(f"{len(uncited)} paragraphe(s) de faits sans citation")
    results.append(CheckResult("citations", "fail" if invalid or urls else ("warn" if uncited else "ok"),
                               "; ".join(issues) or det, uncited + urls))

    # ---- numbers (grounding) and title-only use
    ungrounded, title_only, title_names = [], [], []
    outlet_names = tuple(sorted({a.source for a in articles if re.search(r"\d", a.source)}, key=len, reverse=True))
    all_outlets = {_fold(w) for a in articles for w in re.findall(r"[\w’'-]+", a.source)}
    for sent in split_sentences(text):
        refs = [n for g in CITATION.findall(sent) for n in cited_numbers(g) if 1 <= n <= len(articles)]
        if not refs:
            continue
        srcs = [articles[n - 1] for n in refs]
        short = CITATION.sub("", sent).strip()[:110]
        if all(content_level(a) == "TITRE SEUL" for a in srcs):
            # Only headlines behind this sentence: every figure AND every name must be in a headline
            titles = " ".join(a.title for a in srcs)
            conversions = parenthetical_numbers(sent)
            for num in numbers_in(sent, outlet_names):
                if _number_in_text(num, titles):
                    continue
                if re.sub(r"[\s  .,]", "", num) in conversions:
                    title_names.append(f"« {num} » conversion probable — {short} {refs}")
                else:
                    title_only.append(f"« {num} » absent du titre — {short} {refs}")
            for name in proper_nouns(sent):
                if _fold(name) not in all_outlets and not name_in_titles(name, titles):
                    title_names.append(f"« {name} » absent du titre — {short} {refs}")
            continue
        corpus = " ".join(f"{a.title} {a.summary} {a.full_text}" for a in srcs)
        for num in numbers_in(sent, outlet_names):
            if not _number_in_text(num, corpus):
                ungrounded.append(f"« {num} » — {short} {refs}")
    results.append(CheckResult(
        "chiffres sourcés", "ok" if not ungrounded else "warn",
        "tous les chiffres cités figurent dans les articles" if not ungrounded else
        f"{len(ungrounded)} chiffre(s) absent(s) des articles cités (invention, conversion ou calcul ? à vérifier)",
        ungrounded))
    # An invented figure is a failure; a name may be a translation (China/Chine) → warning to review
    status = "fail" if title_only else ("warn" if title_names else "ok")
    results.append(CheckResult(
        "titres seuls", status,
        "aucun détail ajouté à un titre seul" if status == "ok" else
        f"{len(title_only)} chiffre(s) et {len(title_names)} nom(s) absents des titres cités seuls",
        title_only + title_names))

    # ---- internal jargon visible to the reader
    jargon = re.findall(r"[^.\n]*\b(?:titres? seuls?|texte fourni|résumé seul|dans le titre|"
                        r"l['’]article \[\d+\]|articles? (?:convergent|fournis? ne))\b[^.\n]*", text, re.I)
    results.append(CheckResult("jargon interne", "ok" if not jargon else "warn",
                               "aucun terme interne visible" if not jargon else
                               f"{len(jargon)} mention(s) interne(s) visible(s) par le lecteur",
                               [j.strip()[:140] for j in jargon]))
    africa_none = len(re.findall(r"aucun (?:article|fait)[^.\n]{0,60}afri", text, re.I))
    if africa_none > 1:
        results.append(CheckResult("angle africain", "warn",
                                   f"« aucun article/fait africain » répété {africa_none} fois (une fois suffit)"))

    # ---- attribution: "Outlet name … [n]" must match article n's outlet
    names = sorted({a.source for a in articles}, key=len, reverse=True)
    wrong = []
    for m in CITATION.finditer(text):
        refs = [n for n in cited_numbers(m.group(1)) if 1 <= n <= len(articles)]
        before = text[max(0, m.start() - 45):m.start()]
        # the outlet named closest to the citation, if any
        named = [(before.rfind(nm), nm) for nm in names if nm in before]
        if not named or not refs:
            continue
        _, name = max(named)
        if name not in {articles[n - 1].source for n in refs}:
            actual = ", ".join(f"[{n}] = {articles[n - 1].source}" for n in refs)
            wrong.append(f"« {name} » écrit devant {m.group(0)}, mais {actual}")
    results.append(CheckResult("attribution", "ok" if not wrong else "fail",
                               "noms de médias cohérents avec les numéros cités" if not wrong else
                               f"{len(wrong)} média(s) mal attribué(s)", wrong))

    # ---- viewpoints
    if briefing.required_regions and not quiet_notice:
        key = _find(secs, "lecture") or _find(secs, "points de vue")
        if not key:
            results.append(CheckResult("points de vue", "fail", "section « Lecture croisée » absente"))
        else:
            body = secs[key]
            refs = {n for g in CITATION.findall(body) for n in cited_numbers(g) if 1 <= n <= len(articles)}
            regions = sorted({articles[n - 1].region for n in refs} - {"other"})
            state_cited = any(articles[n - 1].affiliation in ("state", "state_aligned") for n in refs)
            flagged = bool(re.search(r"d['’]État|étatique|officiel|proche du pouvoir", body, re.I))
            words = {"western": "occidenta", "chinese": "chinois", "arab_gulf": "golfe", "iranian": "iranien",
                     "russian": "russe", "indian": "indien", "african": "africain"}
            # every required viewpoint must be either cited or explicitly reported missing
            silent = [r for r in briefing.required_regions
                      if r not in regions and words.get(r, r) not in body.lower()]
            probs = []
            if len(regions) < 3:
                probs.append(f"seulement {len(regions)} point(s) de vue cité(s)")
            if state_cited and not flagged:
                probs.append("médias d'État cités sans être signalés")
            if silent:
                probs.append(f"point(s) de vue ni cité(s) ni signalé(s) absent(s) : {', '.join(silent)}")
            results.append(CheckResult("points de vue", "warn" if probs else "ok",
                                       "; ".join(probs) or f"{len(regions)} points de vue : {', '.join(regions)}"))
    return results
