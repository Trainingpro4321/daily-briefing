"""Station 7 — check an AI briefing against the brief's requirements.

Every check returns a CheckResult (ok / warn / fail + detail). Nothing here
modifies the text: fixing (dropping invalid [n], links…) is the renderer's job.

Checks
  language        mostly French
  structure       L'essentiel / Analyse with 3–7 stories (Faits, Analyse, Monde / Afrique) / Signaux faibles
                  / Recommandations (2–4 leader decisions, each with a horizon and « À revoir si »,
                  never « surveiller » — anything off is a warning, never a rewrite)
  length          min_words–max_words (a short text is fine if it says the day is slow)
  citations       every [n] exists; no raw URL; paragraphs with facts but no citation
  numbers         every number in a cited sentence appears in one of the cited articles
                  (catches invented figures; conversions/calculations show up as warnings to review)
  title_only      numbers supported only by "title only" articles
  details         names absent from the cited articles, figures with no source (warning)

Guardrails (repair, before the checks): a sentence that adds a figure, a name or a guess to a
headline, or a fact sentence whose details are in no cited article, is REMOVED — never rewritten.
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
piste détails sans etat d’etat d'etat media medias""".split())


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


# French names whose English form shares neither stem nor consonants (Inde/India, mer Noire/Black
# Sea…). Without them a faithful translation of a headline would look like an invented name.
# Each French word (folded: no accents, lower case) → English forms; a form longer than 3 letters
# also matches as the start of a word (« brit » → British, Britain).
ALIASES = {
    "inde": ("india",), "indien": ("india",), "indienne": ("india",), "pekin": ("beijing",),
    "coree": ("korea",), "etats": ("us", "usa", "america", "american", "washington"),
    "unis": ("us", "usa", "america", "american", "united"), "americain": ("us", "america"),
    "americaine": ("us", "america"), "royaume": ("uk", "britain", "british", "england"),
    "uni": ("uk", "britain", "british", "united"), "britannique": ("uk", "brit"),
    "allemagne": ("germany", "german"), "allemand": ("german",), "noire": ("black",),
    "rouge": ("red",), "japon": ("japan",), "japonais": ("japan",), "arabie": ("saudi",),
    "saoudite": ("saudi",), "egypte": ("egypt",), "emirats": ("uae", "emirat"),
    "mediterranee": ("mediterranean",), "golfe": ("gulf",), "detroit": ("strait",),
    "nations": ("un", "united"), "unies": ("un", "united"), "ouest": ("west",), "nord": ("north",),
    "sud": ("south",), "est": ("east",), "maroc": ("morocco", "moroccan"), "algerie": ("algeria",),
    "turquie": ("turk",), "turc": ("turk",), "espagne": ("spain", "spanish"),
    "grece": ("greece", "greek"), "chypre": ("cyprus",), "suede": ("sweden", "swedish"),
    "norvege": ("norway", "norwegian"), "danemark": ("denmark", "danish"),
    "finlande": ("finland", "finnish"), "pays": ("netherlands", "dutch", "country", "countries"),
    "bas": ("netherlands", "dutch"), "belgique": ("belgium", "belgian"), "suisse": ("swiss", "switzerland"),
    "autriche": ("austria",), "pologne": ("poland", "polish"), "hongrie": ("hungary", "hungarian"),
    "roumanie": ("romania",), "bielorussie": ("belarus",), "georgie": ("georgia",),
    "armenie": ("armenia",), "azerbaidjan": ("azerbaijan", "azeri"), "ouzbekistan": ("uzbek",),
    "thailande": ("thai",), "nouvelle": ("new",), "zelande": ("zealand",), "bresil": ("brazil",),
    "mexique": ("mexico", "mexican"), "perou": ("peru",), "ouganda": ("uganda",),
    "soudan": ("sudan",), "libye": ("libya",), "syrie": ("syria",), "liban": ("lebanon", "lebanese"),
    "irak": ("iraq",), "jordanie": ("jordan",), "yemen": ("yemen", "houthi"), "koweit": ("kuwait",),
    "bahrein": ("bahrain",), "nepal": ("nepal",), "birmanie": ("myanmar", "burma"),
    "londres": ("london",), "bruxelles": ("brussels",), "geneve": ("geneva",), "moscou": ("moscow",),
    "europe": ("eu", "europe", "european"), "europeenne": ("eu", "europe", "european"),
    "union": ("eu", "union"), "noel": ("christmas", "xmas"), "gardiens": ("guards", "irgc"),
    "pasdarans": ("guards", "irgc"), "otan": ("nato",), "onu": ("un", "united nations"),
    "ue": ("eu",), "oms": ("who",), "afrique": ("africa",), "africain": ("africa",),
    "asie": ("asia",), "asiatique": ("asia",), "amerique": ("america",), "latine": ("latin",),
    "ocean": ("ocean",), "pacifique": ("pacific",), "atlantique": ("atlantic",),
    "chinois": ("china", "chinese", "beijing"), "russe": ("russia", "moscow", "kremlin"),
    "iranien": ("iran", "tehran"), "israelien": ("israel",), "ukrainien": ("ukrain", "kyiv", "kiev"),
    "kirghizistan": ("kyrgyz",), "tadjikistan": ("tajik",), "turkmenistan": ("turkmen",),
    "cisjordanie": ("west bank",), "gaza": ("gaza",), "caire": ("cairo",), "riyad": ("riyadh",),
    "banque": ("bank",), "mondiale": ("world", "global"), "mondial": ("world", "global"),
    "monde": ("world", "global"), "nouvelles": ("new",), "nouveau": ("new",), "routes": ("road", "route"),
    "soie": ("silk",), "centrale": ("central",), "central": ("central",), "federale": ("federal",),
    "reserve": ("reserve", "fed"), "commission": ("commission",), "agence": ("agency",),
    "spatiale": ("space",), "sante": ("health",), "organisation": ("organization", "organisation"),
    "ministere": ("ministry",), "ministre": ("minister",), "premier": ("prime", "first"),
    "president": ("president",), "conseil": ("council",), "securite": ("security",),
    "defense": ("defence", "defense"), "armee": ("army", "military"), "marine": ("navy", "naval"),
    "universite": ("university",), "institut": ("institute",),
    "mecque": ("mecca", "makkah"), "grande": ("greater", "great", "big"), "petite": ("lesser", "little", "small"),
    "affaires": ("affairs",), "etrangeres": ("foreign",), "terre": ("earth",), "soleil": ("sun", "solar"),
    "lune": ("moon", "lunar"), "bureau": ("office", "bureau"), "maison": ("house",), "blanche": ("white",),
    "station": ("station",), "internationale": ("international",),
}


def _alias_in(alias: str, words: list[str], joined: str) -> bool:
    if " " in alias:
        return alias in joined
    return alias in words if len(alias) <= 3 else any(alias in w for w in words)   # east ~ northeast


def parenthetical_numbers(sentence: str) -> set[str]:
    """Figures given in brackets right after another figure: « 1 Lakh (100 000) », « 280 miles
    (environ 450 km) » — conversions, which the prompt allows when the original is given."""
    out = set()
    for m in re.finditer(r"\d[^()]{0,25}\(\s*(?:environ|soit|≈|~|près de)?\s*(\d[\d\s  .,]*)", sentence):
        out.add(re.sub(r"[\s  .,]", "", m.group(1)))
    return out


def name_in_titles(name: str, titles: str) -> bool:
    """Accent- and language-tolerant: 'Chine' ~ 'China' (same 4-letter stem),
    'Téhéran' ~ 'Tehran' (same consonant skeleton t-h-r-n), 'Inde' ~ 'India' (ALIASES).
    A hyphenated name (« Royaume-Uni », « Inde-Tanzanie ») must have every part in the titles.
    Words are matched from their start: « Inde » is not found in « independent »."""
    t = _fold(titles).replace(".", "")
    words = re.findall(r"\w+", t)
    joined = " ".join(words)
    parts = [p for p in re.split(r"[-’']", _fold(name)) if len(p) >= 2] or [_fold(name)]
    skeleton = lambda w: re.sub(r"[aeiouy]", "", w)

    def found(n: str) -> bool:
        # same word, or with a short ending (« Iran » ~ « Iranian »), never « Inde » in « independent »
        if any(w.startswith(n) and len(w) - len(n) <= 3 for w in words) or (len(n) >= 5 and n in joined):
            return True                                              # « Ormuz » ~ « Hormuz »
        if any(_alias_in(a, words, joined) for a in ALIASES.get(n, ())):
            return True
        stem, sk = n[:4], skeleton(n)
        return any((len(n) >= 5 and w.startswith(stem) and abs(len(w) - len(n)) <= 3)   # Chine ~ China
                   or (len(sk) >= 3 and skeleton(w) == sk) for w in words)
    # « d' » / « l' » prefixes and 2-letter link words (« du », « de ») are not names
    parts = [p for p in parts if p not in {"d", "l", "de", "du", "la", "le", "et"}]
    return all(found(p) for p in parts)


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


# ---- guardrails against invented details (sentences are removed, never rewritten) ---------
# What the reader must be able to trust: every FACT comes from the articles. Facts live in
# « L'essentiel », « Faits : », the cross-reading and « Signaux faibles ». General knowledge is
# allowed only in the « Analyse : » and « Monde / Afrique : » lines (context, never a new fact).

_RUBRIC = re.compile(r"^\s*(?:[-•*]\s+)?\*\*\s*([^*\n]{1,40}?)\s*\*\*")
_ANALYSIS_RUBRICS = ("analyse", "monde", "piste", "afrique", "pourquoi", "enjeu")
_RECOMMENDATIONS = re.compile(r"recommandation")      # on _fold()ed headings
# a leader's recommendation: « - **Court terme :** décision — enjeu [n]. *À revoir si* : signal »
_RECO_POINT = re.compile(r"^\s*(?:[-•*]|\d+[.)])\s+(.*)$", re.M)
_RECO_HORIZON = re.compile(r"^\**\s*(?:court|moyen|long)\s+terme", re.I)
_RECO_LABEL = re.compile(r"^\s*(?:court|moyen|long)\s+terme\s*:?\s*", re.I)
_RECO_WATCH = re.compile(r"^(?:surveiller|suivre|observer|rester attentif|garder un œil)\b", re.I)
_RECO_REVISE = re.compile(r"à revoir si|a revoir si", re.I)


def recommendation_issues(section: str) -> list[str]:
    """What keeps a « Recommandations » point from being a leader's decision (warnings only)."""
    issues = []
    for point in _RECO_POINT.findall(section):
        short = CITATION.sub("", point).strip()[:70]
        if not _RECO_HORIZON.match(point):
            issues.append(f"sans horizon (court / moyen / long terme) : {short}")
        if _RECO_WATCH.match(_RECO_LABEL.sub("", point.replace("*", ""), count=1)):
            issues.append(f"« surveiller » n'est pas une décision : {short}")
        if not _RECO_REVISE.search(point):
            issues.append(f"sans « À revoir si » : {short}")
    return issues
# guesses built on a headline (« si elle se concrétise, pourrait… »)
_SPECULATION = re.compile(
    r"\b(?:pourrai(?:t|ent)|devrai(?:t|ent)|laisse(?:nt)? (?:présager|penser|entrevoir|supposer)|"
    r"semble(?:nt)? (?:indiquer|montrer|confirmer|marquer)|probablement|vraisemblablement|sans doute|"
    r"signal(?:e|ent|ant) (?:un|une) (?:virage|tournant|extension|montée|volonté|accélération)|"
    r"si (?:elle|il|elles|ils|cela|ce \w+|cette \w+) (?:se )?(?:concrétis|confirm)\w*)", re.I)
# the headline itself is hedged (« could », « may »…): a French « pourrait » is then a translation
_HEDGED_TITLE = re.compile(r"\b(?:could|may|might|would|likely|expected|set to|poised|plans?|aims?|"
                           r"pourrai(?:t|ent)|devrai(?:t|ent)|vers|risque|\?)", re.I)


def line_kinds(text: str):
    """(line, kind) for every line. kind: heading | fact | analysis | other.
    A line without a rubric of its own belongs to the rubric above it in the same story.
    The whole « Recommandations » section is analysis: advice built on the stories, not facts
    (its sentences may still not add a figure or a name to a headline-only source)."""
    current, advice = "fact", False
    for line in text.splitlines():
        if line.startswith("#"):
            if not line.startswith("###"):
                advice = bool(_RECOMMENDATIONS.search(_fold(line)))
            current = "analysis" if advice else "fact"
            yield line, "heading"
            continue
        if re.match(r"\s*\**\s*sans actualit[ée] notable", line, re.I) or SLOW_DAY.search(line):
            yield line, "other"
            continue
        m = _RUBRIC.match(line)
        if m and not advice:
            current = "analysis" if _fold(m.group(1)).startswith(_ANALYSIS_RUBRICS) else "fact"
        yield line, current


def filter_sentences(text: str, decide) -> tuple[str, list[str]]:
    """Remove every sentence for which decide(sentence, kind, line) returns a reason.
    The rubric label (« **Faits :** », « - **Russe :** ») stays; a rubric left empty says so."""
    notes, out = [], []
    for line, kind in line_kinds(text):
        if kind in ("heading", "other") or not line.strip():
            out.append(line)
            continue
        kept, removed = [], False
        for sent in _SENTENCE_END.split(line):
            reason = decide(sent, kind, line)
            if not reason:
                kept.append(sent)
                continue
            removed = True
            body = CITATION.sub("", sent[_LABEL.match(sent).end():]).strip()
            notes.append(f"phrase retirée ({reason}) : {body[:110]}")
            label = _LABEL.match(sent).group(0) if not kept else ""
            if label.strip():
                kept.append(label.rstrip())
        if not removed:
            out.append(line)
            continue
        new = " ".join(kept)
        if kept and not _ONLY_MARKUP.fullmatch(new):
            out.append(new)
        elif re.fullmatch(r"\s*[-•*]\s+\*\*[^*\n]{1,40}\*\*", new):
            out.append(f"{new} absent des articles du jour.")       # a viewpoint of the cross-reading
        elif re.fullmatch(r"\s*\*\*[^*\n]{1,40}\*\*", new):
            out.append(f"{new} détails non disponibles.")           # « **Faits :** »
        # anything else left empty is dropped
    return "\n".join(out), notes


def _body(sent: str) -> str:
    """The sentence without its rubric label and citations."""
    return CITATION.sub(" ", sent[_LABEL.match(sent).end():])


def _corpus(arts: list[Article]) -> str:
    return " ".join(f"{a.title} {a.summary} {a.full_text}" for a in arts)


def unsupported_detail(articles: list[Article]):
    """The decide() function of filter_sentences for the two mechanical guardrails:
      1. a sentence backed ONLY by headlines may not add a figure, a name, or (in a fact line) a
         guess: everything must be in the headline;
      2. a fact sentence with no citation, carrying a figure or a name, is removed unless that
         figure/name is in an article cited elsewhere in the same line."""
    outlet_names = tuple(sorted({a.source for a in articles if re.search(r"\d", a.source)}, key=len, reverse=True))
    outlets = {_fold(w) for a in articles for w in re.findall(r"[\w’'-]+", a.source)}

    def details(sent: str):
        body = _body(sent)
        return numbers_in(body, outlet_names), [n for n in proper_nouns(body) if _fold(n) not in outlets]

    def missing(sent: str, source_text: str) -> str | None:
        nums, names = details(sent)
        conversions = parenthetical_numbers(sent)
        for num in nums:
            if not _number_in_text(num, source_text) and re.sub(r"[\s  .,]", "", num) not in conversions:
                return f"chiffre « {num} »"
        for name in names:
            if not name_in_titles(name, source_text):
                return f"nom « {name} »"
        return None

    def decide(sent: str, kind: str, line: str) -> str | None:
        refs = [n for g in CITATION.findall(sent) for n in cited_numbers(g) if 1 <= n <= len(articles)]
        if refs:
            srcs = [articles[n - 1] for n in refs]
            if not all(content_level(a) == "TITRE SEUL" for a in srcs):
                return None
            titles = " ".join(a.title for a in srcs)
            what = missing(sent, titles)
            if what:
                return f"{what} absent du titre cité"
            spec = _SPECULATION.search(_body(sent)) if kind == "fact" else None
            if spec and not _HEDGED_TITLE.search(titles):
                return f"supposition « {spec.group(0)} » sur un simple titre"
            return None
        if kind != "fact" or CITATION.search(sent):
            return None
        nums, names = details(sent)
        if not nums and not names:
            return None                      # a sentence with no checkable detail (a transition)
        line_refs = [n for g in CITATION.findall(line) for n in cited_numbers(g) if 1 <= n <= len(articles)]
        if line_refs and not missing(sent, _corpus([articles[n - 1] for n in line_refs])):
            return None                      # the line's citation covers it
        # « L'essentiel » sums up facts cited further down: every detail must be in a cited article
        if cited_anywhere and not missing(sent, cited_anywhere):
            return None
        return "détail sans source"
    cited_anywhere = ""
    def decide_text(text: str):
        nonlocal cited_anywhere
        refs = sorted({n for g in CITATION.findall(text) for n in cited_numbers(g) if 1 <= n <= len(articles)})
        cited_anywhere = _corpus([articles[n - 1] for n in refs])
        return decide
    return decide_text


def repair(text: str, articles: list[Article]) -> tuple[str, CheckResult | None]:
    """Fix what can be fixed mechanically. Returns the text and a « réparations » warning
    listing every change (None when nothing was changed)."""
    text, n_remarks = _strip_title_only_remarks(text)
    text, cite_notes = _drop_invalid_citations(text, len(articles))
    text, attr_notes = _fix_attribution(text, articles)
    text, guard_notes = filter_sentences(text, unsupported_detail(articles)(text))
    text = re.sub(r"(?<=\S)[ \t]{2,}(?=\S)", " ", text)     # inner spaces only (keeps indentation)
    text = re.sub(r"(?<=\S) +([.,)])", r"\1", text)         # « mot . » → « mot. » (keeps French « : »)
    notes = ([f"{n_remarks} mention(s) « titre seul » retirée(s)"] if n_remarks else []) + cite_notes + attr_notes + guard_notes
    if not notes:
        return text, None
    return text, CheckResult("réparations", "warn", f"{len(notes)} correction(s) automatique(s)", notes)


def story_range(max_words: int) -> tuple[int, int]:
    """How many stories a briefing of this length should have (short themes: 2 to 4)."""
    return (2, 4) if max_words < 1000 else (3, 7)


def validate(text: str, cfg: Config, briefing: Briefing, articles: list[Article],
             update: bool = False) -> list[CheckResult]:
    """update=True: a short update of the day (editions.py) — 1 to 3 stories with **Faits :**,
    no L'essentiel / Signaux faibles / viewpoints section. `cfg` carries its word limits."""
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
    reco = secs.get(_find(secs, "recommandation") or "", "")
    n_reco = len(re.findall(r"^\s*(?:[-•*]|\d+[.)])\s", reco, flags=re.M)) or (1 if reco.strip() else 0)
    slow = bool(SLOW_DAY.search(text))
    # A short notice that the day is quiet is a VALID output (the brief: "say so in one or two
    # sentences instead of padding"; the prompt asks for it when there are no articles).
    quiet_notice = slow and n_words < s.min_words
    problems = []
    if missing and not quiet_notice:
        problems.append("sections manquantes : " + ", ".join(missing))
    lo, hi = story_range(s.max_words)
    if not slow and not lo <= len(stories) <= hi:
        problems.append(f"{len(stories)} sujets (attendu {lo} à {hi})")
    if incomplete:
        problems.append(f"{len(incomplete)} sujet(s) sans Faits/Analyse/Monde-Afrique")
    if weak and not 1 <= n_weak <= 3:
        problems.append(f"{n_weak} signaux faibles (attendu 1 à 3)")
    if not _find(secs, "recommandation"):
        problems.append("recommandations absentes")
    elif not 2 <= n_reco <= 4:
        problems.append(f"{n_reco} recommandation(s) (attendu 2 à 4)")
    reco_issues = recommendation_issues(reco)
    if reco_issues:
        problems.append(f"{len(reco_issues)} défaut(s) dans les recommandations")
    if update and not quiet_notice:
        stories = re.split(r"^###\s*", text, flags=re.M)[1:]
        incomplete = [st.splitlines()[0][:60] for st in stories if not re.search(r"faits\s*:", st, re.I)]
        problems = []
        if not 1 <= len(stories) <= 3:
            problems.append(f"{len(stories)} sujets (attendu 1 à 3 dans une mise à jour)")
        if incomplete:
            problems.append(f"{len(incomplete)} sujet(s) sans Faits")
        results.append(CheckResult("structure", "fail" if not stories else ("warn" if problems else "ok"),
                                   "; ".join(problems) or f"mise à jour : {len(stories)} sujet(s)", incomplete))
    elif quiet_notice:
        results.append(CheckResult("structure", "ok", f"avis de journée calme ({n_words} mots)"))
    else:
        results.append(CheckResult("structure", "fail" if missing else ("warn" if problems else "ok"),
                                   "; ".join(problems) or f"{len(stories)} sujets, {n_weak} signal(aux) faible(s), "
                                   f"{n_reco} recommandation(s)",
                                   incomplete + reco_issues))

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

    # ---- names and figures from outside the articles (warning while we measure how often)
    outlets = {_fold(w) for a in articles for w in re.findall(r"[\w’'-]+", a.source)}
    foreign, bare_figures = [], []
    for line, kind in line_kinds(text):
        if kind not in ("fact", "analysis"):
            continue
        for sent in _SENTENCE_END.split(line):
            refs = [n for g in CITATION.findall(sent) for n in cited_numbers(g) if 1 <= n <= len(articles)]
            short = _body(sent).strip()[:110]
            if kind == "fact" and refs:
                corpus = _corpus([articles[n - 1] for n in refs])
                for name in proper_nouns(_body(sent)):
                    if _fold(name) not in outlets and not name_in_titles(name, corpus):
                        foreign.append(f"« {name} » absent des articles cités — {short} {refs}")
            elif kind == "analysis" and not refs:
                for num in numbers_in(_body(sent), outlet_names):
                    bare_figures.append(f"« {num} » sans source (ligne d'analyse) — {short}")
    results.append(CheckResult(
        "détails sourcés", "ok" if not foreign and not bare_figures else "warn",
        "noms et chiffres présents dans les articles cités" if not foreign and not bare_figures else
        f"{len(foreign)} nom(s) absent(s) des articles cités, {len(bare_figures)} chiffre(s) sans source",
        foreign + bare_figures))

    # ---- the day's major stories (« à la une » in the ranking) must not be silently dropped
    majors = [n for n, a in enumerate(articles, 1) if a.major]
    if majors:
        from .rank import StoryIndex
        cited_set = {n for g in CITATION.findall(text) for n in cited_numbers(g) if 1 <= n <= len(articles)}
        index = StoryIndex([a.title for a in articles])
        missed = []
        for n in majors:
            same = [m for m in range(1, len(articles) + 1)
                    if m == n or index.similarity(index.tokens[n - 1], index.tokens[m - 1])
                    >= cfg.ranking.similar_story_threshold]
            if not cited_set & set(same):
                a = articles[n - 1]
                missed.append(f"[{n}] « {a.title[:90]} » ({a.coverage} médias)")
        results.append(CheckResult(
            "sujets majeurs", "warn" if missed else "ok",
            f"{len(missed)} sujet(s) majeur(s) du jour absent(s) de la synthèse" if missed else
            f"{len(majors)} sujet(s) majeur(s) du jour traité(s)", missed))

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
    if briefing.required_regions and not quiet_notice and not update:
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
