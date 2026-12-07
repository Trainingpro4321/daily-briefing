"""Last fallback for an article we cannot read (paywall not bypassed, or only a Google headline):
search the web for the SAME story at a free outlet, and give the AI that outlet's text.

  1. search Bing News for the headline (the RSS format of Bing's public news search, already used
     by the collector) — results of the last 36 hours, from ANOTHER outlet, not a blocked one;
  2. keep results whose headline tells the same story (enough shared key words, and not a denial
     of it: « X will… » vs « X denies it will… »), best match first;
  3. download up to TRIES of them; a copy counts only if it is long enough (not itself paywalled)
     AND its text contains most of the original headline's key words AND every figure of the
     original headline — so a different story with a similar headline is not used;
  4. the article then becomes that outlet's (name, link, text): the citation shows where the
     facts were really read, and the paywalled outlet stays in « also covered by ».

Viewpoint briefings (geopolitics) only accept an outlet of the SAME region, identified from our
own feeds and [[outlet]] list: replacing a Russian article by a Western one would change the
viewpoint. Switch: [search] web_twin_search. A Bing refusal (HTTP 429) stops further searches.

Cost: one Bing search + at most TRIES page downloads per unreadable article, 3 at a time, on
GitHub Actions (≈ 30–60 searches a day, 1–2 minutes). No server, no paid service.
"""
from __future__ import annotations

import re
import threading
from concurrent.futures import ThreadPoolExecutor

import feedparser
import requests

from .clean import _norm_name, bing_real_url, domain_of, html_to_text, title_tokens
from .collect import bing_news_url, entry_datetime
from .enrich import EnrichOutcome, _become, _fetch_text, truncate_words
from .models import Article, Settings
from .resolve import DATE_TOLERANCE, _negations, _numbers

TRIES = 3                  # candidate pages downloaded per article, at most
MIN_OVERLAP = 0.45         # shared key words / key words of the SHORTER headline (outlets reword:
MIN_SHARED_WORDS = 3       #  « Wall Street begins 23-hour trading » ~ « 23-hour trading era begins »)
MIN_KEYWORDS_IN_TEXT = 0.6  # share of the original headline's key words found in the copy's text
WORKERS = 3
# pages built by JavaScript (nothing to extract) or aggregators that only re-host others' text
SKIP_DOMAINS = ("msn.com", "news.google.com", "bing.com", "flipboard.com", "newsbreak.com")


class _Stop:
    def __init__(self):
        self.flag = threading.Event()
        self.reason = ""


def _same_outlet(article: Article, name: str, url: str) -> bool:
    if name and _norm_name(name) == _norm_name(article.source):
        return True
    d = domain_of(url)
    homes = {domain_of(u) for u in (article.url, article.publisher_url) if u and "news.google.com" not in u}
    return any(h and (d == h or d.endswith("." + h) or h.endswith("." + d)) for h in homes)


def candidates(article: Article, entries, settings: Settings, directory, same_region: bool) -> list[dict]:
    """Search results that may be the same story at another outlet, best first."""
    blocked = {_norm_name(b) for b in settings.blocked_outlets}
    out = []
    for e in entries:
        url = bing_real_url(e.get("link", ""))
        if not url or any(domain_of(url) == d or domain_of(url).endswith("." + d) for d in SKIP_DOMAINS):
            continue
        name = (e.get("news_source") or "").strip() or domain_of(url)
        if _same_outlet(article, name, url) or _norm_name(name) in blocked:
            continue
        published = entry_datetime(e)
        if published and article.published and abs(published - article.published) > DATE_TOLERANCE:
            continue
        title = html_to_text(e.get("title", ""))
        score = headline_overlap(article.title, title)
        if score < MIN_OVERLAP or _negations(article.title) != _negations(title):
            continue
        info = directory.lookup(name, url) if directory else None
        if same_region and (info is None or info.region != article.region):
            continue
        out.append({"url": url, "source": info.name if info else name, "title": title,
                    "region": info.region if info else "other",
                    "affiliation": info.affiliation if info else "independent",
                    "tier": info.tier if info else 3, "language": (info.language if info else "") or article.language,
                    "summary": html_to_text(e.get("description", ""))[:400], "feed_text": "",
                    "_score": score})
    # outlets we know and rate first (our feeds, [[outlet]]: tier 1–2), then the closest headline
    out.sort(key=lambda c: (c["tier"], -c["_score"]))
    return out


def headline_overlap(a: str, b: str) -> float:
    ta, tb = title_tokens(a), title_tokens(b)
    shared = ta & tb
    if len(shared) < MIN_SHARED_WORDS:
        return 0.0
    return len(shared) / min(len(ta), len(tb))


def same_story(headline: str, text: str) -> bool:
    """The copy's text has most of the headline's key words and EVERY figure of the headline
    (« $140bn », « 50,000 homes »): a story with other figures is another story."""
    keys = title_tokens(headline)
    if not keys:
        return False
    words = set(re.findall(r"\w+", text.lower()))
    if sum(1 for k in keys if k in words) < MIN_KEYWORDS_IN_TEXT * len(keys):
        return False
    return _numbers(headline) <= _numbers(text)


def find_web_twin(article: Article, settings: Settings, directory, same_region: bool,
                  stop: _Stop, taken: set[str] | None = None, lock=None) -> tuple[dict, str] | None:
    """The first candidate that is free to read, tells the same story, and is not already used
    (by another chosen article, or as another article's copy)."""
    taken = taken if taken is not None else set()
    lock = lock or threading.Lock()
    if stop.flag.is_set():
        return None
    try:
        resp = requests.get(bing_news_url(article.title), timeout=settings.request_timeout_s,
                            headers={"User-Agent": settings.user_agent})
        if resp.status_code == 429:
            stop.reason = "Bing : trop de requêtes (429), recherche arrêtée"
            stop.flag.set()
            return None
        resp.raise_for_status()
    except requests.RequestException:
        return None
    entries = feedparser.parse(resp.content).entries
    for alt in [c for c in candidates(article, entries, settings, directory, same_region)
                if c["url"] not in taken][:TRIES]:
        text, _ = _fetch_text(alt["url"], settings)
        if text and same_story(article.title, text):
            with lock:
                if alt["url"] in taken:
                    continue
                taken.add(alt["url"])
            alt.pop("_score", None)
            return alt, text
    return None


def search_web_twins(articles: list[Article], settings: Settings, directory, strict_ids: set[str],
                     outcomes: dict[str, EnrichOutcome], log=print, taken: set[str] | None = None) -> int:
    """For every article still without text: find and use a free copy of its story.
    `outcomes` (article id → outcome) is updated; returns the number of articles rescued."""
    todo = list({a.id: a for a in articles if not a.full_text}.values())
    if not todo:
        return 0
    stop = _Stop()
    taken = set(taken or ())
    lock = threading.Lock()

    def one(a: Article) -> bool:
        try:
            found = find_web_twin(a, settings, directory, a.id in strict_ids, stop, taken, lock)
        except Exception:                      # never let one search crash the run
            return False
        if not found:
            return False
        alt, text = found
        original = a.source
        _become(a, alt, truncate_words(text, settings.fulltext_max_words))
        o = outcomes.setdefault(a.id, EnrichOutcome(a.id, original, a.title))
        previous = o.detail or o.status or "titre seul"
        o.status, o.words = "twin", len(text.split())
        o.detail = f"{original} illisible ({previous}) → même sujet trouvé en ligne chez {a.source}"
        return True

    with ThreadPoolExecutor(WORKERS) as pool:
        rescued = sum(pool.map(one, todo))
    log(f"    recherche en ligne d'une version gratuite : {rescued} sur {len(todo)} article(s) illisible(s) "
        f"remplacé(s) par le même sujet chez un autre média" + (f" — {stop.reason}" if stop.reason else ""))
    return rescued
