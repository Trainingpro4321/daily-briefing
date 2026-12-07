"""Station 5 — give the AI real material: full article text.

For the top `fulltext_top_n` articles of each briefing, in this order:
  1. the text the publisher already puts in its RSS feed (no download at all)
  2. else download the publisher's page and extract the article text with trafilatura
  If the page looked paywalled (too short, or HTTP 401/403), two opt-in workarounds (config.toml):
  2a. `paywall_tricks = true`: download the page again as Googlebot, Bingbot, Facebook's link
      previewer, then as a browser arriving from Google — each with no cookies, so metered
      paywalls see a first visit — and also read the full text hidden in the page's JSON-LD.
  2b. `archive_fallback = true`: the latest saved copy of that page, first on the Wayback
      Machine (archive.org, official API), then on archive.today. No new copy is requested.
  The article keeps its own outlet and link.
  3. if that fails (paywall, cookie wall, bot block): the SAME story from another outlet that is
     freely readable (« free twin », found in today's pool; SAME region in viewpoint briefings). The article then
     becomes that outlet's: its name, link and text — so the citation shows where the facts
     were read; the paywalled outlet stays in « also covered by ».
  4. (pipeline, after this module) `web_twin_search = true`: still unreadable — or only a Google
     headline — search Bing News for the same story at a free outlet (see twins.py).
Keep at most `fulltext_max_words` words. If all fails, the AI gets the RSS summary instead.
Both workarounds are off by default. Nothing here may crash the run.

Google News links are NOT decoded: the only way to do it is an undocumented internal
Google endpoint (terms-of-service risk). Those articles keep their Google link, which
opens the article in a browser, and are marked as "title only" for the AI.
"""
from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from urllib.parse import urlparse

import requests
import trafilatura

from .models import Article, Settings

WORKERS = 8
MIN_WORDS = 80              # below this, the extraction is probably a paywall/cookie page
ARCHIVE_PREFIX = "https://archive.today/latest/"
WAYBACK_API = "https://archive.org/wayback/available"
WAYBACK_SLOTS = threading.Semaphore(2)  # web.archive.org answers 429 when hit too fast
ARCHIVE_SLOTS = threading.Semaphore(2)  # archive.today rate-limits hard: max 2 requests at once
CAPTCHA_MARKS = ("g-recaptcha", "h-captcha", "cf-challenge", "challenge-form")
BROWSER_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
# Who to pretend to be, in order. Sites that check the visitor's real IP (reverse DNS) refuse
# the fake crawlers; X-Forwarded-For fools only the sites that trust that header.
DISGUISES = (
    ("Googlebot", {"User-Agent": "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)",
                   "X-Forwarded-For": "66.249.66.1", "Referer": "https://www.google.com/"}),
    ("Bingbot", {"User-Agent": "Mozilla/5.0 (compatible; bingbot/2.0; +http://www.bing.com/bingbot.htm)",
                 "X-Forwarded-For": "157.55.39.1"}),
    ("Facebook", {"User-Agent": "facebookexternalhit/1.1 (+http://www.facebook.com/externalhit_uatext.php)"}),
    ("navigateur venant de Google", {"User-Agent": BROWSER_UA, "Referer": "https://www.google.com/"}),
)
_LD_JSON = re.compile(rb'<script[^>]+application/ld\+json[^>]*>(.*?)</script>', re.S | re.I)


def is_google_news(url: str) -> bool:
    return urlparse(url).netloc.endswith("news.google.com")


def extract_text(html: str | bytes, url: str) -> str:
    """Pass raw BYTES when possible: trafilatura then reads the charset declared inside the
    page. (requests guesses Latin-1 when the HTTP header has no charset → 'Pakistanâs'.)"""
    text = trafilatura.extract(html, url=url, include_comments=False, include_tables=False,
                               favor_precision=True) or ""
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def truncate_words(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    cut = " ".join(words[:max_words])
    end = max(cut.rfind(". "), cut.rfind(".\n"))     # end on a sentence when possible
    return (cut[: end + 1] if end > len(cut) * 0.7 else cut) + " […]"


@dataclass
class EnrichOutcome:
    article_id: str
    source: str
    title: str
    status: str = ""        # "ok", "rss", "disguise", "archive", "twin", "short", "http_error", "error", "google_link"
    words: int = 0
    detail: str = ""


@dataclass
class EnrichStats:
    outcomes: list[EnrichOutcome] = field(default_factory=list)
    elapsed_s: float = 0.0

    def count(self, status: str) -> int:
        return sum(1 for o in self.outcomes if o.status == status)


def jsonld_body(html: bytes) -> str:
    """The longest `articleBody` in the page's JSON-LD. Many paywalled sites put the whole
    article there for search engines while hiding it from readers."""
    found: list[str] = []
    def walk(node):
        if isinstance(node, dict):
            body = node.get("articleBody")
            if isinstance(body, str):
                found.append(body)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    for raw in _LD_JSON.findall(html or b""):
        try:
            walk(json.loads(raw.decode("utf-8", "ignore")))
        except ValueError:
            continue
    return re.sub(r"\s*\n\s*", "\n\n", max(found, key=len, default="")).strip()


def _fetch_text(url: str, settings: Settings, headers: dict | None = None,
                read_jsonld: bool = False) -> tuple[str, str]:
    """(text, "") on success, ("", problem) otherwise. `headers` replace our own identity.
    Each call is a fresh request: no cookies are carried over from earlier visits."""
    try:
        resp = requests.get(url, timeout=settings.request_timeout_s, headers={
            "User-Agent": settings.user_agent,
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "en,fr;q=0.8,ar;q=0.6",
            **(headers or {}),
        })
        if resp.status_code >= 400:
            return "", f"HTTP {resp.status_code}"
        text = extract_text(resp.content, resp.url or url)
        if read_jsonld and len(text.split()) < MIN_WORDS:
            text = jsonld_body(resp.content) or text
        n = len(text.split())
        if n < MIN_WORDS:
            return "", f"{n} mots extraits (paywall ?)"
        return text, ""
    except requests.Timeout:
        return "", "délai dépassé"
    except Exception as e:
        return "", f"{type(e).__name__}: {e}"[:160]


def _looks_paywalled(problem: str) -> bool:
    return "paywall" in problem or problem in ("HTTP 401", "HTTP 403")


def _fetch_disguised(url: str, settings: Settings) -> tuple[str, str, str]:
    """Try each disguise in turn. (text, who, "") or ("", "", problem)."""
    problems = []
    for who, headers in DISGUISES:
        text, problem = _fetch_text(url, settings, headers, read_jsonld=True)
        if text:
            return text, who, ""
        problems.append(f"{who} {problem}")
        if problem == "délai dépassé":      # the site is down or ignoring us: stop insisting
            break
    return "", "", "déguisements : " + ", ".join(problems)


def _fetch_wayback(url: str, settings: Settings) -> tuple[str, str]:
    """Closest Wayback Machine snapshot of `url`, as the page was served (`id_`: no toolbar).
    (text, "") or ("", problem)."""
    with WAYBACK_SLOTS:
        try:
            info = requests.get(WAYBACK_API, params={"url": url}, timeout=settings.request_timeout_s,
                                headers={"User-Agent": settings.user_agent}).json()
            snap = (info.get("archived_snapshots") or {}).get("closest") or {}
            if not snap.get("available") or not snap.get("timestamp"):
                return "", "Wayback : aucune copie"
            resp = requests.get(f"https://web.archive.org/web/{snap['timestamp']}id_/{url}",
                                timeout=settings.request_timeout_s,
                                headers={"User-Agent": settings.user_agent})
            if resp.status_code >= 400:
                return "", f"Wayback : HTTP {resp.status_code}"
            text = extract_text(resp.content, url)
            if len(text.split()) < MIN_WORDS:
                text = jsonld_body(resp.content) or text
            if len(text.split()) < MIN_WORDS:
                return "", "Wayback : copie elle aussi tronquée"
            return text, ""
        except requests.Timeout:
            return "", "Wayback : délai dépassé"
        except Exception as e:
            return "", f"Wayback : {type(e).__name__}: {e}"[:160]


def _fetch_archive(url: str, settings: Settings) -> tuple[str, str, str]:
    """Wayback Machine, then archive.today. (text, where, "") or ("", "", problem)."""
    text, why_wb = _fetch_wayback(url, settings)
    if text:
        return text, "Wayback Machine", ""
    text, why_at = _fetch_archive_today(url, settings)
    if text:
        return text, "archive.today", ""
    return "", "", f"{why_wb}, {why_at}"


def _fetch_archive_today(url: str, settings: Settings) -> tuple[str, str]:
    """Latest archive.today snapshot of `url`. (text, "") or ("", problem)."""
    with ARCHIVE_SLOTS:
        try:
            resp = requests.get(ARCHIVE_PREFIX + url, timeout=settings.request_timeout_s, headers={
                "User-Agent": settings.user_agent,
                "Accept": "text/html,application/xhtml+xml",
            })
            if resp.status_code == 429:
                return "", "archive.today : trop de requêtes (429)"
            if resp.status_code >= 400:
                return "", f"archive.today : HTTP {resp.status_code}"
            head = resp.content[:200_000].decode("utf-8", "ignore").lower()
            if any(m in head for m in CAPTCHA_MARKS):
                return "", "archive.today : CAPTCHA"
            text = extract_text(resp.content, resp.url or url)
            if len(text.split()) < MIN_WORDS:
                return "", "archive.today : pas de copie lisible"
            return text, ""
        except requests.Timeout:
            return "", "archive.today : délai dépassé"
        except Exception as e:
            return "", f"archive.today : {type(e).__name__}: {e}"[:160]


def _become(article: Article, alt: dict, text: str) -> None:
    """The article is now the free twin's: its outlet, link and text."""
    old_source = article.source
    for k in ("url", "source", "title", "region", "affiliation", "tier", "language", "summary"):
        if alt.get(k) not in (None, ""):
            setattr(article, k, alt[k])
    article.full_text = text
    article.feed_text = alt.get("feed_text", "")
    article.publisher_url = ""
    covered = [s for s in article.also_covered_by if s != article.source]
    if old_source not in covered and old_source != article.source:
        covered.insert(0, old_source)
    article.also_covered_by = covered


def _download(article: Article, settings: Settings, outcome: EnrichOutcome) -> None:
    try:
        max_w = settings.fulltext_max_words
        if article.feed_text:                                   # 1. the publisher's own feed
            article.full_text = truncate_words(article.feed_text, max_w)
            outcome.status, outcome.words, outcome.detail = "rss", len(article.feed_text.split()), "texte du flux RSS"
            return
        problem = "lien Google Actualités (titre seulement)"
        if not is_google_news(article.url):                     # 2. the publisher's page
            text, problem = _fetch_text(article.url, settings)
            if text:
                article.full_text = truncate_words(text, max_w)
                outcome.status, outcome.words = "ok", len(text.split())
                return
            paywalled, notes = _looks_paywalled(problem), []
            if paywalled and settings.paywall_tricks:                   # 2a. disguises
                text, who, why = _fetch_disguised(article.url, settings)
                if text:
                    article.full_text = truncate_words(text, max_w)
                    outcome.status, outcome.words = "disguise", len(text.split())
                    outcome.detail = f"{problem} → lu en se présentant comme {who}"
                    return
                notes.append(why)
            if paywalled and settings.archive_fallback:                 # 2b. archived copy
                text, where, why = _fetch_archive(article.url, settings)
                if text:
                    article.full_text = truncate_words(text, max_w)
                    outcome.status, outcome.words = "archive", len(text.split())
                    outcome.detail = f"{problem} → copie {where}"
                    return
                notes.append(why)
            problem = " ; ".join([problem, *notes])
        for alt in article.alternates:                          # 3. a free twin, same region
            text = alt.get("feed_text", "")
            if not text and not is_google_news(alt["url"]):
                text, _ = _fetch_text(alt["url"], settings)
            if text:
                original = article.source
                _become(article, alt, truncate_words(text, max_w))
                outcome.status, outcome.words = "twin", len(text.split())
                outcome.detail = f"{original} illisible ({problem}) → même sujet chez {article.source}"
                return
        if is_google_news(article.url):
            outcome.status, outcome.detail = "google_link", problem
        elif problem.startswith("HTTP"):
            outcome.status, outcome.detail = "http_error", problem
        elif "paywall" in problem:
            outcome.status, outcome.detail = "short", problem
        else:
            outcome.status, outcome.detail = "error", problem
    except Exception as e:      # never let one article crash the run
        outcome.status, outcome.detail = "error", f"{type(e).__name__}: {e}"[:160]


def enrich_articles(articles: list[Article], settings: Settings) -> EnrichStats:
    """Download full text for the given articles (each only once), in parallel."""
    unique = list({a.id: a for a in articles}.values())
    outcomes = {a.id: EnrichOutcome(a.id, a.source, a.title) for a in unique}
    start = time.monotonic()
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(lambda a: _download(a, settings, outcomes[a.id]), unique))
    return EnrichStats(list(outcomes.values()), time.monotonic() - start)
