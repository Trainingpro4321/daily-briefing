"""Station 2 — download RSS feeds and Google News searches in parallel.

Nothing in here may crash the run: every failure becomes a FetchResult
with ok=False and a readable error, so one dead source never blocks the others.
"""
from __future__ import annotations

import calendar
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode, urlparse

import feedparser
import requests

from .models import Briefing, Config, Feed, SearchQuery, Settings

# Google News editions: (hl, gl, ceid)
GOOGLE_EDITIONS = {
    "en": ("en-US", "US", "US:en"),
    "fr": ("fr", "FR", "FR:fr"),
    "ar": ("ar", "EG", "EG:ar"),
    "in": ("en-IN", "IN", "IN:en"),
}
FEED_WORKERS = 16
SEARCH_WORKERS = 3    # be gentle with Google: fewer parallel requests
RETRY_PAUSE_S = 20    # wait before retrying searches refused with HTTP 429
RETRY_GAP_S = 3       # then retry them one at a time


@dataclass
class FetchResult:
    label: str                        # human-readable name for reports
    url: str
    ok: bool = False
    http_status: int | None = None
    entries: list = field(default_factory=list)
    error: str = ""
    elapsed_s: float = 0.0
    feed: Feed | None = None          # set for curated feeds
    query: SearchQuery | None = None  # set for searches
    briefing_id: str | None = None    # set for searches
    engine: str = ""                  # "rss" | "google_news" | "bing_news"
    via: str = "primary"              # "primary" | "fallback_url" | "google_site"  (plan B used)
    attempts: int = 0
    primary_error: str = ""           # why the main URL failed, when a plan B was used


def google_news_url(query: str, edition: str) -> str:
    hl, gl, ceid = GOOGLE_EDITIONS[edition]
    return "https://news.google.com/rss/search?" + urlencode(
        {"q": f"{query} when:1d", "hl": hl, "gl": gl, "ceid": ceid})


def bing_news_url(query: str) -> str:
    return "https://www.bing.com/news/search?" + urlencode({"q": query, "format": "rss"})


FUTURE_TOLERANCE = timedelta(hours=3)


def entry_datetime(entry) -> datetime | None:
    """Publication date of a feedparser entry, in UTC, or None if absent.

    Some feeds publish wrong time zones, so dates slightly in the future are
    clamped to "now". Dates far in the future are treated as unknown.
    """
    t = entry.get("published_parsed") or entry.get("updated_parsed")
    if not t:
        return None
    try:
        dt = datetime.fromtimestamp(calendar.timegm(t), timezone.utc)
    except (OverflowError, ValueError, TypeError):
        return None
    now = datetime.now(timezone.utc)
    if dt > now + FUTURE_TOLERANCE:
        return None
    return min(dt, now)


MAX_BYTES = 15_000_000     # refuse huge files (e.g. CGTN's 16 MB full-archive sitemap);
                           # some RSS feeds with full articles exceed 5 MB (TechNode)
SITEMAP_NS = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9",
              "news": "http://www.google.com/schemas/sitemap-news/0.9"}


@dataclass
class Downloaded:
    status_code: int
    content: bytes
    url: str
    retry_after: str = ""      # the site's « Retry-After » header, if any


def download(url: str, settings: Settings, accept: str) -> Downloaded:
    """GET with timeout and a size cap (raises ValueError if the file is too big)."""
    resp = requests.get(url, timeout=settings.request_timeout_s, stream=True,
                        headers={"User-Agent": settings.user_agent, "Accept": accept})
    chunks, size = [], 0
    try:
        for chunk in resp.iter_content(64 * 1024):
            size += len(chunk)
            if size > MAX_BYTES:
                raise ValueError(f"fichier trop volumineux (> {MAX_BYTES // 1_000_000} Mo)")
            chunks.append(chunk)
    finally:
        resp.close()
    headers = getattr(resp, "headers", None) or {}
    return Downloaded(resp.status_code, b"".join(chunks), getattr(resp, "url", url) or url,
                      headers.get("Retry-After", "") if hasattr(headers, "get") else "")


def _iso_to_struct(text: str):
    """'2026-11-30T10:00:00+08:00' → time.struct_time in UTC (the shape feedparser uses)."""
    try:
        dt = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).timetuple()


def parse_news_sitemap(content: bytes) -> list[dict]:
    """Google News sitemap → entries shaped like feedparser's (title, link, published_parsed).

    Format: <urlset><url><loc>…</loc><news:news><news:publication_date>…</news:publication_date>
    <news:title>…</news:title></news:news></url>…</urlset>
    """
    import xml.etree.ElementTree as ET
    root = ET.fromstring(content)
    entries = []
    for url in root.findall("sm:url", SITEMAP_NS):
        loc = (url.findtext("sm:loc", "", SITEMAP_NS) or "").strip()
        news = url.find("news:news", SITEMAP_NS)
        if not loc or news is None:
            continue
        title = (news.findtext("news:title", "", SITEMAP_NS) or "").strip()
        date = news.findtext("news:publication_date", "", SITEMAP_NS) or url.findtext("sm:lastmod", "", SITEMAP_NS)
        entries.append({
            "title": title, "link": loc, "summary": "",
            "published_parsed": _iso_to_struct(date) if date else None,
            "news_keywords": news.findtext("news:keywords", "", SITEMAP_NS) or "",
        })
    return entries


TRANSIENT_HTTP = {408, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524}
RETRY_WAITS_S = (2, 8)     # waits before the 2nd and 3rd attempt
MAX_RETRY_AFTER_S = 20


def fetch(result: FetchResult, settings: Settings, retries: int = 0) -> FetchResult:
    """Download and parse one feed (RSS/Atom or news sitemap). Fills `result` in place.

    `retries`: extra attempts on TRANSIENT failures only (timeout, network, 408/429/5xx),
    after 2 s then 8 s (or the site's Retry-After). A 403/404 is not retried: it won't change
    in a few seconds — that is what the plan B (fetch_feed) is for."""
    start = time.monotonic()
    for attempt in range(retries + 1):
        result.attempts = attempt + 1
        result.error, result.ok, result.entries, result.http_status = "", False, [], None
        wait = _fetch_once(result, settings)
        if result.ok or wait is None or attempt == retries:
            break
        time.sleep(wait if wait else RETRY_WAITS_S[min(attempt, len(RETRY_WAITS_S) - 1)])
    result.elapsed_s = time.monotonic() - start
    return result


def _fetch_once(result: FetchResult, settings: Settings) -> float | None:
    """One attempt. Returns None if the failure is not worth retrying, else the seconds to wait
    (0 = default backoff)."""
    # Only the source's MAIN url is declared a sitemap: its plan-B urls (RSS fallbacks, Google)
    # are recognised by their content below
    declared_sitemap = bool(result.feed and result.feed.type == "sitemap" and result.url == result.feed.url)
    try:
        resp = download(result.url, settings,
                        "application/xml, text/xml, */*" if declared_sitemap else
                        "application/rss+xml, application/atom+xml, application/xml, text/xml, */*")
        result.http_status = resp.status_code
        if resp.status_code >= 400:
            result.error = f"HTTP {resp.status_code}"
            if resp.status_code not in TRANSIENT_HTTP:
                return None
            try:
                return min(float(resp.retry_after), MAX_RETRY_AFTER_S) if resp.retry_after else 0
            except ValueError:
                return 0
        # A news sitemap is recognised by its content too (plan-B URLs may be of either kind)
        is_sitemap = declared_sitemap or b"<urlset" in resp.content[:3000]
        if is_sitemap:
            try:
                result.entries = parse_news_sitemap(resp.content)
            except Exception:
                result.error = "réponse illisible (pas un sitemap valide)"
                return None
            result.ok = True
            return None
        parsed = feedparser.parse(resp.content)
        if not parsed.entries and parsed.bozo:
            # Typical case: an HTML page (cookie wall, block page) instead of RSS
            result.error = "réponse illisible (pas un flux RSS valide)"
            return None
        # A valid but empty feed is "working, nothing to report" (common for narrow searches)
        result.entries = list(parsed.entries)
        result.ok = True
        return None
    except requests.Timeout:
        result.error = f"délai dépassé ({settings.request_timeout_s} s)"
        return 0
    except requests.RequestException as e:
        result.error = f"erreur réseau : {type(e).__name__}"
        return 0
    except ValueError as e:      # size cap
        result.error = str(e)
        return None
    except Exception as e:  # never let one source crash the run
        result.error = f"erreur inattendue : {type(e).__name__}: {e}"
        return None


def _run(tasks: list[FetchResult], settings: Settings, workers: int) -> list[FetchResult]:
    if not tasks:
        return []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda r: fetch(r, settings), tasks))


FEED_RETRIES = 2           # extra attempts on transient errors, for each URL of a source
SITE_PREFIXES = ("www.", "feeds.", "feed.", "rss.")


def site_of(feed: Feed) -> str:
    """Domain used for the Google fallback: `site` from config, else the feed's host."""
    if feed.site:
        return feed.site
    host = urlparse(feed.url).netloc.lower()
    for prefix in SITE_PREFIXES:
        if host.startswith(prefix):
            host = host[len(prefix):]
    return host


def site_edition(feed: Feed) -> str:
    if feed.region == "indian":
        return "in"
    return feed.language if feed.language in GOOGLE_EDITIONS else "en"


def fetch_feed(feed: Feed, settings: Settings, google_allowed: bool = True) -> FetchResult:
    """One source with its plan B, tried in order:
      1. the main URL (with retries on transient errors)
      2. its fallback_urls — also when the main URL answers but is EMPTY (seen with arXiv)
      3. Google News « site:<domain> » (last 24 h) — only if the source is UNREACHABLE
    The result keeps the source's identity (name, region, affiliation) whatever the route."""
    main = fetch(FetchResult(label=feed.id, url=feed.url, feed=feed, engine="rss"), settings, FEED_RETRIES)
    if main.ok and main.entries:
        return main
    why = main.error or "flux vide"
    tried = []                       # plan-B attempts, reported if everything fails
    for alt in feed.fallback_urls:
        r = fetch(FetchResult(label=feed.id, url=alt, feed=feed, engine="rss"), settings, FEED_RETRIES)
        if r.ok and r.entries:
            r.via, r.primary_error = "fallback_url", why
            return r
        tried.append(f"autre adresse : {r.error or 'vide'}")
    if not main.ok and feed.google_fallback and google_allowed:
        g = fetch(FetchResult(label=feed.id, url=google_news_url(f"site:{site_of(feed)}", site_edition(feed)),
                              feed=feed, engine="google_news"), settings, retries=1)
        if g.ok and g.entries:
            g.via, g.primary_error = "google_site", why
            return g
        tried.append(f"Google site:{site_of(feed)} : {g.error or 'aucun article'}")
    if tried and not main.ok:
        main.error = f"{main.error} — plan B échoué ({' ; '.join(tried)})"
    return main


def fetch_feeds(cfg: Config, briefings: list[Briefing]) -> list[FetchResult]:
    """Fetch every enabled feed used by the given briefings (each feed only once), each with
    its plan B (see fetch_feed)."""
    feeds: dict[str, Feed] = {}
    for b in briefings:
        for f in b.feeds:
            if f.enabled:
                feeds[f.id] = f
    if not feeds:
        return []
    with ThreadPoolExecutor(max_workers=FEED_WORKERS) as pool:
        return list(pool.map(lambda f: fetch_feed(f, cfg.settings, cfg.settings.google_news),
                             feeds.values()))


def fetch_searches(cfg: Config, briefings: list[Briefing]) -> list[FetchResult]:
    """Run each briefing's Google News queries. If Google returns nothing at all
    for a briefing and bing_fallback is on, retry that briefing's queries on Bing."""
    if not cfg.settings.google_news:
        return []
    tasks = [
        FetchResult(label=f"[{q.edition}] {q.query}", url=google_news_url(q.query, q.edition),
                    query=q, briefing_id=b.id, engine="google_news")
        for b in briefings for q in b.queries
    ]
    results = _run(tasks, cfg.settings, SEARCH_WORKERS)

    # Google sometimes answers 429 (too many requests) to a few searches: retry those
    # one at a time after a pause, instead of silently losing a topic for the day.
    refused = [r for r in results if r.http_status == 429]
    if refused:
        time.sleep(RETRY_PAUSE_S)
        for r in refused:
            retry = fetch(FetchResult(label=r.label, url=r.url, query=r.query,
                                      briefing_id=r.briefing_id, engine=r.engine), cfg.settings)
            results[results.index(r)] = retry
            time.sleep(RETRY_GAP_S)

    if cfg.settings.bing_fallback:
        fallback = []
        for b in briefings:
            mine = [r for r in results if r.briefing_id == b.id]
            if mine and not any(r.entries for r in mine):
                fallback += [
                    FetchResult(label=f"[bing] {q.query}", url=bing_news_url(q.query),
                                query=q, briefing_id=b.id, engine="bing_news")
                    for q in b.queries
                ]
        results += _run(fallback, cfg.settings, SEARCH_WORKERS)
    return results
