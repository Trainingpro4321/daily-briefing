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
from urllib.parse import urlencode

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
    return Downloaded(resp.status_code, b"".join(chunks), getattr(resp, "url", url) or url)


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


def fetch(result: FetchResult, settings: Settings) -> FetchResult:
    """Download and parse one feed (RSS/Atom or news sitemap). Fills `result` in place."""
    start = time.monotonic()
    is_sitemap = bool(result.feed and result.feed.type == "sitemap")
    try:
        resp = download(result.url, settings,
                        "application/xml, text/xml, */*" if is_sitemap else
                        "application/rss+xml, application/atom+xml, application/xml, text/xml, */*")
        result.http_status = resp.status_code
        if resp.status_code >= 400:
            result.error = f"HTTP {resp.status_code}"
            return result
        if is_sitemap:
            try:
                result.entries = parse_news_sitemap(resp.content)
            except Exception:
                result.error = "réponse illisible (pas un sitemap valide)"
                return result
            result.ok = True
            return result
        parsed = feedparser.parse(resp.content)
        if not parsed.entries and parsed.bozo:
            # Typical case: an HTML page (cookie wall, block page) instead of RSS
            result.error = "réponse illisible (pas un flux RSS valide)"
            return result
        # A valid but empty feed is "working, nothing to report" (common for narrow searches)
        result.entries = list(parsed.entries)
        result.ok = True
    except requests.Timeout:
        result.error = f"délai dépassé ({settings.request_timeout_s} s)"
    except requests.RequestException as e:
        result.error = f"erreur réseau : {type(e).__name__}"
    except ValueError as e:      # size cap
        result.error = str(e)
    except Exception as e:  # never let one source crash the run
        result.error = f"erreur inattendue : {type(e).__name__}: {e}"
    finally:
        result.elapsed_s = time.monotonic() - start
    return result


def _run(tasks: list[FetchResult], settings: Settings, workers: int) -> list[FetchResult]:
    if not tasks:
        return []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda r: fetch(r, settings), tasks))


def fetch_feeds(cfg: Config, briefings: list[Briefing]) -> list[FetchResult]:
    """Fetch every enabled feed used by the given briefings (each feed only once)."""
    feeds: dict[str, Feed] = {}
    for b in briefings:
        for f in b.feeds:
            if f.enabled:
                feeds[f.id] = f
    tasks = [FetchResult(label=f.id, url=f.url, feed=f, engine="rss") for f in feeds.values()]
    return _run(tasks, cfg.settings, FEED_WORKERS)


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
