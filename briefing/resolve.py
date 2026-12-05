"""Find the real publisher URL behind a Google News link.

Google News RSS gives redirect links (news.google.com/rss/articles/<id>) that open
in a browser but cannot be downloaded by a program. Methods, tried in order:

  0. our own collection — the same article from the same outlet may already be in
                today's data (from its RSS feed or sitemap). No network request.
  1. decode   — Google's own decoding service (undocumented, internal "batchexecute"
                endpoint, RPC id "Fbv4je"). Fast and usually works, but unofficial:
                it can stop working without notice and is not a use Google offers.
                Two request variants from the same page: Google's own embedded
                parameters (data-p), else a hand-built array + signature/timestamp.
                Switch: [search] decode_google_links.
  2. publisher — open the publisher's site (homepage given by Google News), read its
                public news sitemap (announced in robots.txt) and RSS feeds, and look
                for an item with the same title published at about the same time.
                Switch: [search] publisher_rss_fallback.

  3. bing      — search Bing News for the exact headline: Bing gives the real URL directly.
                Kept only if Bing returns the SAME headline from the SAME outlet. Also used
                when Google refuses decoding (429): a different service, so not affected.
                Switch: [search] bing_title_lookup.

If all fail, the article keeps its Google link (title only). Nothing here raises.
"""
from __future__ import annotations

import base64
import html as html_lib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import timedelta
from urllib.parse import quote, urljoin, urlparse

import feedparser
import requests

from .clean import domain_of, html_to_text, title_tokens
from .collect import download, entry_datetime, parse_news_sitemap
from .models import Article, Settings

GOOGLE_WORKERS = 2               # Google rate-limits: stay gentle
GOOGLE_DELAY_S = 0.5             # pause between two decodes in the same worker
PUBLISHER_WORKERS = 6
TITLE_MATCH = 0.7                # Jaccard of the two headlines (Google usually repeats the publisher's
                                 # headline verbatim, so true matches score close to 1)
DATE_TOLERANCE = timedelta(hours=36)
BATCH_URL = "https://news.google.com/_/DotsSplashUi/data/batchexecute"
COMMON_FEED_PATHS = ("/feed", "/rss", "/rss.xml", "/feed.xml", "/feeds/all.rss", "/index.xml",
                     "/rss/news", "/feed/rss")


def is_google_news(url: str) -> bool:
    return urlparse(url).netloc.endswith("news.google.com")


# --------------------------------------------------------------------------
# Method 1 — Google decoding (unofficial)
# --------------------------------------------------------------------------
def _article_code(url: str) -> str | None:
    m = re.search(r"/(?:rss/)?articles/([^/?#]+)", urlparse(url).path)
    return m.group(1) if m else None


def _decode_offline(code: str) -> str | None:
    """Pre-2024 IDs embed the URL in base64. Newer ones do not (they need the online call)."""
    try:
        raw = base64.urlsafe_b64decode(code + "=" * (-len(code) % 4))
    except (ValueError, TypeError):
        return None
    m = re.search(rb"https?://[\x21-\x7e]+", raw)
    if not m:
        return None
    url = m.group(0).decode("ascii", "ignore")
    return url if urlparse(url).netloc and not is_google_news(url) else None


def payload_from_data_p(page_html: str) -> str | None:
    """Variant A: reuse the parameters Google itself embeds in the page (<c-wiz data-p="…">).
    More robust to format changes than a hand-built array. (Method published on Stack Overflow,
    question 79388897, Jan. 2025.)"""
    m = re.search(r'<c-wiz[^>]*\sdata-p="([^"]+)"', page_html)
    if not m:
        return None
    obj = json.loads(html_lib.unescape(m.group(1)).replace("%.@.", '["garturlreq",'))
    return json.dumps(obj[:-6] + obj[-2:])


def payload_from_signature(page_html: str, code: str) -> str | None:
    """Variant B: hand-built array + the page's signature and timestamp."""
    sig = re.search(r'data-n-a-sg="([^"]+)"', page_html)
    ts = re.search(r'data-n-a-ts="([^"]+)"', page_html)
    if not (sig and ts):
        return None
    return json.dumps([
        "garturlreq",
        [["X", "X", ["X", "X"], None, None, 1, 1, "US:en", None, 1, None, None, None, None, None, 0, 1],
         "X", "X", 1, [1, 1, 1], 1, 1, None, 0, 0, None, 0],
        code, int(ts.group(1)), sig.group(1),
    ])


def decode_google_news(url: str, settings: Settings) -> str:
    """Return the publisher URL behind a Google News link. Raises on failure.

    One page download, then up to two POSTs (variant A, else variant B)."""
    code = _article_code(url)
    if not code:
        raise ValueError("identifiant Google introuvable dans le lien")
    offline = _decode_offline(code)
    if offline:
        return offline

    headers = {"User-Agent": settings.user_agent}
    page = requests.get(f"https://news.google.com/rss/articles/{code}", headers=headers,
                        timeout=settings.request_timeout_s)
    page.raise_for_status()

    last_error: Exception = ValueError("paramètres introuvables dans la page Google (format modifié ?)")
    for build in (lambda: payload_from_data_p(page.text), lambda: payload_from_signature(page.text, code)):
        try:
            inner = build()
        except (ValueError, IndexError, TypeError) as e:     # malformed data-p
            last_error = e
            continue
        if not inner:
            continue
        body = "f.req=" + quote(json.dumps([[["Fbv4je", inner, None, "generic"]]]))
        resp = requests.post(BATCH_URL, data=body, timeout=settings.request_timeout_s, headers={
            **headers, "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8"})
        resp.raise_for_status()                      # 429 → circuit breaker upstream
        try:
            return parse_batchexecute(resp.text)
        except ValueError as e:
            last_error = e
    raise last_error


def parse_batchexecute(text: str) -> str:
    """Find the 'Fbv4je' row in Google's line-delimited response; the URL is at
    index 1 of the JSON string held in its third element."""
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("["):
            continue
        try:
            rows = json.loads(line)
        except json.JSONDecodeError:
            continue
        for row in rows:
            if isinstance(row, list) and len(row) > 2 and row[1] == "Fbv4je" and isinstance(row[2], str):
                payload = json.loads(row[2])
                url = payload[1] if isinstance(payload, list) and len(payload) > 1 else None
                if isinstance(url, str) and url.startswith("http"):
                    return url
    raise ValueError("adresse absente de la réponse Google")


# --------------------------------------------------------------------------
# Method 2 — the publisher's own RSS feed
# --------------------------------------------------------------------------
def discover_feeds(homepage_html: str, base_url: str) -> list[str]:
    """RSS/Atom feeds announced in the page <head>, then common feed paths."""
    found = []
    for tag in re.findall(r"<link\b[^>]*>", homepage_html, flags=re.I):
        if re.search(r'type=["\']application/(rss|atom)\+xml["\']', tag, re.I):
            href = re.search(r'href=["\']([^"\']+)["\']', tag, re.I)
            if href:
                found.append(urljoin(base_url, html_to_text(href.group(1))))
    root = f"{urlparse(base_url).scheme or 'https'}://{urlparse(base_url).netloc}"
    found += [root + p for p in COMMON_FEED_PATHS]
    return list(dict.fromkeys(found))     # unique, order kept


NEGATIONS = {"deny", "denies", "denied", "denial", "reject", "rejects", "rejected", "refute", "refutes",
             "dismiss", "dismisses", "not", "no", "never", "false", "fake", "won't", "cannot",
             "dément", "dément", "démenti", "nie", "rejette", "pas", "non", "jamais", "faux"}


def _plain(t: str) -> str:
    """Typographic apostrophes/quotes → plain ones (« won’t » must read as « won't »)."""
    return t.replace("’", "'").replace("‘", "'").replace("ʼ", "'")


def _negations(t: str) -> set[str]:
    words = set(re.findall(r"[\w']+", _plain(t).lower()))
    return {w for w in words if w in NEGATIONS or w.endswith("n't")}


FIGURE = re.compile(r"\d[\d.,]*\d|\d")


def _norm_number(n: str) -> str:
    """Canonical form of a figure. Thousands separators are removed (« 1,200 » / « 1.200 » → « 1200 »),
    but a decimal stays a decimal (« 1.2 » / « 1,2 » → « 1.2 »): « $1.2 billion » ≠ « $12 billion »."""
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", n):
        return re.sub(r"[.,]", "", n)
    return n.replace(",", ".")


def _numbers(t: str) -> set[str]:
    """Every figure in a headline, in canonical form."""
    return {_norm_number(n) for n in FIGURE.findall(t)}


def title_match(a: str, b: str) -> float:
    """Similarity of two headlines, used to substitute a real URL — so it must be strict.

    - Symmetric (Jaccard): « Iran, US to hold talks » is NOT a match for « Iran denies it will hold
      talks with US », although every word of the first is in the second.
    - Negation in only one headline (denies, not, won't, won’t…) → not the same story (0).
    - Different figures (« 24 satellites » vs « 28 satellites ») → not the same story (0)."""
    a, b = _plain(a), _plain(b)
    if _negations(a) != _negations(b) or _numbers(a) != _numbers(b):
        return 0.0
    # compare each figure as ONE word in canonical form (« 1,200 » = « 1200 »; « 1.2 » → « 1_2 »,
    # so the decimal is not split into « 1 » and « 2 »)
    same_numbers = lambda t: FIGURE.sub(lambda m: _norm_number(m.group(0)).replace(".", "_"), t)
    ta, tb = title_tokens(same_numbers(a)), title_tokens(same_numbers(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


class PublisherFeeds:
    """Downloads each publisher's feeds at most once per run (thread-safe)."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._entries: dict[str, list] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def _get(self, url: str):
        return requests.get(url, timeout=self.settings.request_timeout_s,
                            headers={"User-Agent": self.settings.user_agent})

    def _news_sitemaps(self, homepage: str) -> list:
        """Entries of the news sitemap(s) announced in the site's robots.txt."""
        p = urlparse(homepage)
        root = f"{p.scheme or 'https'}://{p.netloc}"
        try:
            robots = self._get(f"{root}/robots.txt")
            urls = re.findall(r"(?im)^sitemap:\s*(\S+)", robots.text) if robots.ok else []
        except requests.RequestException:
            return []
        entries = []
        for sm in [u for u in urls if "news" in u.lower()][:2]:
            try:
                r = download(sm, self.settings, "application/xml, text/xml, */*")
                if r.status_code < 400:
                    entries += parse_news_sitemap(r.content)
            except Exception:      # too big, malformed, network…
                continue
        return entries

    def _rss(self, homepage: str) -> list:
        """Entries of the RSS feeds announced on the homepage (else common feed paths)."""
        try:
            page = self._get(homepage)
            candidates = discover_feeds(page.text if page.ok else "", page.url or homepage)
        except requests.RequestException:
            candidates = discover_feeds("", homepage)
        for feed_url in candidates[:6]:          # announced feeds first, then common paths
            try:
                r = self._get(feed_url)
                if r.status_code >= 400:
                    continue
                entries = feedparser.parse(r.content).entries
                if entries:
                    return list(entries)         # first working feed is enough
            except requests.RequestException:
                continue
        return []

    def entries_for(self, homepage: str) -> list:
        domain = domain_of(homepage)
        with self._guard:
            lock = self._locks.setdefault(domain, threading.Lock())
        with lock:
            if domain not in self._entries:
                # Sitemap first: it lists 48 h of articles, RSS often only the last 10-20
                self._entries[domain] = self._news_sitemaps(homepage) + self._rss(homepage)
            return self._entries[domain]

    def find(self, article: Article) -> str | None:
        if not article.publisher_url:
            return None
        best, best_score = None, 0.0
        for e in self.entries_for(article.publisher_url):
            link, title = e.get("link", ""), html_to_text(e.get("title", ""))
            if not link or is_google_news(link):
                continue
            score = title_match(article.title, title)
            when = entry_datetime(e)
            if when and article.published and abs(when - article.published) > DATE_TOLERANCE:
                continue
            if score > best_score:
                best, best_score = link, score
        return best if best_score >= TITLE_MATCH else None


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
def match_in_pool(article: Article, pool: list[Article]) -> str | None:
    """Same outlet + same title + close date in today's collected articles (real URLs only)."""
    best, best_score = None, 0.0
    for p in pool:
        if p.source != article.source or is_google_news(p.url):
            continue
        if p.published and article.published and abs(p.published - article.published) > DATE_TOLERANCE:
            continue
        score = title_match(article.title, p.title)
        if score > best_score:
            best, best_score = p.url, score
    return best if best_score >= TITLE_MATCH else None


BING_WORKERS = 2
BING_DELAY_S = 0.5


def _same_outlet(article: Article, name: str, url: str) -> bool:
    from .clean import _norm_name
    if name and _norm_name(name) == _norm_name(article.source):
        return True
    home = domain_of(article.publisher_url)
    d = domain_of(url)
    return bool(home) and (d == home or d.endswith("." + home))


def find_on_bing(article: Article, settings: Settings) -> str | None:
    """The real URL of `article` according to Bing News (same headline, same outlet), or None.
    Raises requests.HTTPError on HTTP errors (429 = stop asking)."""
    from .clean import bing_real_url
    from .collect import bing_news_url
    resp = requests.get(bing_news_url(f'"{article.title}"'), timeout=settings.request_timeout_s,
                        headers={"User-Agent": settings.user_agent})
    resp.raise_for_status()
    best, best_score = None, 0.0
    for e in feedparser.parse(resp.content).entries:
        url = bing_real_url(e.get("link", ""))
        if not url or "bing.com" in domain_of(url):
            continue
        published = entry_datetime(e)
        if published and article.published and abs(published - article.published) > DATE_TOLERANCE:
            continue
        if not _same_outlet(article, (e.get("news_source") or "").strip(), url):
            continue
        score = title_match(article.title, html_to_text(e.get("title", "")))
        if score > best_score:
            best, best_score = url, score
    return best if best_score >= TITLE_MATCH else None


@dataclass
class ResolveStats:
    own_collection: int = 0
    decoded: int = 0
    publisher_rss: int = 0
    bing: int = 0
    failed: int = 0
    google_blocked: bool = False     # Google answered 429: decoding stopped for this run
    errors: dict[str, int] = field(default_factory=dict)
    elapsed_s: float = 0.0

    def note(self, msg: str) -> None:
        self.errors[msg] = self.errors.get(msg, 0) + 1


def resolve_google_links(articles: list[Article], settings: Settings,
                         pool: list[Article] | None = None) -> ResolveStats:
    """Replace Google News links by real URLs, in place. Each article is handled once.
    `pool` = all of today's collected articles (used for the free method 0)."""
    todo = list({a.id: a for a in articles if is_google_news(a.url)}.values())
    stats = ResolveStats()
    start = time.monotonic()
    lock = threading.Lock()

    def done(a: Article, url: str, how: str) -> None:
        a.original_url, a.url, a.url_resolution = a.url, url, how
        with lock:
            setattr(stats, how, getattr(stats, how) + 1)

    # 0. Already in our own collection (no network)
    if pool:
        still = []
        for a in todo:
            url = match_in_pool(a, pool)
            if url:
                done(a, url, "own_collection")
            else:
                still.append(a)
        todo = still

    # 1. Google decoding. Circuit breaker: as soon as Google answers 429 (too many
    #    requests), stop asking it for the rest of the run and go to the fallback.
    remaining = todo
    if settings.decode_google_links and todo:
        blocked = threading.Event()

        def decode(a: Article) -> Article | None:
            if blocked.is_set():
                return a
            try:
                url = decode_google_news(a.url, settings)
                done(a, url, "decoded")
                return None
            except requests.HTTPError as e:
                code = e.response.status_code if e.response is not None else 0
                if code == 429:
                    blocked.set()
                    stats.google_blocked = True
                with lock:
                    stats.note(f"décodage Google : HTTP {code}")
                return a
            except Exception as e:
                with lock:
                    stats.note(f"décodage Google : {type(e).__name__}")
                return a
            finally:
                if not blocked.is_set():
                    time.sleep(GOOGLE_DELAY_S)
        with ThreadPoolExecutor(GOOGLE_WORKERS) as pool:
            remaining = [a for a in pool.map(decode, todo) if a is not None]

    # 2. Publisher's RSS feed
    if settings.publisher_rss_fallback and remaining:
        feeds = PublisherFeeds(settings)
        def lookup(a: Article) -> Article | None:
            try:
                url = feeds.find(a)
            except Exception as e:
                with lock:
                    stats.note(f"RSS éditeur : {type(e).__name__}")
                return a
            if url:
                done(a, url, "publisher_rss")
                return None
            return a
        with ThreadPoolExecutor(PUBLISHER_WORKERS) as pool:
            remaining = [a for a in pool.map(lookup, remaining) if a is not None]

    # 3. Bing News, by exact headline (real URLs, independent of Google's rate limit)
    if settings.bing_title_lookup and remaining:
        refused = threading.Event()
        def on_bing(a: Article) -> Article | None:
            if refused.is_set():
                return a
            try:
                url = find_on_bing(a, settings)
            except requests.HTTPError as e:
                code = e.response.status_code if e.response is not None else 0
                if code == 429:
                    refused.set()
                with lock:
                    stats.note(f"Bing : HTTP {code}")
                return a
            except Exception as e:
                with lock:
                    stats.note(f"Bing : {type(e).__name__}")
                return a
            finally:
                time.sleep(BING_DELAY_S)
            if url:
                done(a, url, "bing")
                return None
            return a
        with ThreadPoolExecutor(BING_WORKERS) as pool:
            remaining = [a for a in pool.map(on_bing, remaining) if a is not None]

    for a in remaining:
        a.url_resolution = "failed"
    stats.failed = len(remaining)
    stats.elapsed_s = time.monotonic() - start
    return stats
