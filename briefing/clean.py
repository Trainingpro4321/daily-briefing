"""Station 3 — turn raw feed entries into clean Article objects.

  entries_to_articles()  parse, date-filter, identify the outlet, route to briefings
  dedupe()               merge the same story seen at several URLs / outlets
"""
from __future__ import annotations

import hashlib
import html
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qs, urlparse, urlunparse, urlencode

from .collect import FetchResult, entry_datetime
from .keywords import KeywordMatcher
from .models import Article, Briefing, Config, Feed, Outlet

UNKNOWN_TIER = 3
TRACKING_PARAMS = re.compile(r"^(utm_|fbclid|gclid|ocid|cmpid|ref$|src$)", re.I)


# --------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------
def html_to_text(raw: str) -> str:
    text = re.sub(r"<[^>]+>", " ", raw or "")
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


FEED_TEXT_MIN_WORDS = 80     # below this, the feed only carries a teaser
SUMMARY_AS_TEXT_WORDS = 400  # a "summary" this long is the article itself (IEEE Spectrum…)
POSTED_FOOTER = re.compile(r"\s*The post .{0,300} appeared first on .{0,120}$", re.S)


def feed_text_of(entry, max_words: int) -> str:
    """The article text the PUBLISHER gives in its feed (<content:encoded>, or a very long
    summary). Free to use: it is what the outlet distributes. "" if only a teaser."""
    from .enrich import truncate_words
    candidates = []
    for c in entry.get("content") or []:
        candidates.append(html_to_text(c.get("value", "")))
    summary = html_to_text(entry.get("summary", "") or "")
    if len(summary.split()) >= SUMMARY_AS_TEXT_WORDS:
        candidates.append(summary)
    best = max(candidates, key=lambda t: len(t.split()), default="")
    best = POSTED_FOOTER.sub("", best).strip()
    if len(best.split()) < FEED_TEXT_MIN_WORDS:
        return ""
    return truncate_words(best, max_words)


def truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + "…"


def normalize_url(url: str) -> str:
    """Canonical form used to detect duplicates: no tracking params, no fragment, no trailing slash."""
    try:
        p = urlparse(url.strip())
    except ValueError:
        return url.strip()
    query = [(k, v) for k, vs in parse_qs(p.query).items() for v in vs if not TRACKING_PARAMS.match(k)]
    host = p.netloc.lower().removeprefix("www.")
    return urlunparse((p.scheme.lower(), host, p.path.rstrip("/"), "", urlencode(sorted(query)), ""))


def article_id(url: str) -> str:
    return hashlib.sha1(normalize_url(url).encode()).hexdigest()[:12]


def domain_of(url: str) -> str:
    try:
        return urlparse(url).netloc.lower().removeprefix("www.")
    except ValueError:
        return ""


def _norm_name(name: str) -> str:
    name = name.lower().strip().removeprefix("www.")
    name = re.sub(r"\.(com|net|org|fr|in|cn|ir|ru)$", "", name)
    return re.sub(r"[^\w]+", " ", name).strip()


def bing_real_url(url: str) -> str:
    """Bing News wraps links as bing.com/news/apiclick.aspx?...&url=<real url>."""
    if "bing.com" in url:
        real = parse_qs(urlparse(url).query).get("url")
        if real:
            return real[0]
    return url


# --------------------------------------------------------------------------
# Outlet identification (for search results)
# --------------------------------------------------------------------------
@dataclass
class OutletInfo:
    name: str
    region: str
    affiliation: str
    tier: int
    language: str = ""


class OutletDirectory:
    """Finds region / affiliation / tier for an outlet name or domain.

    Sources, in order: our own feeds (by name and by domain), then [[outlet]].
    """

    def __init__(self, feeds: dict[str, Feed], outlets: tuple[Outlet, ...]):
        self.by_name: dict[str, OutletInfo] = {}
        self.by_domain: dict[str, OutletInfo] = {}
        for f in feeds.values():
            info = OutletInfo(f.name, f.region, f.affiliation, f.tier, f.language)
            self.by_name.setdefault(_norm_name(f.name), info)
            # Only map the domain when the feed is the outlet's own (not an aggregator page)
            self.by_domain.setdefault(domain_of(f.url), info)
        for o in outlets:
            info = OutletInfo(o.name, o.region, o.affiliation, o.tier)
            for n in (o.name, *o.aliases):
                self.by_name[_norm_name(n)] = info
            for d in o.domains:
                self.by_domain[d.lower().removeprefix("www.")] = info

    def lookup(self, name: str, *urls: str) -> OutletInfo | None:
        if name and _norm_name(name) in self.by_name:
            return self.by_name[_norm_name(name)]
        for url in urls:
            d = domain_of(url)
            while d:
                if d in self.by_domain:
                    return self.by_domain[d]
                d = d.partition(".")[2] if d.count(".") > 1 else ""   # sub.site.com → site.com
        return None


# --------------------------------------------------------------------------
# Entries → Articles
# --------------------------------------------------------------------------
@dataclass
class CleanStats:
    entries: int = 0
    undated: int = 0
    too_old: int = 0
    no_title_or_link: int = 0
    off_topic: int = 0          # general-feed items matching no briefing keyword
    blocked: int = 0            # search results from blocked outlets
    capped: int = 0             # dropped by max_items_per_feed
    kept: int = 0
    unknown_outlets: Counter = field(default_factory=Counter)

    def add(self, other: "CleanStats") -> None:
        for k in ("entries", "undated", "too_old", "no_title_or_link", "off_topic", "blocked",
                  "capped", "kept"):
            setattr(self, k, getattr(self, k) + getattr(other, k))
        self.unknown_outlets.update(other.unknown_outlets)


def _search_source(entry, result: FetchResult) -> tuple[str, str]:
    """(outlet name, outlet homepage) for a Google/Bing search entry."""
    src = entry.get("source") or {}
    name = (src.get("title") or "").strip() if isinstance(src, dict) else ""
    href = (src.get("href") or "").strip() if isinstance(src, dict) else ""
    if not name:
        name = (entry.get("news_source") or "").strip()     # Bing
    if not name:
        name = domain_of(bing_real_url(entry.get("link", "")))
    return name, href


def entries_to_articles(
    result: FetchResult,
    cfg: Config,
    matchers: dict[str, KeywordMatcher],
    outlets: OutletDirectory,
    now: datetime | None = None,
) -> tuple[list[Article], CleanStats]:
    """Convert one fetch result into routed Articles.

    Routing rules:
      - search result     → the briefing whose query found it
      - specialised feed  → every briefing that lists the feed
      - general feed      → only briefings whose keywords appear in title + summary
    """
    s = cfg.settings
    stats = CleanStats()
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=s.lookback_hours)
    is_search = result.engine in ("google_news", "bing_news")
    # Google « site: » results standing in for one of OUR sources (its plan B): they keep that
    # source's identity (name, region, affiliation) and its routing (feeds + keywords)
    stands_in = is_search and result.feed is not None
    blocked = {_norm_name(b) for b in s.blocked_outlets}
    target_briefings: list[Briefing] = (
        [b for b in cfg.briefings if any(f.id == result.feed.id for f in b.feeds)] if result.feed
        else [cfg.briefing(result.briefing_id)]
    )
    candidates: list[tuple[int, datetime, Article]] = []

    for position, entry in enumerate(result.entries):
        stats.entries += 1
        title = html_to_text(entry.get("title", ""))
        url = entry.get("link", "").strip()
        if not title or not url:
            stats.no_title_or_link += 1
            continue
        published = entry_datetime(entry)
        if published is None:
            stats.undated += 1
            continue
        if published < cutoff:
            stats.too_old += 1
            continue
        summary = html_to_text(entry.get("summary", "") or entry.get("description", ""))

        href = ""
        if is_search:
            url = bing_real_url(url)
            name, href = _search_source(entry, result)
            if _norm_name(name) in blocked or _norm_name(domain_of(href)) in blocked:
                stats.blocked += 1
                continue
            # Google appends " - Outlet" to titles
            if name and title.endswith(f" - {name}"):
                title = title[: -(len(name) + 3)].strip()
            # Google's "summary" is usually just the title + outlet again
            if summary.startswith(title) or summary in (name, ""):
                summary = ""
            if stands_in:
                f = result.feed
                source, region, affiliation, tier, language = f.name, f.region, f.affiliation, f.tier, f.language
            else:
                info = outlets.lookup(name, href, url)
                if info is None:
                    stats.unknown_outlets[name or "?"] += 1
                    info = OutletInfo(name or domain_of(href) or "?", "other", "independent", UNKNOWN_TIER)
                source, region, affiliation, tier = info.name, info.region, info.affiliation, info.tier
                language = info.language or {"in": "en"}.get(result.query.edition, result.query.edition)
        else:
            f = result.feed
            source, region, affiliation, tier, language = f.name, f.region, f.affiliation, f.tier, f.language

        text = f"{title} {summary}"
        routed, hits = [], 0
        for b in target_briefings:
            n = len(matchers[b.id].hits(text))
            if (is_search and not stands_in) or result.feed.kind == "specialised" or n > 0:
                routed.append(b.id)
                hits += n
        if not routed:
            stats.off_topic += 1
            continue

        art = Article(
            id=article_id(url), title=title, url=url, source=source, region=region,
            affiliation=affiliation, language=language, tier=tier, published=published,
            summary=truncate(summary, s.snippet_max_chars), publisher_url=href,
            feed_id=result.feed.id if result.feed else result.engine,
            from_search=is_search, briefing_ids=routed,
            feed_text="" if is_search else feed_text_of(entry, s.fulltext_max_words),
        )
        # Sort key: searches keep Google's relevance order; feeds prefer keyword hits, then recency
        candidates.append((-position if is_search else hits, published, art))

    if is_search:
        candidates.sort(key=lambda c: c[0], reverse=True)
    else:
        candidates.sort(key=lambda c: (c[0] > 0, c[1]), reverse=True)
    kept = [c[2] for c in candidates[: s.max_items_per_feed]]
    stats.capped = len(candidates) - len(kept)
    stats.kept = len(kept)
    return kept, stats


# --------------------------------------------------------------------------
# Deduplication
# --------------------------------------------------------------------------
STOPWORDS = set("""
the and for with from that this into over after amid says said will new has have are was were its
les des pour dans une sur avec par aux est sont qui que du de la le et en un
""".split())
SIMILARITY = 0.55
MIN_SHARED = 3


def title_tokens(title: str) -> frozenset[str]:
    words = re.findall(r"\w+", title.lower())
    return frozenset(w for w in words if len(w) > 2 and w not in STOPWORDS)


def _better(a: Article, b: Article) -> bool:
    """True if `a` should be the main copy rather than `b`."""
    key = lambda x: (not x.from_search, x.region != "other", -x.tier, len(x.summary))
    return key(a) > key(b)


def _mergeable(a: Article, b: Article) -> bool:
    """Two copies of a story are merged only if that loses no viewpoint: same region, or one of
    them is an unclassified outlet ("other"). The SAME event told by a Chinese and an Indian outlet
    stays as two articles — the geopolitical comparison of viewpoints depends on it."""
    return a.region == b.region or "other" in (a.region, b.region)


MAX_ALTERNATES = 5


def _readable(a: Article) -> bool:
    return bool(a.feed_text) or "news.google.com" not in a.url


def as_alternate(a: Article) -> dict:
    return {"url": a.url, "source": a.source, "title": a.title, "region": a.region, "affiliation": a.affiliation,
            "tier": a.tier, "language": a.language, "summary": a.summary, "feed_text": a.feed_text}


def _merge(keep: Article, other: Article) -> None:
    # A same-region copy can stand in for `keep` if `keep` turns out unreadable (paywall…).
    # Only SAME region: replacing it must never change the viewpoint.
    if other.region == keep.region:
        seen = {keep.url} | {x["url"] for x in keep.alternates}
        for alt in ([as_alternate(other)] if _readable(other) else []) + other.alternates:
            if alt["url"] not in seen and len(keep.alternates) < MAX_ALTERNATES:
                keep.alternates.append(alt)
                seen.add(alt["url"])
    for bid in other.briefing_ids:
        if bid not in keep.briefing_ids:
            keep.briefing_ids.append(bid)
    for src in (other.source, *other.also_covered_by):
        if src != keep.source and src not in keep.also_covered_by:
            keep.also_covered_by.append(src)


def dedupe(articles: list[Article]) -> tuple[list[Article], int]:
    """Merge duplicates (same URL, or very similar title). Returns (unique, merged count)."""
    kept: list[Article] = []
    by_url: dict[str, int] = {}
    tokens: list[frozenset[str]] = []
    index: dict[str, list[int]] = {}
    merged = 0

    for art in articles:
        norm = normalize_url(art.url)
        twin = by_url.get(norm)
        if twin is None:
            toks = title_tokens(art.title)
            if len(toks) >= MIN_SHARED:
                shared = Counter(i for t in toks for i in index.get(t, ()))
                for i, n in shared.most_common():
                    if n < MIN_SHARED:
                        break
                    if n / len(toks | tokens[i]) >= SIMILARITY and _mergeable(art, kept[i]):
                        twin = i
                        break
        if twin is None:
            by_url[norm] = len(kept)
            toks = title_tokens(art.title)
            for t in toks:
                index.setdefault(t, []).append(len(kept))
            tokens.append(toks)
            kept.append(art)
            continue

        merged += 1
        main = kept[twin]
        if _better(art, main):
            _merge(art, main)
            art.also_covered_by = [s for s in art.also_covered_by if s != art.source]
            kept[twin] = art
        else:
            _merge(main, art)
        by_url[norm] = twin
    return kept, merged
