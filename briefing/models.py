"""Data shapes shared by every station of the pipeline.

Each station reads and writes only these shapes, so any station can be
rewritten without touching the others.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# Allowed values (validated when the config is loaded).
REGIONS = ("western", "chinese", "arab_gulf", "iranian", "russian", "indian", "african", "other")
AFFILIATIONS = ("independent", "public", "state", "state_aligned")
EDITIONS = ("en", "fr", "ar", "in")
FEED_KINDS = ("specialised", "general")
FEED_TYPES = ("rss", "sitemap")   # rss = RSS/Atom feed ; sitemap = Google "news sitemap" (last 48 h)


# --------------------------------------------------------------------------
# Configuration (loaded from config.toml)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Feed:
    id: str
    name: str                 # display name used in citations, e.g. "Reuters"
    url: str
    region: str               # one of REGIONS (viewpoint of the publisher)
    language: str
    affiliation: str          # one of AFFILIATIONS
    tier: int                 # 1 = top quality, 3 = weak
    kind: str                 # "specialised" (on-topic by nature) or "general" (must match keywords)
    enabled: bool = True
    type: str = "rss"         # one of FEED_TYPES
    # Plan B, tried in order when the main URL fails (or returns nothing):
    fallback_urls: tuple[str, ...] = ()   # other feeds / sitemap / official API of the same source
    google_fallback: bool = True          # last resort: Google News « site:<site> » (last 24 h)
    site: str = ""                        # domain for that search; default: derived from url


@dataclass(frozen=True)
class SearchQuery:
    query: str
    edition: str              # one of EDITIONS


@dataclass(frozen=True)
class Topic:
    """One of the brief's 21 topics, inside a briefing (e.g. "Starlink" in Espace)."""
    name: str
    keywords: tuple[str, ...]
    # places guaranteed to articles of this topic ONLY (not also another topic of the theme);
    # None = [ranking] topic_quota, counting every article of the topic
    quota: int | None = None


@dataclass(frozen=True)
class Briefing:
    id: str
    emoji: str
    title: str
    subtopics: str
    feeds: tuple[Feed, ...]
    queries: tuple[SearchQuery, ...]
    keywords: tuple[str, ...]
    exclude: tuple[str, ...]
    required_regions: tuple[str, ...]
    instructions: str
    special_section: str = ""
    topics: tuple[Topic, ...] = ()
    share_stories: bool = False   # may keep a story another briefing also covers (different angle)
    send_hours_utc: tuple[int, ...] = ()   # editions per day (UTC hours); () = [delivery] hour_utc
    min_words: int | None = None   # this theme's length; None = [general] min_words / max_words
    max_words: int | None = None
    # an article containing one of these words NEVER goes to this theme, even a huge story
    # (« Géopolitique – Mondiale » leaves everything Iran–Gulf to the other geopolitics theme)
    exclude_strict: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModelConfig:
    id: str
    provider: str
    base_url: str             # OpenAI-compatible endpoint
    model: str
    api_key_env: str          # name of the environment variable holding the key
    max_output_tokens: int
    temperature: float
    enabled: bool = True
    # cap on the model's hidden "thinking" (tokens); 0 = not sent. Without it a reasoning model
    # can spend its whole max_output_tokens thinking and return an empty answer.
    reasoning_max_tokens: int = 0
    # OpenRouter only: "price" = cheapest provider first (for a paid model)
    provider_sort: str = ""
    # true = used only to WRITE a briefing, never for the cheap side steps (shortening,
    # fact check): keeps a paid backup from being spent on them
    writing_only: bool = False


@dataclass(frozen=True)
class Settings:
    lookback_hours: int
    max_items_per_feed: int
    max_articles_per_briefing: int
    max_per_source: int
    fulltext_top_n: int
    fulltext_max_words: int
    snippet_max_chars: int
    min_words: int
    max_words: int
    request_timeout_s: int
    user_agent: str
    exclude_keywords: tuple[str, ...]
    google_news: bool
    bing_fallback: bool
    blocked_outlets: tuple[str, ...] = ()
    decode_google_links: bool = False
    publisher_rss_fallback: bool = True
    bing_title_lookup: bool = True       # look up unresolved Google links on Bing News by headline
    paywall_tricks: bool = False         # paywalled page → retry as Googlebot etc., read JSON-LD
    archive_fallback: bool = False       # paywalled page → Wayback Machine, then archive.today
    web_twin_search: bool = False        # unreadable article → search Bing News for a free copy of the story
    benchmark: bool = False              # compare each briefing with Google News top stories (report only)
    delivery_hour_utc: int = 5          # the briefings are sent at HH:20 UTC (0 to 23)
    update_min_words: int = 120          # later editions of the day (short updates): length
    update_max_words: int = 700
    min_new_articles: int = 5            # an update with fewer new relevant articles is not sent
    ai_requests_per_day: int = 50        # the AI account's daily limit (check-config warns above it)
    max_title_only: int = 8              # headline-only articles sent to the AI, at most
    fact_check: bool = False             # a second AI checks every fact sentence against its sources


@dataclass(frozen=True)
class Ranking:
    """Scoring weights (see [ranking] in config.toml)."""
    title_keyword_weight: float = 3.0
    summary_keyword_weight: float = 1.0
    max_keyword_hits: int = 4
    specialised_feed_bonus: float = 2.0
    no_keyword_factor: float = 0.15
    junk_factor: float = 0.2
    title_only_factor: float = 0.8
    freshness_half_life_hours: float = 24.0
    tier_weights: tuple[float, float, float] = (1.5, 1.0, 0.6)
    min_score: float = 1.0
    region_quota: int = 2
    topic_quota: int = 2
    similar_story_threshold: float = 0.3
    cross_briefing_dedupe: bool = True
    relevance_cap: float = 9.0          # keyword points above this do not count (on topic is enough)
    coverage_weight: float = 1.5        # weight of "how many outlets tell this story"
    top_stories: int = 2                # most-covered stories guaranteed a place in each briefing
    top_story_min_outlets: int = 3      # ...if told by at least this many outlets
    big_story_outlets: int = 5          # a briefing's own exclude words are ignored from this coverage
    already_sent_factor: float = 0.35   # score × this for a story already sent on a previous day
    repeat_window_days: int = 3         # how many previous days count as « already sent »


@dataclass(frozen=True)
class Outlet:
    """A media outlet that appears in search results but has no feed of its own."""
    name: str
    region: str
    affiliation: str
    tier: int
    aliases: tuple[str, ...] = ()
    domains: tuple[str, ...] = ()


@dataclass(frozen=True)
class Config:
    settings: Settings
    system_prompt: str
    models: tuple[ModelConfig, ...]
    feeds: dict[str, Feed]
    briefings: tuple[Briefing, ...]
    source_path: Path
    outlets: tuple[Outlet, ...] = ()
    ranking: Ranking = Ranking()

    def briefing(self, briefing_id: str) -> Briefing:
        for b in self.briefings:
            if b.id == briefing_id:
                return b
        raise KeyError(briefing_id)


# --------------------------------------------------------------------------
# Pipeline data
# --------------------------------------------------------------------------
@dataclass
class Article:
    id: str                   # short stable hash of the URL
    title: str
    url: str
    source: str               # outlet name shown in citations
    region: str
    affiliation: str
    language: str
    tier: int
    published: datetime | None
    summary: str = ""
    full_text: str = ""
    publisher_url: str = ""   # outlet homepage, given by Google News for search results
    original_url: str = ""    # the Google News link, when `url` was resolved from it
    url_resolution: str = ""  # "" | "decoded" | "publisher_rss" | "failed"
    feed_id: str = ""         # feed id, or "google_news" / "bing_news" for search results
    from_search: bool = False
    briefing_ids: list[str] = field(default_factory=list)   # briefings this article was routed to
    also_covered_by: list[str] = field(default_factory=list)  # other outlets with the same story
    keyword_hits: dict[str, list[str]] = field(default_factory=dict)  # briefing id → keywords found
    score: float = 0.0
    coverage: int = 0         # outlets telling this story today (set when the article is chosen)
    feed_text: str = ""       # the article text the publisher puts in its own RSS feed, if any
    # Other copies of the SAME story from outlets of the SAME region (merged by dedupe): used when
    # this one cannot be read (paywall, bot block). dicts: url, source, title, affiliation, tier,
    # language, summary, feed_text
    alternates: list[dict] = field(default_factory=list)
    # « le 05/12 — « headline » » when this story was already sent (sent.py)
    told_before: str = ""
    # one of the day's major stories (« à la une » in the ranking: told by many outlets) —
    # set per briefing from selected.json when the briefing is written
    major: bool = False


@dataclass
class BriefingResult:
    briefing_id: str
    date: str
    status: str               # "ok" | "slow_day" | "failed"
    text: str = ""            # AI text with [n] markers, validated
    citations: dict[int, Article] = field(default_factory=dict)
    model_used: str = ""
    missing_viewpoints: list[str] = field(default_factory=list)
    checks: dict[str, object] = field(default_factory=dict)
    error: str = ""
