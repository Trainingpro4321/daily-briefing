"""Station 5 — give the AI real material: full article text.

For the top `fulltext_top_n` articles of each briefing, in this order:
  1. the text the publisher already puts in its RSS feed (no download at all)
  2. else download the publisher's page and extract the article text with trafilatura
  3. if that fails (paywall, cookie wall, bot block): the SAME story from another outlet that is
     freely readable (« free twin », found in today's pool; SAME region in viewpoint briefings). The article then
     becomes that outlet's: its name, link and text — so the citation shows where the facts
     were read; the paywalled outlet stays in « also covered by ».
Keep at most `fulltext_max_words` words. If all fails, the AI gets the RSS summary instead.
Only what publishers serve to any reader is used: no paywall circumvention (no fake crawler
identity, no archive sites, no cookie tricks). Nothing here may crash the run.

Google News links are NOT decoded: the only way to do it is an undocumented internal
Google endpoint (terms-of-service risk). Those articles keep their Google link, which
opens the article in a browser, and are marked as "title only" for the AI.
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from urllib.parse import urlparse

import requests
import trafilatura

from .models import Article, Settings

WORKERS = 8
MIN_WORDS = 80              # below this, the extraction is probably a paywall/cookie page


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
    status: str = ""        # "ok", "rss", "twin", "short", "http_error", "error", "google_link"
    words: int = 0
    detail: str = ""


@dataclass
class EnrichStats:
    outcomes: list[EnrichOutcome] = field(default_factory=list)
    elapsed_s: float = 0.0

    def count(self, status: str) -> int:
        return sum(1 for o in self.outcomes if o.status == status)


def _fetch_text(url: str, settings: Settings) -> tuple[str, str]:
    """(text, "") on success, ("", problem) otherwise."""
    try:
        resp = requests.get(url, timeout=settings.request_timeout_s, headers={
            "User-Agent": settings.user_agent,
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "en,fr;q=0.8,ar;q=0.6",
        })
        if resp.status_code >= 400:
            return "", f"HTTP {resp.status_code}"
        text = extract_text(resp.content, resp.url or url)
        n = len(text.split())
        if n < MIN_WORDS:
            return "", f"{n} mots extraits (paywall ?)"
        return text, ""
    except requests.Timeout:
        return "", "délai dépassé"
    except Exception as e:
        return "", f"{type(e).__name__}: {e}"[:160]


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
