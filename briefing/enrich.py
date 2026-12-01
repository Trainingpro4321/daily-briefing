"""Station 5 — give the AI real material: full article text.

For the top `fulltext_top_n` articles of each briefing:
  1. download the publisher's page and extract the article text with trafilatura
  2. keep at most `fulltext_max_words` words
If extraction fails or is too short (paywall, cookie wall, bot block), the AI simply
gets the RSS summary instead. Nothing here may crash the run.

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
    status: str = ""        # "ok", "short", "http_error", "error", "google_link"
    words: int = 0
    detail: str = ""


@dataclass
class EnrichStats:
    outcomes: list[EnrichOutcome] = field(default_factory=list)
    elapsed_s: float = 0.0

    def count(self, status: str) -> int:
        return sum(1 for o in self.outcomes if o.status == status)


def _download(article: Article, settings: Settings, outcome: EnrichOutcome) -> None:
    if is_google_news(article.url):
        outcome.status, outcome.detail = "google_link", "lien Google Actualités (titre seulement)"
        return
    try:
        resp = requests.get(article.url, timeout=settings.request_timeout_s, headers={
            "User-Agent": settings.user_agent,
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "en,fr;q=0.8,ar;q=0.6",
        })
        if resp.status_code >= 400:
            outcome.status, outcome.detail = "http_error", f"HTTP {resp.status_code}"
            return
        text = extract_text(resp.content, resp.url or article.url)
        outcome.words = len(text.split())
        if outcome.words < MIN_WORDS:
            outcome.status, outcome.detail = "short", f"{outcome.words} mots extraits (paywall ?)"
            return
        article.full_text = truncate_words(text, settings.fulltext_max_words)
        outcome.status = "ok"
    except requests.Timeout:
        outcome.status, outcome.detail = "error", "délai dépassé"
    except Exception as e:
        outcome.status, outcome.detail = "error", f"{type(e).__name__}: {e}"[:160]


def enrich_articles(articles: list[Article], settings: Settings) -> EnrichStats:
    """Download full text for the given articles (each only once), in parallel."""
    unique = list({a.id: a for a in articles}.values())
    outcomes = {a.id: EnrichOutcome(a.id, a.source, a.title) for a in unique}
    start = time.monotonic()
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(lambda a: _download(a, settings, outcomes[a.id]), unique))
    return EnrichStats(list(outcomes.values()), time.monotonic() - start)
