"""Robust collection: retries, plan B per source, source health tracking."""
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from briefing import collect
from briefing.clean import OutletDirectory, entries_to_articles
from briefing.collect import FetchResult, fetch, fetch_feed, site_of
from briefing.config import load_config
from briefing.health import failing_streaks, record
from briefing.keywords import KeywordMatcher

NOW = datetime.now(timezone.utc)


def rss(title="Iran and Saudi Arabia hold talks", link="https://x.com/1"):
    pub = (NOW - timedelta(hours=2)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    return (f'<?xml version="1.0"?><rss><channel><item><title>{title}</title><link>{link}</link>'
            f'<pubDate>{pub}</pubDate></item></channel></rss>').encode()


EMPTY = b'<?xml version="1.0"?><rss><channel><title>t</title></channel></rss>'


class R:
    def __init__(self, status, body=b"", headers=None):
        self.status_code, self._body, self.url = status, body, ""
        self.headers = headers or {}

    def iter_content(self, n):
        yield self._body

    def close(self):
        pass


@pytest.fixture
def cfg():
    return load_config(Path(__file__).resolve().parent.parent / "config.toml")


@pytest.fixture
def net(monkeypatch):
    """Scripted network: URL substring → list of responses (consumed in order)."""
    routes, calls = {}, []
    def get(url, **kw):
        calls.append(url)
        for key, answers in routes.items():
            if key in url:
                return answers.pop(0) if len(answers) > 1 else answers[0]
        return R(404)
    monkeypatch.setattr(collect.requests, "get", get)
    monkeypatch.setattr(collect.time, "sleep", lambda s: None)
    return routes, calls


# ---- 1. retries --------------------------------------------------------------
def test_transient_error_is_retried(net, cfg):
    routes, calls = net
    routes["bbc"] = [R(503), R(200, rss())]
    r = fetch(FetchResult(label="bbc", url="https://feeds.bbci.co.uk/x", feed=cfg.feeds["bbc_world"]),
              cfg.settings, retries=2)
    assert r.ok and r.attempts == 2 and len(r.entries) == 1


def test_permanent_error_is_not_retried(net, cfg):
    routes, calls = net
    routes["bbc"] = [R(403)]
    r = fetch(FetchResult(label="bbc", url="https://feeds.bbci.co.uk/x"), cfg.settings, retries=2)
    assert not r.ok and r.attempts == 1 and len(calls) == 1


def test_retry_after_is_honoured(net, cfg, monkeypatch):
    routes, _ = net
    waits = []
    monkeypatch.setattr(collect.time, "sleep", waits.append)
    routes["bbc"] = [R(429, headers={"Retry-After": "7"}), R(200, rss())]
    r = fetch(FetchResult(label="bbc", url="https://feeds.bbci.co.uk/x"), cfg.settings, retries=2)
    assert r.ok and waits == [7.0]


# ---- 2. plan B -----------------------------------------------------------------
def test_fallback_url_used_when_main_fails(net, cfg):
    routes, _ = net
    feed = replace(cfg.feeds["bbc_world"], url="https://feeds.bbci.co.uk/dead", fallback_urls=("https://bbc.com/alt",))
    routes["/dead"] = [R(404)]
    routes["/alt"] = [R(200, rss())]
    r = fetch_feed(feed, cfg.settings)
    assert r.ok and r.via == "fallback_url" and r.primary_error == "HTTP 404"


def test_fallback_url_used_when_main_is_empty(net, cfg):
    # seen with arXiv from GitHub: the feed answers, but with nothing in it
    routes, _ = net
    feed = cfg.feeds["arxiv_quant_ph"]
    routes["rss.arxiv.org"] = [R(200, EMPTY)]
    routes["export.arxiv.org"] = [R(200, rss("Quantum error correction result", "https://arxiv.org/abs/1"))]
    r = fetch_feed(feed, cfg.settings)
    assert r.via == "fallback_url" and len(r.entries) == 1


def test_google_site_fallback_keeps_the_source_identity(net, cfg):
    routes, _ = net
    feed = replace(cfg.feeds["the_hindu_intl"], url="https://www.thehindu.com/dead.rss")
    routes["thehindu.com/dead"] = [R(403)]
    g = (b'<?xml version="1.0"?><rss><channel><item><title>Iran talks resume in Oman - The Hindu</title>'
         b'<link>https://news.google.com/rss/articles/CBMi1</link><source url="https://www.thehindu.com">'
         b'The Hindu</source><pubDate>' + (NOW - timedelta(hours=1)).strftime("%a, %d %b %Y %H:%M:%S GMT").encode()
         + b'</pubDate></item></channel></rss>')
    routes["news.google.com"] = [R(200, g)]
    r = fetch_feed(feed, cfg.settings)
    assert r.ok and r.via == "google_site" and "site%3Athehindu.com" in r.url
    # cleaned like a search result, but as THIS source (region, routing)
    matchers = {b.id: KeywordMatcher(b.keywords) for b in cfg.briefings}
    arts, _ = entries_to_articles(r, cfg, matchers, OutletDirectory(cfg.feeds, cfg.outlets))
    a = arts[0]
    assert (a.title, a.source, a.region, a.feed_id) == ("Iran talks resume in Oman", "The Hindu", "indian", "the_hindu_intl")
    assert a.briefing_ids == ["geopolitique"]


def test_plan_b_of_a_sitemap_source_is_read_as_rss(net, cfg):
    # seen on GitHub: Indian Express (a sitemap source) blocked → Google answered with RSS, which
    # was parsed as a sitemap and gave « aucun article »
    routes, _ = net
    feed = cfg.feeds["indian_express_sitemap"]
    assert feed.type == "sitemap"
    routes["//indianexpress.com"] = [R(403)]
    routes["news.google.com"] = [R(200, rss("India and Iran sign port deal - The Indian Express",
                                            "https://news.google.com/rss/articles/CBMi2"))]
    r = fetch_feed(feed, cfg.settings)
    assert r.ok and r.via == "google_site" and len(r.entries) == 1

    routes.clear()
    routes["//indianexpress.com/section/world"] = [R(200, rss())]     # an RSS fallback url
    routes["//indianexpress.com"] = [R(403)]
    r = fetch_feed(feed, cfg.settings)
    assert r.via == "fallback_url" and len(r.entries) == 1


def test_no_google_fallback_for_preprints_and_errors_are_reported(net, cfg):
    routes, calls = net
    feed = replace(cfg.feeds["medrxiv"], url="https://connect.medrxiv.org/dead")
    r = fetch_feed(feed, cfg.settings)
    assert not r.ok and not any("news.google.com" in c for c in calls)

    feed = replace(cfg.feeds["bbc_world"], url="https://feeds.bbci.co.uk/dead", fallback_urls=("https://bbc.com/alt",))
    routes["news.google.com"] = [R(429)]
    r = fetch_feed(feed, cfg.settings)
    assert not r.ok and "plan B échoué" in r.error and "site:bbc.com : HTTP 429" in r.error


def test_site_of():
    from briefing.models import Feed
    f = Feed(id="x", name="X", url="https://feeds.example.org/rss", region="western", language="en",
             affiliation="independent", tier=1, kind="general")
    assert site_of(f) == "example.org"
    assert site_of(replace(f, site="bbc.com")) == "bbc.com"


# ---- 4. health -------------------------------------------------------------------
def fr(feed, ok=True, via="primary", entries=1, error=""):
    return FetchResult(label=feed.id, url=feed.url, ok=ok, feed=feed, via=via, entries=[{}] * entries, error=error)


def test_health_streaks(tmp_path, cfg):
    path = tmp_path / "h.csv"
    a, b, c = cfg.feeds["tass"], cfg.feeds["rt"], cfg.feeds["scmp"]
    for day in ("2026-12-01", "2026-12-02", "2026-12-03"):
        record(path, day, [fr(a, ok=False, error="HTTP 403"), fr(b, via="google_site"), fr(c)])
    record(path, "2026-12-03", [fr(a, ok=False, error="HTTP 403"), fr(b, via="google_site"), fr(c)])  # same day again
    streaks = failing_streaks(path)
    assert [(s.source, s.days) for s in streaks] == [("tass", 3)]        # replaced, not counted twice
    assert "HTTP 403" in streaks[0].last_error
    record(path, "2026-12-04", [fr(a), fr(b), fr(c)])                     # back to normal
    assert failing_streaks(path) == []
