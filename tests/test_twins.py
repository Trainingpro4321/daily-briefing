"""Web twin: an unreadable article (paywall, Google headline) is replaced by the SAME story at a
free outlet found on Bing News — never by a different story, a blocked outlet or the same outlet."""
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

from briefing import twins
from briefing.clean import OutletDirectory
from briefing.config import load_config
from briefing.enrich import EnrichOutcome
from briefing.models import Article

NOW = datetime(2026, 12, 7, 6, tzinfo=timezone.utc)
STORY = ("The ministry said the new solar plant near Garissa will supply power to 50,000 homes "
         "and was financed by a consortium of regional banks. ") * 6


def rss(*items):
    body = "".join(
        f"<item><title>{t}</title><link>https://www.bing.com/news/apiclick.aspx?url={u}</link>"
        f"<pubDate>Sun, 07 Dec 2026 05:00:00 GMT</pubDate><News:Source>{src}</News:Source></item>"
        for t, u, src in items)
    return ('<?xml version="1.0"?><rss xmlns:News="https://www.bing.com/news/search?q=&amp;format=rss">'
            f"<channel>{body}</channel></rss>").encode()


class Resp:
    def __init__(self, content, status=200):
        self.content, self.status_code = content, status

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(response=self)


@pytest.fixture(scope="module")
def cfg():
    return load_config(Path(__file__).resolve().parent.parent / "config.toml")


def paywalled(region="western", url="https://paywalled.example/story"):
    return Article(id="p1", title="Kenya opens Garissa solar plant to power 50,000 homes", url=url,
                   source="Paywalled Times", region=region, affiliation="independent", language="en",
                   tier=1, published=NOW)


def run(monkeypatch, cfg, article, feed, pages, strict=False, status=200, taken=()):
    monkeypatch.setattr(twins.requests, "get", lambda url, **kw: Resp(feed, status))
    fetched = []
    def fetch(url, settings, **kw):
        fetched.append(url)
        return pages.get(url, ("", "HTTP 403"))
    monkeypatch.setattr(twins, "_fetch_text", fetch)
    outcomes = {article.id: EnrichOutcome(article.id, article.source, article.title, "short", 0, "paywall")}
    settings = replace(cfg.settings, blocked_outlets=("Blocked News",))
    n = twins.search_web_twins([article], settings, OutletDirectory(cfg.feeds, cfg.outlets),
                               {article.id} if strict else set(), outcomes, log=lambda *a: None, taken=set(taken))
    return n, outcomes[article.id], fetched


def test_free_copy_of_the_same_story_replaces_the_paywalled_article(monkeypatch, cfg):
    a = paywalled()
    feed = rss(("Kenya opens Garissa solar plant for 50,000 homes", "https://free.example/a", "Free Daily"))
    n, o, _ = run(monkeypatch, cfg, a, feed, {"https://free.example/a": (STORY, "")})
    assert n == 1 and o.status == "twin" and "Free Daily" in o.detail
    assert a.source == "Free Daily" and a.url == "https://free.example/a" and "Garissa" in a.full_text
    assert "Paywalled Times" in a.also_covered_by


def test_different_story_with_a_similar_headline_is_not_used(monkeypatch, cfg):
    a = paywalled()
    feed = rss(("Kenya opens Garissa solar plant for 50,000 homes", "https://free.example/a", "Free Daily"))
    other = "Football results from the weekend league in Nairobi and beyond. " * 20
    n, o, _ = run(monkeypatch, cfg, a, feed, {"https://free.example/a": (other, "")})
    assert n == 0 and o.status == "short" and a.source == "Paywalled Times"


@pytest.mark.parametrize("title,url,src", [
    ("Kenya opens Garissa solar plant for 50,000 homes", "https://paywalled.example/b", "Paywalled Times"),
    ("Kenya opens Garissa solar plant for 50,000 homes", "https://blocked.example/b", "Blocked News"),
    ("Kenya denies Garissa solar plant will power 50,000 homes", "https://free.example/d", "Free Daily"),
])
def test_same_outlet_blocked_outlet_or_other_facts_are_skipped(monkeypatch, cfg, title, url, src):
    a = paywalled()
    n, _, fetched = run(monkeypatch, cfg, a, rss((title, url, src)), {url: (STORY, "")})
    assert n == 0 and fetched == []


def test_viewpoint_briefing_needs_an_outlet_of_the_same_region(monkeypatch, cfg):
    a = paywalled(region="russian")
    feed = rss(("Kenya opens Garissa solar plant for 50,000 homes", "https://free.example/a", "Free Daily"))
    n, _, fetched = run(monkeypatch, cfg, a, feed, {"https://free.example/a": (STORY, "")}, strict=True)
    assert n == 0 and fetched == []          # unknown outlet: region cannot be confirmed


def test_copy_already_chosen_is_not_reused(monkeypatch, cfg):
    a = paywalled()
    feed = rss(("Kenya opens Garissa solar plant for 50,000 homes", "https://free.example/a", "Free Daily"))
    n, _, _ = run(monkeypatch, cfg, a, feed, {"https://free.example/a": (STORY, "")},
                  taken={"https://free.example/a"})
    assert n == 0


def test_bing_refusal_stops_quietly(monkeypatch, cfg):
    a = paywalled()
    n, o, fetched = run(monkeypatch, cfg, a, b"", {}, status=429)
    assert n == 0 and o.status == "short" and fetched == []


def test_google_headline_without_outcome_gets_one(monkeypatch, cfg):
    a = paywalled(url="https://news.google.com/rss/articles/abc")
    feed = rss(("Kenya opens Garissa solar plant for 50,000 homes", "https://free.example/a", "Free Daily"))
    monkeypatch.setattr(twins.requests, "get", lambda url, **kw: Resp(feed))
    monkeypatch.setattr(twins, "_fetch_text", lambda url, s, **kw: (STORY, ""))
    outcomes = {}
    n = twins.search_web_twins([a], cfg.settings, OutletDirectory(cfg.feeds, cfg.outlets), set(), outcomes,
                               log=lambda *x: None)
    assert n == 1 and outcomes["p1"].status == "twin" and "titre seul" in outcomes["p1"].detail


def test_copy_with_other_figures_is_another_story(monkeypatch, cfg):
    a = paywalled()
    feed = rss(("Kenya opens Garissa solar plant", "https://free.example/a", "Free Daily"))
    n, _, fetched = run(monkeypatch, cfg, a, feed,
                        {"https://free.example/a": (STORY.replace("50,000", "80,000"), "")})
    assert n == 0 and fetched == ["https://free.example/a"]


def test_reworded_headline_is_accepted():
    assert twins.headline_overlap("Wall Street begins 23-hour trading",
                                  "Tech stocks dominate trading as Wall Street's 23-hour day begins") >= twins.MIN_OVERLAP
