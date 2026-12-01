import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from briefing.clean import (
    OutletDirectory, dedupe, entries_to_articles, html_to_text, normalize_url,
)
from briefing.collect import FetchResult
from briefing.config import load_config
from briefing.keywords import KeywordMatcher
from briefing.models import Article, SearchQuery

NOW = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def cfg():
    return load_config(Path(__file__).resolve().parent.parent / "config.toml")


@pytest.fixture(scope="module")
def tools(cfg):
    matchers = {b.id: KeywordMatcher(b.keywords) for b in cfg.briefings}
    return matchers, OutletDirectory(cfg.feeds, cfg.outlets)


def entry(title, link, hours_ago, summary="", source=None):
    e = {"title": title, "link": link, "summary": summary,
         "published_parsed": time.gmtime((NOW - timedelta(hours=hours_ago)).timestamp())}
    if source:
        e["source"] = {"title": source[0], "href": source[1]}
    return e


def art(title, url, source="X", tier=2, from_search=False, briefings=("geopolitique",)):
    return Article(id=url, title=title, url=url, source=source, region="western",
                   affiliation="independent", language="en", tier=tier, published=NOW,
                   from_search=from_search, briefing_ids=list(briefings))


# ---- helpers ---------------------------------------------------------------
def test_html_to_text():
    assert html_to_text("<p>A &amp; B</p>\n<b>c</b>") == "A & B c"


def test_normalize_url_strips_tracking():
    a = normalize_url("https://www.Site.com/news/x/?utm_source=rss&id=3#top")
    b = normalize_url("https://site.com/news/x?id=3")
    assert a == b


# ---- entries_to_articles -----------------------------------------------------
def test_general_feed_keeps_only_keyword_matches(cfg, tools):
    feed = cfg.feeds["bbc_world"]
    res = FetchResult(label="bbc", url=feed.url, ok=True, feed=feed, engine="rss", entries=[
        entry("Iran and Saudi Arabia hold talks", "https://bbc.co.uk/1", 2),
        entry("Local football results", "https://bbc.co.uk/2", 2),
    ])
    arts, st = entries_to_articles(res, cfg, *tools, now=NOW)
    assert [a.title for a in arts] == ["Iran and Saudi Arabia hold talks"]
    assert st.off_topic == 1
    assert arts[0].source == "BBC" and arts[0].affiliation == "public"


def test_old_and_undated_entries_dropped(cfg, tools):
    feed = cfg.feeds["spacenews"]   # specialised: no keyword needed
    undated = {"title": "No date", "link": "https://s.com/3"}
    res = FetchResult(label="sn", url=feed.url, ok=True, feed=feed, engine="rss", entries=[
        entry("Fresh launch", "https://s.com/1", 3),
        entry("Old launch", "https://s.com/2", 100),
        undated,
    ])
    arts, st = entries_to_articles(res, cfg, *tools, now=NOW)
    assert [a.title for a in arts] == ["Fresh launch"]
    assert st.too_old == 1 and st.undated == 1


def test_google_result_outlet_identified_and_title_cleaned(cfg, tools):
    res = FetchResult(label="g", url="https://news.google.com/rss/search?q=x", ok=True,
                      engine="google_news", briefing_id="geopolitique",
                      query=SearchQuery("Iran", "en"), entries=[
        entry("Iran talks resume - Xinhua", "https://news.google.com/rss/articles/abc", 1,
              summary="Iran talks resume Xinhua", source=("Xinhua", "https://english.news.cn")),
    ])
    arts, _ = entries_to_articles(res, cfg, *tools, now=NOW)
    a = arts[0]
    assert a.title == "Iran talks resume"
    assert (a.source, a.region, a.affiliation) == ("Xinhua", "chinese", "state")
    assert a.summary == ""           # Google summary that just repeats the title is dropped
    assert a.briefing_ids == ["geopolitique"]


def test_blocked_outlet_dropped(cfg, tools):
    res = FetchResult(label="g", url="u", ok=True, engine="google_news", briefing_id="ia",
                      query=SearchQuery("AI", "en"), entries=[
        entry("Buy these AI stocks", "https://news.google.com/x", 1,
              source=("The Motley Fool", "https://www.fool.com")),
    ])
    arts, st = entries_to_articles(res, cfg, *tools, now=NOW)
    assert arts == [] and st.blocked == 1


# ---- dedupe ---------------------------------------------------------------
def test_dedupe_same_url():
    a = art("Title one here", "https://x.com/a?utm_source=rss", source="A")
    b = art("Title one here", "https://x.com/a", source="B")
    out, merged = dedupe([a, b])
    assert len(out) == 1 and merged == 1 and out[0].also_covered_by == ["B"]


def test_dedupe_similar_titles_keeps_best_copy():
    g = art("IBM unveils 1,000-qubit quantum processor", "https://news.google.com/1",
            source="Blog", tier=3, from_search=True, briefings=("quantique",))
    r = art("IBM unveils new 1,000-qubit quantum processor today", "https://reuters.com/1",
            source="Reuters", tier=1, briefings=("ia",))
    out, merged = dedupe([g, r])
    assert len(out) == 1 and merged == 1
    assert out[0].source == "Reuters"                 # curated, better tier wins
    assert out[0].also_covered_by == ["Blog"]
    assert set(out[0].briefing_ids) == {"quantique", "ia"}


def test_dedupe_never_merges_viewpoints_from_different_regions():
    # Review finding 2: the Kim Jong-un story from SCMP (chinese) absorbed BBC, The Hindu,
    # Al Jazeera and Mehr — four viewpoints reduced to names without text or link.
    def regional(title, url, source, region):
        a = art(title, url, source=source)
        a.region = region
        return a
    copies = [
        regional("North Korea's Kim Jong-un takes overnight train to China for talks", "https://scmp.com/1", "SCMP", "chinese"),
        regional("North Korea's Kim Jong-un takes overnight train to China", "https://bbc.co.uk/1", "BBC", "western"),
        regional("Kim Jong-un takes overnight train to China for talks with Xi", "https://thehindu.com/1", "The Hindu", "indian"),
        regional("North Korea's Kim Jong-un takes train to China for talks", "https://reuters.com/1", "Reuters", "western"),
    ]
    out, merged = dedupe(copies)
    assert {a.region for a in out} == {"chinese", "western", "indian"}   # every region keeps its own copy
    assert merged == 1                                                    # only BBC + Reuters (same region)


def test_dedupe_merges_unclassified_outlet_into_known_region():
    a = art("Iran rejects US proposal on Hormuz shipping lanes", "https://news.google.com/x", source="Blog",
            tier=3, from_search=True)
    a.region = "other"
    b = art("Iran rejects US proposal on Hormuz shipping lanes today", "https://irna.ir/1", source="IRNA")
    b.region = "iranian"
    out, merged = dedupe([a, b])
    assert merged == 1 and out[0].source == "IRNA"                       # the known viewpoint is kept


def test_dedupe_keeps_different_stories():
    a = art("Iran and Saudi Arabia hold talks in Riyadh", "https://a.com/1")
    b = art("Iran raises fuel prices amid currency crisis", "https://b.com/1")
    out, merged = dedupe([a, b])
    assert len(out) == 2 and merged == 0
