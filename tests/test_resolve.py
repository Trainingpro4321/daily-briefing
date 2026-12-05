import base64
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import requests

from briefing import resolve
from briefing.config import load_config
from briefing.models import Article
from briefing.resolve import (
    _decode_offline, discover_feeds, parse_batchexecute, resolve_google_links, title_match,
)

NOW = datetime(2026, 11, 30, 12, tzinfo=timezone.utc)


@pytest.fixture()
def settings():
    from dataclasses import replace
    s = load_config(Path(__file__).resolve().parent.parent / "config.toml").settings
    return replace(s, bing_title_lookup=False)     # tests never reach the real Bing


def google_art(title="UBTech unveils Walker S3 humanoid with eight-hour battery",
               publisher="https://technode.com", id_="g1"):
    return Article(id=id_, title=title, url=f"https://news.google.com/rss/articles/CBMi{id_}",
                   source="TechNode", region="chinese", affiliation="independent", language="en",
                   tier=2, published=NOW, publisher_url=publisher, from_search=True)


class Resp:
    def __init__(self, text="", status=200, url="", content=None):
        self.text, self.status_code, self.url = text, status, url
        self.content = content if content is not None else text.encode()
        self.ok = status < 400

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)

    def iter_content(self, n):          # used by collect.download (streamed, size-capped)
        yield self.content

    def close(self):
        pass


# ---- method 1 helpers ----------------------------------------------------------
def test_decode_offline_old_style_id():
    raw = b"\x08\x13\x22\x2bhttps://www.example.com/news/story-123\xd2\x01\x00"
    code = base64.urlsafe_b64encode(raw).decode().rstrip("=")
    assert _decode_offline(code) == "https://www.example.com/news/story-123"


def test_decode_offline_new_style_id_returns_none():
    code = base64.urlsafe_b64encode(b"AU_yqLabcdef-no-url-in-here").decode()
    assert _decode_offline(code) is None


def test_parse_batchexecute():
    inner = json.dumps(["garturlres", "https://publisher.com/a/1", 1])
    body = ")]}'\n\n123\n" + json.dumps([["wrb.fr", "Fbv4je", inner, None, None, None, "generic"]]) \
           + "\n25\n" + json.dumps([["di", 42]])
    assert parse_batchexecute(body) == "https://publisher.com/a/1"


def test_payload_from_data_p():
    from briefing.resolve import payload_from_data_p
    inner = ["CODE123", 1700000000, "SIG", 1, 2, 3, 4, "x", "y"]          # shape is illustrative
    data_p = "%.@." + json.dumps(inner)[1:]                                # Google's '%.@.' prefix
    page = f'<c-wiz jsrenderer="a" data-p="{data_p.replace(chr(34), "&quot;")}"></c-wiz>'
    full = ["garturlreq"] + inner
    assert json.loads(payload_from_data_p(page)) == full[:-6] + full[-2:]
    assert payload_from_data_p("<html>no c-wiz</html>") is None


def test_decode_falls_back_to_signature_variant(monkeypatch, settings):
    from briefing.resolve import decode_google_news
    page = Resp('<c-wiz data-p="not json"></c-wiz><div data-n-a-sg="SIG" data-n-a-ts="1700000000"></div>')
    sent = []

    def fake_post(url, data, **kw):
        sent.append(data)
        inner = json.dumps(["garturlres", "https://publisher.com/real", 1])
        return Resp(")]}'\n\n" + json.dumps([["wrb.fr", "Fbv4je", inner]]))

    monkeypatch.setattr(resolve.requests, "get", lambda *a, **kw: page)
    monkeypatch.setattr(resolve.requests, "post", fake_post)
    url = decode_google_news("https://news.google.com/rss/articles/AUyqLnew?oc=5", settings)
    assert url == "https://publisher.com/real"
    assert len(sent) == 1 and "SIG" in sent[0]          # data-p unusable → signature variant used


def test_parse_batchexecute_without_url_raises():
    with pytest.raises(ValueError):
        parse_batchexecute(")]}'\n\n" + json.dumps([["wrb.fr", "Other", "[]"]]))


# ---- method 2 helpers ----------------------------------------------------------
def test_discover_feeds_reads_head_links_first():
    html = ('<html><head><link rel="alternate" type="application/rss+xml" href="/rss/latest.xml">'
            '<link rel="stylesheet" href="/s.css"></head></html>')
    feeds = discover_feeds(html, "https://site.com/")
    assert feeds[0] == "https://site.com/rss/latest.xml"
    assert "https://site.com/feed" in feeds


def test_title_match():
    from briefing.resolve import TITLE_MATCH
    same = "UBTech unveils Walker S3 humanoid with eight-hour battery life"
    assert title_match(same, same) == 1.0
    assert title_match(same, "UBTech unveils its Walker S3 humanoid with eight-hour battery life") >= TITLE_MATCH
    # figures written differently (eight / 8): rejected on purpose — keep the Google link when in doubt
    assert title_match(same, "UBTech unveils Walker S3 humanoid with 8-hour battery life") == 0.0
    assert title_match("UBTech unveils Walker S3", "Xiaomi launches new phone") == 0


def test_title_match_rejects_containment_and_opposite_meaning():
    # Review finding 5: a short headline fully contained in a longer, different one used to score 1.0
    from briefing.resolve import TITLE_MATCH
    assert title_match("Iran, US to hold talks", "Iran denies it will hold talks with US") < TITLE_MATCH
    assert title_match("Iran and US will hold talks in Oman this week",
                       "Iran and US will not hold talks in Oman this week") == 0.0      # negation guard
    assert title_match("UBTech unveils Walker S3 humanoid robot",
                       "UBTech unveils Walker S3 humanoid with eight-hour battery life") < TITLE_MATCH


def test_title_match_typographic_apostrophe_and_numbers():
    # Second review: « will » vs « won’t » (curly apostrophe) scored 0.8; 24 vs 28 satellites scored 1.0
    assert title_match("Iran and US will hold talks in Oman", "Iran and US won’t hold talks in Oman") == 0.0
    assert title_match("Iran and US will hold talks in Oman", "Iran and US don't hold talks in Oman") == 0.0
    assert title_match("SpaceX launches 24 Starlink satellites", "SpaceX launches 28 Starlink satellites") == 0.0
    assert title_match("SpaceX launches 24 Starlink satellites", "SpaceX launches 24 Starlink satellites") == 1.0
    assert title_match("Deal worth $1,200 million signed", "Deal worth $1200 million signed") == 1.0


def test_title_match_keeps_decimals():
    # Third review: « $1.2 billion » and « $12 billion » scored 1.0 (decimal point removed)
    assert title_match("Fund raises $1.2 billion for satellites", "Fund raises $12 billion for satellites") == 0.0
    assert title_match("Fund raises $1.2 billion for satellites", "Fund raises $1,2 billion for satellites") == 1.0
    assert title_match("Fund raises $1.2 billion for satellites", "Fund raises $1.2 billion for satellites") == 1.0
    assert title_match("Plant output 1.200 tonnes a day", "Plant output 1,200 tonnes a day") == 1.0   # thousands
    assert title_match("Rate falls to 0.5% as GDP grows 2.5%", "Rate falls to 5% as GDP grows 25%") == 0.0


# ---- orchestration ---------------------------------------------------------------
RSS = """<?xml version="1.0"?><rss version="2.0"><channel><title>T</title>
<item><title>UBTech unveils Walker S3 humanoid with eight-hour battery life</title>
<link>https://technode.com/2026/11/30/ubtech-walker-s3/</link>
<pubDate>Mon, 30 Nov 2026 09:00:00 GMT</pubDate></item>
<item><title>Something else entirely</title><link>https://technode.com/other/</link>
<pubDate>Mon, 30 Nov 2026 08:00:00 GMT</pubDate></item>
</channel></rss>"""


def test_decoded_when_google_works(monkeypatch, settings):
    monkeypatch.setattr(resolve, "decode_google_news", lambda url, s: "https://technode.com/real")
    monkeypatch.setattr(resolve, "GOOGLE_DELAY_S", 0)
    a = google_art()
    stats = resolve_google_links([a], settings)
    assert (stats.decoded, a.url, a.url_resolution) == (1, "https://technode.com/real", "decoded")
    assert a.original_url.startswith("https://news.google.com")


def test_falls_back_to_publisher_rss_and_stops_asking_google_after_429(monkeypatch, settings):
    calls = {"google": 0}

    def google_429(url, s):
        calls["google"] += 1
        raise requests.HTTPError(response=Resp(status=429))

    def fake_get(url, **kw):
        if url == "https://technode.com":
            return Resp('<link rel="alternate" type="application/rss+xml" href="/feed/">', url=url)
        if url == "https://technode.com/feed/":
            return Resp(RSS, url=url)
        return Resp("", status=404, url=url)

    monkeypatch.setattr(resolve, "decode_google_news", google_429)
    monkeypatch.setattr(resolve, "GOOGLE_WORKERS", 1)
    monkeypatch.setattr(resolve.requests, "get", fake_get)
    arts = [google_art(id_="1"), google_art(title="Something else entirely", id_="2"),
            google_art(title="A story the publisher never put in its feed", id_="3")]
    stats = resolve_google_links(arts, settings)

    assert calls["google"] == 1                     # circuit breaker: Google asked only once
    assert stats.google_blocked
    assert arts[0].url == "https://technode.com/2026/11/30/ubtech-walker-s3/"
    assert arts[0].url_resolution == "publisher_rss"
    assert arts[1].url == "https://technode.com/other/"
    assert arts[2].url.startswith("https://news.google.com") and arts[2].url_resolution == "failed"
    assert (stats.publisher_rss, stats.failed) == (2, 1)


def test_publisher_match_rejects_far_dates(monkeypatch, settings):
    monkeypatch.setattr(resolve, "decode_google_news",
                        lambda url, s: (_ for _ in ()).throw(ValueError("no")))
    monkeypatch.setattr(resolve, "GOOGLE_DELAY_S", 0)
    monkeypatch.setattr(resolve.requests, "get",
                        lambda url, **kw: Resp(RSS, url=url) if "feed" in url
                        else Resp('<link type="application/rss+xml" href="/feed/">', url=url))
    a = google_art()
    a.published = NOW + timedelta(days=5)          # same title but a different day: not the same article
    stats = resolve_google_links([a], settings)
    assert stats.failed == 1


def test_found_in_own_collection_without_network(monkeypatch, settings):
    def no_network(*a, **kw):
        raise AssertionError("no network call expected")
    monkeypatch.setattr(resolve, "decode_google_news", no_network)
    monkeypatch.setattr(resolve.requests, "get", no_network)
    g = google_art()
    same = Article(id="p1", title="UBTech unveils its Walker S3 humanoid with eight-hour battery life",
                   url="https://technode.com/2026/11/30/ubtech/", source="TechNode", region="chinese",
                   affiliation="independent", language="en", tier=2, published=NOW - timedelta(hours=2))
    other_outlet = replace_source(same, "Other", "https://other.com/x")
    stats = resolve_google_links([g], settings, pool=[other_outlet, same])
    assert stats.own_collection == 1 and g.url == "https://technode.com/2026/11/30/ubtech/"


def replace_source(a, source, url):
    from dataclasses import replace
    return replace(a, id="o1", source=source, url=url)


SITEMAP_XML = """<?xml version="1.0"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"
        xmlns:news="http://www.google.com/schemas/sitemap-news/0.9">
<url><loc>https://technode.com/2026/11/30/walker-s3-sitemap/</loc><news:news>
<news:publication_date>2026-11-30T08:00:00Z</news:publication_date>
<news:title>UBTech unveils Walker S3 humanoid with eight-hour battery life</news:title></news:news></url>
</urlset>"""


def test_publisher_sitemap_found_via_robots(monkeypatch, settings):
    monkeypatch.setattr(resolve, "decode_google_news",
                        lambda url, s: (_ for _ in ()).throw(ValueError("no")))
    monkeypatch.setattr(resolve, "GOOGLE_DELAY_S", 0)

    def fake_get(url, **kw):     # one fake for the whole `requests` module
        if url.endswith("/robots.txt"):
            return Resp("User-agent: *\nSitemap: https://technode.com/news-sitemap.xml\n", url=url)
        if url.endswith("news-sitemap.xml"):
            return Resp(SITEMAP_XML, url=url)
        if url == "https://technode.com":
            return Resp("<html></html>", url=url)  # homepage announces no RSS feed
        return Resp("", status=404, url=url)

    monkeypatch.setattr(resolve.requests, "get", fake_get)
    a = google_art()
    stats = resolve_google_links([a], settings)
    assert stats.publisher_rss == 1
    assert a.url == "https://technode.com/2026/11/30/walker-s3-sitemap/"


def test_decoding_disabled_in_config(monkeypatch, settings):
    from dataclasses import replace
    s = replace(settings, decode_google_links=False, publisher_rss_fallback=False)
    monkeypatch.setattr(resolve, "decode_google_news",
                        lambda *a: (_ for _ in ()).throw(AssertionError("must not be called")))
    stats = resolve_google_links([google_art()], s)
    assert stats.failed == 1 and stats.decoded == 0


# ---- 3. Bing News lookup by headline ---------------------------------------------------
def bing_rss(items):
    pub = NOW.strftime("%a, %d %b %Y %H:%M:%S GMT")
    body = "".join(f"<item><title>{t}</title><link>https://www.bing.com/news/apiclick.aspx?ref=x&amp;url={u}</link>"
                   f"<pubDate>{pub}</pubDate><News:Source>{src}</News:Source></item>" for t, u, src in items)
    return ('<?xml version="1.0"?><rss xmlns:News="https://www.bing.com/news/search?q=x&amp;format=rss">'
            f"<channel>{body}</channel></rss>")


def test_bing_finds_the_same_article_from_the_same_outlet(monkeypatch, settings):
    from dataclasses import replace
    s = replace(settings, decode_google_links=False, publisher_rss_fallback=False, bing_title_lookup=True)
    monkeypatch.setattr(resolve.time, "sleep", lambda x: None)
    monkeypatch.setattr(resolve.requests, "get", lambda url, **k: Resp(bing_rss([
        ("UBTech unveils Walker S3 humanoid robot", "https://other.com/copy", "Other Site"),   # other outlet
        ("UBTech unveils Walker S3 humanoid with eight-hour battery", "https://technode.com/2026/12/05/walker/", "TechNode"),
    ])))
    a = google_art()
    stats = resolve_google_links([a], s)
    assert stats.bing == 1 and a.url == "https://technode.com/2026/12/05/walker/" and a.url_resolution == "bing"


def test_bing_rejects_other_outlets_and_other_headlines(monkeypatch, settings):
    from dataclasses import replace
    s = replace(settings, decode_google_links=False, publisher_rss_fallback=False, bing_title_lookup=True)
    monkeypatch.setattr(resolve.time, "sleep", lambda x: None)
    monkeypatch.setattr(resolve.requests, "get", lambda url, **k: Resp(bing_rss([
        ("UBTech unveils Walker S3 humanoid with eight-hour battery", "https://copycat.com/x", "Copycat News"),
        ("UBTech denies Walker S3 humanoid has eight-hour battery", "https://technode.com/y", "TechNode"),
    ])))
    a = google_art()
    stats = resolve_google_links([a], s)
    assert stats.bing == 0 and stats.failed == 1 and "news.google.com" in a.url
