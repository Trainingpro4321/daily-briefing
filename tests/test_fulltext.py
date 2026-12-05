"""Full text without circumvention: the publisher's own RSS text, then the page, then a free
twin (same story, same region) when the page is paywalled or blocked."""
from datetime import datetime, timezone
from pathlib import Path

import pytest

from briefing import enrich
from briefing.clean import dedupe, feed_text_of
from briefing.config import load_config
from briefing.enrich import enrich_articles
from briefing.models import Article

WORDS = " ".join(f"mot{i}" for i in range(300))
PAGE = f"<html><body><article><h1>T</h1>{''.join(f'<p>{WORDS[:400]} phrase {i}.</p>' for i in range(10))}</article></body></html>"


@pytest.fixture
def settings():
    return load_config(Path(__file__).resolve().parent.parent / "config.toml").settings


def art(source, url, region="western", title="Iran and Saudi Arabia agree to reopen embassies", **kw):
    base = dict(affiliation="independent", language="en", tier=1, summary="Short teaser.")
    return Article(id=url[-6:], title=title, url=url, source=source, region=region,
                   published=datetime.now(timezone.utc), **{**base, **kw})


class Resp:
    def __init__(self, status, body=""):
        self.status_code, self.content, self.url = status, body.encode(), ""


# ---- 1. text from the publisher's feed -----------------------------------------
def test_feed_text_from_content_encoded():
    entry = {"summary": "teaser", "content": [{"value": f"<p>{WORDS}</p><p>The post X appeared first on Y.</p>"}]}
    text = feed_text_of(entry, 800)
    assert len(text.split()) == 300 and "appeared first" not in text


def test_teaser_is_not_feed_text():
    assert feed_text_of({"summary": "a b c", "content": [{"value": "<p>Read more…</p>"}]}, 800) == ""
    assert feed_text_of({"summary": WORDS[:200]}, 800) == ""             # an ordinary summary
    long = " ".join(f"w{i}" for i in range(500))
    assert feed_text_of({"summary": long}, 800) == long                  # IEEE: the article itself


def test_feed_text_used_without_download(monkeypatch, settings):
    monkeypatch.setattr(enrich.requests, "get", lambda *a, **k: pytest.fail("no download needed"))
    a = art("Defense News", "https://defensenews.com/a1", feed_text=WORDS)
    stats = enrich_articles([a], settings)
    assert stats.outcomes[0].status == "rss" and a.full_text.startswith("mot0")


# ---- 2. free twin ------------------------------------------------------------------
def test_dedupe_keeps_same_region_copies_as_alternates():
    lemonde = art("Le Monde", "https://lemonde.fr/x1")
    f24 = art("France 24", "https://france24.com/x2", tier=2)
    cgtn = art("CGTN", "https://cgtn.com/x3", region="chinese")
    out, _ = dedupe([lemonde, f24, cgtn])
    main = next(a for a in out if a.region == "western")
    assert main.source == "Le Monde" and [x["source"] for x in main.alternates] == ["France 24"]
    assert next(a for a in out if a.region == "chinese").alternates == []   # viewpoints untouched


def test_paywalled_article_replaced_by_free_twin(monkeypatch, settings):
    def get(url, **kw):
        return Resp(200, "<html><body><p>Abonnez-vous pour lire la suite.</p></body></html>") \
            if "lemonde" in url else Resp(200, PAGE)
    monkeypatch.setattr(enrich.requests, "get", get)
    a = art("Le Monde", "https://lemonde.fr/x1", also_covered_by=["France 24", "RFI"],
            alternates=[{"url": "https://france24.com/x2", "source": "France 24", "title": "Iran, Saudi reopen embassies",
                         "affiliation": "public", "tier": 1, "language": "fr", "summary": "", "feed_text": ""}])
    stats = enrich_articles([a], settings)
    o = stats.outcomes[0]
    assert o.status == "twin" and "Le Monde illisible" in o.detail
    # the citation now shows where the facts were read; the paywalled outlet is still credited
    assert (a.source, a.url, a.affiliation) == ("France 24", "https://france24.com/x2", "public")
    assert a.full_text and a.also_covered_by == ["Le Monde", "RFI"]
    assert a.region == "western"


def test_google_title_only_gets_text_from_twin_feed(monkeypatch, settings):
    monkeypatch.setattr(enrich.requests, "get", lambda *a, **k: pytest.fail("feed text, no download"))
    a = art("Reuters", "https://news.google.com/rss/articles/CBMi1",
            alternates=[{"url": "https://bbc.co.uk/1", "source": "BBC", "title": "t", "affiliation": "public",
                         "tier": 1, "language": "en", "summary": "", "feed_text": WORDS}])
    stats = enrich_articles([a], settings)
    assert stats.outcomes[0].status == "twin" and a.source == "BBC" and a.url == "https://bbc.co.uk/1"


def test_no_twin_keeps_the_summary(monkeypatch, settings):
    monkeypatch.setattr(enrich.requests, "get", lambda url, **k: Resp(403))
    a = art("Phys.org", "https://phys.org/1")
    stats = enrich_articles([a], settings)
    assert stats.outcomes[0].status == "http_error" and a.full_text == "" and a.source == "Phys.org"


# ---- twins from the whole pool -------------------------------------------------------
def test_pool_twins_respect_viewpoints_only_in_geopolitics():
    from types import SimpleNamespace as NS
    from briefing.pipeline import add_pool_twins
    cfg = load_config(Path(__file__).resolve().parent.parent / "config.toml")
    t = "US F-16 jet crashes near Strait of Hormuz, pilot rescued by drone boat"
    scmp_geo = art("SCMP", "https://scmp.com/g1", region="chinese", title=t)
    scmp_def = art("SCMP", "https://scmp.com/d1", region="chinese", title=t + " says navy")
    national = art("The National", "https://thenational.ae/n1", region="arab_gulf",
                   title="US F-16 jet goes down near Strait of Hormuz and pilot rescued by drone boat", feed_text=WORDS)
    other = art("Blog", "https://blog.com/x", title="Saudi Arabia hosts a football tournament")
    pool = [scmp_geo, scmp_def, national, other]
    sel = lambda bid, a: NS(briefing_id=bid, chosen=[NS(article=a)])
    add_pool_twins(cfg, [sel("geopolitique", scmp_geo), sel("defense", scmp_def)], pool)
    assert scmp_geo.alternates == []                                  # Chinese viewpoint kept
    assert [x["source"] for x in scmp_def.alternates] == ["The National"]
