from datetime import datetime, timezone
from pathlib import Path

import pytest
import requests

from briefing import enrich
from briefing.config import load_config
from briefing.enrich import enrich_articles, extract_text, is_google_news, truncate_words
from briefing.models import Article

ARTICLE_HTML = """<html><head><title>Big news</title></head><body>
<nav>Home | World | Sport | Subscribe</nav>
<article><h1>Big news</h1>
{paras}
</article>
<footer>© 2026 Example Media. Cookie settings.</footer></body></html>"""


def html_with_words(n: int) -> str:
    # Each paragraph must be distinct: trafilatura drops repeated (boilerplate) paragraphs
    paras = "\n".join(
        f"<p>In run {i}, the probe measured a gate fidelity of 99.{i % 10} percent across "
        f"{1000 + i} qubits. Researchers in lab {i} said result {i} needs independent "
        f"replication before any commercial claim {i} can be made.</p>"
        for i in range(max(1, n // 30)))
    return ARTICLE_HTML.format(paras=paras)


@pytest.fixture(scope="module")
def settings():
    """The real config, with the paywall workarounds off: each test switches on what it tests."""
    from dataclasses import replace
    s = load_config(Path(__file__).resolve().parent.parent / "config.toml").settings
    return replace(s, paywall_tricks=False, archive_fallback=False)


def art(url, id_="a1"):
    return Article(id=id_, title="Big news", url=url, source="Example", region="western",
                   affiliation="independent", language="en", tier=2,
                   published=datetime(2026, 11, 30, tzinfo=timezone.utc))


class FakeResponse:
    def __init__(self, text="", status=200, url="", content=None):
        self.text, self.status_code, self.url = text, status, url
        self.content = content if content is not None else text.encode("utf-8")


def test_is_google_news():
    assert is_google_news("https://news.google.com/rss/articles/CBMiabc?oc=5")
    assert not is_google_news("https://www.reuters.com/world/x")


def test_extract_text_drops_navigation():
    text = extract_text(html_with_words(300), "https://example.com/a")
    assert "gate fidelity" in text
    assert "Cookie settings" not in text and "Subscribe" not in text


def test_truncate_words_ends_on_sentence():
    text = "One two three. " * 100           # 300 words
    out = truncate_words(text, 50)
    assert out.endswith("[…]") and len(out.split()) <= 51
    assert out.replace(" […]", "").endswith(".")


def test_truncate_words_short_text_untouched():
    assert truncate_words("short text", 50) == "short text"


def test_download_ok(monkeypatch, settings):
    monkeypatch.setattr(enrich.requests, "get",
                        lambda url, **kw: FakeResponse(html_with_words(1200), url=url))
    a = art("https://example.com/a")
    stats = enrich_articles([a], settings)
    assert stats.count("ok") == 1
    assert "gate fidelity" in a.full_text
    assert len(a.full_text.split()) <= settings.fulltext_max_words + 1


def test_utf8_page_without_http_charset_is_not_garbled(monkeypatch, settings):
    # The page declares UTF-8 only in <meta>; requests would guess Latin-1 for .text
    html = html_with_words(300).replace("<head>", '<head><meta charset="utf-8">')
    html = html.replace("Researchers in lab", "Pakistan’s researchers in lab")
    raw = html.encode("utf-8")
    garbled_text = raw.decode("latin-1")             # what resp.text would contain
    monkeypatch.setattr(enrich.requests, "get",
                        lambda url, **kw: FakeResponse(garbled_text, url=url, content=raw))
    a = art("https://example.com/a")
    enrich_articles([a], settings)
    assert "Pakistan’s" in a.full_text and "â" not in a.full_text


def test_paywall_short_text_keeps_summary(monkeypatch, settings):
    monkeypatch.setattr(enrich.requests, "get",
                        lambda url, **kw: FakeResponse(html_with_words(20), url=url))
    a = art("https://example.com/a")
    stats = enrich_articles([a], settings)
    assert stats.count("short") == 1 and a.full_text == ""


def test_http_error_and_timeout_never_raise(monkeypatch, settings):
    def fake_get(url, **kw):
        if "slow" in url:
            raise requests.Timeout()
        return FakeResponse("", status=403, url=url)
    monkeypatch.setattr(enrich.requests, "get", fake_get)
    stats = enrich_articles([art("https://x.com/1", "1"), art("https://slow.com/2", "2")], settings)
    assert stats.count("http_error") == 1 and stats.count("error") == 1


def test_google_links_not_downloaded(monkeypatch, settings):
    def boom(*a, **kw):
        raise AssertionError("must not request Google")
    monkeypatch.setattr(enrich.requests, "get", boom)
    stats = enrich_articles([art("https://news.google.com/rss/articles/CBMi123")], settings)
    assert stats.count("google_link") == 1


def test_same_article_fetched_once(monkeypatch, settings):
    calls = []
    def fake_get(url, **kw):
        calls.append(url)
        return FakeResponse(html_with_words(300), url=url)
    monkeypatch.setattr(enrich.requests, "get", fake_get)
    a = art("https://example.com/a")
    enrich_articles([a, a], settings)
    assert len(calls) == 1
