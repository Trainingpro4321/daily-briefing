import time
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qs, urlparse

from briefing.collect import entry_datetime, google_news_url


def struct(dt: datetime):
    return time.gmtime(dt.timestamp())


def test_entry_datetime_normal():
    dt = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(hours=5)
    assert entry_datetime({"published_parsed": struct(dt)}) == dt


def test_entry_datetime_uses_updated_when_no_published():
    dt = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    assert entry_datetime({"updated_parsed": struct(dt)}) == dt


def test_entry_datetime_missing():
    assert entry_datetime({}) is None


def test_entry_datetime_slightly_future_is_clamped_to_now():
    future = datetime.now(timezone.utc) + timedelta(hours=1)
    got = entry_datetime({"published_parsed": struct(future)})
    assert got is not None and got <= datetime.now(timezone.utc)


def test_entry_datetime_far_future_is_unknown():
    future = datetime.now(timezone.utc) + timedelta(days=2)
    assert entry_datetime({"published_parsed": struct(future)}) is None


SITEMAP = b"""<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"
        xmlns:news="http://www.google.com/schemas/sitemap-news/0.9">
  <url><loc>https://www.downtoearth.org.in/water/jal-jeevan-mission-2</loc>
    <news:news><news:publication><news:name>Down To Earth</news:name><news:language>en</news:language></news:publication>
      <news:publication_date>2026-11-30T09:15:00+05:30</news:publication_date>
      <news:title><![CDATA[Jal Jeevan Mission 2.0: what changes for rural households]]></news:title>
      <news:keywords>water, rural</news:keywords></news:news></url>
  <url><loc>https://www.downtoearth.org.in/no-news-block</loc></url>
</urlset>"""


def test_parse_news_sitemap():
    from briefing.collect import parse_news_sitemap
    entries = parse_news_sitemap(SITEMAP)
    assert len(entries) == 1                       # <url> without <news:news> is skipped
    e = entries[0]
    assert e["title"] == "Jal Jeevan Mission 2.0: what changes for rural households"
    assert e["link"].endswith("jal-jeevan-mission-2")
    assert entry_datetime(e) == datetime(2026, 11, 30, 3, 45, tzinfo=timezone.utc)   # +05:30 → UTC


def test_sitemap_feed_goes_through_fetch(monkeypatch):
    from pathlib import Path
    from briefing import collect
    from briefing.collect import FetchResult, fetch
    from briefing.config import load_config
    cfg = load_config(Path(__file__).resolve().parent.parent / "config.toml")
    feed = cfg.feeds["down_to_earth_sitemap"]

    class R:
        status_code = 200
        def iter_content(self, n):
            yield SITEMAP
        def close(self): pass
    monkeypatch.setattr(collect.requests, "get", lambda *a, **kw: R())
    res = fetch(FetchResult(label=feed.id, url=feed.url, feed=feed), cfg.settings)
    assert res.ok and len(res.entries) == 1


def test_oversized_file_refused(monkeypatch):
    from pathlib import Path
    from briefing import collect
    from briefing.collect import FetchResult, fetch
    from briefing.config import load_config
    cfg = load_config(Path(__file__).resolve().parent.parent / "config.toml")
    monkeypatch.setattr(collect, "MAX_BYTES", 1000)

    class Big:
        status_code = 200
        def iter_content(self, n):
            for _ in range(10):
                yield b"x" * 500
        def close(self): pass
    monkeypatch.setattr(collect.requests, "get", lambda *a, **kw: Big())
    res = fetch(FetchResult(label="big", url="https://x.com/huge.xml"), cfg.settings)
    assert not res.ok and "volumineux" in res.error


def test_searches_refused_with_429_are_retried(monkeypatch):
    from pathlib import Path
    from briefing import collect
    from briefing.config import load_config
    cfg = load_config(Path(__file__).resolve().parent.parent / "config.toml")
    calls = {}

    class R:
        def __init__(self, status):
            self.status_code = status
        def iter_content(self, n):
            yield b'<?xml version="1.0"?><rss><channel><item><title>T</title><link>https://x/1</link></item></channel></rss>'
        def close(self): pass

    def fake_get(url, **kw):
        calls[url] = calls.get(url, 0) + 1
        return R(429 if calls[url] == 1 and "quantum" in url else 200)   # first try of each quantum search → 429

    monkeypatch.setattr(collect.requests, "get", fake_get)
    monkeypatch.setattr(collect, "RETRY_PAUSE_S", 0)
    monkeypatch.setattr(collect, "RETRY_GAP_S", 0)
    res = collect.fetch_searches(cfg, [cfg.briefing("quantique")])
    assert all(r.ok for r in res)                              # every refused search recovered
    assert any(n == 2 for n in calls.values())                 # … by a second attempt


def test_google_news_url():
    url = google_news_url('"quantum computing" OR qubits', "fr")
    qs = parse_qs(urlparse(url).query)
    assert qs["q"] == ['"quantum computing" OR qubits when:1d']
    assert qs["hl"] == ["fr"] and qs["ceid"] == ["FR:fr"]
