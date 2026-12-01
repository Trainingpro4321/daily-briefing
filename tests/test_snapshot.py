"""Review finding 1: re-collecting must never shift citations onto the wrong source."""
import json
from datetime import datetime, timezone

import pytest

from briefing import storage
from briefing.generate import generation_articles
from briefing.models import Article
from briefing.render import RenderStats, render_inline
from briefing.storage import merge_cache, save_snapshot

NOW = datetime(2026, 12, 1, 8, tzinfo=timezone.utc)


def art(i, source=None, briefings=("espace",), url=None):
    return Article(id=f"a{i}", title=f"Title {i}", url=url or f"https://site{i}.com/x", source=source or f"S{i}",
                   region="western", affiliation="independent", language="en", tier=1, published=NOW,
                   briefing_ids=list(briefings))


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "OUTPUT", tmp_path)
    (tmp_path / "2026-12-01" / "espace").mkdir(parents=True)
    return tmp_path / "2026-12-01" / "espace"


def test_snapshot_is_used_even_if_cache_lost_the_articles(out):
    used = [art(1), art(2), art(3)]
    save_snapshot(out / "sources.json", used)
    got = generation_articles("espace", articles=[], date="2026-12-01")      # empty cache
    assert [a.id for a in got] == ["a1", "a2", "a3"]


def test_snapshot_picks_up_a_google_link_resolved_later(out):
    used = [art(1, url="https://news.google.com/rss/articles/CBMi1")]
    save_snapshot(out / "sources.json", used)
    got = generation_articles("espace", [art(1, url="https://publisher.com/real")], "2026-12-01")
    assert got[0].url == "https://publisher.com/real"


def test_without_snapshot_missing_articles_keep_their_position(out):
    (out / "generation.json").write_text(json.dumps({"article_ids": ["a1", "a2", "a3"]}))
    got = generation_articles("espace", [art(1), art(3)], "2026-12-01", log=lambda *a: None)
    assert [a.id for a in got] == ["a1", "a2", "a3"]        # a2 missing → stand-in, no shift
    assert got[1].url == "" and got[2].source == "S3"
    # [3] must still point to S3, and [2] must not become a link
    out_html = render_inline("Fait [2]. Autre fait [3].", got, "html", RenderStats())
    assert "source indisponible" in out_html and "<a" in out_html and "site3.com" in out_html
    assert out_html.count("<a ") == 1


def test_partial_recollection_keeps_other_briefings_articles():
    old = [art(1, briefings=["espace"]), art(2, briefings=["quantique"]), art(3, briefings=["espace", "ia"])]
    new = [art(4, briefings=["espace"]), art(3, briefings=["espace"])]
    merged = {a.id: a for a in merge_cache(old, new, ["espace"])}
    assert set(merged) == {"a2", "a3", "a4"}                 # a1 (espace only) replaced; a2 kept
    assert merged["a2"].briefing_ids == ["quantique"]
    assert set(merged["a3"].briefing_ids) == {"ia", "espace"}
