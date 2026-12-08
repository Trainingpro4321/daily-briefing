"""No news served twice on different days: what was sent is remembered (sent_history.csv)."""
from datetime import datetime, timezone
from pathlib import Path

import pytest

from briefing import sent
from briefing.config import load_config
from briefing.models import Article
from briefing.prompts import article_block
from briefing.rank import score_pool

NOW = datetime(2026, 12, 7, 6, tzinfo=timezone.utc)


def art(i, title, url=None, source="Reuters"):
    return Article(id=str(i), title=title, url=url or f"https://x.com/{i}", source=source, region="western",
                   affiliation="independent", language="en", tier=1, published=NOW,
                   summary=title + " details", briefing_ids=["espace"], keyword_hits={"espace": ["satellite"]})


@pytest.fixture(scope="module")
def cfg():
    return load_config(Path(__file__).resolve().parent.parent / "config.toml")


def test_record_keeps_cited_only_replaces_same_day_and_drops_old(tmp_path):
    path = tmp_path / sent.FILE
    sent.record(path, "2026-11-20", "espace", [art(9, "Very old")])
    sent.record(path, "2026-12-06", "espace", [art(1, "A"), art(2, "B")])
    sent.record(path, "2026-12-06", "espace", [art(1, "A")])          # re-sent: replaces
    sent.record(path, "2026-12-06", "ia", [art(3, "C")])
    rows = sent.load(path)
    assert [(r.date, r.briefing, r.article_id) for r in rows] == [("2026-12-06", "espace", "1"),
                                                                   ("2026-12-06", "ia", "3")]


def test_cited_articles_are_the_ones_the_text_cites():
    arts = [art(1, "A"), art(2, "B"), art(3, "C")]
    assert [a.id for a in sent.cited_articles("Fait [1, 3]. Autre [3] et [9].", arts)] == ["1", "3"]


def test_window_excludes_today_and_older_days():
    rows = [sent.SentRow(d, "espace", d, "", "t") for d in ("2026-12-03", "2026-12-04", "2026-12-06", "2026-12-07")]
    assert [r.date for r in sent.recent(rows, "2026-12-07", 3)] == ["2026-12-04", "2026-12-06"]


def test_same_article_is_removed_by_id_link_or_headline():
    rows = [sent.SentRow("2026-12-06", "espace", "1", "https://x.com/old", "SpaceX launches Canadian radar satellites")]
    pool = [art(1, "Other title"),                                          # same id
            art(2, "Different", url="https://x.com/old"),                   # same link
            art(3, "SpaceX launches Canadian radar satellites!", url="https://y.com/3"),   # same headline
            art(4, "Blue Origin wins NASA lunar lander contract")]
    keep, removed, marked = sent.apply(pool, rows)
    assert [a.id for a in keep] == ["4"] and removed == 3 and marked == 0


def test_same_story_from_another_outlet_is_marked_not_removed():
    rows = [sent.SentRow("2026-12-06", "geopolitique", "1", "https://a.com/1",
                         "Iran's Guards say two oil tankers hit sea mines in Strait of Hormuz")]
    pool = [art(2, "Iran Revolutionary Guards: tankers hit sea mines in Hormuz strait", source="Al Jazeera"),
            art(3, "Japan and India sign semiconductor supply deal")]
    keep, removed, marked = sent.apply(pool, rows)
    assert removed == 0 and marked == 1
    assert keep[0].told_before.startswith("le 06/12") and keep[1].told_before == ""
    assert "DÉJÀ ENVOYÉ le 06/12" in article_block(1, keep[0])


def test_a_story_already_sent_loses_to_a_new_story(cfg):
    b = cfg.briefing("espace")
    old, new = art(1, "Satellite story told before"), art(2, "Fresh satellite news today")
    old.told_before = "06/12 — « Satellite story told before »"
    scores = {s.article.id: s.score for s in score_pool([old, new], b, cfg, now=NOW)}
    assert scores["1"] == pytest.approx(scores["2"] * cfg.ranking.already_sent_factor, rel=0.05)


def test_no_memory_changes_nothing():
    pool = [art(1, "A story")]
    assert sent.apply(pool, []) == (pool, 0, 0)
