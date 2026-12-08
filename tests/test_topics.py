from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from briefing.config import ConfigError, load_config
from briefing.models import Article
from briefing.prompts import build_messages
from briefing.rank import append_topic_history, rank_briefing

ROOT = Path(__file__).resolve().parent.parent
NOW = datetime.now(timezone.utc)
_n = 0


@pytest.fixture(scope="module")
def cfg():
    return load_config(ROOT / "config.toml")


def art(title, source, briefing="espace", covered=()):
    global _n
    _n += 1
    return Article(id=f"t{_n}", title=title, url=f"https://x.com/{_n}", source=source, region="western",
                   affiliation="independent", language="en", tier=1, published=NOW - timedelta(hours=1),
                   feed_id="google_news", briefing_ids=[briefing], also_covered_by=list(covered),
                   summary="summary text")


def test_topics_loaded_and_keywords_merged(cfg):
    espace = cfg.briefing("espace")
    names = [t.name for t in espace.topics]
    assert "Télescope James Webb" in names and len(names) == 6
    assert "Amazon Leo" in espace.keywords          # topic keywords merged into briefing keywords
    assert sum(len(b.topics) for b in cfg.briefings) == 26   # 21 of the brief + Mondiale split in 5


def test_dominant_topic_cannot_take_all_places(cfg, monkeypatch):
    from dataclasses import replace
    small = replace(cfg, settings=replace(cfg.settings, max_articles_per_briefing=4, max_per_source=4))
    spacex = [art(f"SpaceX Starship flight {w} succeeds", f"Outlet{i}", covered=("a", "b", "c"))
              for i, w in enumerate(["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"])]
    webb = art("James Webb telescope finds distant galaxy", "Webb News")
    sel = rank_briefing(spacex + [webb], small.briefing("espace"), small)
    assert webb in [s.article for s in sel.chosen]          # protected by its topic quota
    assert sel.topic_counts["Télescope James Webb"][1] == 1
    assert "Internet par satellites en orbite basse (hors Starlink)" in sel.empty_topics


def test_prompt_tags_articles_and_lists_empty_topics(cfg):
    b = cfg.briefing("espace")
    msgs = build_messages(cfg, b, [art("Starlink outage hits Africa", "A")],
                          empty_topics=["Télescope James Webb"])
    user = msgs[1]["content"]
    assert "Sujet(s) : Starlink" in user
    assert "SUJETS SANS ARTICLE PERTINENT AUJOURD'HUI : Télescope James Webb" in user


def test_topic_history_replaces_same_day(tmp_path, cfg):
    sel = rank_briefing([art("Starlink expands", "A")], cfg.briefing("espace"), cfg)
    path = tmp_path / "h.csv"
    append_topic_history(path, "2026-11-30", [sel])
    append_topic_history(path, "2026-11-30", [sel])         # same day again: no duplicates
    append_topic_history(path, "2026-12-01", [sel])
    lines = path.read_text().splitlines()
    assert lines[0] == "date,briefing,topic,candidates,chosen"
    assert sum(1 for l in lines if l.startswith("2026-11-30")) == 6
    assert sum(1 for l in lines if l.startswith("2026-12-01")) == 6


def test_topic_without_keywords_is_an_error(tmp_path):
    text = (ROOT / "config.toml").read_text(encoding="utf-8").replace(
        '{ name = "Starlink", keywords = ["Starlink", "Starshield"] }',
        '{ name = "Starlink", keywords = [] }', 1)
    p = tmp_path / "config.toml"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError) as e:
        load_config(p)
    assert "keywords" in str(e.value)
