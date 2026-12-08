"""Benchmark: each Google News top story of a theme is traced to where we lost it (or wrote it)."""
from datetime import datetime, timezone
from pathlib import Path

import pytest

from briefing import benchmark
from briefing.benchmark import Headline, top_for, trace
from briefing.config import load_config
from briefing.models import Article
from briefing.sent import SentRow

NOW = datetime(2026, 12, 7, 6, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def cfg():
    return load_config(Path(__file__).resolve().parent.parent / "config.toml")


def art(i, title, briefing="espace", source="Reuters"):
    return Article(id=str(i), title=title, url=f"https://x.com/{i}", source=source, region="western",
                   affiliation="independent", language="en", tier=1, published=NOW, briefing_ids=[briefing])


def test_top_for_keeps_theme_headlines_in_google_order_without_market_noise(cfg):
    hs = [Headline("Fed holds interest rates steady", "CNN", "BUSINESS/US"),
          Headline("Galaxy S27 leak suggests a softer price bump", "9to5", "TECHNOLOGY/US"),   # 1 word, not Science
          Headline("SpaceX launches 40 Starlink satellites", "CBS", "SCIENCE/US"),
          Headline("AST SpaceMobile satellite stock is a buy, analysts say", "Motley", "BUSINESS/US"),
          Headline("NASA delays Artemis III moon landing", "AP", "SCIENCE/US")]
    assert [h.title for h in top_for(cfg, cfg.briefing("espace"), hs)] == [
        "SpaceX launches 40 Starlink satellites", "NASA delays Artemis III moon landing"]


def test_each_headline_gets_the_stage_where_it_was_lost(cfg):
    written = art(1, "SpaceX launches 40 Starlink satellites from Florida")
    chosen_only = art(2, "NASA delays Artemis III moon landing to 2028")
    pool_only = art(3, "Blue Origin New Glenn rocket explodes on launch pad")
    elsewhere = art(4, "China tests satellite weapon in orbit", briefing="defense")
    pool = [written, chosen_only, pool_only, elsewhere]
    top = [Headline("SpaceX launches 40 Starlink satellites", "CBS", "S"),
           Headline("NASA delays Artemis III moon landing", "AP", "S"),
           Headline("Blue Origin New Glenn rocket explodes on pad", "AP", "S"),
           Headline("China tests satellite weapon in orbit, report says", "FT", "S"),
           Headline("ESA picks Ariane 6 for Galileo navigation launch", "ESA", "S"),
           Headline("Eutelsat OneWeb renewal satellites launched", "AFP", "S")]
    rows = [SentRow("2026-12-06", "espace", "9", "u", "Eutelsat OneWeb renewal satellites launched by SpaceX")]
    res = trace(cfg, cfg.briefing("espace"), top, pool, [written, chosen_only], [written], rows,
                other_chosen=[("defense", elsewhere)])
    assert [st for _, st, _ in res.rows] == ["written", "chosen", "pool", "other", "missing", "sent"]
    assert res.score == "1/6"
    assert "1/6" in benchmark.report(cfg, [res], 6) and "❌ absent de nos sources" in benchmark.report(cfg, [res], 6)


def test_routed_elsewhere_but_not_kept_there_is_a_ranking_loss(cfg):
    elsewhere = art(4, "China tests satellite weapon in orbit", briefing="defense")
    res = trace(cfg, cfg.briefing("espace"), [Headline("China tests satellite weapon in orbit, report says", "FT", "S")],
                [elsewhere], [], [])
    assert res.rows[0][1] == "pool" and "routé vers defense" in res.rows[0][2]


def test_no_headlines_no_report(cfg, monkeypatch, tmp_path):
    from briefing import storage
    monkeypatch.setattr(storage, "OUTPUT", tmp_path)
    assert benchmark.run_benchmark(cfg, list(cfg.briefings), [], log=lambda *a: None) == []
