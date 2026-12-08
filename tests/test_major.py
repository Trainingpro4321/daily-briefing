"""The day's major stories (« à la une »: told by many outlets) are flagged to the AI, and a
briefing that drops one gets a warning."""
from datetime import datetime, timezone
from pathlib import Path

import pytest

from briefing.config import load_config
from briefing.models import Article
from briefing.prompts import article_block
from briefing.rank import rank_briefing, selection_to_json
from briefing.validate import validate

NOW = datetime(2026, 12, 5, 6, tzinfo=timezone.utc)
OUTLETS = ["Reuters", "AP", "BBC", "CNN", "Al Jazeera", "SCMP", "NHK"]


@pytest.fixture(scope="module")
def cfg():
    return load_config(Path(__file__).resolve().parent.parent / "config.toml")


def art(i, title, source="Reuters"):
    return Article(id=str(i), title=title, url=f"https://x.com/{i}", source=source, region="western",
                   affiliation="independent", language="en", tier=1, published=NOW,
                   summary=title + " details", briefing_ids=["ia"], keyword_hits={"ia": ["robot"]})


def test_most_covered_story_is_marked_major_in_the_selection(cfg):
    big = [art(i, f"China proposes rules on how humanoid robots may touch users {i}", OUTLETS[i]) for i in range(7)]
    small = art(10, "Startup unveils warehouse robot arm")
    rows = selection_to_json(rank_briefing(big + [small], cfg.briefing("ia"), cfg, now=NOW))["chosen"]
    assert [r["major"] for r in rows if "humanoid" in r["title"]] == [True]
    assert not next(r for r in rows if r["id"] == "10")["major"]


def test_prompt_tells_the_ai_to_cover_a_major_story():
    a = art(1, "China proposes rules for humanoid robots")
    a.major, a.coverage = True, 7
    assert "SUJET MAJEUR DU JOUR" in article_block(1, a) and "7 médias" in article_block(1, a)
    a.major = False
    assert "SUJET MAJEUR" not in article_block(1, a) and "Couverture" in article_block(1, a)


def test_warning_when_a_major_story_is_missing(cfg):
    major, other = art(1, "China proposes rules for humanoid robots"), art(2, "US Air Force deploys Digit robot")
    major.major, major.coverage = True, 7
    text = "## 🔎 Analyse\n### ▶ Robots\n**Faits :** L'US Air Force déploie Digit [2]."
    checks = {c.name: c for c in validate(text, cfg, cfg.briefing("ia"), [major, other])}
    assert checks["sujets majeurs"].status == "warn" and "humanoid" in checks["sujets majeurs"].items[0]
    ok = {c.name: c for c in validate(text.replace("[2]", "[1, 2]"), cfg, cfg.briefing("ia"), [major, other])}
    assert ok["sujets majeurs"].status == "ok"


def test_topic_quota_counts_only_articles_of_that_topic_alone(cfg):
    from dataclasses import replace
    from briefing.models import Topic
    b = cfg.briefing("geopolitique")
    b = replace(b, required_regions=(), topics=(Topic("Monde", ("Ukraine", "Israel")), Topic("Golfe", ("Iran",))),
                keywords=("Ukraine", "Israel", "Iran"))
    rk = replace(cfg.ranking, top_stories=0)
    c = replace(cfg, ranking=rk, settings=replace(cfg.settings, max_articles_per_briefing=5))
    def g(i, t):
        a = art(i, t, OUTLETS[i % 7]); a.briefing_ids = ["geopolitique"]; return a
    iran = [g(i, t) for i, t in enumerate([
        "Iran and Israel trade strikes near Hormuz tanker lanes", "Israel warns Iran over uranium enrichment levels",
        "Iran parliament debates Israel sanctions bill", "Israel intercepts Iran drones above Golan heights",
        "Iran foreign minister meets Israel critics in Doha", "Israel election shaped by Iran deterrence debate"])]
    world = [g(10, "Ukraine receives long-range missiles from Britain"), g(11, "Ukraine grain corridor reopens")]
    pick = lambda bb: [s.article.id for s in rank_briefing(iran + world, bb, c, now=NOW).chosen]
    assert not {"10", "11"} & set(pick(b))                                  # crowded out: Iran+Israel count as « Monde »
    quota = replace(b, topics=(Topic("Monde", ("Ukraine", "Israel"), 2), Topic("Golfe", ("Iran",))))
    assert {"10", "11"} <= set(pick(quota))                                # 2 places for world-only stories
