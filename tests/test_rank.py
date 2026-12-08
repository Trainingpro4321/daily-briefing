from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from briefing.config import load_config
from briefing.keywords import KeywordMatcher
from briefing.models import Article
from briefing.rank import StoryIndex, rank_briefing, score_pool, story_tokens

NOW = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def cfg():
    return load_config(Path(__file__).resolve().parent.parent / "config.toml")


_n = 0


def art(title, source="Outlet", region="western", tier=2, hours=2, briefing="espace",
        feed_id="google_news", summary="", covered=()):
    global _n
    _n += 1
    return Article(id=str(_n), title=title, url=f"https://x.com/{_n}", source=source, region=region,
                   affiliation="independent", language="en", tier=tier,
                   published=NOW - timedelta(hours=hours), summary=summary, feed_id=feed_id,
                   from_search=feed_id == "google_news", briefing_ids=[briefing],
                   also_covered_by=list(covered))


# ---- keywords: compound ------------------------------------------------------
def test_compound_keyword_needs_both_parts():
    m = KeywordMatcher(("China & agricultur*",))
    assert m.matches("China boosts agricultural drones")
    assert not m.matches("Agricultural drones in Kenya")
    assert not m.matches("China builds a port")


# ---- story similarity ----------------------------------------------------------
def test_story_similarity_paraphrases():
    titles = [
        "SpaceX says report Iran used Starlink to attack US forces is false",
        "SpaceX rejects Starlink claims in Iran attacks",
        "SpaceX launches 24 satellites from Florida",
        "Astronomers find ancient galaxy with Webb",
        "Webb telescope reveals primitive galaxies",
        "NASA budget cut proposed",
    ]
    idx = StoryIndex(titles)
    t = [story_tokens(x) for x in titles]
    assert idx.similarity(t[0], t[1]) >= 0.3          # same event, different words
    assert idx.similarity(t[0], t[2]) < 0.3           # both SpaceX, different events
    assert idx.similarity(t[3], t[5]) == 0.0


# ---- scoring -----------------------------------------------------------------
def test_keyword_in_title_beats_no_keyword(cfg):
    on = art("SpaceX Starship launch succeeds")
    off = art("Horoscope for Monday")
    ranked = score_pool([off, on], cfg.briefing("espace"), cfg, now=NOW)
    assert ranked[0].article is on
    assert ranked[-1].detail.relevance == cfg.ranking.no_keyword_factor


def test_coverage_and_quality_raise_score(cfg):
    a = art("SpaceX Starship launch succeeds", tier=1, covered=("Reuters", "AP"))
    b = art("Starship flight test data released", tier=3)
    ranked = score_pool([b, a], cfg.briefing("espace"), cfg, now=NOW)
    assert ranked[0].article is a


def test_junk_word_penalised(cfg):
    good = art("Starlink expands in Kenya")
    junk = art("Starlink stocks to buy now")
    ranked = score_pool([junk, good], cfg.briefing("espace"), cfg, now=NOW)
    assert ranked[0].article is good and ranked[1].detail.junk == cfg.ranking.junk_factor


def test_readable_copy_beats_title_only_copy_of_same_story(cfg):
    google = art("UBTech unveils Walker S3 humanoid robot", source="Blog")   # Google link, no summary
    google.url = "https://news.google.com/rss/articles/CBMi1"
    feed = art("UBTech unveils Walker S3 humanoid robot with 8-hour battery", source="TechNode",
               feed_id="technode", summary="UBTech said on Monday…", briefing="ia")
    google.briefing_ids = ["ia"]
    ranked = score_pool([google, feed], cfg.briefing("ia"), cfg, now=NOW)
    assert ranked[0].article is feed
    assert ranked[1].detail.access == cfg.ranking.title_only_factor
    sel = rank_briefing([google, feed], cfg.briefing("ia"), cfg)
    assert [s.article.source for s in sel.chosen] == ["TechNode"]    # same story: only the readable copy


def test_specialised_feed_bonus(cfg):
    feed = art("New result on rotation curves", feed_id="spacenews")   # no keyword, specialised feed
    ranked = score_pool([feed], cfg.briefing("espace"), cfg, now=NOW)
    assert ranked[0].detail.relevance == cfg.ranking.specialised_feed_bonus


# ---- selection ---------------------------------------------------------------
def test_cap_per_source(cfg):
    cap = cfg.settings.max_per_source
    arts = [art(f"Starship launch number {i} {w}", source="Space.com")
            for i, w in enumerate(["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf"])]
    sel = rank_briefing(arts, cfg.briefing("espace"), cfg)
    assert sum(1 for s in sel.chosen if s.article.source == "Space.com") == cap


def test_same_story_not_repeated(cfg):
    arts = [
        art("SpaceX says report Iran used Starlink to attack US forces is false", source="A"),
        art("SpaceX rejects Starlink claims in Iran attacks", source="B"),
        art("JWST finds galaxy with record low oxygen", source="C"),
    ]
    sel = rank_briefing(arts, cfg.briefing("espace"), cfg)
    assert {s.article.source for s in sel.chosen} == {"A", "C"} or \
           {s.article.source for s in sel.chosen} == {"B", "C"}


def test_viewpoints_allow_same_story_from_new_region(cfg):
    arts = [
        art("Iran rejects US demands on Hormuz talks", source="BBC", region="western", briefing="geopolitique"),
        art("Iran rejects US demands in Hormuz talks, says FM", source="IRNA", region="iranian",
            briefing="geopolitique"),
        art("Iran rejects US demands over Hormuz talks", source="Guardian", region="western",
            briefing="geopolitique"),
    ]
    sel = rank_briefing(arts, cfg.briefing("geopolitique"), cfg)
    sources = {s.article.source for s in sel.chosen}
    assert "IRNA" in sources and len(sel.chosen) == 2   # second western copy dropped


def test_region_quota_and_missing_regions(cfg):
    arts = [art(f"Iran Gulf talks update {w}", source=f"W{i}", region="western", tier=1,
                briefing="geopolitique", covered=("x", "y"))
            for i, w in enumerate(["alpha", "bravo", "charlie", "delta", "echo"])]
    weak = art("Russia comments on Iran nuclear talks", source="TASS", region="russian", tier=3, hours=28,
               briefing="geopolitique")
    sel = rank_briefing(arts + [weak], cfg.briefing("geopolitique"), cfg)
    assert any(s.article.source == "TASS" and s.reason.startswith("quota") for s in sel.chosen)
    assert "iranian" in sel.missing_regions and "russian" not in sel.missing_regions


def _multi(title, source, briefings, region="western"):
    a = art(title, source=source, region=region, briefing=briefings[0])
    a.briefing_ids = list(briefings)
    return a


def test_shared_story_kept_where_it_fits_best_and_other_refills(cfg):
    from briefing.rank import resolve_shared_stories
    pqc = _multi("Anthropic research weakens post-quantum lattice cryptography standards", "Al Jazeera",
                 ["quantique", "ia"])
    ia_other = art("OpenAI pauses frontier model training for AI safety", source="TechCrunch", briefing="ia")
    q_other = art("Riverlane qLDPC codes for superconducting qubits", source="QCR", briefing="quantique")
    pool = [pqc, ia_other, q_other]
    sels = [rank_briefing(pool, cfg.briefing(b), cfg) for b in ("quantique", "ia")]
    assert all(pqc in [s.article for s in sel.chosen] for sel in sels)          # duplicate before
    sels = resolve_shared_stories(cfg, pool, sels)
    q, ia = sels
    assert pqc in [s.article for s in q.chosen]                                  # fits quantum best
    assert pqc not in [s.article for s in ia.chosen]
    assert ia_other in [s.article for s in ia.chosen]                            # ia still has its own story
    assert list(ia.given_away.values()) == ["quantique"]


def test_paraphrased_shared_story_also_removed(cfg):
    from briefing.rank import resolve_shared_stories
    a = art("Anthropic algorithm could theoretically break post-quantum encryption", source="A", briefing="quantique")
    b = art("Anthropic unveils algorithm that could break post-quantum encryption", source="B", briefing="ia")
    sels = resolve_shared_stories(cfg, [a, b], [rank_briefing([a, b], cfg.briefing(x), cfg)
                                                for x in ("quantique", "ia")])
    total = sum(len(s.chosen) for s in sels)
    assert total == 1                                                            # one copy across briefings


def test_geopolitics_may_share_a_story(cfg):
    from briefing.rank import resolve_shared_stories
    s = _multi("Iran used Starlink against US forces, SpaceX denies report", "Asharq Al-Awsat",
               ["espace", "geopolitique"], region="arab_gulf")
    sels = resolve_shared_stories(cfg, [s], [rank_briefing([s], cfg.briefing(x), cfg)
                                             for x in ("espace", "geopolitique")])
    assert all(s in [x.article for x in sel.chosen] for sel in sels)


def test_dedupe_can_be_switched_off(cfg):
    from dataclasses import replace
    from briefing.rank import resolve_shared_stories
    off = replace(cfg, ranking=replace(cfg.ranking, cross_briefing_dedupe=False))
    pqc = _multi("Anthropic research weakens post-quantum lattice cryptography", "X", ["quantique", "ia"])
    sels = resolve_shared_stories(off, [pqc], [rank_briefing([pqc], off.briefing(b), off) for b in ("quantique", "ia")])
    assert all(pqc in [x.article for x in sel.chosen] for sel in sels)


def test_min_score_leaves_slow_day_short(cfg):
    arts = [art("Horoscope for Monday"), art("Celebrity news roundup")]
    sel = rank_briefing(arts, cfg.briefing("espace"), cfg)
    assert sel.chosen == []


# ---- top news ------------------------------------------------------------------
OUTLETS = ["Reuters", "AP", "BBC", "Le Monde", "Al Jazeera", "The Hindu", "CGTN", "Daily Maverick"]


def big_story(n, briefing="espace", title="Starlink cleared to launch service in India",
              tier=3):
    return [art(f"{title} {w}", source=OUTLETS[i], tier=tier, briefing=briefing)
            for i, w in zip(range(n), ["today", "officially", "now", "finally", "says", "report",
                                       "sources", "update"])]


def test_story_told_by_many_outlets_beats_keyword_stuffed_niche(cfg):
    niche = art("SpaceX Starship Starlink Falcon rocket launch satellite orbit update", tier=2,
                source="Niche Blog")
    big = big_story(6)
    ranked = score_pool([niche] + big, cfg.briefing("espace"), cfg, now=NOW)
    assert ranked[0].article.source != "Niche Blog"
    assert ranked[0].detail.outlets == 6
    assert next(s for s in ranked if s.article is niche).detail.relevance <= cfg.ranking.relevance_cap


def test_top_stories_get_a_place_first_with_their_best_copy(cfg):
    weak = big_story(5, tier=3)
    weak[2].tier = 1                                    # BBC copy: the best of the story
    other = big_story(4, title="Blue Origin New Glenn wins Amazon Kuiper launch contract")
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
             "juliet", "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo",
             "sierra", "tango", "uniform", "victor", "whiskey", "xray", "yankee", "zulu"]
    filler = [art(f"Starship {w} {words[-i - 1]}{i}", source=f"Blog {w}", tier=1)   # 26 small stories
              for i, w in enumerate(words)]
    sel = rank_briefing(weak + other + filler, cfg.briefing("espace"), cfg, now=NOW)
    first = sel.chosen[:2]
    assert all(s.reason.startswith("à la une") for s in first)
    assert first[0].article.source == "BBC" and first[0].article.coverage == 5
    assert "Blue Origin" in first[1].article.title                 # two DIFFERENT stories
    assert sum("Starlink cleared" in s.article.title for s in sel.chosen) == 1


def test_top_stories_need_enough_outlets(cfg):
    small = big_story(2)
    sel = rank_briefing(small, cfg.briefing("espace"), cfg, now=NOW)
    assert not any(s.reason.startswith("à la une") for s in sel.chosen)


def test_topic_exclude_waived_for_a_huge_story_but_not_ads(cfg):
    b = cfg.briefing("quantique")
    crash = [art(f"Bitcoin falls on quantum computing fears {w}", source=OUTLETS[i], briefing="quantique")
             for i, w in zip(range(6), ["a", "b", "c", "d", "e", "f"])]
    lone = art("Bitcoin quantum wallet guide", briefing="quantique")
    ad = [art(f"Quantum stocks to buy now as bitcoin falls on quantum fears {w}", source=OUTLETS[i],
              briefing="quantique") for i, w in zip(range(6), ["g", "h", "i", "j", "k", "l"])]
    ranked = {s.article.id: s for s in score_pool(crash + [lone] + ad, b, cfg, now=NOW)}
    assert ranked[crash[0].id].detail.junk == 1.0                      # 6 outlets: not penalised
    assert ranked[lone.id].detail.junk == cfg.ranking.junk_factor      # alone: still off-topic
    assert ranked[ad[0].id].detail.junk == cfg.ranking.junk_factor     # "stocks to buy": always


def test_prompt_tells_the_ai_how_many_outlets_cover_a_story(cfg):
    from briefing.prompts import article_block
    a = art("Starlink cleared in India")
    a.coverage = 7
    assert "traité aujourd'hui par 7 médias" in article_block(1, a)
    a.coverage = 1
    assert "Couverture" not in article_block(1, a)
