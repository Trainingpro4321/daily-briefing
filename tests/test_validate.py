"""Review finding 4: the title-only check must catch details that a headline cannot support."""
from datetime import datetime, timezone
from pathlib import Path

import pytest

from briefing.config import load_config
from briefing.models import Article
from briefing.validate import name_in_titles, proper_nouns, validate

NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def cfg():
    return load_config(Path(__file__).resolve().parent.parent / "config.toml")


def title_only(title, source="Robot News"):
    return Article(id="1", title=title, url="https://x.com/1", source=source, region="western",
                   affiliation="independent", language="en", tier=2, published=NOW)


def check(cfg, text, arts):
    return {c.name: c for c in validate(text, cfg, cfg.briefing("ia"), arts)}["titres seuls"]


def test_invented_figure_from_a_headline_is_a_failure(cfg):
    # Used to be reported only as a warning by the « chiffres sourcés » check
    arts = [title_only("Volvo tests humanoid robots in car manufacturing")]
    c = check(cfg, "Volvo teste 40 robots humanoïdes dans ses usines [1].", arts)
    assert c.status == "fail" and "40" in c.items[0]


def test_invented_place_from_a_headline_is_flagged(cfg):
    arts = [title_only("Volvo tests humanoid robots in car manufacturing")]
    c = check(cfg, "Volvo teste des robots humanoïdes dans son usine de Göteborg [1].", arts)
    assert c.status == "warn" and "Göteborg" in c.items[0]


def test_faithful_sentence_and_translated_names_pass(cfg):
    arts = [title_only("China tightens export controls on robots, Beijing says")]
    c = check(cfg, "La Chine durcit ses contrôles à l'exportation sur les robots [1].", arts)
    assert c.status == "ok"


def test_outlet_name_is_not_an_invented_detail(cfg):
    arts = [title_only("Volvo tests humanoid robots", source="Automotive News")]
    c = check(cfg, "Selon Automotive News, Volvo teste des robots humanoïdes [1].", arts)
    assert c.status == "ok"


def test_real_false_alarms_from_1_december_are_not_failures(cfg):
    arts = [title_only("Department of Drinking Water Signs MoU to Skill 1 Lakh Youth under Jal Jeevan Mission 2.0")]
    c = check(cfg, "En Inde, le Jal Jeevan Mission 2.0 prévoit de former 1 Lakh (100 000) jeunes [1].", arts)
    assert c.status != "fail"                                     # conversion in brackets, India = Inde
    arts = [title_only("Brain-computer interface helps ALS patient speak")]
    assert check(cfg, "Une interface BCI aide un patient atteint de SLA à parler [1].", arts).status == "ok"


def test_helpers():
    assert proper_nouns("Selon Reuters, Volvo teste à Göteborg [1].") == ["Reuters", "Volvo", "Göteborg"]
    assert name_in_titles("Téhéran", "Tehran says talks are off")
    assert not name_in_titles("Göteborg", "Volvo tests humanoid robots")
