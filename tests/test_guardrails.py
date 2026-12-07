"""Guardrails against invented details (07/12/2026): nothing the articles do not say may reach
the reader, especially when only a headline is known."""
from datetime import datetime, timezone
from pathlib import Path

import pytest

from briefing import factcheck, llm
from briefing.config import load_config
from briefing.llm import LLMResult
from briefing.models import Article
from briefing.prompts import TECHNICAL_RULES, arrange_articles, build_messages
from briefing.validate import name_in_titles, repair, validate

NOW = datetime(2026, 12, 7, tzinfo=timezone.utc)


def art(i, title, text="", summary="", source="Media", region="western"):
    return Article(id=str(i), title=title, url=f"https://x.com/{i}", source=source, region=region,
                   affiliation="independent", language="en", tier=1, published=NOW,
                   summary=summary, full_text=text)


@pytest.fixture(scope="module")
def cfg():
    return load_config(Path(__file__).resolve().parent.parent / "config.toml")


def removed(text, arts):
    new, fixes = repair(text, arts)
    return new, (fixes.items if fixes else [])


# ---- layer 1: what the AI receives ------------------------------------------------------

def test_headlines_come_after_articles_with_text_and_are_capped(cfg):
    arts = [art(1, "T1"), art(2, "T2", text="word " * 100), art(3, "T3"), art(4, "T4", summary="s"),
            art(5, "T5")]
    out, dropped = arrange_articles(arts, 2, None)
    assert [a.id for a in out] == ["2", "4", "1", "3"] and dropped == 1


def test_headline_beyond_cap_kept_when_only_voice_of_a_required_region(cfg):
    geo = cfg.briefing("geopolitique")
    arts = [art(1, "T1"), art(2, "T2"), art(3, "Moscow says", region="russian")]
    out, dropped = arrange_articles(arts, 1, geo)
    assert "3" in [a.id for a in out] and dropped == 1


def test_prompt_has_separate_headline_block_with_list_numbers(cfg):
    arts = [art(1, "Full story", text="word " * 100), art(2, "Bare headline")]
    user = build_messages(cfg, cfg.briefing("espace"), arts, now=NOW)[1]["content"]
    assert "ARTICLES AVEC TEXTE (1" in user and "TITRES À SIGNALER (1)" in user
    assert user.index("[2] Media") > user.index("TITRES À SIGNALER")


# ---- layer 2: the rules -----------------------------------------------------------------

def test_rules_forbid_outside_knowledge_in_fact_lines():
    assert "NE RIEN INVENTER" in TECHNICAL_RULES and "détails non disponibles" in TECHNICAL_RULES


# ---- layer 3: mechanical removal --------------------------------------------------------

HEAD = [art(1, "UK secures new AI safety pledges from developers"),
        art(2, "Port expansion could boost trade, officials say"),
        art(3, "Full", text="The Kenyan government signed a deal worth 300 million dollars with Siemens.")]


def test_invented_figure_on_a_headline_is_removed():
    text = "**Faits :** Le Royaume-Uni obtient des engagements de 16 entreprises [1]. Kenya signe [3]."
    new, notes = removed(text, HEAD)
    assert "16 entreprises" not in new and "Kenya signe [3]" in new
    assert any("chiffre « 16 »" in n for n in notes)


def test_invented_name_on_a_headline_is_removed_but_translation_kept():
    ok = "**Faits :** Le Royaume-Uni obtient de nouveaux engagements de sécurité [1]."
    bad = "**Faits :** Le Royaume-Uni obtient des engagements d'OpenAI et de Google [1]."
    assert removed(ok, HEAD)[0] == ok
    new, notes = removed(bad, HEAD)
    assert "OpenAI" not in new and "**Faits :** détails non disponibles." in new


def test_guess_on_a_headline_removed_in_facts_but_allowed_in_analysis():
    fact = "**Faits :** Le Royaume-Uni obtient des engagements, ce qui pourrait changer la donne [1]."
    analysis = "**Analyse :** Le Royaume-Uni pourrait ainsi peser davantage [1]."
    assert "pourrait" not in removed(fact, HEAD)[0]
    assert removed(analysis, HEAD)[0] == analysis


def test_guess_kept_when_the_headline_itself_is_hedged():
    text = "**Faits :** L'extension du port pourrait stimuler le commerce [2]."
    assert removed(text, HEAD)[0] == text


def test_uncited_fact_with_a_name_is_removed():
    text = "**Faits :** La Tanzanie achète des drones. Le Kenya signe avec Siemens [3]."
    new, notes = removed(text, HEAD)
    assert "Tanzanie" not in new and "Siemens [3]" in new
    assert any("détail sans source" in n for n in notes)


def test_uncited_sentence_covered_by_the_line_citation_is_kept():
    text = "**Faits :** Le Kenya signe avec Siemens. Le contrat vaut 300 millions de dollars [3]."
    assert removed(text, HEAD)[0] == text


def test_essentiel_summing_up_cited_facts_is_kept():
    text = "## 📌 L'essentiel\nLe Kenya signe avec Siemens.\n\n## 🔎 Analyse\n**Faits :** Accord [3]."
    assert removed(text, HEAD)[0] == text


def test_viewpoint_left_empty_says_absent():
    text = "## Lecture croisée\n- **Russe :** Moscou dénonce les engagements de Londres [1]."
    new, _ = removed(text, HEAD)
    assert "- **Russe :** absent des articles du jour." in new


def test_name_matching_is_by_word_start():
    assert not name_in_titles("Inde", "An independent review")
    assert name_in_titles("Inde", "India launches UPI abroad")
    assert not name_in_titles("Inde-Tanzanie", "Tanzania buys patrol boats")
    assert name_in_titles("Nord-Est", "Drones spread across northeast China")
    assert name_in_titles("Kirghizistan", "Kyrgyz bank gets Hong Kong licence")


def test_foreign_name_in_a_cited_full_article_is_a_warning(cfg):
    text = "**Faits :** Le Kenya signe avec Siemens et Huawei [3]."
    checks = {c.name: c for c in validate(text, cfg, cfg.briefing("espace"), HEAD)}
    assert checks["détails sourcés"].status == "warn" and "Huawei" in checks["détails sourcés"].items[0]


# ---- layer 4: the second AI -------------------------------------------------------------

DRAFT = ("**Faits :** Le Kenya signe avec Siemens [3]. Le contrat vaut 300 millions de dollars [3]. "
         "Le Royaume-Uni obtient de nouveaux engagements [1].")


def fake_checker(monkeypatch, answer):
    prompts = []
    def g(messages, models, log=print, **kw):
        prompts.append(messages[0]["content"])
        if isinstance(answer, Exception):
            raise answer
        return LLMResult(answer, "checker")
    monkeypatch.setattr(llm, "generate", g)
    return prompts


@pytest.mark.real_factcheck
def test_sentence_the_sources_do_not_support_is_removed(monkeypatch, cfg):
    prompts = fake_checker(monkeypatch, "A1: OUI\nA2: NON — la source ne donne pas ce montant\nA3: OUI")
    new, res = factcheck.fact_check(cfg, DRAFT, HEAD, cfg.models, log=lambda *a: None)
    assert "300 millions" not in new and "Siemens [3]" in new and "engagements [1]" in new
    assert res.status == "warn" and "ce montant" in res.items[0]
    assert "Siemens" in prompts[0] and "TITRE SEUL" in prompts[0]


@pytest.mark.real_factcheck
def test_all_supported_changes_nothing(monkeypatch, cfg):
    fake_checker(monkeypatch, "A1: OUI\nA2: OUI\nA3: OUI")
    new, res = factcheck.fact_check(cfg, DRAFT, HEAD, cfg.models, log=lambda *a: None)
    assert new == DRAFT and res.status == "ok"


@pytest.mark.real_factcheck
@pytest.mark.parametrize("answer", ["Je ne sais pas.", "A1: NON\nA2: NON\nA3: OUI",
                                    llm.LLMError("aucun modèle")])
def test_unreliable_or_failed_checker_keeps_the_text(monkeypatch, cfg, answer):
    fake_checker(monkeypatch, answer)
    new, res = factcheck.fact_check(cfg, DRAFT, HEAD, cfg.models, log=lambda *a: None)
    assert new == DRAFT and res.status == "warn"


def test_produce_runs_the_fact_check_with_another_model(monkeypatch, cfg, tmp_path):
    from briefing import generate as gen
    from test_gate import ARTS, GOOD, fake
    fake(monkeypatch, [GOOD])
    seen = {}
    def fc(cfg_, text, articles, models, log=print):
        seen["models"] = [m.id for m in models]
        return text.replace("Un autre fait [1].", "Un autre fait [1]. "), None
    monkeypatch.setattr(factcheck, "fact_check", fc)
    gen.produce(cfg, cfg.briefing("espace"), ARTS, [], tmp_path, log=lambda *a: None)
    writer = [m.id for m in cfg.models if m.enabled][0]
    assert seen["models"][0] != writer
