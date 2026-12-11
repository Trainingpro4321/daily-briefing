"""« 🎯 Recommandations » at the end of every full briefing: key recommendations to a leader for
their strategy and decision-making (client request, 11/12/2026)."""
from datetime import datetime, timezone
from pathlib import Path

import pytest

from briefing import editions
from briefing.config import load_config
from briefing.factcheck import claims_of
from briefing.generate import theme_config
from briefing.models import Article
from briefing.prompts import build_messages
from briefing.validate import line_kinds, repair, validate

NOW = datetime(2026, 12, 11, 5, 0, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def cfg():
    return load_config(Path(__file__).resolve().parent.parent / "config.toml")


def art(i, title, text="", bid="defense", summary=None):
    return Article(id=str(i), title=title, url=f"https://x.com/{i}", source=f"M{i}", region="western",
                   affiliation="independent", language="en", tier=1, published=NOW, summary=title if summary is None else summary,
                   full_text=text, briefing_ids=[bid], keyword_hits={bid: ["x"]})


def briefing(reco: str = "", n_stories: int = 3) -> str:
    text = ("## 📌 L'essentiel\nLes drones redessinent la défense aérienne [1].\n\n## 🔎 Analyse\n"
            + "".join(f"### ▶ Sujet {k}\n**Faits :** Les drones se multiplient [1].\n"
                      f"**Analyse :** Cela change les doctrines.\n**Monde / Afrique :** Piste : former.\n"
                      for k in range(1, n_stories + 1))
            + "\n## 📡 Signaux faibles\n- Un signal à suivre [1].")
    return text + (f"\n\n## 🎯 Recommandations\n{reco}" if reco else "")


RECO = ("- **Court terme :** Prioriser la protection des sites énergétiques face aux drones — le risque "
        "grandit [1]. *À revoir si* : les attaques cessent.\n"
        "- **Moyen terme :** Négocier des partenariats de défense aérienne avec des pays déjà équipés — "
        "opportunité de mutualiser les coûts [1]. *À revoir si* : les prix baissent fortement.\n"
        "- **Long terme :** Investir dans la formation d'ingénieurs en guerre électronique — réduire la "
        "dépendance extérieure [1]. *À revoir si* : un accord régional prend le relais.")


def structure(cfg, text, bid="defense"):
    b = cfg.briefing(bid)
    checks = validate(text, theme_config(cfg, b), b, [art(1, "Drones multiply", "Drones multiply.")])
    return {c.name: c for c in checks}["structure"]


def test_every_theme_prompt_asks_for_recommendations_last(cfg):
    for b in cfg.briefings:
        system = build_messages(theme_config(cfg, b), b, [art(1, "x", bid=b.id)], [], NOW)[0]["content"]
        assert "## 🎯 Recommandations" in system, b.id
        assert system.index("## 📡 Signaux faibles") < system.index("## 🎯 Recommandations"), b.id
        assert "recommandations" in system.split("RÈGLES TECHNIQUES")[1], b.id      # in the length budget
        assert "dirigeant" in system and "À revoir si" in system, b.id              # a leader's decisions


def test_updates_have_no_recommendations(cfg):
    b = cfg.briefing("ia")
    upd = editions.Edition(editions.Slot("ia", 11, 2, 3), update=True, since=NOW, since_label="05h00")
    system = build_messages(cfg, b, [art(1, "x", bid="ia")], [], NOW, update=upd)[0]["content"]
    assert "pas de « Recommandations »" in system


def test_structure_counts_recommendations(cfg):
    st = structure(cfg, briefing(RECO))
    assert st.status == "ok" and "3 recommandation(s)" in st.detail


def test_missing_or_too_many_recommendations_is_only_a_warning(cfg):
    st = structure(cfg, briefing())
    assert st.status == "warn" and "recommandations absentes" in st.detail       # never a rewrite
    st = structure(cfg, briefing(RECO + "\n" + RECO))
    assert st.status == "warn" and "6 recommandation(s)" in st.detail


def test_short_theme_with_two_recommendations_is_fine(cfg):
    two = "\n".join(RECO.splitlines()[:2])
    assert structure(cfg, briefing(two, n_stories=2), "developpement").status == "ok"


def test_recommendations_are_advice_not_facts():
    kinds = dict(line_kinds(briefing(RECO)))
    for line in RECO.splitlines():
        assert kinds[line] == "analysis"                       # « Court terme » is not a fact rubric
    assert kinds["**Faits :** Les drones se multiplient [1]."] == "fact"
    # the fact check (a second AI) only reads facts: it never strikes out a recommendation
    claims = [s for s, _ in claims_of(briefing(RECO), 1)]
    assert claims and not any("Prioriser" in s or "Investir" in s for s in claims)


def test_a_recommendation_still_cannot_add_details_to_a_headline():
    """Headline-only source: a recommendation may not add a figure that is not in the title."""
    text = briefing("- **Court terme :** Protéger 40 sites sensibles face aux drones [1]. *À revoir si* : calme.\n" + RECO)
    fixed, note = repair(text, [art(1, "Drones multiply", summary="")])     # title only
    assert "40 sites" not in fixed and note is not None
    assert "Négocier des partenariats" in fixed


def test_watching_is_not_a_decision_and_each_point_needs_a_revision_signal(cfg):
    watch = "- **Long terme :** Surveiller la diffusion des brouilleurs en Afrique [1]."
    st = structure(cfg, briefing("\n".join(RECO.splitlines()[:2]) + "\n" + watch))
    assert st.status == "warn" and "défaut(s) dans les recommandations" in st.detail
    assert any("surveiller" in i for i in st.items)
    assert any("À revoir si" in i for i in st.items)                   # the watch point has no condition
    no_label = "- Réorienter le budget vers la défense aérienne [1]. *À revoir si* : la menace baisse."
    st = structure(cfg, briefing("\n".join(RECO.splitlines()[:2]) + "\n" + no_label))
    assert any("sans horizon" in i for i in st.items)
