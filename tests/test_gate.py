"""Review finding 4: a briefing failing a blocking check must never count as a success."""
from datetime import datetime, timezone
from pathlib import Path

import pytest

from briefing import generate as gen
from briefing.config import load_config
from briefing.llm import LLMResult
from briefing.models import Article

NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)

GOOD = """## 📌 L'essentiel
Fait principal du jour [1].

## 🔎 Analyse
### ▶ Sujet A
**Faits :** Un fait [1].
**Analyse :** Une analyse.
**Monde / Afrique :** Piste : une idée.
### ▶ Sujet B
**Faits :** Un autre fait [1].
**Analyse :** Une analyse.
**Monde / Afrique :** Piste : une idée.
### ▶ Sujet C
**Faits :** Encore un fait [1].
**Analyse :** Une analyse.
**Monde / Afrique :** Piste : une idée.

## 📡 Signaux faibles
- Un signal [1]."""

# A URL written by the AI is blocking and NOT repaired automatically
BAD = GOOD.replace("Fait principal du jour [1].", "Fait principal du jour [1] https://example.com/x.")


@pytest.fixture(scope="module")
def cfg():
    return load_config(Path(__file__).resolve().parent.parent / "config.toml")


ARTS = [Article(id="1", title="Some fact", url="https://x.com/1", source="S", region="western",
                affiliation="independent", language="en", tier=1, published=NOW, full_text="Some fact " * 50)]


def fake(monkeypatch, answers):
    calls = []
    def g(messages, models, log=print, **kw):
        enabled = [m for m in models if m.enabled]
        calls.append(enabled[0].id)
        return LLMResult(answers.pop(0), enabled[0].id)
    monkeypatch.setattr(gen, "generate", g)
    return calls


def test_good_briefing_passes_first_time(monkeypatch, cfg, tmp_path):
    calls = fake(monkeypatch, [GOOD])
    text, res, checks, _, retried = gen.produce(cfg, cfg.briefing("espace"), ARTS, [], tmp_path, log=lambda *a: None)
    assert text == GOOD and not retried and len(calls) == 1


def test_blocking_failure_retries_with_next_model(monkeypatch, cfg, tmp_path):
    calls = fake(monkeypatch, [BAD, GOOD])
    text, res, checks, _, retried = gen.produce(cfg, cfg.briefing("espace"), ARTS, [], tmp_path, log=lambda *a: None)
    first = [m.id for m in cfg.models if m.enabled]
    assert retried and text == GOOD
    assert calls == [first[0], first[1]]                         # second try starts at the NEXT model
    assert (tmp_path / "raw_response_rejected_1.txt").exists()


def test_two_blocking_failures_mean_not_delivered(monkeypatch, cfg, tmp_path):
    fake(monkeypatch, [BAD, BAD])
    with pytest.raises(gen.QualityError) as e:
        gen.produce(cfg, cfg.briefing("espace"), ARTS, [], tmp_path, log=lambda *a: None)
    assert "citations" in str(e.value)


def test_warnings_never_block(monkeypatch, cfg, tmp_path):
    long_good = GOOD.replace("Une analyse.", "Une analyse détaillée. " * 30)    # too long → warning only
    fake(monkeypatch, [long_good, long_good])
    monkeypatch.setattr(gen, "condense", lambda *a, **kw: None)
    text, *_ = gen.produce(cfg, cfg.briefing("espace"), ARTS, [], tmp_path, log=lambda *a: None)
    assert text == long_good


# ---- automatic repairs (3 Dec: citation [30] of 25; 5 Dec: one outlet misnamed) ----------
def test_invalid_citation_is_repaired_not_rejected(monkeypatch, cfg, tmp_path):
    draft = GOOD.replace("Un autre fait [1].", "Un autre fait [1]. Un fait inventé [9].")
    calls = fake(monkeypatch, [draft])
    text, res, checks, _, retried = gen.produce(cfg, cfg.briefing("espace"), ARTS, [], tmp_path, log=lambda *a: None)
    assert not retried and len(calls) == 1
    assert "[9]" not in text and "inventé" not in text and "Un autre fait [1]." in text
    rep = next(c for c in checks if c.name == "réparations")
    assert rep.status == "warn" and any("citation inexistante" in i for i in rep.items)
    assert (tmp_path / "raw_response_before_repair.txt").read_text(encoding="utf-8") == draft


def test_misnamed_outlet_is_corrected(monkeypatch, cfg, tmp_path):
    two = ARTS + [Article(id="2", title="Other fact", url="https://y.com/2", source="BBC", region="western",
                          affiliation="public", language="en", tier=1, published=NOW, full_text="Other fact " * 50)]
    draft = GOOD.replace("Un fait [1].", "Selon BBC [1], un fait.")
    fake(monkeypatch, [draft])
    text, res, checks, _, retried = gen.produce(cfg, cfg.briefing("espace"), two, [], tmp_path, log=lambda *a: None)
    assert not retried and "Selon S [1], un fait." in text
    assert next(c for c in checks if c.name == "attribution").status == "ok"


def test_title_only_remark_removed_but_missing_details_kept():
    from briefing.validate import repair
    text, rep = repair("- Un drone [1] (titre seul, détails non disponibles).\n"
                       "- CGTN [1] attribue, dans un titre seul, les décès à une frappe.\n"
                       "- Une annonce [1] (titre seul) : à suivre.", ARTS)
    assert text == ("- Un drone [1] (détails non disponibles).\n"
                    "- CGTN [1] attribue les décès à une frappe.\n"
                    "- Une annonce [1] : à suivre.")
    assert "titre seul" not in text and rep.items == ["3 mention(s) « titre seul » retirée(s)"]


def test_viewpoint_line_left_empty_says_absent():
    from briefing.validate import repair
    text, _ = repair("- **Russe :** TASS [31] parle d'agression.\n- **Indien :** The Hindu [1] confirme.", ARTS)
    assert text == "- **Russe :** absent des articles du jour.\n- **Indien :** The Hindu [1] confirme."


def test_nothing_to_repair_returns_text_unchanged():
    from briefing.validate import repair
    assert repair(GOOD, ARTS) == (GOOD, None)
