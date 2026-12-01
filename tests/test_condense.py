from pathlib import Path

import pytest

from briefing import generate as gen
from briefing.config import load_config
from briefing.llm import LLMResult

LONG = """## 📌 L'essentiel
Résumé du jour avec un fait [1] et un autre [2].

## 🔎 Analyse
### ▶ Sujet A
**Faits :** """ + ("Détail secondaire répété. " * 400) + """ [1]
**Analyse :** Analyse.
**Monde / Afrique :** Impact [2].

## 📡 Signaux faibles
- Un signal [3]."""


@pytest.fixture(scope="module")
def cfg():
    return load_config(Path(__file__).resolve().parent.parent / "config.toml")


def fake_ai(monkeypatch, answer):
    monkeypatch.setattr(gen, "generate", lambda *a, **kw: LLMResult(answer, "test-model"))


def test_condensed_version_accepted(monkeypatch, cfg):
    short = LONG.replace("Détail secondaire répété. " * 400, "Fait principal.")
    fake_ai(monkeypatch, short)
    assert gen.condense(cfg, LONG, log=lambda *a: None) == short


def test_new_citation_is_refused(monkeypatch, cfg):
    short = LONG.replace("Détail secondaire répété. " * 400, "Fait inventé [7].")
    fake_ai(monkeypatch, short)
    assert gen.condense(cfg, LONG, log=lambda *a: None) is None


def test_lost_section_is_refused(monkeypatch, cfg):
    short = LONG.split("## 📡")[0].replace("Détail secondaire répété. " * 400, "Court.")
    fake_ai(monkeypatch, short)
    assert gen.condense(cfg, LONG, log=lambda *a: None) is None


def test_not_shorter_is_refused(monkeypatch, cfg):
    fake_ai(monkeypatch, LONG + " encore")
    assert gen.condense(cfg, LONG, log=lambda *a: None) is None
