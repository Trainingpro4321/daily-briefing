"""Second review: quiet-day notices, hard length limit, stale result files."""
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from briefing import generate as gen
from briefing import storage
from briefing.config import load_config
from briefing.llm import LLMError, LLMResult
from briefing.validate import validate

NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def cfg():
    return load_config(Path(__file__).resolve().parent.parent / "config.toml")


def fake(monkeypatch, answers):
    def g(messages, models, log=print, **kw):
        if not answers:
            raise LLMError("no more answers")
        return LLMResult(answers.pop(0), [m for m in models if m.enabled][0].id)
    monkeypatch.setattr(gen, "generate", g)


# ---- 3. quiet-day notice ------------------------------------------------------
QUIET = "L'actualité du jour est trop pauvre sur ce thème pour justifier une analyse."


def test_quiet_notice_passes_every_check(cfg):
    for bid in ("espace", "geopolitique"):          # incl. the viewpoints section requirement
        bad = [c for c in validate(QUIET, cfg, cfg.briefing(bid), []) if c.status == "fail"]
        assert bad == [], (bid, bad)


def test_quiet_notice_is_delivered_without_retry(monkeypatch, cfg, tmp_path):
    fake(monkeypatch, [QUIET])
    text, _, _, _, retried = gen.produce(cfg, cfg.briefing("geopolitique"), [], [], tmp_path, log=lambda *a: None)
    assert text == QUIET and not retried


# ---- 4. hard length limit --------------------------------------------------------
def story(n, words):
    return (f"### ▶ Sujet {n}\n**Faits :** " + "le fait de la journée " * (words // 5) + "[1].\n"
            "**Analyse :** Analyse.\n"
            "**Monde / Afrique :** Piste : idée.\n")


def briefing_with(n_stories, words_each):
    return ("## 📌 L'essentiel\nRésumé [1].\n\n## 🔎 Analyse\n"
            + "".join(story(i, words_each) for i in range(1, n_stories + 1))
            + "Sans actualité notable aujourd'hui : Nanobiologie.\n\n## 📡 Signaux faibles\n- Signal [1].")


def test_trim_removes_last_stories_and_keeps_the_no_news_line():
    text = briefing_with(6, 380)                                   # ≈ 2 300 words
    out = gen.trim_to_max(text, 1500)
    assert len(out.split()) <= 1500
    assert "Sujet 1" in out and "Sujet 3" in out and "Sujet 6" not in out
    assert "Sans actualité notable aujourd'hui : Nanobiologie." in out
    assert "## 📡 Signaux faibles" in out


def test_trim_never_goes_below_three_stories():
    out = gen.trim_to_max(briefing_with(3, 700), 1500)
    assert out.count("### ▶") == 3                                 # still too long → the check will fail


def test_too_long_is_blocking(cfg):
    from briefing.models import Article
    a = Article(id="1", title="T", url="https://x/1", source="S", region="western", affiliation="independent",
                language="en", tier=1, published=NOW, full_text="mot " * 100)
    c = {x.name: x for x in validate(briefing_with(3, 900), cfg, cfg.briefing("espace"), [a])}
    assert c["longueur"].status == "fail" and "longueur" in gen.BLOCKING_CHECKS


def test_2514_word_answer_is_never_delivered_as_is(monkeypatch, cfg, tmp_path):
    from briefing.models import Article
    a = Article(id="1", title="T", url="https://x/1", source="S", region="western", affiliation="independent",
                language="en", tier=1, published=NOW, full_text="mot " * 100)
    fake(monkeypatch, [briefing_with(6, 410), briefing_with(6, 410)])     # ≈ 2 514 words, twice
    monkeypatch.setattr(gen, "condense", lambda *a, **kw: None)         # shortening fails
    text, *_ = gen.produce(cfg, cfg.briefing("espace"), [a], [], tmp_path, log=lambda *a: None)
    assert len(text.split()) <= cfg.settings.max_words                 # trimmed, not delivered long


# ---- 5. no stale results after a failure ----------------------------------------
def test_failed_generation_removes_previous_results(monkeypatch, cfg, tmp_path):
    monkeypatch.setattr(storage, "OUTPUT", tmp_path)
    d = tmp_path / "2026-12-01" / "espace"
    d.mkdir(parents=True)
    (d / "selected.json").write_text(json.dumps({"chosen": [], "missing_regions": []}))
    for f in ("briefing.md", "checks.json", "raw_response.txt"):
        (d / f).write_text("ancienne version")
    fake(monkeypatch, [])                                              # every model fails
    with pytest.raises(LLMError):
        gen.generate_briefing(cfg, cfg.briefing("espace"), [], log=lambda *a: None, date="2026-12-01")
    assert not any((d / f).exists() for f in ("briefing.md", "checks.json", "raw_response.txt"))
    assert json.loads((d / "generation.json").read_text())["status"] == "failed"
