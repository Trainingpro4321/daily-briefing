"""`run`: each briefing isolated, failures → exit code 1, summary always written."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from briefing import generate, pipeline, storage
from briefing import run as run_mod
from briefing.config import load_config
from briefing.llm import LLMError


@pytest.fixture
def cfg():
    return load_config(Path(__file__).resolve().parent.parent / "config.toml")


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "OUTPUT", tmp_path)
    monkeypatch.setattr(storage, "load_articles", lambda date=None: [])
    prep = SimpleNamespace(
        collect=SimpleNamespace(fetches=[SimpleNamespace(ok=True, label="a", error="", via="primary", primary_error=""),
                                         SimpleNamespace(ok=False, label="dead feed", error="HTTP 404", via="primary", primary_error="")],
                                articles=[1, 2, 3]),
        resolve_stats=None, selections=[], skipped={},
        enrich_stats=SimpleNamespace(count=lambda s: 0))
    monkeypatch.setattr(pipeline, "prepare_day", lambda *a, **kw: prep)
    monkeypatch.setattr(generate, "render_outputs", lambda *a, **kw: tmp_path / "index.html")
    return tmp_path


def quiet(*a, **kw):
    pass


def test_one_crashing_briefing_does_not_stop_the_others(cfg, env, monkeypatch):
    def gen(cfg, b, articles, log=None, edition=None):
        if b.id == "ia":
            raise KeyError("unexpected bug")            # not an LLMError: a real crash
        if b.id == "sante":
            raise LLMError("aucun modèle d'IA n'a répondu")
        return {"model": "m", "words": 1200, "checks": {"longueur": "ok", "jargon interne": "warn"}}
    monkeypatch.setattr(generate, "generate_briefing", gen)
    rep = run_mod.run_daily(cfg, list(cfg.briefings), log=quiet)
    status = {b.id: b.status for b in rep.briefings}
    assert status["ia"] == "failed" and status["sante"] == "failed"
    assert sum(1 for s in status.values() if s == "ok") == len(status) - 2   # all the others were produced
    assert rep.exit_code == 1
    ok = next(b for b in rep.briefings if b.id == "espace")
    assert ok.warnings == ["jargon interne"] and ok.words == 1200
    summary = json.loads((env / storage.today() / "run_summary.json").read_text())
    assert summary["exit_code"] == 1 and summary["sources_failed"] == ["dead feed — HTTP 404"]
    assert "KeyError" in (env / storage.today() / "run_summary.md").read_text()


def test_all_ok_gives_exit_code_0(cfg, env, monkeypatch):
    monkeypatch.setattr(generate, "generate_briefing", lambda *a, **kw: {"model": "m", "words": 1000})
    rep = run_mod.run_daily(cfg, list(cfg.briefings), log=quiet)
    assert rep.exit_code == 0 and all(b.delivered == "skipped" for b in rep.briefings)


def test_preparation_failure_fails_every_briefing(cfg, env, monkeypatch):
    def boom(*a, **kw):
        raise OSError("network unreachable")
    monkeypatch.setattr(pipeline, "prepare_day", boom)
    called = []
    monkeypatch.setattr(generate, "generate_briefing", lambda *a, **kw: called.append(1))
    rep = run_mod.run_daily(cfg, list(cfg.briefings), log=quiet)
    assert rep.exit_code == 1 and rep.fatal and not called
    assert all(b.status == "failed" for b in rep.briefings)
    assert (env / storage.today() / "run_summary.md").exists()


def test_send_without_telegram_configuration_is_a_failure(cfg, env, monkeypatch):
    # Asking to send without token/chat ID must never look like a success
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.setattr(generate, "generate_briefing", lambda *a, **kw: {"model": "m", "words": 1000})
    rep = run_mod.run_daily(cfg, list(cfg.briefings), deliver=True, log=quiet)
    assert rep.exit_code == 1 and all(b.delivered == "failed" for b in rep.briefings)


def test_send_failed_briefing_gets_notice_and_run_still_fails(cfg, env, monkeypatch):
    from briefing import deliver
    def gen(cfg, b, articles, log=None, edition=None):
        if b.id == "ia":
            raise LLMError("aucun modèle")
        return {"model": "m", "words": 1000}
    monkeypatch.setattr(generate, "generate_briefing", gen)
    monkeypatch.setattr(deliver, "deliver_day", lambda cfg, bs, arts, log=None: [
        deliver.Delivery(b.id, status="notice" if b.id == "ia" else "sent", messages=1) for b in bs])
    rep = run_mod.run_daily(cfg, list(cfg.briefings), deliver=True, log=quiet)
    by = {b.id: b for b in rep.briefings}
    assert by["ia"].delivered == "notice" and by["espace"].delivered == "sent"
    assert rep.exit_code == 1                       # a notice was sent, but the briefing still failed
