"""Each theme is sent as soon as it is written, and a run stopped by the time limit is resumed
by the next hourly check for the missing themes only (December 2026: slow free AI models made
runs hit the 75-min limit before the single send at the end → nothing delivered, whole day
rewritten 2–3 times)."""
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from briefing import deliver, editions, generate, pipeline, storage
from briefing import run as run_mod
from briefing.config import load_config


@pytest.fixture
def cfg():
    return load_config(Path(__file__).resolve().parent.parent / "config.toml")


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "OUTPUT", tmp_path)
    monkeypatch.setattr(storage, "load_articles", lambda date=None: [])
    prep = SimpleNamespace(collect=SimpleNamespace(fetches=[], articles=[]), resolve_stats=None,
                           selections=[], skipped={}, enrich_stats=SimpleNamespace(count=lambda s: 0))
    monkeypatch.setattr(pipeline, "prepare_day", lambda *a, **kw: prep)
    monkeypatch.setattr(generate, "render_outputs", lambda *a, **kw: tmp_path / "index.html")
    return tmp_path


class Stopped(BaseException):
    """Stands for GitHub stopping the step (time limit): not caught by the run."""


def summary(env):
    return json.loads((env / storage.today() / "run_summary.json").read_text())


def test_each_theme_is_sent_right_after_it_is_written(cfg, env, monkeypatch):
    events = []
    monkeypatch.setattr(generate, "generate_briefing",
                        lambda c, b, *a, **kw: events.append(("write", b.id)) or {"model": "m", "words": 900})
    monkeypatch.setattr(deliver, "deliver_day", lambda c, bs, *a, **kw: [
        events.append(("send", b.id)) or deliver.Delivery(b.id, "sent", 1) for b in bs])
    rep = run_mod.run_daily(cfg, list(cfg.briefings), deliver=True, log=lambda *a: None)
    expected = [e for b in cfg.briefings for e in (("write", b.id), ("send", b.id))]
    assert events == expected and rep.exit_code == 0


def test_stopped_run_keeps_what_was_sent_and_the_retry_writes_only_the_rest(cfg, env, monkeypatch):
    ids = [b.id for b in cfg.briefings]
    sent_ids = []

    def gen(c, b, *a, **kw):
        if b.id == ids[3]:                       # the time limit hits while writing the 4th theme
            raise Stopped()
        return {"model": "m", "words": 900}
    monkeypatch.setattr(generate, "generate_briefing", gen)
    monkeypatch.setattr(deliver, "deliver_day", lambda c, bs, *a, **kw: [
        sent_ids.append(b.id) or deliver.Delivery(b.id, "sent", 1) for b in bs])
    slots = editions.parse_slots(" ".join(f"{i}@05" for i in ids), cfg)
    with pytest.raises(Stopped):
        run_mod.run_daily(cfg, list(cfg.briefings), deliver=True, log=lambda *a: None, slots=slots)

    # the 3 finished themes reached Telegram before the stop
    assert sent_ids == ids[:3]
    # run_summary.json was saved after each theme: the workflow marks exactly those 3 as done
    s = summary(env)
    assert s["mode"] == "normal"
    marks = [m for _, _, m in editions.archive_plan(s) if m]
    assert marks == [f"{i}@05" for i in ids[:3]]
    assert {b["id"]: b["status"] for b in s["briefings"]}[ids[4]] == "pending"

    # next hourly check (06:20, within the grace period): only the 5 missing themes are due
    due, _ = editions.due(cfg, datetime(2026, 12, 30, 6, 20, tzinfo=timezone.utc), set(marks))
    assert [d.briefing_id for d in due] == ids[3:]


def test_telegram_down_for_one_theme_does_not_stop_the_next(cfg, env, monkeypatch):
    monkeypatch.setattr(generate, "generate_briefing", lambda *a, **kw: {"model": "m", "words": 900})

    def send(c, bs, *a, **kw):
        if bs[0].id == "espace":
            raise deliver.TelegramError("HTTP 502")
        return [deliver.Delivery(b.id, "sent", 1) for b in bs]
    monkeypatch.setattr(deliver, "deliver_day", send)
    rep = run_mod.run_daily(cfg, list(cfg.briefings), deliver=True, log=lambda *a: None)
    by = {b.id: b.delivered for b in rep.briefings}
    assert by["espace"] == "failed" and sum(v == "sent" for v in by.values()) == len(by) - 1
    assert rep.exit_code == 1                    # not delivered → no marker → retried next hour
    assert "espace@05" not in [m for _, _, m in editions.archive_plan(summary(env))]


def test_workflow_step_stops_before_the_job_so_markers_are_saved():
    wf = (Path(__file__).resolve().parent.parent / ".github/workflows/daily-briefing.yml").read_text()
    step = wf[wf.index("- name: Veille\n"):wf.index("- name: Résumé sur la page du run")]
    job = int(wf.split("name: Veille du jour")[1].split("timeout-minutes:")[1].split()[0])
    assert int(step.split("timeout-minutes:")[1].split()[0]) <= job - 10
