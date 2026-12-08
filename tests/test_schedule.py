"""Hourly check: which theme editions are due now (send_hours_utc per theme, markers per edition)."""
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

from briefing import editions
from briefing.config import ConfigError, load_config
from briefing.schedule import main

ROOT = Path(__file__).resolve().parent.parent
at = lambda h, m=20: datetime(2026, 12, 1, h, m, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def base():
    return load_config(ROOT / "config.toml")


def with_hours(cfg, **hours):
    """Config with 2 themes: geopolitique (hours given) and ia (default: [delivery] hour_utc = 5)."""
    bs = [replace(cfg.briefing("geopolitique"), send_hours_utc=tuple(hours.get("geopolitique", ()))),
          replace(cfg.briefing("ia"), send_hours_utc=tuple(hours.get("ia", ())))]
    return replace(cfg, briefings=tuple(bs), settings=replace(cfg.settings, delivery_hour_utc=5))


def due_now(cfg, h, m=20, done=()):
    return [s.marker for s in editions.due(cfg, at(h, m), set(done))[0]]


def test_single_edition_at_the_configured_hour(base):
    cfg = with_hours(base)
    assert due_now(cfg, 5) == ["geopolitique@05", "ia@05"]


def test_github_late_start_is_still_sent_within_grace(base):
    cfg = with_hours(base)
    assert due_now(cfg, 6) == due_now(cfg, 7, 55) == ["geopolitique@05", "ia@05"]
    assert due_now(cfg, 4) == due_now(cfg, 8) == []


def test_never_twice(base):
    cfg = with_hours(base)
    assert due_now(cfg, 6, done=["ia@05"]) == ["geopolitique@05"]


def test_three_editions_for_one_theme_one_for_the_other(base):
    cfg = with_hours(base, geopolitique=[5, 11, 17])
    done = ["geopolitique@05", "ia@05"]
    assert due_now(cfg, 11, done=done) == ["geopolitique@11"]
    assert due_now(cfg, 13, done=done) == ["geopolitique@11"]                # grace
    assert due_now(cfg, 17, done=done + ["geopolitique@11"]) == ["geopolitique@17"]
    assert due_now(cfg, 9, done=done) == []


def test_next_edition_takes_over_a_missed_one(base):
    cfg = with_hours(base, geopolitique=[5, 6])
    # 05 never ran; at 06 the 06 edition is due, not the late 05 one
    assert due_now(cfg, 6) == ["geopolitique@06", "ia@05"]


def test_manual_run_takes_the_edition_whose_hour_has_come(base):
    cfg = with_hours(base, geopolitique=[5, 11, 17])
    b = cfg.briefing("geopolitique")
    assert [editions.slot_now(cfg, b, at(h)).hour for h in (3, 5, 12, 23)] == [5, 5, 11, 17]


def test_parse_slots(base):
    cfg = with_hours(base, geopolitique=[5, 11, 17])
    slots = editions.parse_slots("geopolitique@11 ia@05", cfg)
    assert (slots["geopolitique"].number, slots["geopolitique"].total, slots["ia"].total) == (2, 3, 1)


def test_writes_github_output(tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    done = tmp_path / "done"
    cfg = load_config(ROOT / "config.toml")
    done.write_text("\n".join(editions.slots_of(cfg, b)[0].marker for b in cfg.briefings))
    main(["--done", str(done)], now=at(cfg.settings.delivery_hour_utc))
    assert out.read_text() == "due=false\neditions=\n"


def test_legacy_sent_marker_counts_as_first_editions_done(tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    cfg = load_config(ROOT / "config.toml")
    main(["--legacy-sent"], now=at(cfg.settings.delivery_hour_utc))
    assert "due=false" in out.read_text()


def test_broken_config_runs_so_the_failure_is_visible(tmp_path, monkeypatch):
    bad = tmp_path / "config.toml"
    bad.write_text("this is = = not toml", encoding="utf-8")
    out = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    main(["--config", str(bad)])
    assert out.read_text() == "due=true\neditions=\n"


@pytest.mark.parametrize("old,new", [
    ("[delivery]\nhour_utc = 5", "[delivery]\nhour_utc = 24"),
    ('id = "espace"\n', 'id = "espace"\nsend_hours_utc = [5, 25]\n'),
    ('id = "espace"\n', 'id = "espace"\nsend_hours_utc = [5, 5]\n'),
])
def test_hours_validated(tmp_path, old, new):
    text = (ROOT / "config.toml").read_text(encoding="utf-8")
    assert old in text
    p = tmp_path / "config.toml"
    p.write_text(text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ConfigError) as e:
        load_config(p)
    assert "hour" in str(e.value)


def test_archive_plan_keeps_morning_and_updates_apart():
    summary = {"mode": "normal", "briefings": [
        {"id": "geopolitique", "edition_hour": 11, "update": True, "status": "ok", "delivered": "sent"},
        {"id": "ia", "edition_hour": 11, "update": True, "status": "skipped", "delivered": "skipped"},
        {"id": "espace", "edition_hour": 5, "update": False, "status": "failed", "delivered": "failed"},
        {"id": "defense", "edition_hour": 14, "update": True, "status": "failed", "delivered": "skipped"},
    ]}
    assert editions.archive_plan(summary) == [("geopolitique", "geopolitique/maj-11h", "geopolitique@11"),
                                              ("ia", "ia/maj-11h", "ia@11"),
                                              ("espace", "espace", ""),
                                              ("defense", "defense/maj-14h", "defense@14")]
    assert all(m == "" for *_, m in editions.archive_plan({**summary, "mode": "test"}))
