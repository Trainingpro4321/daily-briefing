from datetime import datetime, timezone
from pathlib import Path

from briefing.schedule import is_due, main

at = lambda h, m=20: datetime(2026, 12, 1, h, m, tzinfo=timezone.utc)


def test_due_at_the_configured_hour():
    assert is_due(5, at(5), done_today=False)[0]


def test_github_late_start_is_still_sent_within_grace():
    assert is_due(5, at(6), False)[0] and is_due(5, at(7, 55), False)[0]


def test_never_twice_a_day():
    assert not is_due(5, at(6), done_today=True)[0]


def test_too_early_and_too_late():
    assert not is_due(5, at(4), False)[0]
    assert not is_due(5, at(9), False)[0]


def test_writes_github_output(tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    main(["--done-today"])
    assert out.read_text() == "due=false\n"


def test_broken_config_runs_so_the_failure_is_visible(tmp_path, monkeypatch):
    bad = tmp_path / "config.toml"
    bad.write_text("this is = = not toml", encoding="utf-8")
    out = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    main(["--config", str(bad)])
    assert out.read_text() == "due=true\n"


def test_delivery_hour_validated(tmp_path):
    from briefing.config import ConfigError, load_config
    root = Path(__file__).resolve().parent.parent
    text = (root / "config.toml").read_text(encoding="utf-8").replace("[delivery]\nhour_utc = 5", "[delivery]\nhour_utc = 18", 1)
    p = tmp_path / "config.toml"
    p.write_text(text, encoding="utf-8")
    try:
        load_config(p)
        assert False, "18 must be refused (the workflow only wakes up from 00:20 to 12:20 UTC)"
    except ConfigError as e:
        assert "hour_utc" in str(e)
