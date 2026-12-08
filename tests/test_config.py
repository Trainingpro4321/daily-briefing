from pathlib import Path

import pytest

from briefing.config import ConfigError, load_config

REAL = Path(__file__).resolve().parent.parent / "config.toml"


def write_variant(tmp_path, old, new):
    text = REAL.read_text(encoding="utf-8")
    assert old in text, f"test setup: {old!r} not found in config.toml"
    path = tmp_path / "config.toml"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    return path


def errors_for(path):
    with pytest.raises(ConfigError) as exc:
        load_config(path)
    return "\n".join(exc.value.errors)


def test_real_config_is_valid():
    cfg = load_config(REAL)
    assert len(cfg.briefings) == 8
    assert [b.id for b in cfg.briefings][:2] == ["geopolitique", "monde"]     # client order: geopolitics first
    geo = cfg.briefing("geopolitique")
    assert "iranian" in geo.required_regions
    assert all(f.id in cfg.feeds for f in geo.feeds)
    assert any(m.enabled for m in cfg.models)


def test_unknown_feed_reference_suggests_fix(tmp_path):
    path = write_variant(tmp_path, '"spacenews", "space_com"', '"spacenws", "space_com"')
    msg = errors_for(path)
    assert "spacenws" in msg and "spacenews" in msg  # suggestion offered


def test_invalid_region(tmp_path):
    path = write_variant(tmp_path, 'region = "russian"', 'region = "russia"')
    assert "russia" in errors_for(path)


def test_typo_in_key_is_reported(tmp_path):
    path = write_variant(tmp_path, "keywords = [\n  \"quantum\"", "keywrods = [\n  \"quantum\"")
    assert "keywrods" in errors_for(path)


def test_duplicate_feed_id(tmp_path):
    path = write_variant(tmp_path, 'id = "phys_org_quantum"', 'id = "arxiv_quant_ph"')
    assert "plusieurs fois" in errors_for(path)


def test_syntax_error_is_readable(tmp_path):
    path = write_variant(tmp_path, "lookback_hours = 30", "lookback_hours = = 30")
    assert "syntaxe" in errors_for(path)


def test_all_errors_reported_at_once(tmp_path):
    path = write_variant(tmp_path, 'region = "russian"', 'region = "russia"')
    text = path.read_text(encoding="utf-8").replace('tier = 1\nkind = "general"', 'tier = 7\nkind = "general"', 1)
    path.write_text(text, encoding="utf-8")
    msg = errors_for(path)
    assert "russia" in msg and "tier" in msg
