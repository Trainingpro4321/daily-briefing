"""The model chain in config.toml after the December 2026 outages."""
from pathlib import Path

from briefing.config import load_config
from briefing.generate import models_after, side_models

CFG = load_config(Path(__file__).resolve().parents[1] / "config.toml")
BY_ID = {m.id: m for m in CFG.models}


def test_paid_backup_is_ready_but_off_until_the_client_approves():
    paid = BY_ID["nemotron-super-payant"]
    assert paid.enabled is False
    assert not paid.model.endswith(":free") and paid.writing_only and paid.provider_sort == "price"


def test_free_model_first_dead_model_off_gemini_as_second_company():
    enabled = [m.id for m in CFG.models if m.enabled]
    assert enabled[0] == "nemotron-super"
    assert "nemotron-ultra" not in enabled
    assert "gemini-flash-lite" in enabled
    assert all(m.model.endswith(":free") or m.provider != "openrouter" or m.model == "openrouter/free"
               for m in CFG.models if m.enabled), "a paid model is enabled"


def test_thinking_is_capped_on_the_main_model():
    m = BY_ID["nemotron-super"]
    assert 0 < m.reasoning_max_tokens < m.max_output_tokens


def test_writing_only_model_never_used_for_side_steps():
    models = [BY_ID["nemotron-super"], BY_ID["nemotron-super-payant"].__class__(
        **{**BY_ID["nemotron-super-payant"].__dict__, "enabled": True}), BY_ID["gemini-flash-lite"]]
    checker = side_models(models_after(models, "nemotron-super"))
    assert [m.id for m in checker] == ["gemini-flash-lite"]
