import pytest
import requests

from briefing import llm
from briefing.llm import LLMError, generate
from briefing.models import ModelConfig

GOOD = "Voici une synthèse détaillée de l'actualité du jour, avec des faits et des sources [1]."


def model(id_, enabled=True, env="TEST_KEY"):
    return ModelConfig(id=id_, provider="openrouter", base_url="https://api.test/v1", model=f"m/{id_}",
                       api_key_env=env, max_output_tokens=500, temperature=0.3, enabled=enabled)


class Resp:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body or {}, headers or {}
        self.text = str(body)

    def json(self):
        return self._body


def ok(text=GOOD):
    return Resp(200, {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                      "usage": {"prompt_tokens": 100, "completion_tokens": 20}})


def err(status, msg="boom", headers=None):
    return Resp(status, {"error": {"message": msg}}, headers)


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("TEST_KEY", "sk-test")


def script(monkeypatch, responses):
    """Make requests.post return the given responses in order; record calls."""
    calls = []
    def fake_post(url, **kw):
        calls.append(kw["json"]["model"])
        r = responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr(llm.requests, "post", fake_post)
    return calls


def run(models):
    waits = []
    return generate([{"role": "user", "content": "x"}], models, log=lambda *a: None,
                    sleep=waits.append), waits


def test_first_model_answers(monkeypatch):
    calls = script(monkeypatch, [ok()])
    res, waits = run([model("a"), model("b")])
    assert res.model_id == "a" and res.text == GOOD and calls == ["m/a"] and waits == []
    assert res.prompt_tokens == 100


def test_retry_on_429_then_success_honours_retry_after(monkeypatch):
    calls = script(monkeypatch, [err(429, headers={"Retry-After": "7"}), ok()])
    res, waits = run([model("a")])
    assert res.model_id == "a" and calls == ["m/a", "m/a"] and waits == [7.0]


def test_withdrawn_model_skipped_without_retry(monkeypatch):
    calls = script(monkeypatch, [err(404, "No endpoints found for m/a"), ok()])
    res, waits = run([model("a"), model("b")])
    assert res.model_id == "b" and calls == ["m/a", "m/b"] and waits == []


def test_timeouts_exhaust_retries_then_next_model(monkeypatch):
    calls = script(monkeypatch, [requests.Timeout(), requests.Timeout(), requests.Timeout(), ok()])
    res, waits = run([model("a"), model("b")])
    assert res.model_id == "b" and calls == ["m/a"] * 3 + ["m/b"]
    assert waits == list(llm.BACKOFF_S)


def test_empty_answer_is_a_failure(monkeypatch):
    script(monkeypatch, [ok(""), ok(""), ok(""), ok()])
    res, _ = run([model("a"), model("b")])
    assert res.model_id == "b"


def test_truncated_answer_is_never_accepted(monkeypatch):
    # Review finding 4: a briefing cut off by the token limit used to be accepted
    cut = Resp(200, {"choices": [{"message": {"content": GOOD + " Et la suite du sujet"},
                                  "finish_reason": "length"}]})
    calls = script(monkeypatch, [cut, cut, cut, ok()])
    res, _ = run([model("a"), model("b")])
    assert res.model_id == "b" and calls == ["m/a"] * 3 + ["m/b"]


def test_disabled_models_and_missing_key(monkeypatch):
    calls = script(monkeypatch, [ok()])
    res, _ = run([model("off", enabled=False), model("nokey", env="ABSENT_KEY"), model("c")])
    assert res.model_id == "c" and calls == ["m/c"]       # no request sent without a key


def test_all_fail_raises_with_summary(monkeypatch):
    script(monkeypatch, [err(401, "invalid key"), err(404, "no endpoints")])
    with pytest.raises(LLMError) as e:
        run([model("a"), model("b")])
    assert "a" in str(e.value) and "b" in str(e.value)


def test_error_body_with_status_200(monkeypatch):
    script(monkeypatch, [Resp(200, {"error": {"message": "provider down"}}), ok()])
    res, _ = run([model("a"), model("b")])
    assert res.model_id == "b"


def test_key_never_in_error_messages(monkeypatch):
    monkeypatch.setenv("TEST_KEY", "sk-secret-123")
    script(monkeypatch, [err(401, "bad"), err(401, "bad")])
    with pytest.raises(LLMError) as e:
        run([model("a"), model("b")])
    assert "sk-secret-123" not in str(e.value)
