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


def test_gemini_list_shaped_error_is_read_and_retried():
    """Gemini can answer `[{"error": {...}}]`: it must read as an HTTP error (retried on 429/503),
    not crash with « 'list' object has no attribute 'get' »."""
    import requests
    from briefing.llm import _error_text, _transient
    r = requests.Response()
    r.status_code = 503
    r._content = b'[{"error": {"code": 503, "message": "The model is overloaded.", "status": "UNAVAILABLE"}}]'
    assert _error_text(r) == "The model is overloaded."
    assert _transient(requests.HTTPError("HTTP 503", response=r))


# ---- reliability fixes (January 2027) --------------------------------------------------------
from dataclasses import replace


@pytest.fixture(autouse=True)
def fresh_quota():
    llm.reset_quota_state()
    yield
    llm.reset_quota_state()


def free(id_):
    return replace(model(id_), model=f"m/{id_}:free")


QUOTA = "Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free model requests per day"


def test_daily_free_quota_skips_every_openrouter_free_model_without_waiting(monkeypatch):
    other = replace(model("gemini"), provider="gemini")
    calls = script(monkeypatch, [err(429, QUOTA), ok(), ok()])
    res, waits = run([free("a"), free("b"), other])
    assert res.model_id == "gemini"
    assert calls == ["m/a:free", "m/gemini"]          # b never called: same exhausted quota
    assert waits == []                                  # no pointless retry waits
    # the next theme in the same run goes straight past the free models
    calls.clear()
    res, _ = run([free("a"), other])
    assert res.model_id == "gemini" and calls == ["m/gemini"]


def test_quota_message_on_a_paid_model_is_an_ordinary_429(monkeypatch):
    calls = script(monkeypatch, [err(429, QUOTA), ok()])
    res, waits = run([model("paid")])
    assert res.model_id == "paid" and len(calls) == 2 and waits


def test_slow_model_gets_no_more_retries_after_its_time_budget(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(llm.time, "monotonic", lambda: clock[0])
    def slow_timeout(url, **kw):
        clock[0] += 300                                  # each try burns 5 minutes
        if kw["json"]["model"] == "m/slow":
            raise requests.Timeout("read timed out")
        return ok()
    monkeypatch.setattr(llm.requests, "post", slow_timeout)
    seen = []
    res = generate([{"role": "user", "content": "x"}], [model("slow"), model("next")],
                   log=lambda *a: None, sleep=lambda s: seen.append(s))
    assert res.model_id == "next"
    assert [a.model_id for a in res.attempts] == ["slow", "slow", "next"]   # 2 tries, not 3


def test_request_options_are_sent_to_openrouter_only():
    m = replace(model("a"), reasoning_max_tokens=6000, provider_sort="price")
    body = llm.request_body(m, [], None)
    assert body["reasoning"] == {"max_tokens": 6000} and body["provider"] == {"sort": "price"}
    g = replace(m, provider="gemini")
    assert "reasoning" not in llm.request_body(g, [], None)
    assert "provider" not in llm.request_body(g, [], None)
    assert "reasoning" not in llm.request_body(model("plain"), [], None)
