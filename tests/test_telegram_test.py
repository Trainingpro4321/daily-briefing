"""`python -m briefing telegram-test` (workflow mode « telegram »): token check + one test message."""
from briefing import deliver


def fake_post(responses, sent):
    def _post(method, payload, timeout=30):
        sent.append((method, payload))
        return dict(responses[method])
    return _post


def test_sends_one_message_per_chat_and_masks_ids(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:SECRET")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "-1001234567890, 987654321")
    monkeypatch.setattr(deliver.time, "sleep", lambda s: None)
    sent, logs = [], []
    monkeypatch.setattr(deliver, "_post", fake_post({
        "getMe": {"ok": True, "_status": 200, "result": {"first_name": "Veille", "username": "veille_bot"}},
        "sendMessage": {"ok": True, "_status": 200}}, sent))
    assert deliver.send_test(logs.append)
    assert [p["chat_id"] for m, p in sent if m == "sendMessage"] == ["-1001234567890", "987654321"]
    out = "\n".join(logs)
    assert "@veille_bot" in out and "…7890" in out
    assert "1234567890" not in out and "SECRET" not in out        # public logs: no full ID, no token


def test_wrong_token_is_explained(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "bad")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    logs = []
    monkeypatch.setattr(deliver, "_post", fake_post({
        "getMe": {"ok": False, "_status": 401, "description": "Unauthorized"}}, []))
    assert not deliver.send_test(logs.append)
    assert "token du bot incorrect" in "\n".join(logs)


def test_unknown_chat_fails_with_hint(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:SECRET")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "555")
    logs = []
    monkeypatch.setattr(deliver, "_post", fake_post({
        "getMe": {"ok": True, "_status": 200, "result": {"username": "veille_bot"}},
        "sendMessage": {"ok": False, "_status": 400, "description": "Bad Request: chat not found"}}, []))
    assert not deliver.send_test(logs.append)
    assert "Démarrer" in "\n".join(logs)


def test_missing_secrets(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    logs = []
    assert not deliver.send_test(logs.append)
    assert "TELEGRAM_BOT_TOKEN manquant" in logs[0]
