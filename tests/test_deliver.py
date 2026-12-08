import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest

from briefing import deliver, storage
from briefing.config import load_config
from briefing.deliver import LIMIT, TelegramError, build_messages, deliver_day, send_text, visible_len
from briefing.models import Article

NOW = datetime(2026, 12, 1, 6, tzinfo=timezone.utc)
TOKEN = "123456789:SECRET-token-value"


@pytest.fixture
def cfg():
    return load_config(Path(__file__).resolve().parent.parent / "config.toml")


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111, 222")
    monkeypatch.setattr(deliver, "GAP_S", 0)
    monkeypatch.setattr(deliver.time, "sleep", lambda s: None)


ARTS = [Article(id=str(i), title=f"Title {i} & <co>", url=f"https://site{i}.com/a?x=1&y=2", source=f"Media {i}",
                region="western", affiliation="independent", language="en", tier=1, published=NOW)
        for i in range(1, 6)]


def long_briefing(stories=8, sentences=12):
    s = ("La mission a livré des résultats importants pour la recherche orbitale et ses partenaires [1, 2]. "
         "**Les analystes** jugent l'avancée notable, avec des *nuances* [3]. ")
    body = "".join(f"### ▶ Sujet {k}\n**Faits :** {s * sentences}\n**Analyse :** Analyse [4].\n"
                   f"**Monde / Afrique :** Piste : idée [5].\n" for k in range(1, stories + 1))
    return f"## 📌 L'essentiel\nRésumé [1].\n\n## 🔎 Analyse\n{body}\n## 📡 Signaux faibles\n- Un signal [2]."


# ---- formatting & splitting ----------------------------------------------------------
def test_short_briefing_is_one_message_with_header_and_footer(cfg):
    msgs = build_messages(cfg.briefing("espace"), "mardi 1 décembre 2026", long_briefing(1, 1), ARTS)
    assert len(msgs) == 1
    m = msgs[0]
    assert m.startswith("<b>🚀 Espace</b>\n<i>mardi 1 décembre 2026</i>")
    assert "<b>📌 L'essentiel</b>" in m                                  # bold section titles
    assert '<a href="https://site1.com/a?x=1&amp;y=2">Media 1</a>' in m    # clickable media name
    assert "https://" not in to_visible(m)                                 # no raw URL shown
    assert " title=" not in m                                              # Telegram: href only
    assert "Vérifiez les sources" in m and m.rstrip().endswith("</i>")


def to_visible(m):
    return re.sub(r"<[^>]+>", "", m)


def test_long_briefing_split_into_numbered_parts_without_breaking_links(cfg):
    text = long_briefing()
    msgs = build_messages(cfg.briefing("espace"), "mardi 1 décembre 2026", text, ARTS)
    n = len(msgs)
    assert n >= 2
    for k, m in enumerate(msgs, 1):
        assert visible_len(m) <= LIMIT
        assert m.count("<a ") == m.count("</a>")                           # no link cut in two
        assert m.count("<b>") == m.count("</b>") and m.count("<i>") == m.count("</i>")
        if k == 1:
            assert f"(1/{n})" in m
        else:
            assert m.startswith(f"<b>🚀 Espace</b> <i>(suite {k}/{n})</i>")
    assert sum("Vérifiez les sources" in m for m in msgs) == 1 and "Vérifiez" in msgs[-1]
    # nothing lost: every citation link of the original is in some part
    total = sum(m.count("<a ") for m in msgs)
    assert total == len(re.findall(r"\d", "".join(re.findall(r"\[[\d, ]+\]", text))))


def test_one_giant_paragraph_is_split_at_sentences(cfg):
    giant = "## 🔎 Analyse\n" + ("Une phrase factuelle avec une source [1]. " * 400)
    msgs = build_messages(cfg.briefing("espace"), "mardi", giant, ARTS)
    assert len(msgs) >= 3 and all(visible_len(m) <= LIMIT for m in msgs)
    assert all(m.count("<a ") == m.count("</a>") for m in msgs)


# ---- sending ------------------------------------------------------------------------
class R:
    def __init__(self, status, body):
        self.status_code, self._b, self.text = status, body, json.dumps(body)

    def json(self):
        return self._b


def script(monkeypatch, responses):
    sent = []
    def post(url, json=None, timeout=None):
        sent.append((url, json))
        r = responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr(deliver.requests, "post", post)
    return sent


def test_flood_control_is_honoured(monkeypatch):
    sent = script(monkeypatch, [R(429, {"ok": False, "parameters": {"retry_after": 3}}), R(200, {"ok": True})])
    assert send_text("111", "<b>x</b>", log=lambda *a: None) == "html" and len(sent) == 2


def test_parse_error_falls_back_to_plain_text(monkeypatch):
    sent = script(monkeypatch, [R(400, {"ok": False, "description": "Bad Request: can't parse entities"}),
                                R(200, {"ok": True})])
    mode = send_text("111", '<b>Titre</b> [<a href="https://r.com/x">Reuters</a>]', log=lambda *a: None)
    assert mode == "plain"
    second = sent[1][1]
    assert "parse_mode" not in second and second["text"] == "Titre [Reuters (https://r.com/x)]"
    assert second["link_preview_options"] == {"is_disabled": True}


def test_errors_never_contain_the_token(monkeypatch):
    import requests
    script(monkeypatch, [requests.ConnectionError(f"Max retries exceeded with url: /bot{TOKEN}/sendMessage")])
    with pytest.raises(TelegramError) as e:
        send_text("111", "x", log=lambda *a: None)
    assert TOKEN not in str(e.value) and "<TOKEN>" in str(e.value)


def test_blocked_bot_gives_a_clear_hint(monkeypatch):
    script(monkeypatch, [R(403, {"ok": False, "description": "Forbidden: bot was blocked by the user"})])
    with pytest.raises(TelegramError) as e:
        send_text("111", "x", log=lambda *a: None)
    assert "Démarrer" in str(e.value)


def test_deliver_day_sends_ok_briefings_and_notices_for_failed(cfg, monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "OUTPUT", tmp_path)
    ok_dir = tmp_path / "2026-12-01" / "espace"
    ok_dir.mkdir(parents=True)
    (ok_dir / "generation.json").write_text(json.dumps({"status": "ok", "date": NOW.isoformat()}))
    (ok_dir / "raw_response.txt").write_text(long_briefing(1, 1))
    storage.save_snapshot(ok_dir / "sources.json", ARTS)
    bad_dir = tmp_path / "2026-12-01" / "ia"
    bad_dir.mkdir(parents=True)
    (bad_dir / "generation.json").write_text(json.dumps({"status": "failed", "date": NOW.isoformat()}))
    sent = script(monkeypatch, [R(200, {"ok": True})] * 4)
    res = deliver_day(cfg, [cfg.briefing("espace"), cfg.briefing("ia")], [], date="2026-12-01",
                      log=lambda *a: None)
    assert [r.status for r in res] == ["sent", "notice"]
    assert [p["chat_id"] for _, p in sent] == ["111", "222", "111", "222"]          # both recipients
    assert "indisponible aujourd'hui" in sent[2][1]["text"]


def test_missing_configuration_is_an_error(cfg, monkeypatch):
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "")
    with pytest.raises(TelegramError):
        deliver_day(cfg, [], [])


# ---- story layout (client request: a clear separator and a number for each story) ----------------
def test_each_story_is_numbered_with_a_separator_and_blank_lines(cfg):
    m = build_messages(cfg.briefing("espace"), "mardi", long_briefing(3, 1), ARTS)[0]
    assert m.count(deliver.SEPARATOR) == 4                       # 3 stories + before « Signaux faibles »
    for k in (1, 2, 3):
        assert f"{deliver.SEPARATOR}\n<b>📰 Sujet {k}/3 — Sujet {k}</b>" in m
    assert "▶" not in m
    assert "\n\n<b>Analyse :</b>" in m and "\n\n<b>Monde / Afrique :</b>" in m   # empty line between paragraphs


def test_a_story_is_never_cut_between_two_messages(cfg):
    msgs = build_messages(cfg.briefing("espace"), "mardi", long_briefing(8, 6), ARTS)
    assert len(msgs) >= 2
    for k in range(1, 9):
        holder = [m for m in msgs if f"Sujet {k}/8 — " in m]
        assert len(holder) == 1 and "Monde / Afrique" in holder[0].split(f"Sujet {k}/8 — ")[1]
