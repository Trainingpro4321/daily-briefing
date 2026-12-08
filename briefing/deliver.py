"""Telegram delivery — one message per briefing (split into numbered parts when too long).

Format (the brief's "Delivery" section):
  - bold header with the briefing name and date; bold section titles
  - each story opened by a separator line and a numbered title « 📰 Sujet 2/4 — … », an empty
    line between paragraphs, and a story never cut between two messages when it fits in one
  - sources as clickable media names « [Reuters] », never raw URLs; link previews off
  - footer: AI-generated text, check the sources before quoting
  - > 4,096 characters → parts « (1/3) », « (suite 2/3) »… split only between paragraphs or
    sentences, never inside a link or bold text
  - several recipients: TELEGRAM_CHAT_ID = "id1,id2"
  - a failed briefing → short notice « synthèse indisponible aujourd'hui »
Reliability: Telegram's « retry after N s » honoured; if Telegram rejects the formatting, the
same text is re-sent as plain text; the bot token never appears in logs or error messages.
"""
from __future__ import annotations

import html
import json
import os
import re
import time
from dataclasses import dataclass, field

import requests

from .models import Article, Briefing, Config
from .render import DISCLAIMER, RenderStats, parse_blocks, render_inline

API = "https://api.telegram.org"
LIMIT = 4096                 # Telegram: max characters per message, counted AFTER entity parsing
SAFE_LIMIT = 3900            # margin for the part header « (suite 2/3) »
GAP_S = 1.1                  # pause between messages (Telegram allows ~1 message/second per chat)
MAX_RETRY_AFTER = 60


class TelegramError(Exception):
    pass


def token() -> str:
    return os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()


def chat_ids() -> list[str]:
    return [c.strip() for c in os.environ.get("TELEGRAM_CHAT_ID", "").split(",") if c.strip()]


def _hide(text: str) -> str:
    """Never let the token leak into a log line (requests puts the URL in its errors)."""
    t = token()
    return text.replace(t, "<TOKEN>") if t else text


# --------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------
def visible_len(fragment: str) -> int:
    """Length Telegram counts: text after removing tags and decoding entities."""
    return len(html.unescape(re.sub(r"<[^>]+>", "", fragment)))


def to_plain(fragment: str) -> str:
    """Fallback when Telegram rejects the HTML: links become « Name (url) », tags removed."""
    out = re.sub(r'<a href="([^"]*)">(.*?)</a>', lambda m: f"{m.group(2)} ({html.unescape(m.group(1))})",
                 fragment, flags=re.S)
    return html.unescape(re.sub(r"<[^>]+>", "", out))


SEPARATOR = "━━━━━━━━━━━━━━━"


def groups_html(text: str, articles: list[Article]) -> list[list[str]]:
    """AI text → Telegram HTML, grouped: each story (### heading and its paragraphs) is one group,
    opened by a separator line and a numbered title « 📰 Sujet 2/4 — … »; every other section
    (## heading and its paragraphs) is a group too. Each block is balanced (tags open and close
    inside it). Blocks are shown with an empty line between them."""
    stats = RenderStats()
    blocks = parse_blocks(text)
    n_stories = sum(1 for b in blocks if b.kind == "h3")
    groups: list[list[str]] = []
    k = n = 0
    for b in blocks:
        body = render_inline(b.text, articles, "html", stats)
        body = re.sub(r' title="[^"]*"', "", body)      # Telegram accepts <a href> only
        if b.kind == "h3":
            k += 1
            title = re.sub(r"^\s*[▶►▸•*-]+\s*", "", body)
            groups.append([f"{SEPARATOR}\n<b>📰 Sujet {k}/{n_stories} — {title}</b>"])
        elif b.kind == "h2":
            # a section after the stories: close the last story with a separator too
            groups.append([(f"{SEPARATOR}\n" if k else "") + f"<b>{body}</b>"])
        else:
            if not groups:
                groups.append([])
            if b.kind == "li":
                groups[-1].append(f"• {body}")
            elif b.kind == "oli":
                n += 1
                groups[-1].append(f"{n}. {body}")
            else:
                groups[-1].append(body)
        if b.kind != "oli":
            n = 0
    return [g for g in groups if g]


def _split_block(block: str, limit: int) -> list[str]:
    """Split ONE too-long block at sentence ends that are outside any tag (never inside a link
    or bold text). Falls back to word boundaries outside tags."""
    tokens = re.split(r"(<[^>]+>)", block)
    pieces, current, depth = [], "", 0
    for tok in tokens:
        if tok.startswith("<"):
            depth += -1 if tok.startswith("</") else 1
            current += tok
            continue
        for part in re.split(r"(?<=[.!?;])(\s+)", tok):
            if depth == 0 and visible_len(current + part) > limit and current.strip():
                pieces.append(current.strip())
                current = ""
            current += part
    if current.strip():
        pieces.append(current.strip())
    return pieces


def split_messages(header_first: str, header_next, groups: list, footer: str) -> list[str]:
    """Pack groups (stories, sections) into messages under SAFE_LIMIT, an empty line between
    blocks. A story is never cut between two messages unless it is longer than a whole message
    on its own. header_next(k, n) → header of part k. `groups` may also be a flat list of blocks."""
    groups = [g if isinstance(g, list) else [g] for g in groups]
    budget = SAFE_LIMIT - max(visible_len(header_first), visible_len(header_next(9, 9))) - visible_len(footer)
    gap = "\n\n"
    bodies, current = [], []

    def add(unit: str) -> None:
        nonlocal current
        if current and visible_len(gap.join(current + [unit])) > budget:
            bodies.append(gap.join(current))
            current = []
        current.append(unit)

    for g in groups:
        whole = gap.join(g)
        if visible_len(whole) <= budget:
            add(whole)                       # the story stays in one message
            continue
        for b in g:                          # longer than a message: split between paragraphs…
            for u in (_split_block(b, budget) if visible_len(b) > budget else [b]):
                add(u)                       # …and inside a paragraph only at sentence ends
    if current:
        bodies.append(gap.join(current))
    n = len(bodies)
    msgs = []
    for k, body in enumerate(bodies, 1):
        head = header_first + (f" <i>(1/{n})</i>" if n > 1 else "") if k == 1 else header_next(k, n)
        msgs.append(f"{head}\n\n{body.strip()}" + (f"\n\n{footer}" if k == n else ""))
    return msgs


def build_messages(briefing: Briefing, date_label: str, text: str, articles: list[Article]) -> list[str]:
    title = html.escape(f"{briefing.emoji} {briefing.title}", quote=False)
    first = f"<b>{title}</b>\n<i>{html.escape(date_label)}</i>"
    nxt = lambda k, n: f"<b>{title}</b> <i>(suite {k}/{n})</i>"
    footer = f"<i>🤖 {html.escape(DISCLAIMER, quote=False)}</i>"
    return split_messages(first, nxt, groups_html(text, articles), footer)


def failure_notice(briefing: Briefing, date_label: str) -> str:
    return (f"⚠️ <b>{html.escape(f'{briefing.emoji} {briefing.title}', quote=False)}</b> — "
            f"{html.escape(date_label)}\nSynthèse indisponible aujourd'hui (problème technique).")


# --------------------------------------------------------------------------
# Sending
# --------------------------------------------------------------------------
def _post(method: str, payload: dict, timeout: float = 30) -> dict:
    t = token()
    if not t:
        raise TelegramError("TELEGRAM_BOT_TOKEN manquant (fichier .env ou secret GitHub)")
    try:
        r = requests.post(f"{API}/bot{t}/{method}", json=payload, timeout=timeout)
    except requests.RequestException as e:
        raise TelegramError(_hide(f"réseau : {type(e).__name__}: {e}")) from None
    try:
        data = r.json()
    except ValueError:
        data = {"ok": False, "description": r.text[:200]}
    data["_status"] = r.status_code
    return data


def send_text(chat_id: str, text: str, log=print) -> str:
    """Send one message. Returns "html" or "plain" (the fallback used). Raises TelegramError."""
    payload = {"chat_id": chat_id, "text": text, "parse_mode": "HTML",
               "link_preview_options": {"is_disabled": True}}
    mode = "html"
    for attempt in range(4):
        data = _post("sendMessage", payload)
        if data.get("ok"):
            return mode
        desc = _hide(str(data.get("description", "")))
        status = data["_status"]
        if status == 429 and attempt < 3:                         # flood control
            wait = min(float((data.get("parameters") or {}).get("retry_after", 5)), MAX_RETRY_AFTER)
            log(f"    Telegram demande d'attendre {wait:.0f} s")
            time.sleep(wait + 0.5)
            continue
        if status == 400 and "parse" in desc.lower() and mode == "html":
            log("    mise en forme refusée par Telegram : renvoi en texte simple")
            payload = {"chat_id": chat_id, "text": to_plain(text)[:LIMIT],
                       "link_preview_options": {"is_disabled": True}}
            mode = "plain"
            continue
        hint = ""
        if status == 403 or "chat not found" in desc.lower():
            hint = " → vérifiez le chat ID et que le destinataire a appuyé sur « Démarrer » dans le bot"
        elif status == 401:
            hint = " → token du bot incorrect"
        raise TelegramError(f"HTTP {status} : {desc}{hint}")
    raise TelegramError("Telegram refuse encore après plusieurs essais (limite de débit)")


@dataclass
class Delivery:
    briefing_id: str
    status: str = "skipped"          # "sent" | "notice" | "failed"
    messages: int = 0
    plain_fallbacks: int = 0
    errors: list[str] = field(default_factory=list)


def deliver_day(cfg: Config, briefings: list[Briefing], articles: list[Article], date: str | None = None,
                log=print) -> list[Delivery]:
    """Send every briefing of the day to every recipient, in config order.
    A briefing that failed (or was not generated) → short notice instead."""
    from datetime import datetime, timezone

    from .generate import edition_label, generation_articles
    from .prompts import french_date
    from .storage import day_dir

    chats = chat_ids()
    if not token() or not chats:
        raise TelegramError("Telegram non configuré : TELEGRAM_BOT_TOKEN et TELEGRAM_CHAT_ID requis")
    results = []
    for b in briefings:
        d = day_dir(date) / b.id
        meta = json.loads((d / "generation.json").read_text(encoding="utf-8")) if (d / "generation.json").exists() else {}
        when = datetime.fromisoformat(meta["date"]) if meta.get("date") else datetime.now(timezone.utc)
        label = french_date(when) + edition_label(meta)
        res = Delivery(b.id)
        if meta.get("status") == "ok" and (d / "raw_response.txt").exists():
            msgs = build_messages(b, label, (d / "raw_response.txt").read_text(encoding="utf-8"),
                                  generation_articles(b.id, articles, date, log=lambda *a: None))
            res.status = "sent"
        else:
            msgs = [failure_notice(b, label)]
            res.status = "notice"
        log(f"  {b.emoji} {b.id} : {len(msgs)} message(s) → {len(chats)} destinataire(s)")
        for chat in chats:
            for m in msgs:
                try:
                    if send_text(chat, m, log) == "plain":
                        res.plain_fallbacks += 1
                    res.messages += 1
                except TelegramError as e:
                    res.errors.append(f"{chat[-4:]}… : {e}")
                    log(f"    ❌ {e}")
                    break                            # next recipient
                time.sleep(GAP_S)
        if res.errors:
            res.status = "failed"
        results.append(res)
    return results


def recent_chats() -> list[dict]:
    """Chats that wrote to the bot recently (official getUpdates) — to find one's chat ID."""
    data = _post("getUpdates", {"timeout": 0})
    if not data.get("ok"):
        raise TelegramError(_hide(f"HTTP {data['_status']} : {data.get('description', '')}"))
    seen = {}
    for u in data.get("result", []):
        chat = (u.get("message") or u.get("edited_message") or {}).get("chat")
        if chat:
            seen[chat["id"]] = {"id": chat["id"], "type": chat.get("type"),
                                "name": chat.get("first_name") or chat.get("title") or "",
                                "username": chat.get("username") or ""}
    return list(seen.values())


def _masked(chat_id: str) -> str:
    """Logs of a public repository are public: never print a whole chat ID."""
    return f"…{chat_id[-4:]}" if len(chat_id) > 4 else "…"


def send_test(log=print) -> bool:
    """Check the Telegram integration only (no AI, no news): the token is valid (getMe), then one
    short test message to each chat of TELEGRAM_CHAT_ID. Returns True when every chat received it."""
    if not token():
        log("❌ TELEGRAM_BOT_TOKEN manquant (secret GitHub ou fichier .env)")
        return False
    ids = chat_ids()
    if not ids:
        log("❌ TELEGRAM_CHAT_ID manquant (secret GitHub ou fichier .env)")
        return False
    me = _post("getMe", {})
    if not me.get("ok"):
        hint = " → token du bot incorrect" if me["_status"] == 401 else ""
        log(f"❌ token refusé par Telegram : HTTP {me['_status']} {_hide(str(me.get('description', '')))}{hint}")
        return False
    bot = me["result"]
    log(f"✅ token valide : bot « {bot.get('first_name', '')} » (@{bot.get('username', '?')})")
    stamp = time.strftime("%d/%m/%Y %H:%M UTC", time.gmtime())
    text = (f"✅ <b>Test de connexion — Veille quotidienne</b>\n\n"
            f"Ce message confirme que le bot peut écrire dans cette conversation ({stamp}).\n"
            f"Aucune synthèse n'est envoyée par ce test.")
    ok = True
    for i, cid in enumerate(ids):
        if i:
            time.sleep(GAP_S)
        try:
            send_text(cid, text, log)
            log(f"✅ message de test envoyé au chat {_masked(cid)}")
        except TelegramError as e:
            ok = False
            log(f"❌ chat {_masked(cid)} : {e}")
    return ok
