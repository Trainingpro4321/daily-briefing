"""Station 8 — turn the AI text into readable output.

Two layers, so new outputs (Telegram) reuse the same core:
  core      parse_blocks()  : AI Markdown → blocks (h2, h3, p, li, oli)
            render_inline() : escape text, **bold**/*italic*, and [n] → outlet links;
                              invalid [n] are dropped, raw URLs removed
  outputs   render_markdown(), render_html_briefing(), render_index()
            (render_telegram() will be added on the same core)

Citations: "[3, 7]" becomes "[Asharq Al-Awsat], [RFI]" — media names, never raw URLs.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass

from .models import Article
from .prompts import content_level

CITATION = re.compile(r"\s?\[(\d+(?:\s*[,;–-]\s*\d+)*)\]")
RAW_URL = re.compile(r"\(?\bhttps?://[^\s)\]]+\)?|\bwww\.[^\s)\]]+\.\w{2,}[^\s)\]]*")
DISCLAIMER = ("Synthèse générée automatiquement par une IA à partir des articles cités. "
              "Vérifiez les sources avant de citer un fait.")


@dataclass
class Block:
    kind: str       # "h2" | "h3" | "p" | "li" | "oli"
    text: str       # raw inline text (still contains **bold** and [n])


@dataclass
class RenderStats:
    citations: int = 0
    dropped_invalid: int = 0
    removed_urls: int = 0


def parse_blocks(text: str) -> list[Block]:
    blocks = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s in ("---", "***"):
            continue
        if s.startswith("### "):
            blocks.append(Block("h3", s[4:].strip()))
        elif s.startswith("## ") or s.startswith("# "):
            blocks.append(Block("h2", s.lstrip("#").strip()))
        elif re.match(r"^[-•*]\s+", s):
            blocks.append(Block("li", re.sub(r"^[-•*]\s+", "", s)))
        elif re.match(r"^\d+[.)]\s+", s):
            blocks.append(Block("oli", re.sub(r"^\d+[.)]\s+", "", s)))
        else:
            blocks.append(Block("p", s))
    return blocks


def _refs(group: str, n_articles: int, stats: RenderStats) -> list[int]:
    out = []
    for part in re.split(r"\s*[,;]\s*", group):
        if re.fullmatch(r"\d+\s*[–-]\s*\d+", part):
            a, b = (int(x) for x in re.split(r"\s*[–-]\s*", part))
            nums = range(a, b + 1) if 0 < b - a <= 10 else (a, b)
        elif part.strip().isdigit():
            nums = (int(part),)
        else:
            nums = ()
        for n in nums:
            if 1 <= n <= n_articles:
                if n not in out:
                    out.append(n)
            else:
                stats.dropped_invalid += 1
    return out


def _tooltip(a: Article) -> str:
    when = a.published.strftime("%d/%m %H:%M UTC") if a.published else ""
    return f"{a.title} — {when} — {content_level(a).lower()}"


def render_inline(text: str, articles: list[Article], fmt: str, stats: RenderStats) -> str:
    """fmt: "html" (also the base for Telegram) or "markdown"."""
    # 1. raw URLs written by the AI are removed (the brief forbids them)
    text, n_urls = RAW_URL.subn("", text)
    stats.removed_urls += n_urls

    # 2. citations → placeholders, so escaping does not touch them
    links: list[str] = []

    def cite(m: re.Match) -> str:
        refs = _refs(m.group(1), len(articles), stats)
        if not refs:
            return ""
        stats.citations += len(refs)
        parts, seen = [], {}
        for n in refs:
            a = articles[n - 1]
            seen[a.source] = seen.get(a.source, 0) + 1
            label = a.source if seen[a.source] == 1 else f"{a.source} {seen[a.source]}"
            if not a.url:                    # stand-in for a missing article: name only, no link
                parts.append(label if fmt == "markdown" else html.escape(label))
            elif fmt == "markdown":
                parts.append(f"[{label}]({a.url})")
            else:
                parts.append(f'<a href="{html.escape(a.url, quote=True)}" '
                             f'title="{html.escape(_tooltip(a), quote=True)}">{html.escape(label)}</a>')
        links.append(" [" + ", ".join(parts) + "]")
        return f"\x00{len(links) - 1}\x00"

    text = CITATION.sub(cite, text)
    text = re.sub(r"\s{2,}", " ", text).strip()

    if fmt == "markdown":
        out = text
    else:
        out = html.escape(text, quote=False)
        out = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", out)
        out = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", out)
        out = re.sub(r"(?<!\w)_(?!\s)(.+?)(?<!\s)_(?!\w)", r"<i>\1</i>", out)
    return re.sub(r"\x00(\d+)\x00", lambda m: links[int(m.group(1))], out)


# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------
def render_markdown(title: str, date_label: str, text: str, articles: list[Article]) -> tuple[str, RenderStats]:
    stats = RenderStats()
    lines = [f"# {title} — {date_label}", ""]
    prev = None
    for b in parse_blocks(text):
        body = render_inline(b.text, articles, "markdown", stats)
        if b.kind in ("h2", "h3"):
            lines += ["", ("## " if b.kind == "h2" else "### ") + body, ""]
        elif b.kind == "li":
            lines.append(f"- {body}")
        elif b.kind == "oli":
            lines.append(f"1. {body}")
        else:
            if prev in ("li", "oli"):
                lines.append("")
            lines += [body, ""]
        prev = b.kind
    lines += ["", "---", f"_{DISCLAIMER}_", ""]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)), stats


def render_html_body(text: str, articles: list[Article]) -> tuple[str, RenderStats]:
    stats = RenderStats()
    out, open_list = [], None
    for b in parse_blocks(text):
        tag = {"li": "ul", "oli": "ol"}.get(b.kind)
        if open_list and tag != open_list:
            out.append(f"</{open_list}>")
            open_list = None
        body = render_inline(b.text, articles, "html", stats)
        if tag:
            if not open_list:
                out.append(f"<{tag}>")
                open_list = tag
            out.append(f"<li>{body}</li>")
        else:
            out.append(f"<{b.kind}>{body}</{b.kind}>")
    if open_list:
        out.append(f"</{open_list}>")
    return "\n".join(out), stats


@dataclass
class PageSection:
    id: str
    emoji: str
    title: str
    body_html: str              # rendered briefing ("" if not generated / failed)
    articles: list[Article]
    meta: dict                  # generation.json
    checks: list                # list[validate.CheckResult]
    error: str = ""


CSS = """
:root{--bg:#fafaf7;--fg:#1d1d1b;--muted:#6b6b66;--card:#fff;--line:#e4e2dc;--accent:#1f5fbf;
--ok:#1e7d3a;--warn:#a66300;--fail:#b3261e;--chip:#f0eee8}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#141413;--fg:#ecebe6;--muted:#a3a29b;
--card:#1d1d1b;--line:#33322e;--accent:#7fb0ff;--ok:#6fcf8a;--warn:#f2b15c;--fail:#ff8a80;--chip:#262624}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:17px/1.6 Georgia,"Times New Roman",serif}
header.top{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 16px;z-index:2}
header.top h1{font:600 18px/1.3 system-ui,sans-serif;margin:0 0 8px}
nav{display:flex;flex-wrap:wrap;gap:6px}nav a{font:14px system-ui,sans-serif;text-decoration:none;color:var(--fg);
background:var(--chip);border:1px solid var(--line);border-radius:999px;padding:3px 10px}
main{max-width:820px;margin:0 auto;padding:16px}
section.briefing{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 22px 18px;margin:22px 0}
section.briefing>h1{font:700 26px/1.25 system-ui,sans-serif;margin:16px 0 4px}
.meta{font:13px system-ui,sans-serif;color:var(--muted)}
h2{font:700 20px/1.3 system-ui,sans-serif;margin:26px 0 8px;border-bottom:1px solid var(--line);padding-bottom:4px}
h3{font:600 17px/1.35 system-ui,sans-serif;margin:20px 0 6px}
p{margin:8px 0}ul,ol{padding-left:22px}a{color:var(--accent)}
.checks{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0;font:13px system-ui,sans-serif}
.check{border-radius:6px;padding:2px 8px;border:1px solid var(--line)}
.check.ok{color:var(--ok)}.check.warn{color:var(--warn)}.check.fail{color:var(--fail);font-weight:600}
details{font:14px/1.5 system-ui,sans-serif;margin:10px 0}summary{cursor:pointer;color:var(--muted)}
.alerts li{margin:4px 0}.disclaimer{font:italic 13px system-ui,sans-serif;color:var(--muted);
border-top:1px solid var(--line);margin-top:18px;padding-top:8px}
.sources li{margin:6px 0}.muted{color:var(--muted)}
.lvl{font:11px system-ui,sans-serif;border-radius:4px;padding:1px 6px;margin-right:4px;border:1px solid var(--line)}
.lvl.full{color:var(--ok)}.lvl.summary{color:var(--warn)}.lvl.title{color:var(--fail)}
.error{color:var(--fail);font:15px system-ui,sans-serif}
"""


def render_index(date_label: str, sections: list[PageSection]) -> str:
    icon = {"ok": "✅", "warn": "⚠️", "fail": "❌"}

    def worst(checks) -> str:
        st = {c.status for c in checks}
        return "fail" if "fail" in st else "warn" if "warn" in st else "ok"

    nav = "".join(
        f'<a href="#{s.id}">{s.emoji} {html.escape(s.title)} '
        f'{icon[worst(s.checks)] if s.checks else "❌"}</a>' for s in sections)
    parts = []
    for s in sections:
        m = s.meta or {}
        meta = (f"Modèle : {html.escape(str(m.get('model', '—')))} · {m.get('words', '—')} mots · "
                f"{m.get('elapsed_s', '—')} s · {len(s.articles)} articles"
                if not s.error else "")
        checks = "".join(f'<span class="check {c.status}" title="{html.escape(c.detail, quote=True)}">'
                         f'{icon[c.status]} {html.escape(c.name)}</span>' for c in s.checks)
        alerts = [c for c in s.checks if c.status != "ok"]
        alerts_html = ""
        if alerts:
            items = "".join(
                f"<li><b>{html.escape(c.name)}</b> : {html.escape(c.detail)}"
                + ("<ul>" + "".join(f"<li>{html.escape(i)}</li>" for i in c.items[:8]) + "</ul>" if c.items else "")
                + "</li>" for c in alerts)
            alerts_html = f'<details><summary>Alertes des contrôles ({len(alerts)})</summary><ul class="alerts">{items}</ul></details>'
        body = s.body_html if not s.error else f'<p class="error">Synthèse indisponible : {html.escape(s.error)}</p>'
        parts.append(
            f'<section class="briefing" id="{s.id}"><h1>{s.emoji} {html.escape(s.title)}</h1>'
            f'<div class="meta">{date_label} · {meta}</div><div class="checks">{checks}</div>{alerts_html}'
            f'{body}<p class="disclaimer">{DISCLAIMER}</p>'
            f'<details><summary>Sources ({len(s.articles)}) — survolez une citation pour voir le titre de l\'article</summary>'
            f'{sources_html(s.articles)}</details></section>')
    return (f'<!doctype html><html lang="fr"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Veille du {date_label}</title><style>{CSS}</style></head><body>'
            f'<header class="top"><h1>Veille quotidienne — {date_label}</h1><nav>{nav}</nav></header>'
            f'<main>{"".join(parts)}</main></body></html>')


def sources_html(articles: list[Article]) -> str:
    rows = []
    for n, a in enumerate(articles, 1):
        level = content_level(a)
        cls = {"TEXTE COMPLET": "full", "RÉSUMÉ": "summary", "TITRE SEUL": "title"}[level]
        when = a.published.strftime("%d/%m %H:%M") if a.published else ""
        rows.append(
            f'<li><span class="lvl {cls}">{level.lower()}</span> '
            f'<b>{html.escape(a.source)}</b> <span class="muted">· {html.escape(a.region)} · '
            f'{html.escape(a.affiliation)} · {when}</span><br>'
            f'<a href="{html.escape(a.url, quote=True)}">{html.escape(a.title)}</a></li>')
    return '<ol class="sources">' + "\n".join(rows) + "</ol>"
