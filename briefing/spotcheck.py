"""Acceptance criterion: "in a spot check of 20 citations, every link opens the article it is
cited for, and no source or URL is invented."

Draws N citations at random (spread across briefings). For each:
  - the claim (sentence of the briefing that carries the citation)
  - the link is opened: HTTP status, and the page title compared with the cited article's title
  - the passage of the cited article that best matches the claim (shared names / numbers),
    so a human can confirm support in seconds
Output: output/<date>/spotcheck.md with boxes to tick.
"""
from __future__ import annotations

import html
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import requests

from .clean import title_tokens
from .models import Article, Config
from .prompts import content_level
from .storage import day_dir
from .validate import CITATION, cited_numbers, split_sentences

STOP = set("""dans pour avec plus cette sont leur leurs entre selon depuis aussi mais comme être avoir
that this with from have been were their which would there about after into over""".split())


@dataclass
class Item:
    briefing_id: str
    n: int
    claim: str
    article: Article
    http_status: int | None = None
    final_url: str = ""
    page_title: str = ""
    title_match: float = 0.0
    passage: str = ""
    shared: list[str] = None


def _anchors(text: str) -> set[str]:
    """Language-independent anchors: numbers, Capitalised names, long words."""
    numbers = {re.sub(r"[\s  ,.]", "", n) for n in re.findall(r"\d[\d\s  ,.]*\d|\d", text)}
    names = {w.lower() for w in re.findall(r"\b[A-ZÀ-Ý][\w’'-]{2,}", text)}
    longw = {w.lower() for w in re.findall(r"\w{7,}", text)} - STOP
    return {x for x in numbers | names | longw if x}


def best_passage(claim: str, a: Article) -> tuple[str, list[str]]:
    source = a.full_text or a.summary or a.title
    sentences = re.split(r"(?<=[.!?])\s+", source.replace("\n", " "))
    want = _anchors(CITATION.sub(" ", claim))
    best, best_shared = "", []
    for i, s in enumerate(sentences):
        window = " ".join(sentences[i:i + 2])           # 2 sentences of context
        shared = sorted(want & _anchors(window))
        if len(shared) > len(best_shared):
            best, best_shared = window, shared
    return (best or sentences[0])[:500], best_shared


def _check_link(item: Item, settings) -> None:
    try:
        r = requests.get(item.article.url, timeout=settings.request_timeout_s, allow_redirects=True,
                         headers={"User-Agent": settings.user_agent, "Accept": "text/html"})
        item.http_status, item.final_url = r.status_code, r.url
        m = re.search(r"<title[^>]*>(.*?)</title>", r.text[:300_000], re.S | re.I)
        # content="…" may contain the other quote character (« SpaceX says it has 'no evidence' »)
        og = re.search(r'<meta[^>]+property=["\']og:title["\'][^>]+content=(["\'])(.*?)\1', r.text[:300_000],
                       re.I | re.S)
        raw = og.group(2) if og else (m.group(1) if m else "")
        item.page_title = html.unescape(raw).strip()
        a, b = title_tokens(item.article.title), title_tokens(item.page_title)
        item.title_match = len(a & b) / len(a) if a else 0.0
    except requests.RequestException as e:
        item.page_title = f"erreur : {type(e).__name__}"


def draw(cfg: Config, articles: list[Article], n: int = 20, seed: int | None = None,
         date: str | None = None) -> list[Item]:
    from .generate import generation_articles
    pools: dict[str, list[Item]] = {}
    for b in cfg.briefings:
        d = day_dir(date) / b.id
        if not (d / "raw_response.txt").exists():
            continue
        chosen = generation_articles(b.id, articles, date, log=lambda *a: None)
        for sent in split_sentences((d / "raw_response.txt").read_text(encoding="utf-8")):
            for g in CITATION.findall(sent):
                for k in cited_numbers(g):
                    if 1 <= k <= len(chosen) and chosen[k - 1].url:
                        pools.setdefault(b.id, []).append(Item(b.id, k, sent.strip(), chosen[k - 1]))
    rng = random.Random(seed)
    for items in pools.values():
        rng.shuffle(items)
    picked: list[Item] = []
    while len(picked) < n and any(pools.values()):       # round-robin across briefings
        for bid in list(pools):
            if pools[bid] and len(picked) < n:
                picked.append(pools[bid].pop())
    return picked


def run_spotcheck(cfg: Config, articles: list[Article], n: int = 20, seed: int | None = None,
                  date: str | None = None) -> tuple[str, list[Item]]:
    items = draw(cfg, articles, n, seed, date)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda it: _check_link(it, cfg.settings), items))
    for it in items:
        it.passage, it.shared = best_passage(it.claim, it.article)

    ok_links = sum(1 for it in items if it.http_status and it.http_status < 400)
    ok_titles = sum(1 for it in items if it.title_match >= 0.5)
    L = [f"# Vérification de {len(items)} citations tirées au hasard\n",
         "Critère d'acceptation : chaque lien ouvre l'article cité, et rien n'est inventé.\n",
         f"**Automatique :** liens qui s'ouvrent {ok_links}/{len(items)} · "
         f"titre de la page conforme {ok_titles}/{len(items)}  ",
         "**À cocher à la main :** l'article soutient-il l'affirmation ?\n"]
    for i, it in enumerate(items, 1):
        a = it.article
        link = "✅" if it.http_status and it.http_status < 400 else f"❌ ({it.http_status or it.page_title})"
        title = ("✅" if it.title_match >= 0.5 else "⚠️") + f" « {it.page_title[:110]} »"
        claim = CITATION.sub(lambda m: f"[{m.group(1)}]", it.claim)
        L += [f"## {i}. {it.briefing_id} — [{it.n}] {a.source} ({content_level(a).lower()})\n",
              f"**Affirmation :** {claim}\n",
              f"**Lien :** {link} {a.url}  ",
              f"**Titre attendu :** {a.title}  ",
              f"**Titre de la page :** {title}\n",
              f"**Passage le plus proche dans l'article** (repères communs : {', '.join(it.shared[:8]) or 'aucun'}) :",
              f"> {it.passage}\n",
              "- [ ] le lien ouvre bien cet article",
              "- [ ] l'article soutient l'affirmation\n"]
    report = "\n".join(L) + "\n"
    (day_dir(date) / "spotcheck.md").write_text(report, encoding="utf-8")
    return report, items
