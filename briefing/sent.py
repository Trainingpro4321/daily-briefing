"""Memory of what was already SENT, so the same news is not served twice on different days.

Articles are collected over the last `lookback_hours` (30 h) while the run is daily (24 h):
without this memory an article of the overlap is sent two days in a row, and a story told
again the next day by another outlet comes back as if it were new (history 1–7 Dec 2026:
38 of 945 articles sent twice, 61 more repeating the previous day's story).

  sent_history.csv   one line per article CITED in a briefing that reached Telegram
                     (date, briefing, article id, url, title, edition hour, run start) —
                     the last KEEP_DAYS days.
                     Written after delivery only: a test run or a failed send records nothing.
                     Kept from day to day on the `history` branch, like topic_history.csv.

Before ranking (all briefings, last `repeat_window_days` days + today's EARLIER editions):
  - the SAME article (same id, link or headline) is removed from today's pool;
  - the same STORY told by another article is kept but marked: its score is multiplied by
    `already_sent_factor`, it cannot be a « top story », and the AI is told what was already
    sent so it reports only what is new.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from datetime import date as Date, timedelta
from pathlib import Path

from .models import Article

FILE = "sent_history.csv"
KEEP_DAYS = 14
STORY_SIMILARITY = 0.5     # StoryIndex similarity for « the same story »
MIN_SHARED = 3             # …and at least 3 shared headline words
COLUMNS = ["date", "briefing", "article_id", "url", "title", "edition", "sent_at"]


@dataclass
class SentRow:
    date: str
    briefing: str
    article_id: str
    url: str
    title: str
    edition: str = ""      # « 05 »: the scheduled hour of the edition (old rows: empty)
    sent_at: str = ""      # ISO time the run started (its articles were collected from then)

    def hour(self, default: int) -> int:
        return int(self.edition) if self.edition.isdigit() else default


def _norm_title(t: str) -> str:
    return re.sub(r"\W+", " ", t.casefold()).strip()


def load(path: Path) -> list[SentRow]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return [SentRow(*(r.get(c, "") for c in COLUMNS)) for r in csv.DictReader(f)]


def recent(rows: list[SentRow], today: str, days: int, before_hour: int | None = None,
           default_hour: int = 5) -> list[SentRow]:
    """Rows of the previous `days` days, plus today's rows of editions scheduled before
    `before_hour` (none if None). Re-running an edition never hides its own articles."""
    first = (Date.fromisoformat(today) - timedelta(days=days)).isoformat() if days else today
    return [r for r in rows if first <= r.date < today
            or (r.date == today and before_hour is not None and r.hour(default_hour) < before_hour)]


def last_sent(rows: list[SentRow], today: str, briefing_id: str, before_hour: int,
              default_hour: int = 5) -> SentRow | None:
    """This theme's latest edition sent today before `before_hour`, if any."""
    mine = [r for r in rows if r.date == today and r.briefing == briefing_id
            and r.hour(default_hour) < before_hour]
    return max(mine, key=lambda r: (r.hour(default_hour), r.sent_at)) if mine else None


def record(path: Path, today: str, briefing_id: str, articles: list[Article], edition: str = "",
           sent_at: str = "") -> int:
    """Add the articles a delivered edition cited. Re-sending the same edition the same day
    replaces its lines; lines older than KEEP_DAYS are dropped."""
    first = (Date.fromisoformat(today) - timedelta(days=KEEP_DAYS)).isoformat()
    rows = [r for r in load(path) if r.date >= first
            and not (r.date == today and r.briefing == briefing_id and r.edition == edition)]
    seen = set()
    for a in articles:
        if a.id not in seen:
            seen.add(a.id)
            rows.append(SentRow(today, briefing_id, a.id, a.url, a.title, edition, sent_at))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for r in sorted(rows, key=lambda r: (r.date, r.edition, r.briefing)):
            w.writerow([r.date, r.briefing, r.article_id, r.url, r.title, r.edition, r.sent_at])
    return len(seen)


def cited_articles(text: str, articles: list[Article]) -> list[Article]:
    from .validate import CITATION, cited_numbers
    nums = {n for g in CITATION.findall(text) for n in cited_numbers(g) if 1 <= n <= len(articles)}
    return [articles[n - 1] for n in sorted(nums)]


def apply(articles: list[Article], rows: list[SentRow], today: str = "") -> tuple[list[Article], int, int]:
    """Today's pool without the articles already sent, and with `told_before` set on the
    articles that repeat a story already sent. Returns (pool, removed, marked)."""
    from .rank import StoryIndex
    if not rows:
        return articles, 0, 0
    ids = {r.article_id for r in rows}
    urls = {r.url for r in rows if r.url}
    titles = {_norm_title(r.title) for r in rows}
    keep, removed = [], 0
    for a in articles:
        a.told_before = ""
        same = (a.id in ids or a.url in urls or (a.publisher_url and a.publisher_url in urls)
                or _norm_title(a.title) in titles)
        if same:
            removed += 1
        else:
            keep.append(a)
    index = StoryIndex([r.title for r in rows] + [a.title for a in keep])
    old, new = index.tokens[:len(rows)], index.tokens[len(rows):]
    marked = 0
    for a, toks in zip(keep, new):
        best, best_sim = None, 0.0
        for r, t in zip(rows, old):
            if len(toks & t) < MIN_SHARED:
                continue
            sim = index.similarity(toks, t)
            if sim > best_sim:
                best, best_sim = r, sim
        if best and best_sim >= STORY_SIMILARITY:
            if best.date == today and best.edition:
                when = f"aujourd'hui (édition de {best.edition}h)"
            else:
                when = f"le {Date.fromisoformat(best.date):%d/%m}"
            a.told_before = f"{when} — « {best.title} »"
            marked += 1
    return keep, removed, marked
