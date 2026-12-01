"""Source health over time — so a source that silently dies is noticed and fixed.

output/source_health.csv, one line per (day, source):
    date, source, status, via, items, detail
status:  ok       the main URL worked
         plan_b   rescued by a fallback URL or by Google « site: » (works, but should be checked)
         empty    answered with no article (normal for weekly sources — not a failure)
         failed   nothing worked, plan B included
A source `failed` for STREAK_ALERT days in a row is listed « à réparer » in the run summary.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

STREAK_ALERT = 3
FIELDS = ["date", "source", "status", "via", "items", "detail"]


def status_of(fetch) -> str:
    if not fetch.ok:
        return "failed"
    if fetch.via != "primary":
        return "plan_b"
    return "ok" if fetch.entries else "empty"


def record(path: Path, date: str, fetches: list) -> None:
    """Write today's lines (feeds only; re-running a day replaces that day's lines)."""
    rows = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["date"] != date]
    for fr in fetches:
        if fr.feed is None:
            continue
        detail = fr.error if not fr.ok else (fr.primary_error if fr.via != "primary" else "")
        rows.append({"date": date, "source": fr.feed.id, "status": status_of(fr), "via": fr.via,
                     "items": len(fr.entries), "detail": detail[:200]})
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


@dataclass
class Streak:
    source: str
    days: int
    last_error: str


def failing_streaks(path: Path, min_days: int = STREAK_ALERT) -> list[Streak]:
    """Sources whose most recent `days` recorded runs are ALL failures (consecutive)."""
    if not path.exists():
        return []
    by_source: dict[str, list[dict]] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            by_source.setdefault(r["source"], []).append(r)
    out = []
    for source, rows in by_source.items():
        rows.sort(key=lambda r: r["date"])
        n = 0
        for r in reversed(rows):
            if r["status"] != "failed":
                break
            n += 1
        if n >= min_days:
            out.append(Streak(source, n, rows[-1]["detail"]))
    return sorted(out, key=lambda s: -s.days)
