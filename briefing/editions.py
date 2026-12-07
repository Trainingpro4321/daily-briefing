"""Several editions per day for some themes ([[briefing]] send_hours_utc = [5, 11, 17]).

  - The FIRST edition sent on a given day is the full briefing (L'essentiel, Analyse…).
  - Every LATER edition that day is a short UPDATE: only articles published since the last
    edition actually sent, nothing already sent (sent_history.csv), 1 to 3 stories.
    With fewer than `min_new_articles` new relevant articles, nothing is sent (« rien de nouveau »).
  - A theme without send_hours_utc keeps a single edition at [delivery] hour_utc.

Scheduling: the workflow wakes every hour at :20. `due()` returns the (theme, hour) slots to run
now. Slot h is due from h:20 until GRACE_HOURS later (GitHub may start late) — but never once
the theme's next slot has come (that one takes over). A slot that ran leaves a marker
`<day>/editions/<theme>@<HH>` on the `history` branch, so it never runs twice.

Standard library only: imported by the hourly check, which has no `pip install`.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import datetime

GRACE_HOURS = 2


@dataclass(frozen=True)
class Slot:
    briefing_id: str
    hour: int                 # scheduled hour (UTC)
    number: int               # 1 = first slot of the day
    total: int                # slots per day for this theme

    @property
    def marker(self) -> str:
        return marker(self.briefing_id, self.hour)


@dataclass
class Edition:
    """What a run really produces for one theme (decided at run time, from what was sent)."""
    slot: Slot
    update: bool = False              # a short update (something was already sent today)
    since: datetime | None = None     # updates: only articles published after this
    since_label: str = ""             # « 05h20 »

    @property
    def label(self) -> str:
        return f"mise à jour de {self.slot.hour:02d}h" if self.update else ""


def marker(briefing_id: str, hour: int) -> str:
    return f"{briefing_id}@{hour:02d}"


def hours_of(cfg, briefing) -> tuple[int, ...]:
    return tuple(sorted(set(briefing.send_hours_utc))) or (cfg.settings.delivery_hour_utc,)


def slots_of(cfg, briefing) -> list[Slot]:
    hs = hours_of(cfg, briefing)
    return [Slot(briefing.id, h, i, len(hs)) for i, h in enumerate(hs, 1)]


def window(hours: tuple[int, ...], i: int) -> range:
    """Hours (UTC) during which slot i may still run."""
    nxt = hours[i + 1] if i + 1 < len(hours) else 24
    return range(hours[i], min(hours[i] + GRACE_HOURS, nxt - 1) + 1)


def due(cfg, now: datetime, done: set[str]) -> tuple[list[Slot], list[str]]:
    """The slots to run now, and one line per theme explaining the decision."""
    run, why = [], []
    for b in cfg.briefings:
        hs = hours_of(cfg, b)
        current = [s for i, s in enumerate(slots_of(cfg, b)) if now.hour in window(hs, i)]
        plan = ", ".join(f"{h:02d}:20" for h in hs)
        if not current:
            why.append(f"{b.id} : rien à cette heure (envois prévus {plan} UTC)")
        elif current[0].marker in done:
            why.append(f"{b.id} : édition de {current[0].hour:02d}h déjà faite")
        else:
            run.append(current[0])
            why.append(f"{b.id} : ▶ édition de {current[0].hour:02d}h ({current[0].number}/{current[0].total})")
    return run, why


def slot_now(cfg, briefing, now: datetime) -> Slot:
    """Manual runs: the latest slot whose hour has come (the first one before it)."""
    slots = slots_of(cfg, briefing)
    passed = [s for s in slots if s.hour <= now.hour]
    return passed[-1] if passed else slots[0]


def parse_slots(text: str, cfg) -> dict[str, Slot]:
    """« geopolitique@05 ia@11 » (the check job's output) → {id: Slot}."""
    out = {}
    for item in text.replace(",", " ").split():
        bid, _, h = item.partition("@")
        b = cfg.briefing(bid)
        hour = int(h)
        match = [s for s in slots_of(cfg, b) if s.hour == hour]
        out[bid] = match[0] if match else Slot(bid, hour, 1, 1)
    return out


def plan(cfg, briefings, slots: dict[str, Slot], now: datetime, rows, today: str) -> dict[str, Edition]:
    """For each theme of this run: full briefing, or update since the last edition sent today
    (`rows` = sent_history.csv). A theme whose earlier editions all failed gets a full briefing."""
    from datetime import timezone
    from .sent import last_sent
    default = cfg.settings.delivery_hour_utc
    out = {}
    for b in briefings:
        slot = slots.get(b.id) or slot_now(cfg, b, now)
        last = last_sent(rows, today, b.id, slot.hour, default)
        if not last:
            out[b.id] = Edition(slot)
            continue
        try:
            since = datetime.fromisoformat(last.sent_at)
        except ValueError:
            since = None
        if since is None:
            since = datetime.fromisoformat(today).replace(hour=last.hour(default), tzinfo=timezone.utc)
        if since.tzinfo is None:
            since = since.replace(tzinfo=timezone.utc)
        out[b.id] = Edition(slot, update=True, since=since, since_label=f"{since:%Hh%M}")
    return out


def requests_per_day(cfg) -> tuple[int, float]:
    """(editions per day, AI requests per day on an average day)."""
    n = sum(len(hours_of(cfg, b)) for b in cfg.briefings)
    # measured: ~1.5 requests per edition (writing, sometimes condensing or a rewrite),
    # +1 with the fact check
    per = 1.5 + (1 if cfg.settings.fact_check else 0)
    return n, n * per


# --------------------------------------------------------------------------
# History branch: where each run's files go, which markers to leave
# --------------------------------------------------------------------------
def archive_plan(summary: dict) -> list[tuple[str, str, str]]:
    """From run_summary.json: (theme dir in output/<day>/, dir on the history branch, marker or "")
    for every theme of the run. Updates go to <theme>/maj-HHh/ so the morning edition stays."""
    rows = []
    for b in summary.get("briefings", []):
        hour = b.get("edition_hour")
        dest = b["id"] + (f"/maj-{hour:02d}h" if b.get("update") and hour is not None else "")
        # done = sent, notice sent, nothing new, or a failed update (not retried: it would spend
        # the day's AI budget again for a short message)
        done = summary.get("mode") == "normal" and (
            b.get("delivered") in ("sent", "notice") or b.get("status") == "skipped"
            or (b.get("update") and b.get("status") == "failed"))
        rows.append((b["id"], dest, marker(b["id"], hour) if done and hour is not None else ""))
    return rows


def main(argv: list[str] | None = None) -> int:
    """python3 -m briefing.editions plan output/<day>/run_summary.json
    → one line per theme: <source dir> <history dir> <marker or ->"""
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2 or argv[0] != "plan":
        print(main.__doc__)
        return 2
    try:
        summary = json.load(open(argv[1], encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    for src, dest, mark in archive_plan(summary):
        print(src, dest, mark or "-")
    return 0


if __name__ == "__main__":
    sys.exit(main())
