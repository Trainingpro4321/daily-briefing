"""Is it time to send today's briefings?  (called every hour by the GitHub workflow)

    python3 -m briefing.schedule [--done-today]

Due when: the configured hour ([delivery] hour_utc in config.toml) has come — with a grace of
GRACE_HOURS, because GitHub sometimes starts scheduled runs late — and the briefings have not
been sent yet today (--done-today, set by the workflow from the « sent » marker).

Standard library only (no `pip install` needed): the hourly check costs a few seconds.
Writes `due=true|false` to $GITHUB_OUTPUT when run inside GitHub Actions.
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone

from .config import ConfigError, load_config

GRACE_HOURS = 2      # hour_utc = 5 → still sent if GitHub only wakes us at 06:20 or 07:20


def is_due(hour_utc: int, now: datetime, done_today: bool) -> tuple[bool, str]:
    if done_today:
        return False, "déjà envoyé aujourd'hui"
    if now.hour < hour_utc:
        return False, f"trop tôt ({now:%H:%M} UTC, envoi prévu à {hour_utc:02d}:20 UTC)"
    if now.hour > hour_utc + GRACE_HOURS:
        return False, (f"heure d'envoi dépassée ({now:%H:%M} UTC, prévu à {hour_utc:02d}:20 UTC) — "
                       "lancez le workflow à la main si besoin")
    return True, f"heure d'envoi ({hour_utc:02d}:20 UTC) atteinte"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="briefing.schedule")
    ap.add_argument("--done-today", action="store_true", help="les synthèses du jour ont déjà été envoyées")
    ap.add_argument("--config", help="chemin de config.toml")
    args = ap.parse_args(argv)
    try:
        hour = load_config(args.config).settings.delivery_hour_utc
    except ConfigError as e:
        # A broken config must not stay silent: run anyway so that the main job fails loudly
        # (and GitHub sends its failure e-mail) instead of skipping every morning.
        print("❌ config.toml invalide :\n  - " + "\n  - ".join(e.errors))
        due, reason = True, "configuration invalide : lancement pour signaler l'erreur"
    else:
        due, reason = is_due(hour, datetime.now(timezone.utc), args.done_today)
    print(f"{'▶ envoi' if due else '⏸ rien à faire'} : {reason}")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"due={'true' if due else 'false'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
