"""Which editions are due now?  (called every hour by the GitHub workflow)

    python3 -m briefing.schedule [--done FILE] [--legacy-sent]

Each theme is sent at its hours ([[briefing]] send_hours_utc, default [delivery] hour_utc), with
a grace of GRACE_HOURS because GitHub sometimes starts scheduled runs late (see editions.py).
--done FILE   the markers already on the history branch today, one per line (« ia@05 »)
--legacy-sent today's single « sent » marker of the old workflow exists: first editions are done

Standard library only (no `pip install` needed): the hourly check costs a few seconds.
Writes `due=true|false` and `editions=<theme>@<HH> …` to $GITHUB_OUTPUT inside GitHub Actions.
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone

from .config import ConfigError, load_config
from .editions import GRACE_HOURS, due, slots_of  # noqa: F401  (GRACE_HOURS: documentation)


def main(argv: list[str] | None = None, now: datetime | None = None) -> int:
    ap = argparse.ArgumentParser(prog="briefing.schedule")
    ap.add_argument("--done", help="fichier des éditions déjà faites aujourd'hui (une par ligne)")
    ap.add_argument("--legacy-sent", action="store_true", help="ancien marqueur « sent » présent aujourd'hui")
    ap.add_argument("--config", help="chemin de config.toml")
    args = ap.parse_args(argv)
    now = now or datetime.now(timezone.utc)
    editions = ""
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        # A broken config must not stay silent: run anyway so that the main job fails loudly
        # (and GitHub sends its failure e-mail) instead of skipping every edition.
        print("❌ config.toml invalide :\n  - " + "\n  - ".join(e.errors))
        is_due, lines = True, ["configuration invalide : lancement pour signaler l'erreur"]
    else:
        done = set()
        if args.done and os.path.exists(args.done):
            done = {l.strip() for l in open(args.done, encoding="utf-8") if l.strip()}
        if args.legacy_sent:
            done |= {slots_of(cfg, b)[0].marker for b in cfg.briefings}
        slots, lines = due(cfg, now, done)
        is_due = bool(slots)
        editions = " ".join(s.marker for s in slots)
    print(f"{now:%H:%M} UTC — {'▶ envoi' if is_due else '⏸ rien à faire'}")
    for line in lines:
        print("  " + line)
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"due={'true' if is_due else 'false'}\neditions={editions}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
