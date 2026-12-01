"""Small shared helpers."""
from __future__ import annotations

import sys


def log(message: str = "") -> None:
    print(message, flush=True)


def warn(message: str) -> None:
    print(f"⚠ {message}", file=sys.stderr, flush=True)
