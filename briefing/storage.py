"""Read/write output/<date>/ — the article cache and reports."""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .models import Article

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "output"


def today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def day_dir(date: str | None = None) -> Path:
    d = OUTPUT / (date or today())
    d.mkdir(parents=True, exist_ok=True)
    return d


def _article_to_dict(a: Article) -> dict:
    d = asdict(a)
    d["published"] = a.published.isoformat() if a.published else None
    return d


def _article_from_dict(d: dict) -> Article:
    d = dict(d)
    d["published"] = datetime.fromisoformat(d["published"]) if d.get("published") else None
    return Article(**d)


def save_articles(articles: list[Article], date: str | None = None) -> Path:
    path = day_dir(date) / "articles.json"
    data = [_article_to_dict(a) for a in articles]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load_articles(date: str | None = None) -> list[Article]:
    path = day_dir(date) / "articles.json"
    if not path.exists():
        raise FileNotFoundError(f"Pas de cache pour {date or today()} : lancez d'abord « collect ».")
    return [_article_from_dict(d) for d in json.loads(path.read_text(encoding="utf-8"))]


def save_snapshot(path: Path, articles: list[Article]) -> None:
    """The exact, ordered list of articles one generation used: [n] = articles[n-1], forever."""
    path.write_text(json.dumps([_article_to_dict(a) for a in articles], ensure_ascii=False, indent=1),
                    encoding="utf-8")


def load_snapshot(path: Path) -> list[Article]:
    return [_article_from_dict(d) for d in json.loads(path.read_text(encoding="utf-8"))]


def merge_cache(old: list[Article], new: list[Article], briefing_ids: list[str]) -> list[Article]:
    """Partial re-collection (`collect --only x`): replace briefing x's articles in the day's cache
    and keep every other briefing's articles untouched."""
    redone = set(briefing_ids)
    kept: dict[str, Article] = {}
    for a in old:
        rest = [b for b in a.briefing_ids if b not in redone]
        if rest:
            a.briefing_ids = rest
            kept[a.id] = a
    for a in new:
        if a.id in kept:                     # article also used by another briefing: merge routing
            a.briefing_ids = list(dict.fromkeys(kept[a.id].briefing_ids + a.briefing_ids))
        kept[a.id] = a
    return list(kept.values())


def save_text(name: str, text: str, date: str | None = None) -> Path:
    path = day_dir(date) / name
    path.write_text(text, encoding="utf-8")
    return path
