"""Keyword matching used for routing (step 4) and scoring (step 5).

Rules (documented for the owner in config.toml):
  - case-insensitive, whole words:   "robot"  matches "Robot" but not "robotics"
  - trailing *  = prefix:            "astronom*" matches "astronomy", "astronomers"
  - short ALL-CAPS acronyms (<= 5 letters) are case-sensitive:
                                     "LEO" matches "LEO" but not the name "Leo"
  - Arabic keywords match anywhere in a word (Arabic attaches و / ال / ب to words)
  - "A & B" matches only if A and B both appear:  "China & agricultur*"
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_ARABIC = re.compile(r"[؀-ۿ]")


def _compile(keyword: str) -> re.Pattern:
    kw = keyword.strip()
    if _ARABIC.search(kw):
        return re.compile(re.escape(kw))
    prefix = kw.endswith("*")
    if prefix:
        kw = kw[:-1]
    body = re.escape(kw).replace(r"\ ", r"[\s\-]+")    # "brain implant" also matches "brain-implant"
    tail = r"\w*" if prefix else r"(?!\w)"
    acronym = kw.isupper() and len(kw) <= 5 and kw.isalpha()
    flags = 0 if acronym else re.IGNORECASE
    return re.compile(rf"(?<!\w){body}{tail}", flags)


@dataclass
class KeywordMatcher:
    keywords: tuple[str, ...]

    def __post_init__(self):
        # each keyword → list of patterns that must ALL match ("A & B")
        self._patterns = [(kw, [_compile(part) for part in kw.split("&") if part.strip()])
                          for kw in self.keywords]

    def hits(self, text: str) -> list[str]:
        """Keywords found in `text` (each counted once)."""
        return [kw for kw, pats in self._patterns if all(p.search(text) for p in pats)]

    def matches(self, text: str) -> bool:
        return any(all(p.search(text) for p in pats) for _, pats in self._patterns)
