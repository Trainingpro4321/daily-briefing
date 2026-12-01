from datetime import datetime, timezone

from briefing.models import Article
from briefing.spotcheck import _anchors, best_passage


def art(full_text):
    return Article(id="1", title="T", url="https://x", source="S", region="western",
                   affiliation="independent", language="en", tier=1,
                   published=datetime(2026, 12, 1, tzinfo=timezone.utc), full_text=full_text)


def test_anchors_are_language_independent():
    fr = _anchors("Le cargo Cygnus XL transporte environ 11 000 livres vers l'ISS [4].")
    en = _anchors("The Cygnus XL spacecraft is carrying approximately 11,000 pounds to the ISS.")
    assert {"cygnus", "11000", "iss"} <= (fr & en)


def test_best_passage_finds_the_supporting_sentence():
    a = art("The weather was fine. NASA launched Cygnus XL with 11,000 pounds of cargo on Sunday. "
            "Officials thanked the crew.")
    passage, shared = best_passage("Le Cygnus XL emporte 11 000 livres de fret [4].", a)
    assert "11,000 pounds" in passage and "11000" in shared
