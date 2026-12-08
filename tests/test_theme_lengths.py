"""Per-theme settings from the client's table: own length (short themes), strict exclusion
between the two geopolitics themes, one morning edition each."""
from datetime import datetime, timezone
from pathlib import Path

import pytest

from briefing.config import load_config
from briefing.generate import theme_config, trim_to_max
from briefing.models import Article
from briefing.prompts import build_messages
from briefing.rank import rank_briefing
from briefing.validate import story_range, validate

NOW = datetime(2026, 12, 8, 6, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def cfg():
    return load_config(Path(__file__).resolve().parent.parent / "config.toml")


def art(i, title, bid="monde"):
    return Article(id=str(i), title=title, url=f"https://x.com/{i}", source=f"M{i}", region="western",
                   affiliation="independent", language="en", tier=1, published=NOW, summary=title,
                   briefing_ids=[bid], keyword_hits={bid: ["x"]})


def test_client_table(cfg):
    ids = [b.id for b in cfg.briefings]
    assert ids == ["geopolitique", "monde", "espace", "ia", "defense", "quantique", "sante", "developpement"]
    assert all(b.send_hours_utc == () for b in cfg.briefings)                 # 1 per day, morning
    lengths = {b.id: (theme_config(cfg, b).settings.min_words, theme_config(cfg, b).settings.max_words)
               for b in cfg.briefings}
    assert lengths["sante"] == (600, 900) and lengths["developpement"] == (300, 600)
    assert lengths["quantique"] == (300, 1500) and lengths["espace"] == (600, 1500)


def test_short_theme_prompt_and_checks(cfg):
    b = cfg.briefing("developpement")
    system = build_messages(theme_config(cfg, b), b, [art(1, "x", "developpement")], [], NOW)[0]["content"]
    assert "jamais plus de 600" in system and "TRÈS COURTE" in system
    quant = cfg.briefing("quantique")
    system = build_messages(theme_config(cfg, quant), quant, [art(1, "x", "quantique")], [], NOW)[0]["content"]
    assert "jamais plus de 1500" in system and "version courte (300 à 600 mots" in system
    assert story_range(600) == (2, 4) and story_range(1500) == (3, 7)
    two = ("## 📌 L'essentiel\nRésumé [1].\n\n## 🔎 Analyse\n" + "".join(
        f"### ▶ S{k}\n**Faits :** Fait [1].\n**Analyse :** A.\n**Monde / Afrique :** Piste : B.\n" for k in (1, 2))
        + "\n## 📡 Signaux faibles\n- Signal [1].")
    st = {c.name: c for c in validate(two, theme_config(cfg, b), b, [art(1, "x", "developpement")])}["structure"]
    assert "sujets (attendu" not in st.detail
    assert trim_to_max(two, 5, story_range(600)[0]).count("### ") == 2           # never below 2 stories


def test_world_geopolitics_never_takes_an_iran_gulf_story(cfg):
    pool = [art(1, "Houthis strike Riyadh tower as Iran war widens"), art(2, "UK pledges long-range missiles for Ukraine"),
            art(3, "Saudi Arabia hosts Ukraine peace talks")]
    chosen = {s.article.id for s in rank_briefing(pool, cfg.briefing("monde"), cfg, now=NOW).chosen}
    assert chosen == {"2"}
