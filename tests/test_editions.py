"""Several editions a day: later editions are short updates with only what is new since the last
edition sent, and nothing is sent when there is nothing new."""
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from briefing import editions, generate, pipeline, sent, storage
from briefing import run as run_mod
from briefing.config import load_config
from briefing.generate import edition_config, trim_to_max
from briefing.models import Article
from briefing.prompts import build_messages
from briefing.validate import validate

TODAY = "2026-12-07"
NOW = datetime(2026, 12, 7, 11, 25, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def cfg():
    base = load_config(Path(__file__).resolve().parent.parent / "config.toml")
    geo = replace(base.briefing("geopolitique"), send_hours_utc=(5, 11, 17))
    return replace(base, briefings=tuple(geo if b.id == "geopolitique" else b for b in base.briefings),
                   settings=replace(base.settings, delivery_hour_utc=5))


def art(i, title, hour=10, source="Reuters"):
    return Article(id=str(i), title=title, url=f"https://x.com/{i}", source=source, region="western",
                   affiliation="independent", language="en", tier=1,
                   published=datetime(2026, 12, 7, hour, tzinfo=timezone.utc), summary=title + " details",
                   briefing_ids=["geopolitique"], keyword_hits={"geopolitique": ["iran"]})


def row(edition, briefing="geopolitique", date=TODAY, i="1", title="Old story", sent_at=""):
    return sent.SentRow(date, briefing, i, f"https://x.com/{i}", title, edition, sent_at)


def update(cfg, hour=11, since="2026-12-07T05:20:00+00:00"):
    slot = [s for s in editions.slots_of(cfg, cfg.briefing("geopolitique")) if s.hour == hour][0]
    t = datetime.fromisoformat(since)
    return editions.Edition(slot, update=True, since=t, since_label=f"{t:%Hh%M}")


# ---- what counts as already sent ------------------------------------------------------------
def test_earlier_editions_of_today_count_as_sent_but_not_the_one_being_redone():
    rows = [row("05", i="a"), row("11", i="b"), row("", date="2026-12-06", i="c"), row("05", date="2026-12-01", i="d")]
    assert [r.article_id for r in sent.recent(rows, TODAY, 3, before_hour=11)] == ["a", "c"]
    assert [r.article_id for r in sent.recent(rows, TODAY, 3, before_hour=5)] == ["c"]
    assert [r.article_id for r in sent.recent(rows, TODAY, 3)] == ["c"]          # single edition: as before


def test_record_keeps_each_edition_and_replaces_a_resent_one(tmp_path):
    path = tmp_path / sent.FILE
    sent.record(path, TODAY, "geopolitique", [art(1, "A")], "05", "2026-12-07T05:20:00+00:00")
    sent.record(path, TODAY, "geopolitique", [art(2, "B")], "11", "2026-12-07T11:20:00+00:00")
    sent.record(path, TODAY, "geopolitique", [art(3, "C")], "11", "2026-12-07T11:40:00+00:00")
    rows = sent.load(path)
    assert [(r.edition, r.article_id) for r in rows] == [("05", "1"), ("11", "3")]


def test_same_story_sent_this_morning_is_marked_with_the_edition():
    keep, _, marked = sent.apply([art(2, "Iran Guards say tankers hit sea mines in the Strait of Hormuz")],
                                 [row("05", title="Iran's Guards say two tankers hit sea mines in Strait of Hormuz")],
                                 TODAY)
    assert marked == 1 and keep[0].told_before.startswith("aujourd'hui (édition de 05h)")


# ---- full briefing or update ----------------------------------------------------------------
def test_first_edition_of_the_day_is_full_later_ones_are_updates(cfg):
    b = cfg.briefing("geopolitique")
    slots = editions.parse_slots("geopolitique@11", cfg)
    assert not editions.plan(cfg, [b], slots, NOW, [], TODAY)["geopolitique"].update
    ed = editions.plan(cfg, [b], slots, NOW, [row("05", sent_at="2026-12-07T05:21:07+00:00")], TODAY)["geopolitique"]
    assert ed.update and ed.since_label == "05h21" and ed.slot.number == 2
    # morning failed (nothing recorded) → the 11h edition is the full briefing
    other = editions.plan(cfg, [b], slots, NOW, [row("05", briefing="ia")], TODAY)["geopolitique"]
    assert not other.update


def test_update_only_sees_articles_published_since_the_last_edition(cfg, monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "OUTPUT", tmp_path)
    pool = [art(1, "Old morning story about Iran talks", hour=4), art(2, "New Iran statement on Hormuz", hour=10)]
    sels = pipeline.rank_all(cfg, [cfg.briefing("geopolitique")], pool, {"geopolitique": update(cfg)})
    assert [s.article.id for s in sels[0].chosen] == ["2"]


def test_quiet_update_is_skipped_full_briefing_never(cfg):
    sel = SimpleNamespace(briefing_id="geopolitique", chosen=[1, 2])
    assert "rien de nouveau" in pipeline.quiet_updates(cfg, [sel], {"geopolitique": update(cfg)})["geopolitique"]
    full = editions.Edition(update(cfg).slot)
    assert pipeline.quiet_updates(cfg, [sel], {"geopolitique": full}) == {}


# ---- the update text ------------------------------------------------------------------------
UPDATE_TEXT = """## 🔄 Mise à jour de 11h

### ▶ Nouvelles frappes près d'Ormuz
**Faits :** Reuters rapporte de nouvelles frappes près du détroit d'Ormuz et une réunion d'urgence à Doha [1].
**Analyse :** Une escalade qui pèse sur le trafic pétrolier et sur les négociations en cours entre les pays du Golfe.

### ▶ Accord commercial Inde–Japon
**Faits :** Le Japon et l'Inde signent un accord sur les semi-conducteurs, selon Reuters [2].
**Analyse :** Une étape de plus dans la diversification des chaînes d'approvisionnement asiatiques."""


def test_update_prompt_asks_for_the_short_format(cfg):
    ed = update(cfg)
    msgs = build_messages(edition_config(cfg, True), cfg.briefing("geopolitique"),
                          [art(1, "New Iran statement on Hormuz")], [], NOW, update=ed)
    system, user = msgs[0]["content"], msgs[1]["content"]
    assert "MISE À JOUR" in system and "Mise à jour de 11h" in system and "depuis 05h20 UTC" in user
    assert f"jamais plus de {cfg.settings.update_max_words}" in system
    assert "POINTS DE VUE" not in user and "Budget : L'essentiel" not in system
    full = build_messages(cfg, cfg.briefing("geopolitique"), [art(1, "x")], [], NOW)[0]["content"]
    assert "MISE À JOUR" not in full and "Budget : L'essentiel" in full


def test_update_passes_its_own_structure_check_without_viewpoint_section(cfg):
    arts = [art(1, "Strikes near Hormuz, emergency meeting in Doha"), art(2, "Japan and India sign chip deal")]
    checks = {c.name: c for c in validate(UPDATE_TEXT, edition_config(cfg, True), cfg.briefing("geopolitique"),
                                         arts, update=True)}
    assert checks["structure"].status == "ok" and checks["longueur"].status in ("ok", "warn")
    assert "points de vue" not in checks
    # the same text as a full briefing fails (no L'essentiel / Analyse / Lecture croisée)
    full = {c.name: c for c in validate(UPDATE_TEXT, cfg, cfg.briefing("geopolitique"), arts)}
    assert full["structure"].status == "fail"


def test_long_update_is_trimmed_down_to_one_story_at_least():
    long_text = UPDATE_TEXT + "\n\n### ▶ Troisième sujet\n**Faits :** " + "mot " * 400 + "[1]."
    assert trim_to_max(long_text, 120, 1).count("### ") == 2          # the long last story goes first
    assert trim_to_max(long_text, 20, 1).count("### ") == 1           # never below one story


# ---- the run --------------------------------------------------------------------------------
def test_run_skips_quiet_update_and_records_editions(cfg, monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "OUTPUT", tmp_path)
    monkeypatch.setattr(storage, "load_articles", lambda date=None: [])
    sent.record(tmp_path / sent.FILE, storage.today(), "geopolitique", [art(9, "Morning")], "05",
                f"{storage.today()}T05:20:00+00:00")
    seen = {}

    def prepare(cfg, briefings, partial=False, log=None, editions=None):
        seen.update(partial=partial, editions=editions)
        return SimpleNamespace(collect=SimpleNamespace(fetches=[], articles=[]), resolve_stats=None, selections=[],
                               enrich_stats=SimpleNamespace(count=lambda s: 0),
                               skipped={"geopolitique": "rien de nouveau : 2 article(s)"})
    monkeypatch.setattr(pipeline, "prepare_day", prepare)
    monkeypatch.setattr(generate, "render_outputs", lambda *a, **kw: tmp_path / "index.html")
    monkeypatch.setattr(generate, "generate_briefing", lambda *a, **kw: pytest.fail("no AI call for a skipped update"))
    import briefing.deliver as deliver
    monkeypatch.setattr(deliver, "deliver_day", lambda cfg, bs, *a, **kw: [] if not bs else pytest.fail("sent"))
    rep = run_mod.run_daily(cfg, [cfg.briefing("geopolitique")], deliver=True, log=lambda *a: None,
                            slots=editions.parse_slots("geopolitique@11", cfg))
    out = rep.briefings[0]
    assert seen["partial"] and seen["editions"]["geopolitique"].update
    assert out.status == "skipped" and out.delivered == "skipped" and rep.exit_code == 0
    assert (out.edition_hour, out.update) == (11, True)
    assert editions.archive_plan({"mode": "normal", "briefings": [vars(out)]})[0][2] == "geopolitique@11"
