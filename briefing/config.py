"""Load and validate config.toml.

The owner is non-technical, so every problem is reported as a readable
French message pointing at the exact place in the file, and ALL problems
are reported at once (not just the first one).
"""
from __future__ import annotations

import difflib
import tomllib
from pathlib import Path
from typing import Any

from .models import (
    AFFILIATIONS, EDITIONS, FEED_KINDS, FEED_TYPES, REGIONS,
    Briefing, Config, Feed, ModelConfig, Outlet, Ranking, SearchQuery, Settings, Topic,
)

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "config.toml"
HOURS = tuple(range(24))            # UTC hours a briefing can be sent at (the workflow wakes every hour)


class ConfigError(Exception):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("\n".join(errors))


class _Checker:
    """Reads values from a TOML table while collecting validation errors."""

    def __init__(self, errors: list[str], where: str, table: Any, allowed: set[str]):
        self.errors, self.where = errors, where
        self.table = table if isinstance(table, dict) else {}
        if not isinstance(table, dict):
            self.err("doit être une section (table)")
            return
        for key in self.table:
            if key not in allowed:
                hint = difflib.get_close_matches(key, allowed, n=1)
                tip = f" Vouliez-vous dire « {hint[0]} » ?" if hint else ""
                self.err(f"clé inconnue « {key} ».{tip}")

    def err(self, msg: str) -> None:
        self.errors.append(f"{self.where} : {msg}")

    def get(self, key: str, typ: type | tuple, default: Any = ..., *, choices=None, min_value=None):
        if key not in self.table:
            if default is ...:
                self.err(f"« {key} » est obligatoire")
                return None
            return default
        value = self.table[key]
        # bool is a subclass of int in Python: refuse true/false where a number is expected
        if (typ in (int, float) or typ == (int, float)) and isinstance(value, bool):
            self.err(f"« {key} » doit être un nombre, pas {value!r}")
            return None
        if typ == float and isinstance(value, int):
            value = float(value)
        if not isinstance(value, typ):
            self.err(f"« {key} » a un type incorrect ({type(value).__name__})")
            return None
        if choices is not None and value not in choices:
            self.err(f"« {key} » = {value!r} n'est pas valide. "
                     f"Valeurs possibles : {', '.join(map(str, choices))}")
            return None
        if min_value is not None and value < min_value:
            self.err(f"« {key} » doit être au moins {min_value}")
            return None
        return value

    def str_list(self, key: str, default: Any = ..., *, choices=None) -> tuple[str, ...]:
        value = self.get(key, list, default)
        if value is None:
            return ()
        out = []
        for item in value:
            if not isinstance(item, str) or not item.strip():
                self.err(f"« {key} » ne doit contenir que du texte non vide")
                continue
            if choices is not None and item not in choices:
                self.err(f"« {key} » contient {item!r}. Valeurs possibles : {', '.join(choices)}")
                continue
            out.append(item.strip())
        return tuple(out)


def _ids_unique(errors: list[str], kind: str, ids: list[str]) -> None:
    seen: set[str] = set()
    for i in ids:
        if i in seen:
            errors.append(f"{kind} : l'identifiant « {i} » est utilisé plusieurs fois")
        seen.add(i)


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else DEFAULT_PATH
    if not path.exists():
        raise ConfigError([f"Fichier de configuration introuvable : {path}"])
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ConfigError([f"Erreur de syntaxe dans {path.name} : {e}. "
                           "Vérifiez les guillemets, crochets et virgules autour de cette ligne."])

    errors: list[str] = []
    top = _Checker(errors, path.name, raw,
                   {"general", "search", "delivery", "ranking", "prompt", "model", "feed", "briefing", "outlet"})

    # ---- [general] --------------------------------------------------------
    g = _Checker(errors, "[general]", raw.get("general", {}), {
        "lookback_hours", "max_items_per_feed", "max_articles_per_briefing", "max_per_source",
        "fulltext_top_n", "fulltext_max_words", "snippet_max_chars", "min_words", "max_words",
        "request_timeout_s", "user_agent", "exclude_keywords", "max_title_only", "fact_check",
    })
    s = _Checker(errors, "[search]", raw.get("search", {}),
                 {"google_news", "bing_fallback", "blocked_outlets",
                  "decode_google_links", "publisher_rss_fallback", "bing_title_lookup",
                  "paywall_tricks", "archive_fallback", "web_twin_search", "benchmark"})
    dl = _Checker(errors, "[delivery]", raw.get("delivery", {}),
                  {"hour_utc", "update_min_words", "update_max_words", "min_new_articles", "ai_requests_per_day"})
    settings = Settings(
        lookback_hours=g.get("lookback_hours", int, min_value=1),
        max_items_per_feed=g.get("max_items_per_feed", int, min_value=1),
        max_articles_per_briefing=g.get("max_articles_per_briefing", int, min_value=1),
        max_per_source=g.get("max_per_source", int, min_value=1),
        fulltext_top_n=g.get("fulltext_top_n", int, min_value=0),
        fulltext_max_words=g.get("fulltext_max_words", int, min_value=50),
        snippet_max_chars=g.get("snippet_max_chars", int, min_value=50),
        min_words=g.get("min_words", int, min_value=1),
        max_words=g.get("max_words", int, min_value=1),
        request_timeout_s=g.get("request_timeout_s", int, min_value=1),
        user_agent=g.get("user_agent", str),
        exclude_keywords=g.str_list("exclude_keywords", []),
        max_title_only=g.get("max_title_only", int, 8, min_value=0),
        fact_check=g.get("fact_check", bool, False),
        google_news=s.get("google_news", bool, True),
        bing_fallback=s.get("bing_fallback", bool, False),
        blocked_outlets=s.str_list("blocked_outlets", []),
        decode_google_links=s.get("decode_google_links", bool, False),
        publisher_rss_fallback=s.get("publisher_rss_fallback", bool, True),
        bing_title_lookup=s.get("bing_title_lookup", bool, True),
        paywall_tricks=s.get("paywall_tricks", bool, False),
        archive_fallback=s.get("archive_fallback", bool, False),
        web_twin_search=s.get("web_twin_search", bool, False),
        benchmark=s.get("benchmark", bool, False),
        delivery_hour_utc=dl.get("hour_utc", int, 5, choices=HOURS),
        update_min_words=dl.get("update_min_words", int, 120, min_value=1),
        update_max_words=dl.get("update_max_words", int, 700, min_value=1),
        min_new_articles=dl.get("min_new_articles", int, 5, min_value=0),
        ai_requests_per_day=dl.get("ai_requests_per_day", int, 50, min_value=1),
    )
    if isinstance(settings.update_min_words, int) and isinstance(settings.update_max_words, int) \
            and settings.update_min_words >= settings.update_max_words:
        errors.append("[delivery] : « update_min_words » doit être plus petit que « update_max_words »")
    if isinstance(settings.min_words, int) and isinstance(settings.max_words, int) \
            and settings.min_words >= settings.max_words:
        errors.append("[general] : « min_words » doit être plus petit que « max_words »")

    # ---- [ranking] --------------------------------------------------------
    d = Ranking()
    r = _Checker(errors, "[ranking]", raw.get("ranking", {}), set(Ranking.__dataclass_fields__))
    num = (int, float)
    tiers = r.get("tier_weights", list, list(d.tier_weights))
    if tiers is not None and (len(tiers) != 3 or not all(isinstance(x, num) and not isinstance(x, bool)
                                                           and x > 0 for x in tiers)):
        r.err("« tier_weights » doit contenir 3 nombres positifs (tiers 1, 2 et 3)")
        tiers = None
    threshold = r.get("similar_story_threshold", num, d.similar_story_threshold, min_value=0)
    if isinstance(threshold, (int, float)) and threshold > 1:
        r.err("« similar_story_threshold » doit être entre 0 et 1")
    ranking = Ranking(
        title_keyword_weight=r.get("title_keyword_weight", num, d.title_keyword_weight, min_value=0),
        summary_keyword_weight=r.get("summary_keyword_weight", num, d.summary_keyword_weight, min_value=0),
        max_keyword_hits=r.get("max_keyword_hits", int, d.max_keyword_hits, min_value=1),
        specialised_feed_bonus=r.get("specialised_feed_bonus", num, d.specialised_feed_bonus, min_value=0),
        no_keyword_factor=r.get("no_keyword_factor", num, d.no_keyword_factor, min_value=0),
        junk_factor=r.get("junk_factor", num, d.junk_factor, min_value=0),
        title_only_factor=r.get("title_only_factor", num, d.title_only_factor, min_value=0),
        freshness_half_life_hours=r.get("freshness_half_life_hours", num, d.freshness_half_life_hours,
                                        min_value=1),
        tier_weights=tuple(float(x) for x in tiers) if tiers else d.tier_weights,
        min_score=r.get("min_score", num, d.min_score, min_value=0),
        region_quota=r.get("region_quota", int, d.region_quota, min_value=0),
        topic_quota=r.get("topic_quota", int, d.topic_quota, min_value=0),
        cross_briefing_dedupe=r.get("cross_briefing_dedupe", bool, d.cross_briefing_dedupe),
        similar_story_threshold=threshold if threshold is not None else d.similar_story_threshold,
        relevance_cap=r.get("relevance_cap", num, d.relevance_cap, min_value=0),
        coverage_weight=r.get("coverage_weight", num, d.coverage_weight, min_value=0),
        top_stories=r.get("top_stories", int, d.top_stories, min_value=0),
        top_story_min_outlets=r.get("top_story_min_outlets", int, d.top_story_min_outlets, min_value=2),
        big_story_outlets=r.get("big_story_outlets", int, d.big_story_outlets, min_value=2),
        already_sent_factor=r.get("already_sent_factor", num, d.already_sent_factor, min_value=0),
        repeat_window_days=r.get("repeat_window_days", int, d.repeat_window_days, min_value=0),
    )

    # ---- [prompt] ---------------------------------------------------------
    p = _Checker(errors, "[prompt]", raw.get("prompt", {}), {"system"})
    system_prompt = p.get("system", str) or ""
    if system_prompt and "{special_section}" not in system_prompt:
        p.err("le texte doit contenir le repère {special_section} (là où s'insère la section spéciale d'un thème)")

    # ---- [[model]] --------------------------------------------------------
    models = []
    for i, m in enumerate(top.get("model", list, []) or []):
        c = _Checker(errors, f"[[model]] n°{i + 1}", m, {
            "id", "provider", "base_url", "model", "api_key_env",
            "max_output_tokens", "temperature", "enabled",
            "reasoning_max_tokens", "provider_sort", "writing_only"})
        c.where = f"[[model]] « {c.table.get('id', i + 1)} »"
        models.append(ModelConfig(
            id=c.get("id", str), provider=c.get("provider", str),
            base_url=c.get("base_url", str), model=c.get("model", str),
            api_key_env=c.get("api_key_env", str),
            max_output_tokens=c.get("max_output_tokens", int, 6000, min_value=256),
            temperature=c.get("temperature", float, 0.3),
            enabled=c.get("enabled", bool, True),
            reasoning_max_tokens=c.get("reasoning_max_tokens", int, 0, min_value=0),
            provider_sort=c.get("provider_sort", str, ""),
            writing_only=c.get("writing_only", bool, False),
        ))
        m = models[-1]
        if m.provider_sort not in ("", "price", "throughput", "latency"):
            errors.append(f"{c.where} : provider_sort doit être price, throughput ou latency")
        if m.reasoning_max_tokens and m.max_output_tokens and m.reasoning_max_tokens >= m.max_output_tokens:
            errors.append(f"{c.where} : reasoning_max_tokens doit rester sous max_output_tokens "
                          "(sinon il ne reste rien pour la réponse)")
    _ids_unique(errors, "[[model]]", [m.id for m in models if m.id])
    if not any(m.enabled for m in models):
        errors.append("[[model]] : au moins un modèle d'IA doit être activé (enabled = true)")

    # ---- [[feed]] ---------------------------------------------------------
    feeds: dict[str, Feed] = {}
    feed_list = []
    for i, f in enumerate(top.get("feed", list, []) or []):
        c = _Checker(errors, f"[[feed]] n°{i + 1}", f, {
            "id", "name", "url", "region", "language", "affiliation", "tier", "kind", "enabled", "note",
            "type", "fallback_urls", "google_fallback", "site"})
        c.where = f"[[feed]] « {c.table.get('id', i + 1)} »"
        url = c.get("url", str)
        if url and not url.startswith(("http://", "https://")):
            c.err("« url » doit commencer par http:// ou https://")
        c.get("note", str, "")
        feed = Feed(
            id=c.get("id", str), name=c.get("name", str), url=url,
            region=c.get("region", str, choices=REGIONS),
            language=c.get("language", str),
            affiliation=c.get("affiliation", str, "independent", choices=AFFILIATIONS),
            tier=c.get("tier", int, 2, choices=(1, 2, 3)),
            kind=c.get("kind", str, choices=FEED_KINDS),
            enabled=c.get("enabled", bool, True),
            type=c.get("type", str, "rss", choices=FEED_TYPES),
            fallback_urls=c.str_list("fallback_urls", []),
            google_fallback=c.get("google_fallback", bool, True),
            site=c.get("site", str, ""),
        )
        for alt in feed.fallback_urls:
            if not alt.startswith(("http://", "https://")):
                c.err(f"« fallback_urls » : {alt!r} doit commencer par http:// ou https://")
        feed_list.append(feed)
        if feed.id:
            feeds[feed.id] = feed
    _ids_unique(errors, "[[feed]]", [f.id for f in feed_list if f.id])

    # ---- [[outlet]] -------------------------------------------------------
    outlets = []
    for i, o in enumerate(top.get("outlet", list, []) or []):
        c = _Checker(errors, f"[[outlet]] n°{i + 1}", o,
                     {"name", "region", "affiliation", "tier", "aliases", "domains", "note"})
        c.where = f"[[outlet]] « {c.table.get('name', i + 1)} »"
        c.get("note", str, "")
        outlets.append(Outlet(
            name=c.get("name", str), region=c.get("region", str, choices=REGIONS),
            affiliation=c.get("affiliation", str, "independent", choices=AFFILIATIONS),
            tier=c.get("tier", int, 2, choices=(1, 2, 3)),
            aliases=c.str_list("aliases", []), domains=c.str_list("domains", []),
        ))

    # ---- [[briefing]]-----------------------------------------------------
    briefings = []
    for i, b in enumerate(top.get("briefing", list, []) or []):
        c = _Checker(errors, f"[[briefing]] n°{i + 1}", b, {
            "id", "emoji", "title", "subtopics", "feeds", "queries", "keywords", "exclude",
            "required_regions", "instructions", "special_section", "topics", "share_stories",
            "send_hours_utc", "min_words", "max_words", "exclude_strict"})
        c.where = f"[[briefing]] « {c.table.get('id', i + 1)} »"

        feed_refs = []
        for fid in c.str_list("feeds", []):
            if fid in feeds:
                feed_refs.append(feeds[fid])
            else:
                hint = difflib.get_close_matches(fid, feeds.keys(), n=1)
                tip = f" Vouliez-vous dire « {hint[0]} » ?" if hint else ""
                c.err(f"le flux « {fid} » n'existe dans aucune section [[feed]].{tip}")

        queries = []
        for j, q in enumerate(c.get("queries", list, []) or []):
            qc = _Checker(errors, f"{c.where} › queries n°{j + 1}", q, {"q", "edition"})
            text, edition = qc.get("q", str), qc.get("edition", str, choices=EDITIONS)
            if text and edition:
                queries.append(SearchQuery(text, edition))

        topics = []
        for j, t in enumerate(c.get("topics", list, []) or []):
            tc = _Checker(errors, f"{c.where} › topics n°{j + 1}", t, {"name", "keywords", "quota"})
            name, kws = tc.get("name", str), tc.str_list("keywords")
            quota = tc.get("quota", int, None, min_value=0)
            if name and not kws:
                tc.err("« keywords » ne doit pas être vide")
            if name and kws:
                topics.append(Topic(name, kws, quota))
        _ids_unique(errors, f"{c.where} › topics", [t.name for t in topics])

        # The briefing's keywords = its own list + every topic's keywords (no duplicates)
        keywords = c.str_list("keywords", [])
        keywords = tuple(dict.fromkeys(keywords + tuple(k for t in topics for k in t.keywords)))
        if not keywords:
            c.err("aucun mot-clé : ajoutez « keywords » ou des « topics » (servent à trier les articles)")

        hours = c.get("send_hours_utc", list, []) or []
        if not all(isinstance(h, int) and not isinstance(h, bool) and h in HOURS for h in hours):
            c.err("« send_hours_utc » : liste d'heures UTC entières de 0 à 23, ex. [5, 11, 17]")
            hours = []
        elif len(set(hours)) != len(hours):
            c.err("« send_hours_utc » : une heure apparaît deux fois")
        briefings.append(Briefing(
            id=c.get("id", str), emoji=c.get("emoji", str, ""), title=c.get("title", str),
            subtopics=c.get("subtopics", str), feeds=tuple(feed_refs), queries=tuple(queries),
            keywords=keywords, exclude=c.str_list("exclude", []),
            required_regions=c.str_list("required_regions", [], choices=REGIONS),
            instructions=c.get("instructions", str), special_section=c.get("special_section", str, ""),
            topics=tuple(topics), share_stories=c.get("share_stories", bool, False),
            send_hours_utc=tuple(sorted(set(hours))),
            min_words=c.get("min_words", int, None, min_value=1),
            max_words=c.get("max_words", int, None, min_value=1),
            exclude_strict=c.str_list("exclude_strict", []),
        ))
        bmin = briefings[-1].min_words or settings.min_words
        bmax = briefings[-1].max_words or settings.max_words
        if isinstance(bmin, int) and isinstance(bmax, int) and bmin >= bmax:
            c.err(f"« min_words » ({bmin}) doit être plus petit que « max_words » ({bmax})")
        if not feed_refs and not queries:
            c.err("aucune source : ajoutez au moins un flux (feeds) ou une recherche (queries)")
    _ids_unique(errors, "[[briefing]]", [b.id for b in briefings if b.id])
    if not briefings:
        errors.append("aucun thème [[briefing]] n'est défini")

    if errors:
        raise ConfigError(errors)

    return Config(
        settings=settings, system_prompt=system_prompt, models=tuple(models),
        feeds=feeds, briefings=tuple(briefings), source_path=path, outlets=tuple(outlets),
        ranking=ranking,
    )
