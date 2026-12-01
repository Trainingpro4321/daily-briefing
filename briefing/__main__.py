"""Command-line entry point:  python -m briefing <command>

Commands that are not built yet say which step will implement them.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import ConfigError, load_config
from .utils import log

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "output"

NOT_YET = {
    "run": "étapes 4 à 10",
}


def cmd_check_config(args) -> int:
    cfg = load_config(args.config)
    log(f"✅ Configuration valide : {cfg.source_path}")
    log("")
    enabled_feeds = [f for f in cfg.feeds.values() if f.enabled]
    n_sitemaps = sum(1 for f in enabled_feeds if f.type == "sitemap")
    log(f"Sources : {len(enabled_feeds)} actives / {len(cfg.feeds)} "
        f"({len(enabled_feeds) - n_sitemaps} flux RSS, {n_sitemaps} sitemaps)")
    log(f"Modèles d'IA (ordre d'essai) : "
        + ", ".join(m.id for m in cfg.models if m.enabled))
    log("")
    log(f"{'Thème':<16}{'Flux':>6}{'Recherches':>12}{'Mots-clés':>11}  Points de vue requis")
    for b in cfg.briefings:
        regions = ", ".join(b.required_regions) or "-"
        log(f"{b.emoji} {b.id:<14}{len(b.feeds):>5}{len(b.queries):>12}{len(b.keywords):>11}  {regions}")

    # Coverage of required viewpoints by curated feeds (not counting Google News)
    for b in cfg.briefings:
        if not b.required_regions:
            continue
        covered = {f.region for f in b.feeds if f.enabled}
        missing = [r for r in b.required_regions if r not in covered]
        if missing:
            log(f"\n⚠ {b.id} : aucun flux dédié pour : {', '.join(missing)} "
                "(dépend alors uniquement de Google Actualités)")
    return 0


def select_briefings(cfg, only: str | None):
    if not only:
        return list(cfg.briefings)
    try:
        return [cfg.briefing(only)]
    except KeyError:
        ids = ", ".join(b.id for b in cfg.briefings)
        raise SystemExit(f"Thème inconnu : « {only} ». Choix possibles : {ids}")


def cmd_sources(args) -> int:
    from .sources_report import run_sources
    cfg = load_config(args.config)
    briefings = select_briefings(cfg, args.only)
    log(f"Vérification des sources pour {len(briefings)} thème(s)…")
    path, report, ok = run_sources(cfg, briefings, OUTPUT_DIR)
    log(report)
    log(f"Rapport enregistré : {path}")
    return 0 if ok else 1


def cmd_collect(args) -> int:
    """Full data pipeline: fetch → clean → dedupe → rank → full text → cache."""
    from .pipeline import (collect_articles, collect_report, enrich_report, enrich_selected,
                           rank_all, resolve_selected)
    from .storage import save_articles, save_text
    cfg = load_config(args.config)
    briefings = select_briefings(cfg, args.only)
    res = collect_articles(cfg, briefings)
    report = collect_report(cfg, res)
    log("")
    log(report.split("## Points de vue")[0].split("## Échantillon")[0])
    log(f"Rapport complet : {save_text('collect.md', report)}")
    log("")
    selections = rank_all(cfg, briefings, res.articles)
    resolved = resolve_selected(cfg, selections, res.articles)
    stats = enrich_selected(cfg, selections)
    to_save = res.articles
    if args.only:
        # Partial run: update the day's cache, never wipe the other briefings' articles
        from .storage import load_articles, merge_cache
        try:
            to_save = merge_cache(load_articles(), res.articles, [b.id for b in briefings])
        except FileNotFoundError:
            pass
    log(f"Articles enregistrés : {save_articles(to_save)}")
    save_text("enrich.md", enrich_report(cfg, selections, stats, resolved))
    log("")
    save_selections(cfg, selections)
    return 0


def save_selections(cfg, selections) -> None:
    import json
    from .rank import selection_report, selection_to_json
    from .storage import day_dir, save_text
    for sel in selections:
        d = day_dir() / sel.briefing_id
        d.mkdir(exist_ok=True)
        (d / "selected.json").write_text(
            json.dumps(selection_to_json(sel), ensure_ascii=False, indent=1), encoding="utf-8")
    report = selection_report(cfg, selections)
    path = save_text("selection.md", report)
    log(report.split("\nScore =")[0])
    log(f"Détail : {path}  (+ <thème>/selected.json)")
    from .rank import append_topic_history, topic_report
    from .storage import OUTPUT, today
    topics = topic_report(cfg, selections)
    log(f"Sujets : {save_text('topics.md', topics)}")
    if len(selections) == len(cfg.briefings):          # full runs only, so days are comparable
        append_topic_history(OUTPUT / "topic_history.csv", today(), selections)
    empty = [(sel.briefing_id, t) for sel in selections for t in sel.empty_topics]
    if empty:
        log("Sujets sans article retenu aujourd'hui : " + " ; ".join(f"{b} › {t}" for b, t in empty))


def _load_cache():
    from .storage import load_articles
    try:
        return load_articles()
    except FileNotFoundError as e:
        log(str(e))
        return None


def cmd_rank(args) -> int:
    """Re-rank cached articles (fast; keeps any full text already downloaded)."""
    from .pipeline import rank_all
    cfg = load_config(args.config)
    articles = _load_cache()
    if articles is None:
        return 1
    save_selections(cfg, rank_all(cfg, select_briefings(cfg, args.only), articles))
    return 0


def cmd_enrich(args) -> int:
    """Rank cached articles, then download full text for the selected ones."""
    from .pipeline import enrich_report, enrich_selected, rank_all, resolve_selected
    from .storage import save_articles, save_text
    cfg = load_config(args.config)
    articles = _load_cache()
    if articles is None:
        return 1
    selections = rank_all(cfg, select_briefings(cfg, args.only), articles)
    resolved = resolve_selected(cfg, selections, articles)
    stats = enrich_selected(cfg, selections)
    save_articles(articles)
    save_selections(cfg, selections)
    report = enrich_report(cfg, selections, stats, resolved)
    log(report.split("\n## Échecs")[0])
    log(f"Détail : {save_text('enrich.md', report)}")
    return 0


def cmd_generate(args) -> int:
    """AI step only, from the saved selection. One briefing failing never stops the others."""
    from .generate import generate_briefing, load_empty_topics, load_selection
    from .llm import LLMError
    from .prompts import build_messages
    from .storage import day_dir
    cfg = load_config(args.config)
    articles = _load_cache()
    if articles is None:
        return 1
    failed = []
    for b in select_briefings(cfg, args.only):
        log(f"\n=== {b.emoji} {b.title}")
        try:
            if args.prompt_only:
                chosen, missing = load_selection(b.id, articles)
                msgs = build_messages(cfg, b, chosen, missing, empty_topics=load_empty_topics(b.id))
                path = day_dir() / b.id / "prompt.txt"
                path.write_text(f"===== SYSTEM =====\n{msgs[0]['content']}\n\n===== USER =====\n"
                                f"{msgs[1]['content']}", encoding="utf-8")
                log(f"  prompt écrit : {path}")
                continue
            generate_briefing(cfg, b, articles, log=log)
        except (LLMError, FileNotFoundError) as e:
            failed.append(b.id)
            log(f"  ❌ {e}")
    if not args.prompt_only:
        from .generate import render_outputs
        log(f"\nPage de lecture : {render_outputs(cfg, list(cfg.briefings), articles, log)}")
    if failed:
        log(f"\nThèmes en échec : {', '.join(failed)}")
    return 1 if failed else 0


def cmd_render(args) -> int:
    """Rebuild briefing.md + index.html from the saved AI answers (no AI call)."""
    from .generate import render_outputs
    cfg = load_config(args.config)
    articles = _load_cache()
    if articles is None:
        return 1
    log(f"Page de lecture : {render_outputs(cfg, list(cfg.briefings), articles, log)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        from dotenv import load_dotenv
        load_dotenv(PROJECT_ROOT / ".env")   # explicit path: works from any working directory
    except ImportError:
        pass

    parser = argparse.ArgumentParser(prog="briefing", description="Veille quotidienne — moteur")
    parser.add_argument("--config", help="chemin du fichier de configuration (défaut : config.toml)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check-config", help="vérifier config.toml")
    p = sub.add_parser("sources", help="tester tous les flux et recherches, rapport de couverture")
    p.add_argument("--only", help="identifiant d'un seul thème")
    p = sub.add_parser("collect", help="collecter, nettoyer, dédoublonner puis classer les articles")
    p.add_argument("--only", help="identifiant d'un seul thème")
    p = sub.add_parser("rank", help="reclasser les articles déjà collectés (rapide, sans téléchargement)")
    p.add_argument("--only", help="identifiant d'un seul thème")
    p = sub.add_parser("enrich", help="reclasser puis télécharger le texte complet des articles retenus")
    p.add_argument("--only", help="identifiant d'un seul thème")
    sub.add_parser("models", help="vérifier la clé, les modèles gratuits disponibles et les modèles configurés")
    p = sub.add_parser("generate", help="rédiger les synthèses à partir des articles déjà collectés")
    p.add_argument("--only", help="identifiant d'un seul thème")
    p.add_argument("--prompt-only", action="store_true",
                   help="écrire prompt.txt sans appeler l'IA (pour relire le prompt)")
    sub.add_parser("render", help="reconstruire briefing.md et index.html sans appeler l'IA")
    p = sub.add_parser("spotcheck", help="vérifier 20 citations tirées au hasard (critère d'acceptation)")
    p.add_argument("--n", type=int, default=20, help="nombre de citations (défaut : 20)")
    p.add_argument("--seed", type=int, help="graine du tirage (pour refaire le même tirage)")
    for name in NOT_YET:
        p = sub.add_parser(name, help=f"(à venir : {NOT_YET[name]})")
        p.add_argument("--only", help="identifiant d'un seul thème")
    args = parser.parse_args(argv)

    try:
        if args.command == "check-config":
            return cmd_check_config(args)
        if args.command == "sources":
            return cmd_sources(args)
        if args.command == "collect":
            return cmd_collect(args)
        if args.command == "rank":
            return cmd_rank(args)
        if args.command == "enrich":
            return cmd_enrich(args)
        if args.command == "generate":
            return cmd_generate(args)
        if args.command == "render":
            return cmd_render(args)
        if args.command == "spotcheck":
            from .spotcheck import run_spotcheck
            from .storage import day_dir
            cfg = load_config(args.config)
            articles = _load_cache()
            if articles is None:
                return 1
            report, _ = run_spotcheck(cfg, articles, args.n, args.seed)
            log(report.split("\n## ")[0])
            log(f"Détail : {day_dir() / 'spotcheck.md'}")
            return 0
        if args.command == "models":
            from .models_check import check_models
            return 1 if check_models(load_config(args.config), log) else 0
        log(f"Commande « {args.command} » pas encore disponible : {NOT_YET[args.command]}.")
        return 2
    except ConfigError as e:
        log(f"❌ {len(e.errors)} problème(s) dans la configuration :")
        for msg in e.errors:
            log(f"  - {msg}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
