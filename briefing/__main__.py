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

NOT_YET: dict[str, str] = {}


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

    # Editions per day and the AI budget they need
    from .editions import hours_of, requests_per_day
    log("\nÉditions par jour (UTC) :")
    for b in cfg.briefings:
        hs = hours_of(cfg, b)
        log(f"  {b.emoji} {b.id:<14} {len(hs)} × " + ", ".join(f"{h:02d}:20" for h in hs)
            + ("  (1re = synthèse complète, suivantes = mises à jour)" if len(hs) > 1 else ""))
    n, avg = requests_per_day(cfg)
    limit = cfg.settings.ai_requests_per_day
    worst = n * (2 * (2 if cfg.settings.fact_check else 1) + 1)   # rewrite + condense on every edition
    log(f"Budget IA : {n} édition(s)/jour ≈ {avg:.0f} requêtes un jour normal, jusqu'à ~{worst} un mauvais jour "
        f"(limite du compte : {limit}/jour ; les mises à jour sans nouveauté ne coûtent rien)")
    if avg > limit:
        log(f"⚠ trop d'éditions pour la limite de {limit} requêtes/jour : des synthèses échoueront chaque jour. "
            "Réduisez send_hours_utc, ou achetez une fois 10 $ de crédit OpenRouter (limite portée à 1000/jour) "
            "puis mettez ai_requests_per_day = 1000 dans [delivery].")
    elif worst > limit:
        log(f"⚠ les jours difficiles (réécritures, raccourcissements), {worst} requêtes peuvent dépasser la limite "
            f"de {limit} : les dernières éditions de la journée risquent d'échouer.")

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
    from .pipeline import prepare_day
    cfg = load_config(args.config)
    prepare_day(cfg, select_briefings(cfg, args.only), partial=bool(args.only), log=log)
    return 0


from .pipeline import save_selections  # noqa: E402  (shared with run)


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
    stats = enrich_selected(cfg, selections, articles)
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
    from .prompts import arrange_articles, build_messages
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
                chosen, _ = arrange_articles(chosen, cfg.settings.max_title_only, b)
                from .generate import theme_config
                msgs = build_messages(theme_config(cfg, b), b, chosen, missing, empty_topics=load_empty_topics(b.id))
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
    p = sub.add_parser("run", help="chaîne complète : collecte, rédaction, contrôles, page (et envoi)")
    p.add_argument("--only", help="identifiant d'un seul thème")
    p.add_argument("--send", action="store_true",
                   help="envoyer sur Telegram (sinon : mode test, rien n'est envoyé)")
    p.add_argument("--editions", help="éditions à produire, ex. « geopolitique@05 ia@11 » (donné par "
                                      "la vérification horaire) ; sinon l'édition dont l'heure est venue")
    p = sub.add_parser("send", help="envoyer sur Telegram les synthèses déjà rédigées aujourd'hui")
    p.add_argument("--only", help="identifiant d'un seul thème")
    sub.add_parser("telegram-test", help="vérifier le token et envoyer un message de test (sans IA)")
    sub.add_parser("telegram-setup", help="trouver le chat ID des personnes qui ont écrit au bot")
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
        if args.command == "run":
            from .run import run_daily
            cfg = load_config(args.config)
            if args.editions:          # from the hourly check: « geopolitique@05 ia@11 »
                from .editions import parse_slots
                slots = parse_slots(args.editions, cfg)
                briefings = [b for b in cfg.briefings if b.id in slots]
            else:                      # by hand: the edition whose hour has come
                slots, briefings = {}, select_briefings(cfg, args.only)
            return run_daily(cfg, briefings, deliver=args.send, log=log, slots=slots).exit_code
        if args.command == "send":
            from .deliver import TelegramError, deliver_day
            cfg = load_config(args.config)
            articles = _load_cache() or []
            try:
                res = deliver_day(cfg, select_briefings(cfg, args.only), articles, log=log)
            except TelegramError as e:
                log(f"❌ {e}")
                return 1
            return 1 if any(r.status == "failed" for r in res) else 0
        if args.command == "telegram-test":
            from .deliver import send_test
            return 0 if send_test(log) else 1
        if args.command == "telegram-setup":
            from .deliver import TelegramError, recent_chats
            try:
                chats = recent_chats()
            except TelegramError as e:
                log(f"❌ {e}")
                return 1
            if not chats:
                log("Aucun message reçu : ouvrez le bot dans Telegram, appuyez sur « Démarrer » et écrivez-lui.")
            for c in chats:
                log(f"chat ID {c['id']} — {c['type']} — {c['name']} {('@' + c['username']) if c['username'] else ''}")
            return 0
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
