"""`models` command — which AI models work today, and what are this key's limits?"""
from __future__ import annotations

import time

from .llm import api_key, call_model, openrouter_free_models, openrouter_key_info
from .models import Config

PING = [{"role": "user", "content": "Réponds uniquement par le mot : OK"}]
INTERESTING = ("deepseek", "qwen", "llama", "gemma", "mistral", "glm", "kimi", "gpt-oss", "nemotron")


def check_models(cfg: Config, log=print) -> int:
    failures = 0
    or_models = [m for m in cfg.models if m.provider == "openrouter"]
    key = api_key(or_models[0]) if or_models else ""

    # 1. Key limits (OpenRouter)
    if or_models:
        log("== Clé OpenRouter")
        if not key:
            log(f"  ❌ variable {or_models[0].api_key_env} absente (fichier .env ?)")
            failures += 1
        else:
            try:
                info = openrouter_key_info(key)
                log(f"  ✅ clé valide · offre gratuite : {info.get('is_free_tier')} · "
                    f"limite de crédit : {info.get('limit')} · utilisé : {info.get('usage')}")
                if info.get("rate_limit"):
                    log(f"  limite de débit : {info['rate_limit']}")
            except Exception as e:
                log(f"  ❌ {type(e).__name__}: {e}")
                failures += 1

    # 2. Free catalogue today
    catalogue = {}
    try:
        free = openrouter_free_models()
        catalogue = {m["id"]: m for m in free}
        log(f"\n== Modèles gratuits sur OpenRouter aujourd'hui : {len(free)}")
        picks = sorted((m for m in free if any(k in m["id"] for k in INTERESTING)),
                       key=lambda m: -(m.get("context_length") or 0))
        for m in picks[:20]:
            log(f"  · {m['id']:<55} contexte {m.get('context_length') or '?':>7}")
    except Exception as e:
        log(f"\n== Catalogue indisponible : {type(e).__name__}: {e}")

    # 3. Configured models: present in catalogue? live ping
    log("\n== Modèles configurés (ordre d'essai)")
    for m in cfg.models:
        if not m.enabled:
            log(f"  ⏸  {m.id:<24} désactivé")
            continue
        listed = ""
        if m.provider == "openrouter" and catalogue and m.model not in catalogue:
            listed = "  ⚠️ absent du catalogue gratuit"
        start = time.monotonic()
        try:
            # a 2-word ping only checks that the model answers; a cut-off "OK" is fine here
            text, _ = call_model(m, PING, max_tokens=200, timeout=90, min_chars=1, allow_truncated=True)
            log(f"  ✅ {m.id:<24} {m.model:<45} {time.monotonic() - start:5.1f} s  « {text[:30]} »{listed}")
        except Exception as e:
            failures += 1
            log(f"  ❌ {m.id:<24} {m.model:<45} {time.monotonic() - start:5.1f} s  "
                f"{type(e).__name__}: {str(e)[:120]}{listed}")
    return failures
