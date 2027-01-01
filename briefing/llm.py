"""Station 6 — one client for every OpenAI-compatible provider, with a fallback chain.

OpenRouter, Google Gemini and Mistral all accept the same request format
(POST <base_url>/chat/completions), so a provider is just: base_url + model + key.

For each model in config order:
  - retry on overload (429, 5xx, timeout) with increasing waits, honouring Retry-After
  - skip immediately if the model is withdrawn/unknown (404, "no endpoints") or the key
    is missing/invalid (401/403)
  - treat an empty answer as a failure (reasoning models can spend all tokens thinking)
  - give each model a time budget (MODEL_BUDGET_S): a stuck model cannot eat the whole run
  - once OpenRouter says the account's FREE daily quota is used up, skip every OpenRouter
    free model for the rest of the run (retrying them only wastes minutes)
The API key is read from the environment and never logged.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import requests

from .models import ModelConfig

RETRIES_PER_MODEL = 2            # attempts after the first one, on transient errors
BACKOFF_S = (10, 30)             # waits before retry 1 and retry 2
MAX_WAIT_S = 60                  # cap on a provider's Retry-After
TIMEOUT_S = 240                  # long answers (1,500 words) can take minutes on free tiers
MODEL_BUDGET_S = 480             # no new retry on a model once this much time went into it
MIN_CHARS = 50                   # shorter than this = empty/broken answer
APP_HEADERS = {"X-Title": "Veille quotidienne"}   # optional, shown in the OpenRouter dashboard


class LLMError(Exception):
    pass


class EmptyAnswer(LLMError):
    """The model answered, but with (almost) nothing — often transient."""


class QuotaExhausted(LLMError):
    """OpenRouter's free-model daily quota is used up: every free model there fails until 00:00 UTC."""


class TruncatedAnswer(LLMError):
    """The model stopped because it ran out of tokens (finish_reason = "length"): the text is cut
    off mid-way and must never be published. Often transient (thinking length varies)."""


@dataclass
class Attempt:
    model_id: str
    ok: bool
    detail: str
    elapsed_s: float


@dataclass
class LLMResult:
    text: str
    model_id: str
    attempts: list[Attempt] = field(default_factory=list)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


def api_key(model: ModelConfig) -> str:
    return os.environ.get(model.api_key_env, "").strip()


def is_openrouter_free(model: ModelConfig) -> bool:
    return model.provider == "openrouter" and (model.model.endswith(":free") or model.model == "openrouter/free")


# set once OpenRouter answers "free-models-per-day"; lasts for this process (one run)
_free_quota_exhausted = False


def reset_quota_state() -> None:
    global _free_quota_exhausted
    _free_quota_exhausted = False


def request_body(model: ModelConfig, messages: list[dict], max_tokens: int | None = None) -> dict:
    body = {"model": model.model, "messages": messages, "temperature": model.temperature,
            "max_tokens": max_tokens or model.max_output_tokens}
    if model.provider == "openrouter":          # OpenRouter-only options (others may refuse them)
        if model.reasoning_max_tokens:
            body["reasoning"] = {"max_tokens": model.reasoning_max_tokens}
        if model.provider_sort:
            body["provider"] = {"sort": model.provider_sort}
    return body


def _retry_after(resp: requests.Response | None) -> float | None:
    if resp is None:
        return None
    value = resp.headers.get("Retry-After")
    try:
        return min(float(value), MAX_WAIT_S) if value else None
    except ValueError:
        return None


def _error_text(resp: requests.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, list) and data:      # Gemini: [{"error": {...}}]
            data = data[0]
        err = data.get("error", data) if isinstance(data, dict) else data
        msg = err.get("message", "") if isinstance(err, dict) else str(err)
    except ValueError:
        msg = resp.text
    return " ".join(str(msg).split())[:200]


def call_model(model: ModelConfig, messages: list[dict], max_tokens: int | None = None,
               timeout: float = TIMEOUT_S, min_chars: int = MIN_CHARS,
               allow_truncated: bool = False) -> tuple[str, dict]:
    """One request to one model. Returns (text, usage). Raises requests/LLM errors."""
    key = api_key(model)
    if not key:
        raise LLMError(f"clé absente : variable {model.api_key_env} non définie")
    resp = requests.post(
        model.base_url.rstrip("/") + "/chat/completions",
        timeout=timeout,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", **APP_HEADERS},
        json=request_body(model, messages, max_tokens),
    )
    if resp.status_code >= 400:
        text = _error_text(resp)
        if resp.status_code == 429 and "free-models-per-day" in text and is_openrouter_free(model):
            raise QuotaExhausted(f"HTTP 429 : quota gratuit du jour épuisé ({text[:80]})")
        raise requests.HTTPError(f"HTTP {resp.status_code} : {text}", response=resp)
    data = resp.json()
    if isinstance(data, list):                  # Gemini wraps some answers in a list
        data = data[0] if data and isinstance(data[0], dict) else {"error": data or "réponse vide"}
    if data.get("error"):                       # some providers answer 200 with an error body
        raise LLMError(f"erreur du fournisseur : {_error_text(resp)}")
    choices = data.get("choices") or []
    text = ((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
    finish = choices[0].get("finish_reason") if choices else None
    if len(text) < min_chars:
        raise EmptyAnswer(f"réponse vide ou trop courte ({len(text)} caractères, fin : {finish})")
    if finish == "length" and not allow_truncated:
        raise TruncatedAnswer(f"réponse tronquée : limite de {max_tokens or model.max_output_tokens} "
                              f"jetons atteinte ({len(text.split())} mots reçus)")
    return text, data.get("usage") or {}


def _transient(e: Exception) -> bool:
    if isinstance(e, (requests.Timeout, requests.ConnectionError)):
        return True
    if isinstance(e, requests.HTTPError) and e.response is not None:
        return e.response.status_code in (408, 409, 425, 429, 500, 502, 503, 504)
    return isinstance(e, (EmptyAnswer, TruncatedAnswer))     # both often transient


def generate(messages: list[dict], models: tuple[ModelConfig, ...] | list[ModelConfig],
             log=print, sleep=time.sleep) -> LLMResult:
    """Try each enabled model in order until one answers. Raises LLMError if all fail."""
    global _free_quota_exhausted
    attempts: list[Attempt] = []
    for model in [m for m in models if m.enabled]:
        if _free_quota_exhausted and is_openrouter_free(model):
            attempts.append(Attempt(model.id, False, "ignoré : quota gratuit OpenRouter épuisé", 0.0))
            continue
        model_start = time.monotonic()
        for attempt in range(RETRIES_PER_MODEL + 1):
            start = time.monotonic()
            try:
                text, usage = call_model(model, messages)
                attempts.append(Attempt(model.id, True, "ok", time.monotonic() - start))
                return LLMResult(text, model.id, attempts, usage.get("prompt_tokens"),
                                 usage.get("completion_tokens"))
            except Exception as e:
                detail = f"{type(e).__name__}: {e}"[:240]
                attempts.append(Attempt(model.id, False, detail, time.monotonic() - start))
                log(f"    ✗ {model.id} (essai {attempt + 1}) : {detail}")
                if isinstance(e, QuotaExhausted):
                    _free_quota_exhausted = True
                    log("      quota gratuit OpenRouter épuisé : modèles gratuits OpenRouter ignorés jusqu'à la fin")
                    break
                if not _transient(e) or attempt == RETRIES_PER_MODEL:
                    break                                   # next model
                resp = getattr(e, "response", None)
                wait = _retry_after(resp) or BACKOFF_S[min(attempt, len(BACKOFF_S) - 1)]
                if time.monotonic() - model_start + wait > MODEL_BUDGET_S:
                    log(f"      {model.id} trop lent ({time.monotonic() - model_start:.0f} s) : modèle suivant")
                    break
                log(f"      nouvel essai dans {wait:.0f} s")
                sleep(wait)
    raise LLMError("aucun modèle d'IA n'a répondu — " +
                   "; ".join(f"{a.model_id}: {a.detail}" for a in attempts[-3:]))


# --------------------------------------------------------------------------
# OpenRouter account / catalogue (official endpoints)
# --------------------------------------------------------------------------
OPENROUTER = "https://openrouter.ai/api/v1"


def openrouter_key_info(key: str) -> dict:
    """GET /key — limits and usage of the current key."""
    r = requests.get(f"{OPENROUTER}/key", headers={"Authorization": f"Bearer {key}"}, timeout=20)
    r.raise_for_status()
    return r.json().get("data", {})


def openrouter_free_models() -> list[dict]:
    """GET /models — public catalogue; keep the free ones (price 0 or id ending in ':free')."""
    r = requests.get(f"{OPENROUTER}/models", timeout=30)
    r.raise_for_status()
    out = []
    for m in r.json().get("data", []):
        pricing = m.get("pricing") or {}
        free = m.get("id", "").endswith(":free") or (
            str(pricing.get("prompt")) in ("0", "0.0") and str(pricing.get("completion")) in ("0", "0.0"))
        if free:
            out.append(m)
    return out
