"""Catalogue fetching, context-window probes, modality checks, and model listing
for `OpenAiCompatibleHttpEngine`.

Internal module composed by `engines/openai_compat_http.py`.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING, Any

import httpx

from .._generated.models import DriverModel
from ._catalogue import (
    _LIST_TIMEOUT,
    _SHOW_CONCURRENCY,
    _SHOW_TIMEOUT,
    CatalogueError,
    from_lmstudio,
    from_openai_list,
    from_openrouter,
    ollama_entry,
    upstream_words,
    with_openrouter_images,
    with_openrouter_videos,
)
from ._compat_payload import (
    _NO_SUCH_PATH,
    COMPAT_LOGGER_NAME,
    _is_plausible_chat_model,
    _only_or_named,
    classify_openai_model,
)

if TYPE_CHECKING:
    from .openai_compat_http import OpenAiCompatibleHttpEngine

log = logging.getLogger(COMPAT_LOGGER_NAME)

# How long a discovered context window is trusted before the backend is asked again.
_CONTEXT_TTL_SECONDS = 300.0

# How long a *miss* is remembered.
_CONTEXT_MISS_TTL = 30.0

# Total wall-clock the three probes share.
_CONTEXT_PROBE_BUDGET_SECONDS = 2.0

# Per-request deadline for the three context probes.
_CONTEXT_PROBE_TIMEOUT = httpx.Timeout(_CONTEXT_PROBE_BUDGET_SECONDS, connect=2.0)


async def fetch_catalogue(engine: OpenAiCompatibleHttpEngine) -> list[DriverModel]:
    """Read this account's list from the provider's own listing."""
    client = engine._client()
    headers = engine._headers()
    source = engine._dialect.catalogue

    async def read(path: str) -> Any:
        response = await client.get(path, headers=headers, timeout=_LIST_TIMEOUT)
        if response.status_code >= 400:
            raise CatalogueError(
                f"{source} refused the model list ({response.status_code}): "
                f"{upstream_words(response)}"
            )
        try:
            return response.json()
        except ValueError as e:
            raise CatalogueError(f"{source}'s model list was not JSON") from e

    if source == "openrouter":
        models = from_openrouter(await read("/v1/models/user?output_modalities=all"))
        try:
            images = await read("/v1/images/models")
        except (CatalogueError, httpx.HTTPError) as e:
            log.warning(
                "OpenRouter's image model list could not be read (%s); image models are "
                "served without their listed settings until the next refresh",
                e,
            )
        else:
            models = with_openrouter_images(models, images)
        try:
            videos = await read("/v1/videos/models")
        except (CatalogueError, httpx.HTTPError) as e:
            log.warning(
                "OpenRouter's video model list could not be read (%s); video models are "
                "served without their listed settings until the next refresh",
                e,
            )
        else:
            models = with_openrouter_videos(models, videos)
        return [engine._with_fixed_temperature(m) for m in models]
    if source == "ollama":
        body = await read("/api/tags")
        listed = body.get("models") if isinstance(body, dict) else None
        names = [
            m.get("name") or m.get("model")
            for m in (listed if isinstance(listed, list) else [])
            if isinstance(m, dict)
        ]
        gate = asyncio.Semaphore(_SHOW_CONCURRENCY)

        async def show(name: str) -> dict[str, Any] | None:
            async with gate:
                try:
                    answer = await client.post(
                        "/api/show",
                        headers=headers,
                        json={"model": name},
                        timeout=_SHOW_TIMEOUT,
                    )
                    if answer.status_code >= 400:
                        return None
                    shown = answer.json()
                    return shown if isinstance(shown, dict) else None
                except (httpx.HTTPError, ValueError):
                    return None

        valid = [n for n in names if isinstance(n, str) and n]
        shows = await asyncio.gather(*(show(n) for n in valid))
        return [
            ollama_entry(name, shown, engine.engine_defaults(name))
            for name, shown in zip(valid, shows, strict=True)
        ]
    if source == "lmstudio":
        try:
            return from_lmstudio(await read("/api/v0/models"), engine.engine_defaults())
        except CatalogueError:
            pass
    body = await read("/v1/models")
    classify = classify_openai_model if engine._filter_models else None
    return [
        engine._with_chat_tools(engine._with_fixed_temperature(m))
        for m in from_openai_list(body, engine.engine_defaults(), classify=classify)
    ]


async def probe_modality(engine: OpenAiCompatibleHttpEngine, modality: str) -> bool:
    """Confirm `modality` on a loaded llama.cpp model without caching across restarts."""
    try:
        async with asyncio.timeout(2.0):
            client = engine._client()
            response = await client.get("/props", headers=engine._headers(), timeout=2.0)
            if response.status_code != 200:
                return False
            props = response.json()
            if not isinstance(props, dict):
                return False
            modalities = props.get("modalities")
            if not isinstance(modalities, dict) or modalities.get(modality) is not True:
                return False
            response = await client.get("/v1/models", headers=engine._headers(), timeout=2.0)
            if response.status_code != 200:
                return False
            body = response.json()
            models = body.get("data") if isinstance(body, dict) else None
            return bool(
                isinstance(models, list)
                and len(models) == 1
                and isinstance(models[0], dict)
                and models[0].get("id") == engine._upstream_model_id
            )
    except (httpx.HTTPError, ValueError, TimeoutError):
        return False


async def context_window(engine: OpenAiCompatibleHttpEngine) -> int | None:
    """The context window this backend resolved, read back from it."""
    now = time.perf_counter()
    if engine._context_window_checked_at is not None:
        ttl = _CONTEXT_TTL_SECONDS if engine._context_window is not None else _CONTEXT_MISS_TTL
        if now - engine._context_window_checked_at < ttl:
            return engine._context_window

    deadline = now + _CONTEXT_PROBE_BUDGET_SECONDS
    found: int | None = None
    try:
        client = engine._client()
        for source in (engine._ctx_llama_cpp, engine._ctx_vllm, engine._ctx_ollama):
            if time.perf_counter() >= deadline:
                break
            try:
                found = await source(client)
            except (httpx.HTTPError, ValueError, TypeError, KeyError):
                found = None
            if found is not None:
                break
    except (httpx.HTTPError, ValueError):
        found = None

    engine._context_window_checked_at = time.perf_counter()
    if found is not None:
        if found != engine._context_window:
            log.info(
                "backend at %s reports a context window of %d tokens",
                engine._base_url,
                found,
            )
        engine._context_window = found
    return engine._context_window


async def ctx_llama_cpp(
    engine: OpenAiCompatibleHttpEngine, client: httpx.AsyncClient
) -> int | None:
    """`GET /props` -- what `llama-server` resolved, post-clamp."""
    response = await client.get("/props", headers=engine._headers(), timeout=_CONTEXT_PROBE_TIMEOUT)
    if response.status_code in _NO_SUCH_PATH:
        engine._llama_cpp = False
        return None
    if response.status_code >= 400:
        return None
    props = response.json()
    if not isinstance(props, dict):
        engine._llama_cpp = False
        return None
    settings = props.get("default_generation_settings")
    value = settings.get("n_ctx") if isinstance(settings, dict) else None
    if value is None:
        value = props.get("n_ctx")
    found = value if isinstance(value, int) and value > 0 else None
    engine._llama_cpp = found is not None and not str(
        props.get("build_info", "")
    ).lower().startswith("strata")
    return found


async def ctx_vllm(engine: OpenAiCompatibleHttpEngine, client: httpx.AsyncClient) -> int | None:
    """`GET /v1/models` -- vLLM puts `max_model_len` on each card."""
    response = await client.get(
        "/v1/models", headers=engine._headers(), timeout=_CONTEXT_PROBE_TIMEOUT
    )
    if response.status_code >= 400:
        return None
    body = response.json()
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, list):
        return None
    cards = [c for c in data if isinstance(c, dict)]
    card = _only_or_named(cards, engine._upstream_model_id, keys=("id",))
    value = card.get("max_model_len") if card else None
    return value if isinstance(value, int) and value > 0 else None


async def ctx_ollama(engine: OpenAiCompatibleHttpEngine, client: httpx.AsyncClient) -> int | None:
    """`GET /api/ps` -- the window Ollama chose for a loaded model."""
    response = await client.get(
        "/api/ps",
        headers=engine._headers(),
        timeout=_CONTEXT_PROBE_TIMEOUT,
    )
    if response.status_code >= 400:
        return None
    body = response.json()
    models = body.get("models") if isinstance(body, dict) else None
    if not isinstance(models, list):
        return None
    entries = [m for m in models if isinstance(m, dict)]
    entry = _only_or_named(entries, engine._upstream_model_id, keys=("name", "model"))
    value = entry.get("context_length") if entry else None
    return value if isinstance(value, int) and value > 0 else None


async def list_models(engine: OpenAiCompatibleHttpEngine) -> list[str]:
    """Live-fetch the model catalog from the configured base URL."""
    headers: dict[str, str] = {"Accept": "application/json"}
    if engine._api_key:
        headers["Authorization"] = f"Bearer {engine._api_key}"
    try:
        response = await engine._client().get(
            "/v1/models", headers=headers, timeout=httpx.Timeout(15.0, connect=5.0)
        )
        if response.status_code >= 400:
            return []
        body = response.json()
    except (httpx.HTTPError, ValueError):
        return []
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, list):
        return []
    ids: list[str] = []
    for entry in data:
        if not isinstance(entry, dict):
            continue
        mid = entry.get("id")
        if not isinstance(mid, str):
            continue
        if engine._filter_models and not _is_plausible_chat_model(mid):
            continue
        ids.append(mid)
    ids.sort()
    return ids
