"""Embeddings, reranking, moderation, token counting, and capability probes
for `OpenAiCompatibleHttpEngine`.

Internal module composed by `engines/openai_compat_http.py`.
"""

from __future__ import annotations

import logging
import math
import time
from typing import TYPE_CHECKING, Any

import httpx

from .._generated.models import (
    EmbedResponse,
    GenerateRequest,
    ModerateRequest,
    ModerateResponse,
    ModerationPartType,
    RerankedPassage,
    RerankPassagesRequest,
    RerankPassagesResponse,
    RerankScale,
    Usage,
)
from ..failures import input_too_long, request_id, retry_after
from ..images import attachment_kinds
from ._catalogue import upstream_words
from ._compat_payload import (
    _NO_SUCH_PATH,
    _NOT_NOW,
    COMPAT_LOGGER_NAME,
    _redact,
    _sanitize_upstream_payload,
    _timed_out,
    _usage_from_envelope,
)
from ._subprocess import CliError
from .base import ModelNotServed, ModelRequired, RerankUnsupported, TokenCountUnsupported

if TYPE_CHECKING:
    from .openai_compat_http import OpenAiCompatibleHttpEngine

log = logging.getLogger(COMPAT_LOGGER_NAME)

# A count is two small HTTP calls handled beside the slots, never a prefill.
_COUNT_TIMEOUT_SECONDS = 30.0

# How long the "do you rerank" probe may take.
_RERANK_PROBE_TIMEOUT = httpx.Timeout(5.0, connect=2.0)

# Fixed question and two passages (relevant + unrelated) to detect logit vs probability scale.
_RERANK_PROBE_QUERY = "What is the capital of France?"
_RERANK_PROBE_PASSAGES = ("Paris is the capital of France.", "Bananas are a yellow fruit.")


# --------------------------------------------------------------------------- #
# Envelope & score helpers
# --------------------------------------------------------------------------- #


def _vectors_from_envelope(body: Any, *, expected: int) -> list[list[float]]:
    """`data[].embedding`, ordered by `index`."""
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, list) or not data:
        raise CliError(f"openai_compat_http returned no embeddings: {body!r}")
    rows: list[tuple[int, list[float]]] = []
    for position, entry in enumerate(data):
        if not isinstance(entry, dict):
            raise CliError(f"openai_compat_http returned a malformed embedding entry: {entry!r}")
        vector = entry.get("embedding")
        if isinstance(vector, str):
            raise CliError(
                "openai_compat_http returned a base64 embedding for a float request; "
                "the driver asks for floats and the gateway does any encoding"
            )
        if not isinstance(vector, list) or not vector:
            raise CliError(f"openai_compat_http returned a malformed embedding: {entry!r}")
        index = entry.get("index")
        rows.append((index if isinstance(index, int) else position, [float(x) for x in vector]))
    rows.sort(key=lambda r: r[0])
    if len(rows) != expected:
        raise CliError(
            f"openai_compat_http returned {len(rows)} embeddings for {expected} inputs; "
            "order and count are the only way a caller can match vectors to text"
        )
    return [v for _, v in rows]


def _number(value: Any) -> float | None:
    """A finite number, or None."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return float(value)


def _probe_scores(body: Any) -> list[float]:
    """The scores a probe's answer carries, and none for an answer that has none."""
    results = body.get("results") if isinstance(body, dict) else None
    if not isinstance(results, list):
        return []
    scores = (_number(r.get("relevance_score")) for r in results if isinstance(r, dict))
    return [s for s in scores if s is not None]


def _rerank_scores(body: Any, *, passages: int, owed: int) -> list[tuple[int, float]]:
    """`results[].index` and `.relevance_score`, each passage once."""
    results = body.get("results") if isinstance(body, dict) else None
    if not isinstance(results, list) or not results:
        raise CliError(f"openai_compat_http returned no rerank results: {str(body)[:200]!r}")
    scored: dict[int, float] = {}
    for entry in results:
        index = entry.get("index") if isinstance(entry, dict) else None
        raw = _number(entry.get("relevance_score")) if isinstance(entry, dict) else None
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < passages
            or index in scored
            or raw is None
        ):
            raise CliError(
                f"openai_compat_http returned a malformed rerank result for {passages} "
                f"passages: {entry!r}"
            )
        scored[index] = raw
    if len(scored) < owed:
        raise CliError(
            f"openai_compat_http returned {len(scored)} rerank scores for {owed} passages; a "
            "passage is matched to its score by index alone, so none may be missing"
        )
    return list(scored.items())


def _logistic(x: float) -> float:
    """`1 / (1 + e^-x)`, overflow-safe for large negative logits."""
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _count(value: Any) -> int | None:
    """A token count, or None for anything that is not a whole number of them."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _rerank_usage(usage: Any) -> Usage | None:
    """`prompt_tokens` and `total_tokens`, the two a reranker reports."""
    if not isinstance(usage, dict):
        return None
    prompt = _count(usage.get("prompt_tokens"))
    total = _count(usage.get("total_tokens"))
    if prompt is None and total is None:
        return None
    return Usage(promptTokens=prompt, totalTokens=total)


# --------------------------------------------------------------------------- #
# Operations: moderate, embed, rerank, token count, probes
# --------------------------------------------------------------------------- #


async def moderate(
    engine: OpenAiCompatibleHttpEngine, request: ModerateRequest
) -> ModerateResponse:
    """`POST /v1/moderations` upstream (P6)."""
    started = time.perf_counter()
    target = engine.resolve_model(request.model)
    wire: list[Any]
    if request.parts:
        wire = [
            {"type": "image_url", "image_url": {"url": part.image}}
            if part.type is ModerationPartType.image
            else {"type": "text", "text": part.text or ""}
            for part in request.parts
        ]
    else:
        wire = [getattr(text, "root", text) for text in request.texts or []]
    client = engine._client()
    try:
        response = await client.post(
            "/v1/moderations",
            headers={
                **engine._headers(),
                **({"X-Request-ID": str(request.requestId)} if request.requestId else {}),
            },
            json={"model": target.upstream, "input": wire},
        )
    except httpx.ConnectTimeout as e:
        raise CliError(f"openai_compat_http could not connect: {e!r}") from e
    except httpx.TimeoutException as e:
        raise _timed_out(e, engine._timeout_seconds, "the moderation") from e
    except httpx.HTTPError as e:
        raise CliError(f"openai_compat_http moderation failed: {e!r}") from e
    if response.status_code >= 400:
        raise CliError(
            f"openai_compat_http returned {response.status_code} for a moderation: "
            f"{_redact(response.text[:500])}",
            upstream_status=response.status_code,
            retry_after_seconds=retry_after(response.headers.get("Retry-After")),
        )
    try:
        body = response.json()
        results = body["results"]
        if not isinstance(results, list):
            raise TypeError("results is not a list")
    except (ValueError, KeyError, TypeError) as e:
        raise CliError(f"openai_compat_http moderation answer was not usable: {e}") from e
    return ModerateResponse(
        id=body.get("id") if isinstance(body.get("id"), str) else None,
        results=[r for r in results if isinstance(r, dict)],
        modelId=engine._public_model_id(body.get("model"), target),
        latencyMs=int((time.perf_counter() - started) * 1000),
    )


async def embed(
    engine: OpenAiCompatibleHttpEngine, inputs: list[str], *, model: str | None = None
) -> EmbedResponse:
    """`POST /v1/embeddings` upstream, always asking for floats."""
    started = time.perf_counter()
    target = engine.resolve_model(model)
    payload: dict[str, Any] = {"model": target.upstream, "input": inputs}

    client = engine._client()
    try:
        response = await client.post(
            "/v1/embeddings",
            headers={
                **engine._headers(),
                **({"X-Request-ID": str(request_id.get())} if request_id.get() else {}),
            },
            json=payload,
        )
    except httpx.ConnectTimeout as e:
        raise CliError(f"openai_compat_http could not connect: {e!r}") from e
    except httpx.TimeoutException as e:
        raise _timed_out(e, engine._timeout_seconds, "the embeddings request") from e
    except httpx.HTTPError as e:
        raise CliError(f"openai_compat_http embeddings request failed: {e!r}") from e

    if response.status_code >= 400:
        raise CliError(
            f"openai_compat_http returned {response.status_code} for embeddings: "
            f"{_redact(response.text[:500])}",
            upstream_status=response.status_code,
            retry_after_seconds=retry_after(response.headers.get("Retry-After")),
        )
    try:
        body = response.json()
    except ValueError as e:
        raise CliError(
            f"openai_compat_http returned non-JSON for embeddings: {response.text[:200]!r}"
        ) from e

    vectors = _vectors_from_envelope(body, expected=len(inputs))
    return EmbedResponse(
        embeddings=vectors,
        modelId=engine._public_model_id(body.get("model"), target),
        backend=engine.backend_kind,
        usage=_usage_from_envelope(body.get("usage") or {}),
        latencyMs=int((time.perf_counter() - started) * 1000),
    )


async def rerank(
    engine: OpenAiCompatibleHttpEngine, request: RerankPassagesRequest
) -> RerankPassagesResponse:
    """`POST /v1/rerank` upstream (MR6)."""
    started = time.perf_counter()
    target = engine.resolve_model(request.model)
    if target.entry is not None:
        raise RerankUnsupported(
            f"{target.id!r} is a model on an account, and no account sorts results yet"
        )
    passages = [document.root for document in request.documents]
    payload: dict[str, Any] = {
        "model": target.upstream,
        "query": request.query,
        "documents": passages,
    }
    if request.topN is not None:
        payload["top_n"] = request.topN
    try:
        response = await engine._client().post(
            "/v1/rerank",
            headers={
                **engine._headers(),
                **({"X-Request-ID": str(request.requestId)} if request.requestId else {}),
            },
            json=payload,
        )
    except httpx.ConnectTimeout as e:
        raise CliError(f"openai_compat_http could not connect: {e!r}") from e
    except httpx.TimeoutException as e:
        raise _timed_out(e, engine._timeout_seconds, "the rerank") from e
    except httpx.HTTPError as e:
        raise CliError(f"openai_compat_http rerank request failed: {e!r}") from e

    if response.status_code >= 400:
        raise engine._rerank_failure(response)
    try:
        body = response.json()
    except ValueError as e:
        raise CliError(
            f"openai_compat_http returned non-JSON for a rerank: {response.text[:200]!r}"
        ) from e

    owed = len(passages) if request.topN is None else min(request.topN, len(passages))
    scored = _rerank_scores(body, passages=len(passages), owed=owed)
    scale = engine._scale_of([raw for _, raw in scored])
    rows = [
        RerankedPassage(
            index=index,
            score=_logistic(raw) if scale is RerankScale.logit else raw,
            rawScore=raw,
        )
        for index, raw in scored
    ]
    rows.sort(key=lambda row: (-row.score, row.index))
    if request.topN is not None:
        rows = rows[: request.topN]
    return RerankPassagesResponse(
        results=rows,
        scale=scale,
        modelId=engine._public_model_id(body.get("model"), target),
        backend=engine.backend_kind,
        usage=_rerank_usage(body.get("usage")),
        latencyMs=int((time.perf_counter() - started) * 1000),
        requestId=request.requestId,
    )


def rerank_failure(engine: OpenAiCompatibleHttpEngine, response: httpx.Response) -> Exception:
    """Interpret a failed `/v1/rerank` response."""
    status = response.status_code
    words = _redact(upstream_words(response))
    if status in _NO_SUCH_PATH:
        engine._rerank = False
        return RerankUnsupported(f"the backend answered {status}: {words}")
    message = f"openai_compat_http returned {status} for a rerank: {words}"
    if input_too_long(words):
        message = (
            "openai_compat_http refused a rerank: the question and one passage together "
            f"are longer than the backend reads at once. It said: {words.rstrip('. ')}. "
            "Send shorter passages."
        )
    return CliError(
        message,
        upstream_status=status,
        retry_after_seconds=retry_after(response.headers.get("Retry-After")),
    )


def scale_of(engine: OpenAiCompatibleHttpEngine, scores: list[float]) -> RerankScale:
    """Determine the scale of rerank scores, promoting permanently to `logit` if any fall
    outside [0, 1]."""
    known = engine._rerank_scale
    if known is RerankScale.logit:
        return known
    outside = next((s for s in scores if not 0.0 <= s <= 1.0), None)
    if outside is None:
        return RerankScale.probability
    log.info(
        "backend at %s answered a rerank score of %g, outside 0 to 1%s, so its scores are "
        "logits: they are mapped through 1 / (1 + e^-x) from now on",
        engine._base_url,
        outside,
        " after being taken for probabilities" if known is not None else "",
    )
    engine._rerank_scale = RerankScale.logit
    return RerankScale.logit


async def count_prompt_tokens(engine: OpenAiCompatibleHttpEngine, request: GenerateRequest) -> int:
    """Count prompt tokens via llama.cpp `/apply-template` + `/tokenize`."""
    kinds = attachment_kinds(request.messages)
    if "image" in kinds:
        raise TokenCountUnsupported(
            "an image's token cost is decided by the projector when it encodes the "
            "picture, and the chat template renders only a marker for it"
        )
    if kinds:
        raise TokenCountUnsupported(
            "an attachment's token cost is decided by the encoder that reads it, and "
            "the chat template renders only a marker for it"
        )
    if engine._dialect.openai_parameters:
        raise TokenCountUnsupported("OpenAI's own API cannot count a chat prompt here")
    target = engine.resolve_model(request.model)
    payload = _sanitize_upstream_payload(
        engine._payload_for(request, target), upstream_model=target.upstream
    )
    client = engine._client()
    try:
        rendered = await client.post(
            "/apply-template",
            headers=engine._headers(),
            json=payload,
            timeout=_COUNT_TIMEOUT_SECONDS,
        )
        if rendered.status_code in (404, 405, 501):
            raise TokenCountUnsupported(
                f"this backend has no /apply-template (HTTP {rendered.status_code}); "
                "only llama.cpp's llama-server can count a chat prompt without generating"
            )
        if rendered.status_code >= 400:
            raise CliError(
                f"openai_compat_http /apply-template returned {rendered.status_code}: "
                f"{_redact(rendered.text[:500])}",
                upstream_status=rendered.status_code,
            )
        prompt = rendered.json().get("prompt")
        if not isinstance(prompt, str):
            raise CliError("openai_compat_http /apply-template returned no prompt")
        counted = await client.post(
            "/tokenize",
            headers=engine._headers(),
            json={"content": prompt, "add_special": True},
            timeout=_COUNT_TIMEOUT_SECONDS,
        )
        if counted.status_code >= 400:
            raise CliError(
                f"openai_compat_http /tokenize returned {counted.status_code}: "
                f"{_redact(counted.text[:500])}",
                upstream_status=counted.status_code,
            )
        tokens = counted.json().get("tokens")
    except httpx.TimeoutException as e:
        raise _timed_out(e, _COUNT_TIMEOUT_SECONDS, "the token count") from e
    except httpx.HTTPError as e:
        raise CliError(f"openai_compat_http token count failed: {e!r}") from e
    except ValueError as e:
        raise CliError("openai_compat_http token count returned non-JSON") from e
    if not isinstance(tokens, list):
        raise CliError("openai_compat_http /tokenize returned no tokens")
    return len(tokens)


async def probe_rerank(engine: OpenAiCompatibleHttpEngine) -> bool | None:
    """Determine whether this backend reranks and on what scale."""
    if engine._rerank is not None:
        return engine._rerank
    try:
        target = engine.resolve_model(None)
        response = await engine._client().post(
            "/v1/rerank",
            headers=engine._headers(),
            json={
                "model": target.upstream,
                "query": _RERANK_PROBE_QUERY,
                "documents": list(_RERANK_PROBE_PASSAGES),
            },
            timeout=_RERANK_PROBE_TIMEOUT,
        )
    except (httpx.HTTPError, ModelNotServed, ModelRequired) as e:
        log.debug("rerank probe inconclusive: %s", e)
        return None
    if response.status_code in _NOT_NOW:
        log.debug("rerank probe inconclusive (HTTP %s, not now)", response.status_code)
        return None
    scores: list[float] = []
    if response.status_code == 200:
        try:
            scores = _probe_scores(response.json())
        except ValueError:
            scores = []
    if engine._rerank is not None:
        return engine._rerank
    answer = bool(scores)
    if answer:
        outside = any(not 0.0 <= s <= 1.0 for s in scores)
        scale = (
            RerankScale.logit
            if outside or engine._rerank_scale is RerankScale.logit
            else RerankScale.probability
        )
        engine._rerank_scale = scale
        log.info("backend at %s reranks, scale: %s", engine._base_url, scale.value)
    engine._rerank = answer
    return answer


async def probe_embeddings(engine: OpenAiCompatibleHttpEngine) -> bool:
    """Determine whether this backend embeds (probing rerank first)."""
    if engine._embeddings is not None:
        return engine._embeddings
    reranks = await engine.probe_rerank()
    if reranks is None:
        return False
    if reranks:
        log.info("backend at %s reranks, so it is not asked to embed", engine._base_url)
        engine._embeddings = False
        return False
    try:
        await engine.embed(["1"])
    except CliError as e:
        status = getattr(e, "upstream_status", None)
        if status is None:
            log.debug("embeddings probe inconclusive (transport): %s", e)
            return False
        if status in _NOT_NOW:
            log.debug("embeddings probe inconclusive (HTTP %s, not now): %s", status, e)
            return False
        log.info("backend at %s does not serve embeddings (HTTP %s)", engine._base_url, status)
        engine._embeddings = False
        return False
    except (httpx.HTTPError, ValueError) as e:
        log.debug("embeddings probe inconclusive: %s", e)
        return False
    log.info("backend at %s serves embeddings", engine._base_url)
    engine._embeddings = True
    return True
