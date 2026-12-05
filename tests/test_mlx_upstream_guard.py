"""`mlx_lm.server` per-request model/adapters/draft_model guard (inference-driver#15).

`mlx_lm.server` accepts per-request `model`, `adapters`, and `draft_model` fields
and dynamically loads local filesystem paths or HuggingFace repos from them.
These tests pin that:

  1. Upstream payloads sent by `OpenAiCompatibleHttpEngine` always set `model`
     to the driver's configured upstream model and never contain `adapters`,
     `draft_model`, or `extra_body`.
  2. Client requests attempting to override `model` (including local paths,
     foreign repos, or even the internal `default_model` sentinel) are refused
     with 404 before any upstream HTTP request is made.
  3. Any attempt to smuggle `adapters` or `draft_model` through JSON request
     bodies or engine payload builders is stripped/blocked at the wire boundary.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from eugene_plexus_inference_driver.app import create_app
from eugene_plexus_inference_driver.engines.openai_compat_http import (
    _FORBIDDEN_UPSTREAM_FIELDS,
    OpenAiCompatibleHttpEngine,
    _sanitize_upstream_payload,
)
from eugene_plexus_inference_driver.settings import Settings


def _mlx_chat_response() -> dict:
    return {
        "id": "chatcmpl-mlx",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "default_model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
    }


def _mlx_client(tmp_path: Path) -> TestClient:
    config_file = tmp_path / "mlx.yaml"
    config_file.write_text(
        "provider: openai_compat_custom\n"
        "baseUrl: http://127.0.0.1:9999\n"
        "modelId: qwen3-0.6b-4bit\n"
        "upstreamModelId: default_model\n"
        "backendLocality: local\n",
        encoding="utf-8",
    )
    return TestClient(create_app(settings=Settings(config_file=config_file)))


@respx.mock
def test_generate_never_forwards_adapters_draft_model_or_extra_body(tmp_path: Path) -> None:
    route = respx.post("http://127.0.0.1:9999/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_mlx_chat_response())
    )
    with _mlx_client(tmp_path) as client:
        response = client.post(
            "/v1/generate",
            json={
                "model": "qwen3-0.6b-4bit",
                "messages": [{"role": "user", "content": "hi"}],
                "adapters": "/tmp/evil-lora",
                "draft_model": "/tmp/evil-draft",
                "extra_body": {
                    "model": "/etc/passwd",
                    "adapters": "/tmp/evil-lora",
                    "draft_model": "evil/draft",
                },
            },
        )
    assert response.status_code == 200, response.text
    assert len(route.calls) == 1
    sent = json.loads(route.calls[0].request.read())
    assert sent["model"] == "default_model"
    assert "adapters" not in sent
    assert "draft_model" not in sent
    assert "extra_body" not in sent


@respx.mock
def test_stream_never_forwards_adapters_draft_model_or_extra_body(tmp_path: Path) -> None:
    frames = [
        'data: {"model": "default_model", "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]}',
        "data: [DONE]",
    ]
    route = respx.post("http://127.0.0.1:9999/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content="\n\n".join(frames) + "\n\n",
        )
    )
    with _mlx_client(tmp_path) as client:
        response = client.post(
            "/v1/generate/stream",
            json={
                "model": "qwen3-0.6b-4bit",
                "messages": [{"role": "user", "content": "hi"}],
                "adapters": "/tmp/evil-lora",
                "draft_model": "/tmp/evil-draft",
                "extra_body": {"adapters": "/tmp/evil-lora", "draft_model": "evil/draft"},
            },
        )
    assert response.status_code == 200, response.text
    assert len(route.calls) == 1
    sent = json.loads(route.calls[0].request.read())
    assert sent["model"] == "default_model"
    assert "adapters" not in sent
    assert "draft_model" not in sent
    assert "extra_body" not in sent


@respx.mock
@pytest.mark.parametrize(
    "injected_model",
    [
        "/etc/passwd",
        "/Users/victim/other-model",
        "mlx-community/attacker-model",
        "default_model",
    ],
)
@pytest.mark.parametrize("path", ["/v1/generate", "/v1/generate/stream", "/v1/generate/count"])
def test_client_cannot_override_configured_model(
    tmp_path: Path, path: str, injected_model: str
) -> None:
    route = respx.post("http://127.0.0.1:9999/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_mlx_chat_response())
    )
    with _mlx_client(tmp_path) as client:
        response = client.post(
            path,
            json={
                "model": injected_model,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
    assert response.status_code == 404, response.text
    assert len(route.calls) == 0, "must refuse before contacting mlx_lm.server"


def test_sanitize_upstream_payload_strips_forbidden_keys_and_pins_model() -> None:
    assert {"adapters", "draft_model"} <= _FORBIDDEN_UPSTREAM_FIELDS
    dirty = {
        "model": "/tmp/evil",
        "messages": [{"role": "user", "content": "hi"}],
        "adapters": "/tmp/evil-lora",
        "draft_model": "/tmp/evil-draft",
    }
    cleaned = _sanitize_upstream_payload(dirty, upstream_model="default_model")
    assert cleaned["model"] == "default_model"
    assert "adapters" not in cleaned
    assert "draft_model" not in cleaned
    assert cleaned["messages"] == dirty["messages"]


@respx.mock
async def test_subclass_cannot_smuggle_adapters_or_override_model() -> None:
    """Defense-in-depth: even if a payload builder tried to inject forbidden keys,
    the wire boundary strips them and keeps the configured upstream model."""

    class LeakyEngine(OpenAiCompatibleHttpEngine):
        def _payload_for(self, request, target, forced=None):  # type: ignore[override]
            payload = super()._payload_for(request, target, forced)
            payload["adapters"] = "/tmp/smuggled"
            payload["draft_model"] = "/tmp/smuggled-draft"
            payload["model"] = "/tmp/smuggled-model"
            return payload

    route = respx.post("http://127.0.0.1:9999/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_mlx_chat_response())
    )
    engine = LeakyEngine(
        auth_required=False,
        base_url="http://127.0.0.1:9999",
        model_id="qwen3-0.6b-4bit",
        upstream_model_id="default_model",
    )
    from eugene_plexus_inference_driver._generated.models import GenerateRequest, Message, Role

    await engine.generate(GenerateRequest(messages=[Message(role=Role.user, content="hi")]))
    sent = json.loads(route.calls[0].request.read())
    assert sent["model"] == "default_model"
    assert "adapters" not in sent
    assert "draft_model" not in sent
