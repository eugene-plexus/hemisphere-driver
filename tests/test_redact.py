"""`_redact` removes the credential, not only the word before it (inference-driver#13).

It replaced `"Bearer "` with `"Bearer <redacted>"`, which kept the key right
after the marker, and about 19 call sites pass upstream error bodies through
it into driver errors and logs. Every token below is an obviously fake one.
"""

from __future__ import annotations

import time

import pytest

from eugene_plexus_inference_driver.engines import _redact as shared
from eugene_plexus_inference_driver.engines.gemini_api import GeminiApiEngine
from eugene_plexus_inference_driver.engines.openai_compat_http import _redact

FAKE = "FAKE0123456789abcdefFAKE"

#: (input, the fake token that must be gone, words that must stay)
CASES = [
    (f"401: Bearer {FAKE} was rejected", FAKE, ["401:", "was rejected"]),
    (f"401: bearer {FAKE} was rejected", FAKE, ["401:", "was rejected"]),
    (f"401: BEARER {FAKE} was rejected", FAKE, ["401:", "was rejected"]),
    (f"Authorization: Bearer {FAKE}\nHost: example.test", FAKE, ["Authorization:", "Host:"]),
    (f"authorization: Basic {FAKE}; retry later", FAKE, ["authorization:", "retry later"]),
    (f"Authorization: {FAKE} next", FAKE, ["Authorization:", "next"]),
    (f'{{"Authorization": "Bearer {FAKE}", "id": 7}}', FAKE, ['"id": 7']),
    (f"x-api-key: {FAKE}\nretry-after: 3", FAKE, ["x-api-key:", "retry-after: 3"]),
    (f"X-Api-Key={FAKE} was bad", FAKE, ["X-Api-Key", "was bad"]),
    (f"api-key: {FAKE}", FAKE, ["api-key:"]),
    (f"x-goog-api-key: {FAKE} was bad", FAKE, ["x-goog-api-key:", "was bad"]),
    (f'{{"x-api-key": "{FAKE}", "ok": false}}', FAKE, ['"ok": false']),
    (
        f"GET https://api.example.test/v1/models?key={FAKE}&alt=sse failed",
        FAKE,
        ["https://api.example.test/v1/models?key=", "&alt=sse", "failed"],
    ),
    (
        f"POST /v1/chat?api_key={FAKE}&stream=1 refused",
        FAKE,
        ["/v1/chat?api_key=", "&stream=1", "refused"],
    ),
    (
        "Incorrect API key provided: sk-FAKEFAKEFAKE0123456789. See docs",
        "sk-FAKEFAKEFAKE0123456789",
        ["Incorrect API key provided:", "See docs"],
    ),
    (
        "bad key sk-ant-api03-FAKE-FAKE_0123456789 sent",
        "sk-ant-api03-FAKE-FAKE_0123456789",
        ["bad key", "sent"],
    ),
    (
        "bad key sk-proj-FAKE_0123456789-FAKE sent",
        "sk-proj-FAKE_0123456789-FAKE",
        ["bad key", "sent"],
    ),
    ("token gsk_FAKE0123456789FAKE rejected", "gsk_FAKE0123456789FAKE", ["token", "rejected"]),
    ("token xai-FAKE0123456789FAKE rejected", "xai-FAKE0123456789FAKE", ["token", "rejected"]),
    (
        "token AIzaFAKE0123456789_FAKE-x rejected",
        "AIzaFAKE0123456789_FAKE-x",
        ["token", "rejected"],
    ),
]


@pytest.mark.parametrize("text, secret, kept", CASES)
def test_the_credential_is_gone_and_the_words_around_it_stay(
    text: str, secret: str, kept: list[str]
) -> None:
    out = _redact(text)

    assert secret not in out, out
    assert "<redacted>" in out, out
    for word in kept:
        assert word in out, (word, out)


def test_text_without_a_credential_is_unchanged() -> None:
    text = (
        '{"error": {"message": "model not found", "type": "invalid_request_error"}} '
        "Ask the task owner; risk-adjusted rates apply."
    )
    assert _redact(text) == text


def test_a_large_body_is_linear_and_never_raises() -> None:
    nasty = [
        "Bearer " + "a" * 2_000_000,
        "Bearer" + " " * 2_000_000,
        "Authorization" + " " * 2_000_000,
        "authorization: " + " " * 2_000_000,
        "key=" * 500_000,
        "sk-" + "-" * 2_000_000,
        "sk-ant-" * 300_000,
        "Authorization: Bearer " * 100_000,
        "x-api-key" * 200_000,
        "AIza" * 500_000,
        '"' * 1_000_000 + "api_key" + "\\" * 1_000_000,
    ]
    for body in nasty:
        start = time.perf_counter()
        out = _redact(body)
        assert isinstance(out, str)
        assert time.perf_counter() - start < 5.0, body[:20]


def test_a_non_string_does_not_raise() -> None:
    assert isinstance(_redact(None), str)  # type: ignore[arg-type]
    assert isinstance(_redact(b"Bearer " + FAKE.encode()), str)  # type: ignore[arg-type]
    assert FAKE not in _redact(b"Bearer " + FAKE.encode())  # type: ignore[arg-type]


def test_a_known_secret_is_removed_wherever_it_sits() -> None:
    secret = "plain-fake-secret-value"
    out = shared.redact(f"the upstream said {secret}, not {secret}.", secret)
    assert secret not in out
    assert out.count("<redacted>") == 2
    assert shared.redact("nothing here", "") == "nothing here"


def test_gemini_scrubs_through_the_same_helper() -> None:
    engine = GeminiApiEngine.__new__(GeminiApiEngine)
    engine._api_key = "plain-fake-secret-value"
    out = engine._scrub(f"x-goog-api-key: {FAKE} and plain-fake-secret-value and ?key={FAKE}")
    assert FAKE not in out
    assert "plain-fake-secret-value" not in out
