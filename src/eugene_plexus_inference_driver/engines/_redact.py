"""Take credentials out of text an upstream echoed back.

Upstream error bodies end up in driver errors and in logs, and a provider
that rejects a request often repeats what it was sent: the `Authorization`
header, an `x-api-key`, a `?key=` query. Everything here replaces the
credential itself and keeps the words around it, so the error still says
what went wrong.

What it covers:

  * an exact secret the caller knows (`secrets`), wherever it sits;
  * `Authorization:` / `Proxy-Authorization:` values, with or without a
    scheme (`Bearer`, `Basic`, `Token`, `Digest`), also in JSON text;
  * `x-api-key`, `api-key`, `apikey`, `x-goog-api-key` and
    `x-auth-token` headers, with `:` or `=`;
  * `key=` and `access_token=` in a URL or query (this also catches
    `api_key=`);
  * `Bearer <token>` in any letter case;
  * bare tokens with a well-known prefix: `sk-` (OpenAI, `sk-ant-`
    Anthropic, `sk-proj-`), `gsk_` (Groq), `xai-` (xAI), `AIza` (Google).

Every pattern is linear: nothing nests an unbounded repeat inside another,
the gaps between a name and its value are bounded, and the one optional
scheme is possessive, so a large body cannot make it backtrack. `redact`
never raises: if it ever fails, the whole text is withheld rather than
passed on with a credential in it.
"""

from __future__ import annotations

import re

REDACTED = "<redacted>"

# A header or field value ends at whitespace, a quote, a delimiter or a
# backslash (JSON text that was dumped again escapes its quotes). `<` ends
# it too, so text that was already redacted is left as it is.
_VALUE = r"[^\s\"',;}&\\<]+"
_NAME_TO_VALUE = r"(\\?[\"']?[ \t]{0,8}[:=][ \t]{0,8}\\?[\"']?)"

_AUTHORIZATION = re.compile(
    r"(?i)\b(proxy-authorization|authorization)\b"
    + _NAME_TO_VALUE
    + r"((?:bearer|basic|token|digest)[ \t]{1,8})?+"
    + r"(?!<redacted>)"
    + _VALUE
)
_KEY_HEADER = re.compile(
    r"(?i)\b(x-goog-api-key|x-api-key|api-key|apikey|x-auth-token)\b"
    + _NAME_TO_VALUE
    + r"(?!<redacted>)"
    + _VALUE
)
_KEY_QUERY = re.compile(r"(?i)(key|access_token)(=)(?!<redacted>)" + _VALUE)
_BEARER = re.compile(r"(?i)\b(bearer)([ \t]{1,8})(?!<redacted>)[A-Za-z0-9._~+/=\-]+")
_PREFIXED = re.compile(r"(?<![A-Za-z0-9])(?:sk-|gsk_|xai-|AIza)[A-Za-z0-9_\-]{8,}")

_WITHHELD = "<text withheld: it could not be checked for credentials>"


def _keep_name(match: re.Match[str]) -> str:
    return match.group(1) + match.group(2) + REDACTED


def _keep_scheme(match: re.Match[str]) -> str:
    return match.group(1) + match.group(2) + (match.group(3) or "") + REDACTED


def redact(text: object, *secrets: str | None) -> str:
    """Return `text` with every credential in it replaced by `<redacted>`."""
    try:
        if isinstance(text, bytes):
            text = text.decode("utf-8", "replace")
        elif not isinstance(text, str):
            text = str(text)
        for secret in sorted((s for s in secrets if s), key=len, reverse=True):
            text = text.replace(secret, REDACTED)
        text = _AUTHORIZATION.sub(_keep_scheme, text)
        text = _KEY_HEADER.sub(_keep_name, text)
        text = _KEY_QUERY.sub(_keep_name, text)
        text = _BEARER.sub(lambda m: m.group(1) + m.group(2) + REDACTED, text)
        return _PREFIXED.sub(REDACTED, text)
    except Exception:
        return _WITHHELD
