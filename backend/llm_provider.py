"""LLM provider abstraction for the JARVIS AI brain.

One narrow contract (:class:`LLMProvider`) with two implementations: a provider
that always fails honestly, and an OpenAI-compatible HTTP client that also
speaks to Ollama's ``/v1/chat/completions`` endpoint. Swapping the backend is a
configuration change, not a code change.

Security properties enforced here:

* The API key lives only in memory and is only ever placed in an
  ``Authorization`` header. It is never logged, never put in an exception
  message, and :meth:`OpenAICompatibleProvider.__repr__` prints the host and
  model but not the credential (CWE-532).
* Upstream error bodies are **never** relayed to the caller. A provider that
  echoes the request (including the key) in its error body would otherwise leak
  it straight into a client-visible frame. Only the numeric status is used, and
  it is mapped to a fixed local message (CWE-209).
* Redirects are not followed, so a 302 cannot move a request that carries an
  ``Authorization`` header to a host the operator did not configure.
* Every retry is bounded by ``llm_max_retries`` with exponential backoff, and
  only transient failures (timeout, connection error, 408/409/429/5xx) are
  retried. A 400/401/403/404 fails immediately (CWE-400: no unbounded loop).
* A reply is validated for shape and bounded in length before it is returned,
  so a hostile or broken provider cannot hand the app an unbounded string.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Final, Protocol, Sequence
from urllib.parse import urlparse

import httpx

from .config import Settings

logger = logging.getLogger("jarvis.llm")

# --------------------------------------------------------------------------- #
# Error codes (these reach the client, so they are a stable contract)
# --------------------------------------------------------------------------- #
CODE_NOT_CONFIGURED: Final = "llm_not_configured"
CODE_AUTH_FAILED: Final = "llm_auth_failed"
CODE_RATE_LIMITED: Final = "llm_rate_limited"
CODE_TIMEOUT: Final = "llm_timeout"
CODE_NETWORK: Final = "llm_network_error"
CODE_UPSTREAM: Final = "llm_upstream_error"
CODE_BAD_RESPONSE: Final = "llm_bad_response"

#: Transient HTTP statuses that are worth another attempt.
RETRYABLE_STATUS: Final[frozenset[int]] = frozenset({408, 409, 429, 500, 502, 503, 504})

#: Hard ceiling on one reply. A model that ignores ``max_tokens`` still cannot
#: hand the app a megabyte of text.
MAX_REPLY_CHARS: Final = 8000

DEFAULT_MAX_RETRIES: Final = 2
BASE_BACKOFF_SECONDS: Final = 0.35
MAX_BACKOFF_SECONDS: Final = 4.0

#: Longest model name echoed back to a client.
MAX_MODEL_CHARS: Final = 96


@dataclass(frozen=True)
class LLMMessage:
    """One chat message. ``role`` is ``system``, ``user`` or ``assistant``."""

    role: str
    content: str

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class LLMCompletion:
    """A validated, length-bounded reply."""

    text: str
    model: str
    provider: str


class LLMError(Exception):
    """A provider failure, already mapped to a client-safe code and message.

    ``message`` is safe to show to a user: it never contains the API key, the
    upstream response body, or the request payload.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.status = status


class LLMProvider(Protocol):
    """The whole contract. Nothing else in the app knows how a model is called."""

    name: str

    def is_configured(self) -> bool:
        """True when a request could actually be sent."""

    async def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        max_tokens: int,
        temperature: float,
        timeout: float,
    ) -> LLMCompletion:
        """Return a validated completion, or raise :class:`LLMError`."""


# --------------------------------------------------------------------------- #
# Disabled provider
# --------------------------------------------------------------------------- #
class NullProvider:
    """The ``LLM_PROVIDER=none`` implementation.

    It never answers. Every call raises :class:`LLMError` with
    ``llm_not_configured``, because returning a canned string here is exactly
    the "fake AI response" this project refuses to do.
    """

    name = "none"

    def is_configured(self) -> bool:
        return False

    def __repr__(self) -> str:
        return "<NullProvider>"

    async def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        max_tokens: int,
        temperature: float,
        timeout: float,
    ) -> LLMCompletion:
        raise LLMError(
            CODE_NOT_CONFIGURED,
            "no AI provider is configured: set LLM_PROVIDER and, for a hosted "
            "provider, LLM_API_KEY in the backend environment",
        )


# --------------------------------------------------------------------------- #
# OpenAI-compatible provider (OpenAI, Ollama, most gateways)
# --------------------------------------------------------------------------- #
def _completion_url(base_url: str) -> str:
    """Join ``base_url`` with ``/chat/completions`` without doubling slashes."""
    return base_url.rstrip("/") + "/chat/completions"


def _status_error(status: int) -> LLMError:
    """Map an HTTP status onto a fixed, client-safe error.

    Deliberately takes only the status code: the response body is attacker- or
    provider-controlled text and is dropped, not echoed.
    """
    if status in (401, 403):
        return LLMError(
            CODE_AUTH_FAILED,
            "the AI provider rejected the credentials; check LLM_API_KEY",
            retryable=False,
            status=status,
        )
    if status == 429:
        return LLMError(
            CODE_RATE_LIMITED,
            "the AI provider is rate limiting this key; try again shortly",
            retryable=True,
            status=status,
        )
    if status == 404:
        return LLMError(
            CODE_UPSTREAM,
            "the configured model or endpoint was not found by the provider",
            retryable=False,
            status=status,
        )
    if status in RETRYABLE_STATUS:
        # 408/409/429 and the transient 5xx family. Consulted through the
        # constant so the retry policy has exactly one definition, matching the
        # module docstring.
        return LLMError(
            CODE_UPSTREAM,
            "the AI provider reported a temporary server error",
            retryable=True,
            status=status,
        )
    return LLMError(
        CODE_UPSTREAM,
        f"the AI provider rejected the request (HTTP {status})",
        retryable=False,
        status=status,
    )


async def _sleep_backoff(base: float, attempt: int) -> None:
    """Exponential backoff, capped. ``base <= 0`` disables the wait in tests."""
    if base <= 0:
        await asyncio.sleep(0)
        return
    delay = min(MAX_BACKOFF_SECONDS, base * (2**attempt))
    await asyncio.sleep(delay)


class OpenAICompatibleProvider:
    """Talks to any ``/v1/chat/completions`` endpoint.

    Covers OpenAI itself, Ollama (``http://host:11434/v1``), LM Studio, vLLM and
    most hosted gateways. ``api_key`` is optional so a local Ollama needs none.
    """

    name = "openai-compatible"

    def __init__(
        self,
        *,
        provider: str,
        base_url: str,
        model: str,
        api_key: str | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        transport: httpx.AsyncBaseTransport | None = None,
        backoff_base: float = BASE_BACKOFF_SECONDS,
    ) -> None:
        self.provider = provider
        self._url = _completion_url(base_url)
        self._host = urlparse(self._url).hostname or ""
        self._model = model.strip()
        self._api_key = (api_key or "").strip() or None
        self._max_retries = max(0, min(int(max_retries), 5))
        # Injectable transport is the seam the unit tests use to exercise every
        # failure path without touching the network.
        self._transport = transport
        self._backoff_base = backoff_base

    # ``repr`` is printed by pytest failure output and by logging on error.
    # The credential must not appear in either.
    def __repr__(self) -> str:
        return (
            f"<OpenAICompatibleProvider provider={self.provider!r} "
            f"host={self._host!r} model={self._model!r}>"
        )

    def is_configured(self) -> bool:
        return bool(self._url) and bool(self._model)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=self._transport,
            # Never follow a redirect: the next hop would receive the
            # Authorization header meant for the configured host.
            follow_redirects=False,
        )

    async def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        max_tokens: int,
        temperature: float,
        timeout: float,
    ) -> LLMCompletion:
        if not self.is_configured():
            raise LLMError(
                CODE_NOT_CONFIGURED,
                "no AI provider endpoint is configured: set LLM_BASE_URL and LLM_MODEL",
            )

        body = {
            "model": self._model,
            "messages": [message.as_dict() for message in messages],
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": False,
        }

        attempts = self._max_retries + 1
        last_error: LLMError | None = None

        async with self._client() as client:
            for attempt in range(attempts):
                try:
                    response = await client.post(
                        self._url,
                        json=body,
                        headers=self._headers(),
                        timeout=timeout,
                    )
                except httpx.TimeoutException:
                    last_error = LLMError(
                        CODE_TIMEOUT,
                        "the AI provider did not answer in time",
                        retryable=True,
                    )
                except httpx.HTTPError:
                    # Connection refused, DNS failure, TLS error, read error.
                    last_error = LLMError(
                        CODE_NETWORK,
                        "could not reach the AI provider",
                        retryable=True,
                    )
                else:
                    if response.status_code == 200:
                        return self._parse(response)
                    last_error = _status_error(response.status_code)

                if not last_error.retryable or attempt == attempts - 1:
                    raise last_error
                logger.warning(
                    "llm attempt %d/%d failed (%s), retrying",
                    attempt + 1,
                    attempts,
                    last_error.code,
                )
                await _sleep_backoff(self._backoff_base, attempt)

        # Unreachable in practice: the loop always raises on the last attempt.
        raise last_error or LLMError(
            CODE_UPSTREAM, "the AI provider request failed", retryable=False
        )

    def _parse(self, response: httpx.Response) -> LLMCompletion:
        """Validate the envelope strictly. Anything unexpected is a failure."""
        try:
            payload = response.json()
        except ValueError as exc:
            raise LLMError(
                CODE_BAD_RESPONSE,
                "the AI provider returned a body that is not JSON",
                retryable=False,
            ) from exc

        if not isinstance(payload, dict):
            raise LLMError(
                CODE_BAD_RESPONSE,
                "the AI provider returned an unexpected body",
                retryable=False,
            )

        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMError(
                CODE_BAD_RESPONSE,
                "the AI provider returned no choices",
                retryable=False,
            )

        first = choices[0]
        if not isinstance(first, dict):
            raise LLMError(
                CODE_BAD_RESPONSE,
                "the AI provider returned a malformed choice",
                retryable=False,
            )

        message = first.get("message")
        if not isinstance(message, dict):
            raise LLMError(
                CODE_BAD_RESPONSE,
                "the AI provider returned no message",
                retryable=False,
            )

        content = message.get("content")
        if not isinstance(content, str):
            raise LLMError(
                CODE_BAD_RESPONSE,
                "the AI provider returned no text",
                retryable=False,
            )

        text = content.strip()
        if not text:
            raise LLMError(
                CODE_BAD_RESPONSE,
                "the AI provider returned an empty reply",
                retryable=False,
            )

        if len(text) > MAX_REPLY_CHARS:
            text = text[:MAX_REPLY_CHARS].rstrip()

        model = payload.get("model")
        model_name = model[:MAX_MODEL_CHARS] if isinstance(model, str) else self._model

        return LLMCompletion(text=text, model=model_name, provider=self.provider)


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
def build_provider(
    settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None
) -> LLMProvider:
    """Pick the provider the environment asked for.

    ``none`` yields a :class:`NullProvider` that fails honestly rather than a
    stub that invents an answer.
    """
    if settings.llm_provider == "none":
        return NullProvider()

    api_key = (
        settings.llm_api_key.get_secret_value()
        if settings.llm_api_key is not None
        else None
    )
    return OpenAICompatibleProvider(
        provider=settings.llm_provider,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        api_key=api_key,
        max_retries=settings.llm_max_retries,
        transport=transport,
    )
