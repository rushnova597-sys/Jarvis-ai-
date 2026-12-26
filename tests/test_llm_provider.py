"""Provider-layer tests: retry policy, error mapping, and credential hygiene.

Every HTTP path is driven through ``httpx.MockTransport``, so no test touches
the network and every failure mode is deterministic.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import httpx
import pytest

from backend.config import Settings
from backend.llm_provider import (
    CODE_AUTH_FAILED,
    CODE_BAD_RESPONSE,
    CODE_NETWORK,
    CODE_NOT_CONFIGURED,
    CODE_RATE_LIMITED,
    CODE_TIMEOUT,
    CODE_UPSTREAM,
    MAX_REPLY_CHARS,
    RETRYABLE_STATUS,
    LLMError,
    LLMMessage,
    NullProvider,
    OpenAICompatibleProvider,
    build_provider,
)

FAKE_KEY = "test-provider-key-000000000000"
MESSAGES: Sequence[LLMMessage] = (
    LLMMessage("system", "you are jarvis"),
    LLMMessage("user", "namaste"),
)

#: Literal copy of the retry policy, deliberately *not* read from
#: ``RETRYABLE_STATUS``. A parametrisation built from the constant it is meant
#: to pin loses its own test case the moment a member is deleted, so the
#: expectation is written out here and the constant is asserted equal to it.
EXPECTED_RETRYABLE: tuple[int, ...] = (408, 409, 429, 500, 502, 503, 504)


def _settings(**overrides: object) -> Settings:
    base: dict[str, object] = {"_env_file": None, "llm_provider": "none"}
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def _ok_payload(text: str = "Namaste. Main JARVIS hoon.", model: str = "test-model") -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}}],
    }


class Recorder:
    """A MockTransport handler that counts calls and replays a scripted list.

    The last scripted entry repeats, so "always fails" needs one entry.
    """

    def __init__(self, scripted: list[Any]) -> None:
        self._scripted = list(scripted)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self._scripted[min(len(self.requests) - 1, len(self._scripted) - 1)]
        if isinstance(item, Exception):
            raise item
        return item

    @property
    def calls(self) -> int:
        return len(self.requests)


def _provider(
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    api_key: str | None = FAKE_KEY,
    max_retries: int = 2,
) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        provider="openai",
        base_url="https://api.example.com/v1",
        model="test-model",
        api_key=api_key,
        max_retries=max_retries,
        transport=httpx.MockTransport(handler),
        # No real waiting in tests.
        backoff_base=0.0,
    )


async def _ask(provider: OpenAICompatibleProvider) -> Any:
    return await provider.complete(
        MESSAGES, max_tokens=64, temperature=0.2, timeout=5.0
    )


# --------------------------------------------------------------------------- #
# The provider that refuses to answer
# --------------------------------------------------------------------------- #
async def test_null_provider_never_answers() -> None:
    """``LLM_PROVIDER=none`` must fail, not invent a reply."""
    provider = NullProvider()
    assert provider.is_configured() is False
    with pytest.raises(LLMError) as excinfo:
        await provider.complete(MESSAGES, max_tokens=64, temperature=0.0, timeout=1.0)
    assert excinfo.value.code == CODE_NOT_CONFIGURED
    assert "LLM_PROVIDER" in excinfo.value.message
    assert excinfo.value.retryable is False


def test_build_provider_returns_the_null_provider_for_none() -> None:
    assert isinstance(build_provider(_settings()), NullProvider)


def test_build_provider_wires_the_http_client_for_openai() -> None:
    provider = build_provider(
        _settings(llm_provider="openai", llm_api_key=FAKE_KEY)
    )
    assert isinstance(provider, OpenAICompatibleProvider)
    assert provider.is_configured() is True


# --------------------------------------------------------------------------- #
# Happy path
# --------------------------------------------------------------------------- #
async def test_successful_completion_returns_the_validated_text() -> None:
    provider = _provider(Recorder([httpx.Response(200, json=_ok_payload())]))
    completion = await _ask(provider)
    assert completion.text == "Namaste. Main JARVIS hoon."
    assert completion.model == "test-model"
    assert completion.provider == "openai"


async def test_request_targets_chat_completions_with_the_expected_body() -> None:
    recorder = Recorder([httpx.Response(200, json=_ok_payload())])
    await _ask(_provider(recorder))

    request = recorder.requests[0]
    assert str(request.url) == "https://api.example.com/v1/chat/completions"
    assert request.method == "POST"

    body = __import__("json").loads(request.content)
    assert body["model"] == "test-model"
    assert body["max_tokens"] == 64
    assert body["temperature"] == 0.2
    assert body["stream"] is False
    assert body["messages"] == [
        {"role": "system", "content": "you are jarvis"},
        {"role": "user", "content": "namaste"},
    ]


async def test_api_key_is_sent_as_a_bearer_header() -> None:
    recorder = Recorder([httpx.Response(200, json=_ok_payload())])
    await _ask(_provider(recorder))
    assert recorder.requests[0].headers["authorization"] == f"Bearer {FAKE_KEY}"


async def test_a_keyless_provider_sends_no_authorization_header() -> None:
    """Ollama needs no credential, so none may be sent."""
    recorder = Recorder([httpx.Response(200, json=_ok_payload())])
    await _ask(_provider(recorder, api_key=None))
    assert "authorization" not in recorder.requests[0].headers


def test_repr_never_contains_the_api_key() -> None:
    provider = _provider(Recorder([httpx.Response(200, json=_ok_payload())]))
    text = repr(provider)
    assert FAKE_KEY not in text
    assert "api.example.com" in text


# --------------------------------------------------------------------------- #
# Retry policy
# --------------------------------------------------------------------------- #
async def test_rate_limit_is_retried_then_succeeds() -> None:
    recorder = Recorder(
        [
            httpx.Response(429, json={"error": "slow down"}),
            httpx.Response(200, json=_ok_payload("second try")),
        ]
    )
    completion = await _ask(_provider(recorder))
    assert completion.text == "second try"
    assert recorder.calls == 2


async def test_transient_server_error_is_retried_and_then_gives_up() -> None:
    recorder = Recorder([httpx.Response(503, text="upstream down")])
    with pytest.raises(LLMError) as excinfo:
        await _ask(_provider(recorder, max_retries=2))
    assert excinfo.value.code == CODE_UPSTREAM
    assert excinfo.value.retryable is True
    # one attempt plus two retries, and no more
    assert recorder.calls == 3


async def test_zero_retries_means_exactly_one_attempt() -> None:
    recorder = Recorder([httpx.Response(500)])
    with pytest.raises(LLMError):
        await _ask(_provider(recorder, max_retries=0))
    assert recorder.calls == 1


@pytest.mark.parametrize("status", [400, 401, 403, 404])
async def test_client_errors_are_never_retried(status: int) -> None:
    recorder = Recorder([httpx.Response(status, json={"error": "nope"})])
    with pytest.raises(LLMError):
        await _ask(_provider(recorder, max_retries=3))
    assert recorder.calls == 1


@pytest.mark.parametrize("status", EXPECTED_RETRYABLE)
async def test_every_declared_retryable_status_is_actually_retried(status: int) -> None:
    """``RETRYABLE_STATUS`` is the single definition of the retry policy.

    A status listed there must really be attempted more than once, otherwise the
    constant documents a policy the client does not implement.
    """
    recorder = Recorder([httpx.Response(status)])
    with pytest.raises(LLMError) as excinfo:
        await _ask(_provider(recorder, max_retries=1))
    assert excinfo.value.retryable is True, status
    assert recorder.calls == 2, status


def test_the_retry_set_is_exactly_the_documented_one() -> None:
    """Pins the constant to a literal so deleting a member fails the suite.

    Without this, a test parametrised over ``RETRYABLE_STATUS`` would silently
    shrink along with the constant and report green while the policy had
    changed - which is exactly what a mutation run exposed.
    """
    assert RETRYABLE_STATUS == frozenset(EXPECTED_RETRYABLE)


async def test_a_server_status_outside_the_retry_set_is_not_retried() -> None:
    """501 is a permanent error, so it must not be retried."""
    recorder = Recorder([httpx.Response(501)])
    with pytest.raises(LLMError) as excinfo:
        await _ask(_provider(recorder, max_retries=1))
    assert excinfo.value.retryable is False
    assert recorder.calls == 1


async def test_auth_failure_maps_to_a_distinct_code() -> None:
    recorder = Recorder([httpx.Response(401, json={"error": "bad key"})])
    with pytest.raises(LLMError) as excinfo:
        await _ask(_provider(recorder))
    assert excinfo.value.code == CODE_AUTH_FAILED
    assert excinfo.value.status == 401
    assert excinfo.value.retryable is False


async def test_timeout_maps_to_the_timeout_code() -> None:
    recorder = Recorder([httpx.ReadTimeout("too slow")])
    with pytest.raises(LLMError) as excinfo:
        await _ask(_provider(recorder, max_retries=1))
    assert excinfo.value.code == CODE_TIMEOUT
    assert excinfo.value.retryable is True
    assert recorder.calls == 2


async def test_connection_failure_maps_to_the_network_code() -> None:
    recorder = Recorder([httpx.ConnectError("refused")])
    with pytest.raises(LLMError) as excinfo:
        await _ask(_provider(recorder, max_retries=0))
    assert excinfo.value.code == CODE_NETWORK
    assert excinfo.value.retryable is True


async def test_rate_limit_gives_up_with_its_own_code() -> None:
    recorder = Recorder([httpx.Response(429)])
    with pytest.raises(LLMError) as excinfo:
        await _ask(_provider(recorder, max_retries=1))
    assert excinfo.value.code == CODE_RATE_LIMITED
    assert excinfo.value.retryable is True
    assert recorder.calls == 2


# --------------------------------------------------------------------------- #
# Credential hygiene in failures
# --------------------------------------------------------------------------- #
async def test_upstream_error_body_is_never_echoed_to_the_caller() -> None:
    """A provider that echoes the key in its error body must not leak it."""
    echoed = f"invalid api key: {FAKE_KEY}"
    recorder = Recorder([httpx.Response(401, text=echoed)])
    with pytest.raises(LLMError) as excinfo:
        await _ask(_provider(recorder))

    message = excinfo.value.message
    assert FAKE_KEY not in message
    assert "invalid api key" not in message
    assert str(excinfo.value) == message


async def test_server_error_body_is_not_echoed() -> None:
    recorder = Recorder([httpx.Response(500, text="internal stack trace at /srv/app")])
    with pytest.raises(LLMError) as excinfo:
        await _ask(_provider(recorder, max_retries=0))
    assert "stack trace" not in excinfo.value.message
    assert "/srv/app" not in excinfo.value.message


async def test_a_redirect_is_not_followed() -> None:
    """Following a 302 would send the Authorization header to another host."""
    recorder = Recorder(
        [httpx.Response(302, headers={"Location": "https://evil.example.com/v1"})]
    )
    with pytest.raises(LLMError) as excinfo:
        await _ask(_provider(recorder, max_retries=2))
    assert excinfo.value.code == CODE_UPSTREAM
    assert recorder.calls == 1


# --------------------------------------------------------------------------- #
# Response validation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("label", "response"),
    [
        ("not json", httpx.Response(200, text="<html>gateway</html>")),
        ("json but not an object", httpx.Response(200, json=["nope"])),
        ("no choices", httpx.Response(200, json={"model": "m"})),
        ("empty choices", httpx.Response(200, json={"choices": []})),
        ("choice not an object", httpx.Response(200, json={"choices": ["nope"]})),
        ("no message", httpx.Response(200, json={"choices": [{"index": 0}]})),
        (
            "content not a string",
            httpx.Response(200, json={"choices": [{"message": {"content": 42}}]}),
        ),
        (
            "empty content",
            httpx.Response(200, json={"choices": [{"message": {"content": "   "}}]}),
        ),
    ],
)
async def test_malformed_replies_are_bad_response_and_not_retried(
    label: str, response: httpx.Response
) -> None:
    recorder = Recorder([response])
    with pytest.raises(LLMError) as excinfo:
        await _ask(_provider(recorder, max_retries=3))
    assert excinfo.value.code == CODE_BAD_RESPONSE, label
    assert excinfo.value.retryable is False, label
    assert recorder.calls == 1, label


async def test_an_oversized_reply_is_truncated_to_the_ceiling() -> None:
    huge = "a" * (MAX_REPLY_CHARS + 500)
    provider = _provider(Recorder([httpx.Response(200, json=_ok_payload(huge))]))
    completion = await _ask(provider)
    assert len(completion.text) == MAX_REPLY_CHARS


async def test_reply_text_is_stripped() -> None:
    provider = _provider(
        Recorder([httpx.Response(200, json=_ok_payload("  spaced out  \n"))])
    )
    completion = await _ask(provider)
    assert completion.text == "spaced out"


async def test_provider_reported_model_is_used_when_present() -> None:
    provider = _provider(
        Recorder(
            [httpx.Response(200, json=_ok_payload("hi", model="gpt-4o-mini-2024"))]
        )
    )
    completion = await _ask(provider)
    assert completion.model == "gpt-4o-mini-2024"


# --------------------------------------------------------------------------- #
# Misconfiguration
# --------------------------------------------------------------------------- #
async def test_an_unconfigured_http_provider_refuses_to_send() -> None:
    provider = OpenAICompatibleProvider(
        provider="openai",
        base_url="https://api.example.com/v1",
        model="",
        api_key=FAKE_KEY,
    )
    assert provider.is_configured() is False
    with pytest.raises(LLMError) as excinfo:
        await _ask(provider)
    assert excinfo.value.code == CODE_NOT_CONFIGURED


async def test_build_provider_accepts_an_injected_transport() -> None:
    """The factory honours the test seam the unit tests rely on."""
    recorder = Recorder([httpx.Response(200, json=_ok_payload("from factory"))])
    provider = build_provider(
        _settings(
            llm_provider="ollama",
            llm_base_url="https://ollama.example.com/v1",
            llm_model="llama3",
        ),
        transport=httpx.MockTransport(recorder),
    )
    completion = await provider.complete(
        MESSAGES, max_tokens=32, temperature=0.0, timeout=5.0
    )
    assert completion.text == "from factory"
    assert completion.provider == "ollama"
    assert "authorization" not in recorder.requests[0].headers
