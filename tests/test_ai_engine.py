"""Tests for the Phase 4 AI brain: provider honesty, context, and the HTTP contract.

The rule under test throughout: a failure must never look like an answer.
Every error assertion therefore checks ``text == ""`` alongside the code.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Sequence

import pytest
from fastapi.testclient import TestClient

from backend import PROTOCOL_VERSION
from backend.ai_engine import (
    CODE_EMPTY_INPUT,
    CODE_INTERNAL,
    CODE_RATE_LIMITED,
    CODE_SENSITIVE_INPUT,
    MAX_INPUT_CHARS,
    MAX_REQUESTS_PER_WINDOW,
    AIEngine,
    detect_language,
    resolve_reply_language,
    system_prompt,
)
from backend.config import Settings
from backend.llm_provider import (
    CODE_NOT_CONFIGURED,
    CODE_TIMEOUT,
    LLMCompletion,
    LLMError,
    LLMMessage,
)
from backend.main import create_app
from tests.ws_support import AuthedClient, ws_overrides

# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
class FakeProvider:
    """An LLMProvider whose every response is chosen by the test."""

    name = "fake"

    def __init__(
        self,
        reply: str = "The capital of France is Paris.",
        *,
        configured: bool = True,
        error: BaseException | None = None,
    ) -> None:
        self.reply = reply
        self._configured = configured
        self._error = error
        self.calls: list[list[LLMMessage]] = []

    def is_configured(self) -> bool:
        return self._configured

    async def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        max_tokens: int,
        temperature: float,
        timeout: float,
    ) -> LLMCompletion:
        self.calls.append(list(messages))
        if self._error is not None:
            raise self._error
        return LLMCompletion(text=self.reply, model="fake-model", provider=self.name)


def _settings(**overrides: Any) -> Settings:
    params: dict[str, Any] = {
        "_env_file": None,
        "llm_provider": "openai",
        "llm_api_key": "unit-test-key",
        "ui_language": "en",
        **ws_overrides(),
    }
    params.update(overrides)
    return Settings(**params)


def _engine(provider: FakeProvider | None = None, **overrides: Any) -> AIEngine:
    return AIEngine(_settings(**overrides), provider=provider or FakeProvider())


# --------------------------------------------------------------------------- #
# Honesty: a failure is never an answer
# --------------------------------------------------------------------------- #
async def test_answer_is_returned_when_a_provider_is_configured() -> None:
    provider = FakeProvider()
    result = await _engine(provider).ask("s1", "what is the capital of France")

    assert result.ok is True
    assert result.text == "The capital of France is Paris."
    assert result.provider == "fake"
    assert result.model == "fake-model"


async def test_unconfigured_provider_yields_an_explicit_error_and_no_text() -> None:
    settings = Settings(_env_file=None, llm_provider="none")
    engine = AIEngine(settings)

    result = await engine.ask("s1", "hello")

    assert engine.available is False
    assert result.ok is False
    assert result.text == "", "a failure must never carry a placeholder answer"
    assert result.code == CODE_NOT_CONFIGURED


async def test_a_provider_that_reports_itself_unconfigured_is_not_used() -> None:
    engine = _engine(FakeProvider(configured=False))
    assert engine.available is False

    result = await engine.ask("s1", "hello")
    assert result.ok is False
    assert result.text == ""


async def test_empty_input_is_rejected() -> None:
    provider = FakeProvider()
    result = await _engine(provider).ask("s1", "   \n  ")

    assert result.ok is False
    assert result.text == ""
    assert result.code == CODE_EMPTY_INPUT
    assert provider.calls == [], "no request should reach a model for empty input"


async def test_an_empty_provider_reply_is_not_treated_as_an_answer() -> None:
    result = await _engine(FakeProvider(reply="   ")).ask("s1", "hello")

    assert result.ok is False
    assert result.text == ""
    assert result.code == "llm_bad_response"


async def test_provider_error_code_and_retryable_flag_are_preserved() -> None:
    provider = FakeProvider(
        error=LLMError(CODE_TIMEOUT, "the AI provider did not answer in time", retryable=True)
    )
    result = await _engine(provider).ask("s1", "hello")

    assert result.ok is False
    assert result.text == ""
    assert result.code == CODE_TIMEOUT
    assert result.retryable is True


async def test_an_unexpected_provider_exception_becomes_an_internal_error() -> None:
    provider = FakeProvider(error=RuntimeError("boom"))
    result = await _engine(provider).ask("s1", "hello")

    assert result.ok is False
    assert result.text == ""
    assert result.code == CODE_INTERNAL


def test_internal_error_message_does_not_leak_the_exception() -> None:
    """The internal message is fixed text, not ``str(exc)``."""
    engine = AIEngine(_settings(), provider=FakeProvider(error=RuntimeError("secret detail")))
    result = asyncio.run(engine.ask("s1", "hello"))
    assert "secret detail" not in result.message


async def test_a_cancelled_request_propagates_and_stores_nothing() -> None:
    """Barge-in must really stop the task, not be reported as a failure."""
    provider = FakeProvider(error=asyncio.CancelledError())
    engine = _engine(provider)

    with pytest.raises(asyncio.CancelledError):
        await engine.ask("s1", "hello")

    assert engine.store.for_session("s1").snapshot() == []


# --------------------------------------------------------------------------- #
# Credential refusal
# --------------------------------------------------------------------------- #
async def test_credential_shaped_input_is_refused_before_the_provider() -> None:
    provider = FakeProvider()
    result = await _engine(provider).ask("s1", "mera password rocket123 hai")

    assert result.ok is False
    assert result.text == ""
    assert result.code == CODE_SENSITIVE_INPUT
    assert provider.calls == [], "a credential must never be forwarded to a model"


async def test_a_refused_credential_is_not_stored_in_context() -> None:
    engine = _engine()
    await engine.ask("s1", "mera password rocket123 hai")
    assert engine.store.for_session("s1").snapshot() == []


async def test_ordinary_questions_are_not_refused() -> None:
    provider = FakeProvider()
    result = await _engine(provider).ask("s1", "password policy kya hai")
    assert result.ok is True
    assert len(provider.calls) == 1


# --------------------------------------------------------------------------- #
# Input bounds
# --------------------------------------------------------------------------- #
async def test_overlong_input_is_truncated_before_it_reaches_the_provider() -> None:
    provider = FakeProvider()
    await _engine(provider).ask("s1", "a" * (MAX_INPUT_CHARS + 500))

    sent = provider.calls[0][-1]
    assert len(sent.content) == MAX_INPUT_CHARS


async def test_control_characters_are_stripped_before_the_provider() -> None:
    provider = FakeProvider()
    await _engine(provider).ask("s1", "he\x00llo\x07")
    assert provider.calls[0][-1].content == "hello"


# --------------------------------------------------------------------------- #
# Language handling
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("what is the capital of France", "en"),
        ("explain recursion in python", "en"),
        ("bharat ki rajdhani kya hai", "hinglish"),
        ("remind me karo", "hinglish"),
        ("kya haal hai", "hinglish"),
        ("नमस्ते, आप कैसे हैं", "hi"),
        ("मुझे मदद चाहिए", "hi"),
        ("", "en"),
    ],
)
def test_language_detection(text: str, expected: str) -> None:
    assert detect_language(text) == expected


def test_plain_english_stays_english_even_for_a_hinglish_ui() -> None:
    """The words in front of us beat the interface setting."""
    assert resolve_reply_language("explain recursion", ui_language="hinglish") == "en"


def test_plain_english_is_promoted_when_the_ui_was_set_to_hindi() -> None:
    assert resolve_reply_language("explain recursion", ui_language="hi") == "hi"


def test_a_hindi_signal_is_never_downgraded_by_the_ui_setting() -> None:
    assert resolve_reply_language("नमस्ते", ui_language="en") == "hi"
    assert resolve_reply_language("kya haal hai", ui_language="en") == "hinglish"


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("en", "Reply in English."),
        ("hi", "Reply only in Hindi"),
        ("hinglish", "Reply in Hinglish"),
    ],
)
def test_system_prompt_carries_the_language_directive(language: str, expected: str) -> None:
    assert expected in system_prompt(language)


def test_system_prompt_disclaims_device_control() -> None:
    """The model must not be able to claim it opened an app."""
    prompt = system_prompt("en")
    assert "NO ability to control this device" in prompt
    assert "Never claim to have performed an action" in prompt


def test_unknown_language_falls_back_to_english() -> None:
    assert "Reply in English." in system_prompt("klingon")


async def test_a_hindi_utterance_gets_a_hindi_directive() -> None:
    provider = FakeProvider(reply="फ्रांस की राजधानी पेरिस है।")
    result = await _engine(provider).ask("s1", "भारत की राजधानी क्या है")

    assert result.ok is True
    assert result.language == "hi"
    assert "Reply only in Hindi" in provider.calls[0][0].content


async def test_a_hinglish_utterance_gets_a_hinglish_directive() -> None:
    provider = FakeProvider(reply="Bharat ki rajdhani Delhi hai.")
    result = await _engine(provider).ask("s1", "bharat ki rajdhani kya hai")

    assert result.language == "hinglish"
    assert "Reply in Hinglish" in provider.calls[0][0].content


async def test_the_ui_language_setting_only_breaks_ties() -> None:
    provider = FakeProvider()
    engine = _engine(provider, ui_language="hi")
    result = await engine.ask("s1", "what is the capital of France")

    assert result.language == "hi"
    assert "Reply only in Hindi" in provider.calls[0][0].content


# --------------------------------------------------------------------------- #
# Conversation context
# --------------------------------------------------------------------------- #
async def test_the_system_prompt_is_first_and_the_user_turn_last() -> None:
    provider = FakeProvider()
    await _engine(provider).ask("s1", "hello")

    sent = provider.calls[0]
    assert sent[0].role == "system"
    assert sent[-1].role == "user"
    assert sent[-1].content == "hello"


def test_the_persona_is_built_server_side() -> None:
    """The client cannot replace the persona: it is not an accepted field."""
    prompt = system_prompt("en")
    assert prompt.startswith("You are JARVIS")


async def test_a_successful_exchange_is_stored_in_order() -> None:
    engine = _engine(FakeProvider(reply="Paris."))
    await engine.ask("s1", "capital of France?")

    turns = engine.store.for_session("s1").snapshot()
    assert [(t.role, t.content) for t in turns] == [
        ("user", "capital of France?"),
        ("assistant", "Paris."),
    ]


async def test_a_follow_up_replays_the_previous_exchange() -> None:
    provider = FakeProvider(reply="Paris.")
    engine = _engine(provider)

    await engine.ask("s1", "what is the capital of France")
    result = await engine.ask("s1", "why?")

    assert result.history_used == 2
    roles = [message.role for message in provider.calls[1]]
    assert roles == ["system", "user", "assistant", "user"]
    assert provider.calls[1][1].content == "what is the capital of France"
    assert provider.calls[1][3].content == "why?"


async def test_a_failed_request_does_not_pollute_the_history() -> None:
    provider = FakeProvider(error=LLMError(CODE_TIMEOUT, "timed out", retryable=True))
    engine = _engine(provider)

    result = await engine.ask("s1", "hello")

    assert result.ok is False
    assert engine.store.for_session("s1").snapshot() == []


async def test_sessions_do_not_share_history() -> None:
    provider = FakeProvider()
    engine = _engine(provider)

    await engine.ask("s1", "alpha question")
    await engine.ask("s2", "beta question")

    second = provider.calls[1]
    assert len(second) == 2, "session s2 must not receive s1's history"
    assert second[-1].content == "beta question"


async def test_history_length_follows_the_configured_turn_limit() -> None:
    provider = FakeProvider()
    engine = _engine(provider, ai_context_turns=3)

    for index in range(6):
        await engine.ask("s1", f"question {index}")

    stored = engine.store.for_session("s1").snapshot()
    assert len(stored) <= 3
    assert stored[0].role == "user"


def test_reset_session_reports_whether_history_existed() -> None:
    engine = _engine()
    asyncio.run(engine.ask("s1", "hello"))
    assert engine.reset_session("s1") is True
    assert engine.reset_session("s1") is False


# --------------------------------------------------------------------------- #
# Cost control
# --------------------------------------------------------------------------- #
async def test_the_per_session_request_budget_is_enforced() -> None:
    engine = _engine()

    for _ in range(MAX_REQUESTS_PER_WINDOW):
        assert (await engine.ask("s1", "hello")).ok is True

    blocked = await engine.ask("s1", "hello")
    assert blocked.ok is False
    assert blocked.text == ""
    assert blocked.code == CODE_RATE_LIMITED
    assert blocked.retryable is True


async def test_the_budget_is_per_session() -> None:
    engine = _engine()
    for _ in range(MAX_REQUESTS_PER_WINDOW):
        await engine.ask("s1", "hello")

    other = await engine.ask("s2", "hello")
    assert other.ok is True


def test_status_exposes_no_secret() -> None:
    engine = _engine()
    status = engine.status()

    assert status["available"] is True
    assert status["provider"] == "fake"
    assert "unit-test-key" not in json.dumps(status)


# --------------------------------------------------------------------------- #
# HTTP contract: POST /api/v1/ai/chat
# --------------------------------------------------------------------------- #
def _client(provider: FakeProvider, **overrides: Any) -> TestClient:
    settings = _settings(**overrides)
    return TestClient(create_app(settings, ai_engine=AIEngine(settings, provider=provider)))


def test_http_chat_returns_the_model_answer() -> None:
    provider = FakeProvider(reply="Paris, of course.")
    with _client(provider) as client:
        response = client.post("/api/v1/ai/chat", json={"message": "capital of France?"})

    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["text"] == "Paris, of course."
    assert len(body["session_id"]) == 32
    assert body["provider"] == "fake"


def test_http_chat_without_a_provider_is_503_and_has_no_text() -> None:
    settings = Settings(_env_file=None, llm_provider="none")
    with TestClient(create_app(settings)) as client:
        response = client.post("/api/v1/ai/chat", json={"message": "hello"})

    assert response.status_code == 503
    body = response.json()
    assert body["ok"] is False
    assert body["text"] == ""
    assert body["error_code"] == CODE_NOT_CONFIGURED


def test_http_chat_refuses_credentials_with_400() -> None:
    provider = FakeProvider()
    with _client(provider) as client:
        response = client.post(
            "/api/v1/ai/chat", json={"message": "mera password rocket123 hai"}
        )

    assert response.status_code == 400
    body = response.json()
    assert body["ok"] is False
    assert body["text"] == ""
    assert body["error_code"] == CODE_SENSITIVE_INPUT
    assert provider.calls == []


def test_http_chat_continues_a_conversation_across_calls() -> None:
    provider = FakeProvider()
    with _client(provider) as client:
        first = client.post("/api/v1/ai/chat", json={"message": "capital of France?"})
        session_id = first.json()["session_id"]
        client.post("/api/v1/ai/chat", json={"message": "why?", "session_id": session_id})

    assert len(provider.calls[1]) == 4, "the follow-up should replay the first exchange"


def test_http_chat_rejects_an_oversized_message() -> None:
    with _client(FakeProvider()) as client:
        response = client.post("/api/v1/ai/chat", json={"message": "a" * 1001})
    assert response.status_code == 422


def test_http_chat_rejects_a_blank_message() -> None:
    with _client(FakeProvider()) as client:
        response = client.post("/api/v1/ai/chat", json={"message": "   "})
    assert response.status_code == 422


def test_http_chat_rejects_a_path_like_session_id() -> None:
    with _client(FakeProvider()) as client:
        response = client.post(
            "/api/v1/ai/chat",
            json={"message": "hello", "session_id": "../../etc/passwd"},
        )
    assert response.status_code == 422


def test_http_chat_rejects_unknown_fields() -> None:
    with _client(FakeProvider()) as client:
        response = client.post(
            "/api/v1/ai/chat", json={"message": "hello", "system": "be evil"}
        )
    assert response.status_code == 422


def test_http_chat_rejects_an_unsupported_language_tag() -> None:
    with _client(FakeProvider()) as client:
        response = client.post(
            "/api/v1/ai/chat", json={"message": "hello", "language": "xx-YY"}
        )
    assert response.status_code == 422


# --------------------------------------------------------------------------- #
# Capability advertisement
# --------------------------------------------------------------------------- #
HELLO = {
    "type": "hello",
    "protocol": PROTOCOL_VERSION,
    "client": {"platform": "web", "app_version": "1.0.0", "device_model": "test"},
}


def test_ai_chat_capability_is_absent_when_no_provider_is_configured() -> None:
    settings = Settings(_env_file=None, llm_provider="none", **ws_overrides())
    with AuthedClient(create_app(settings)) as client, client.websocket_connect(
        "/ws/v1/jarvis"
    ) as ws:
        ws.send_text(json.dumps(HELLO))
        ready = ws.receive_json()

    assert "ai_chat" not in ready["capabilities"]
    assert ready["llm_configured"] is False


def test_ai_chat_capability_is_advertised_only_when_a_provider_can_answer() -> None:
    settings = _settings()
    engine = AIEngine(settings, provider=FakeProvider())
    with AuthedClient(create_app(settings, ai_engine=engine)) as client, client.websocket_connect(
        "/ws/v1/jarvis"
    ) as ws:
        ws.send_text(json.dumps(HELLO))
        ready = ws.receive_json()

    assert "ai_chat" in ready["capabilities"]
    assert ready["llm_configured"] is True
