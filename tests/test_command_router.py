"""Tests for the Phase 8 command router.

The rule under test throughout: a plan is not an execution.

The backend has no Android runtime, so ``executed`` is False on every path and
a refusal never carries text that could be mistaken for a result. These tests
also pin the permission matrix (blocked / not permitted / client unsupported),
the confirmation protocol, and the HTTP and WebSocket contracts.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend import PROTOCOL_VERSION
from backend.ai_engine import AIEngine
from backend.command_router import (
    ACTIONS,
    CODE_BLOCKED,
    CODE_CLIENT_UNSUPPORTED,
    CODE_CONFIRMATION_EXPIRED,
    CODE_INVALID_PARAMS,
    CODE_NOT_PERMITTED,
    CODE_UNSUPPORTED,
    EXECUTOR_BACKEND,
    EXECUTOR_DEVICE,
    MAX_CHAIN_STEPS,
    MAX_PENDING_CONFIRMATIONS,
    REGISTRY,
    SENSITIVITY_BLOCKED,
    SENSITIVITY_CONFIRM,
    SENSITIVITY_SAFE,
    STATUS_AWAITING_CONFIRMATION,
    STATUS_DISMISSED,
    STATUS_FAILED,
    STATUS_PENDING,
    STEP_AWAITING_CONFIRMATION,
    STEP_FAILED,
    STEP_PLANNED,
    STEP_SKIPPED,
    Action,
    ChainStep,
    CommandPolicy,
    CommandRouter,
    ConfirmationStore,
    action_names,
    check_permission,
    is_confirmation,
    is_denial,
    package_hint,
    split_chain,
)
from backend.config import Settings
from backend.main import create_app
from backend.schemas import capabilities_for
from tests.ws_support import AuthedClient, ws_overrides

DISPATCH_ON = CommandPolicy(allow_device_dispatch=True)


def _router(**policy_kwargs: object) -> CommandRouter:
    """A router whose device dispatch is on unless the test says otherwise."""
    return CommandRouter(CommandPolicy(allow_device_dispatch=True, **policy_kwargs))


# --------------------------------------------------------------------------- #
# Registry structure
# --------------------------------------------------------------------------- #
def test_registry_is_not_empty_and_names_are_unique() -> None:
    names = [action.name for action in ACTIONS]
    assert len(names) == len(set(names)) == len(REGISTRY) == 14


def test_registry_lookup_matches_action_names() -> None:
    """``action_names`` keeps declaration order: blocked actions are listed
    first so a reader sees the refusal group before the dispatchable ones."""
    names = action_names()
    assert names == tuple(REGISTRY)
    assert set(names) == set(REGISTRY)
    assert names[0] == "shell_exec"


@pytest.mark.parametrize("action", ACTIONS, ids=[a.name for a in ACTIONS])
def test_every_action_is_fully_described(action: Action) -> None:
    assert action.description.strip()
    assert action.patterns, f"{action.name} has no pattern"
    assert action.executor in {EXECUTOR_BACKEND, EXECUTOR_DEVICE}
    assert action.sensitivity in {
        SENSITIVITY_SAFE,
        SENSITIVITY_CONFIRM,
        SENSITIVITY_BLOCKED,
    }


@pytest.mark.parametrize(
    "action", [a for a in ACTIONS if a.executor == EXECUTOR_DEVICE and a.sensitivity
               != SENSITIVITY_BLOCKED],
    ids=lambda a: a.name,
)
def test_every_dispatchable_action_declares_a_capability(action: Action) -> None:
    """A device action with no capability could never be gated. None exist."""
    assert action.capability, f"{action.name} declares no capability"


def test_shell_execution_is_the_only_permanently_blocked_action() -> None:
    blocked = [a.name for a in ACTIONS if a.sensitivity == SENSITIVITY_BLOCKED]
    assert blocked == ["shell_exec"]


def test_action_rejects_an_unknown_executor() -> None:
    with pytest.raises(ValueError, match="unknown executor"):
        Action(
            name="x",
            executor="daemon",
            sensitivity=SENSITIVITY_SAFE,
            capability="device.intent",
            description="d",
            patterns=(),
        )


def test_action_rejects_an_unknown_sensitivity() -> None:
    with pytest.raises(ValueError, match="unknown sensitivity"):
        Action(
            name="x",
            executor=EXECUTOR_DEVICE,
            sensitivity="maybe",
            capability="device.intent",
            description="d",
            patterns=(),
        )


# --------------------------------------------------------------------------- #
# Matching: a command is recognised and mapped to the right action
# --------------------------------------------------------------------------- #
ROUTABLE: list[tuple[str, str]] = [
    ("open youtube", "open_app"),
    ("open spotify", "open_app"),
    ("instagram kholo", "open_app"),
    ("youtube kholo", "open_app"),
    ("open whatsapp", "whatsapp_open"),
    ("youtube pe arijit singh chalao", "youtube_search"),
    ("search python tutorial on youtube", "youtube_search"),
    ("open settings", "open_settings"),
    ("open wifi", "open_settings"),
    ("settings kholo", "open_settings"),
    ("volume 50", "set_volume"),
    ("awaaz 30", "set_volume"),
    ("brightness 80", "set_brightness"),
    ("turn on flashlight", "toggle_flashlight"),
    ("flashlight off", "toggle_flashlight"),
    ("call amma", "call"),
    ("lock the screen", "lock_screen"),
    ("send whatsapp to rahul saying hello bhai", "whatsapp_send"),
    ("rahul ko whatsapp message bhejo kal milte hain", "whatsapp_send"),
    ("open example.com", "open_website"),
    ("search best laptops", "web_search"),
]


@pytest.mark.parametrize(("utterance", "expected"), ROUTABLE)
def test_a_command_maps_to_its_registered_action(
    utterance: str, expected: str
) -> None:
    result = _router().handle("sess-1", utterance, language="en")

    assert result is not None, f"{utterance!r} was not recognised at all"
    assert result.action == expected


NOT_COMMANDS: list[str] = [
    "what is the capital of France",
    "tell me a joke",
    "how do I open a bank account",
    "youtube kya hai",
    "mera password rocket123 hai",
    "why is the sky blue",
    "explain photosynthesis",
    "kal mausam kaisa hai",
    "who are you",
    "write a python function to sort a list",
]


@pytest.mark.parametrize("utterance", NOT_COMMANDS)
def test_ordinary_questions_are_left_to_the_model(utterance: str) -> None:
    """The router must not swallow a question just because it names an app."""
    assert _router().handle("sess-1", utterance, language="en") is None


def test_an_empty_utterance_is_not_a_command() -> None:
    assert _router().handle("sess-1", "   ", language="en") is None


def test_an_overlong_utterance_is_truncated_not_rejected() -> None:
    result = _router().handle("sess-1", "open " + "a" * 5000, language="en")
    # Either it matched a truncated app name or it fell through; it must not raise.
    assert result is None or result.action in REGISTRY


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
def test_volume_level_is_extracted() -> None:
    result = _router().handle("sess-1", "volume 50", language="en")
    assert result is not None
    assert result.params == {"level": "50"}


def test_hindi_volume_word_is_extracted() -> None:
    result = _router().handle("sess-1", "awaaz 30", language="en")
    assert result is not None
    assert result.params["level"] == "30"


def test_a_trailing_verb_is_not_kept_inside_a_youtube_query() -> None:
    """Regression: the greedy pattern used to leave 'chalao' in the query."""
    result = _router().handle("sess-1", "youtube pe arijit singh chalao", language="en")
    assert result is not None
    assert result.params["q"] == "arijit singh"


def test_a_bare_open_verb_is_not_taken_as_a_search_query() -> None:
    """Regression: 'youtube kholo' must open the app, not search for 'kholo'."""
    result = _router().handle("sess-1", "youtube kholo", language="en")
    assert result is not None
    assert result.action == "open_app"
    assert result.params.get("app") == "youtube"


def test_a_known_app_gets_a_package_hint() -> None:
    result = _router().handle("sess-1", "instagram kholo", language="en")
    assert result is not None
    assert result.params["package_hint"] == package_hint("instagram")
    assert result.params["package_hint"] == "com.instagram.android"


def test_an_unknown_app_gets_no_invented_package_name() -> None:
    """An unknown app must leave the hint empty rather than guess a package."""
    result = _router().handle("sess-1", "open zzzunknownapp", language="en")
    assert result is not None
    assert result.params.get("app") == "zzzunknownapp"
    assert result.params.get("package_hint", "") == ""
    assert package_hint("zzzunknownapp") == ""


def test_whatsapp_recipient_and_body_are_extracted() -> None:
    result = _router().handle(
        "sess-1", "send whatsapp to rahul saying hello bhai", language="en"
    )
    assert result is not None
    assert result.params["to"] == "rahul"
    assert result.params["body"] == "hello bhai"


def test_a_whatsapp_send_without_a_body_is_rejected_as_invalid_params() -> None:
    result = _router().handle(
        "sess-1", "rahul ko whatsapp message bhejo", language="en"
    )
    assert result is not None
    assert result.ok is False
    assert result.code == CODE_INVALID_PARAMS


# --------------------------------------------------------------------------- #
# Permission: the default deployment dispatches nothing
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("action", ACTIONS, ids=[a.name for a in ACTIONS])
def test_default_policy_refuses_every_action_with_a_reason(action: Action) -> None:
    """With device dispatch off, nothing is dispatchable and nothing claims to be."""
    refusal = check_permission(action, CommandPolicy())
    assert refusal is not None
    code, message = refusal
    assert code in {CODE_BLOCKED, CODE_CLIENT_UNSUPPORTED}
    assert message.strip()


@pytest.mark.parametrize(
    "utterance", [u for u, _ in ROUTABLE], ids=[u for u, _ in ROUTABLE]
)
def test_no_device_command_is_reported_as_executed_under_the_default_policy(
    utterance: str,
) -> None:
    result = CommandRouter().handle("sess-1", utterance, language="en")

    assert result is not None
    assert result.ok is False
    assert result.code == CODE_CLIENT_UNSUPPORTED
    # A refusal must not carry text that could be read as a result.
    assert result.text == ""
    assert result.executed is False
    assert result.status == ""


def test_a_blocked_action_is_refused_before_any_policy_question() -> None:
    """'run command' is refused for being a shell request, not for policy."""
    permissive = CommandPolicy(
        allow_device_dispatch=True,
        allowed_actions=frozenset({"shell_exec"}),
        declared_capabilities=frozenset({"device.intent"}),
    )
    refusal = check_permission(REGISTRY["shell_exec"], permissive)
    assert refusal is not None
    assert refusal[0] == CODE_BLOCKED
    assert "permanently" in refusal[1].lower()


@pytest.mark.parametrize(
    "utterance",
    ["run command ls", "execute the script backup", "sudo whoami", "shell command whoami"],
)
def test_shell_requests_are_blocked_even_with_dispatch_enabled(utterance: str) -> None:
    result = _router().handle("sess-1", utterance, language="en")

    assert result is not None
    assert result.ok is False
    assert result.code == CODE_BLOCKED
    assert result.action == "shell_exec"
    assert result.executed is False


def test_a_denied_action_is_not_permitted() -> None:
    router = _router(denied_actions=frozenset({"open_app"}))
    result = router.handle("sess-1", "open spotify", language="en")
    assert result is not None
    assert result.code == CODE_NOT_PERMITTED
    assert result.executed is False


def test_an_allowlist_restricts_dispatch_to_what_it_names() -> None:
    router = _router(allowed_actions=frozenset({"set_volume"}))
    refused = router.handle("sess-1", "open spotify", language="en")
    allowed = router.handle("sess-1", "volume 20", language="en")

    assert refused is not None and refused.code == CODE_NOT_PERMITTED
    assert allowed is not None and allowed.ok is True
    assert allowed.executed is False


def test_a_client_that_did_not_declare_the_capability_is_refused() -> None:
    router = _router(declared_capabilities=frozenset({"device.intent"}))

    allowed = router.handle("sess-1", "open spotify", language="en")
    refused = router.handle("sess-1", "volume 50", language="en")

    assert allowed is not None and allowed.ok is True
    assert refused is not None
    assert refused.ok is False
    assert refused.code == CODE_CLIENT_UNSUPPORTED
    assert "device.audio" in refused.message


def test_declaring_no_capabilities_at_all_accepts_the_registry() -> None:
    """None means "the client declared nothing", not "the client can do nothing"."""
    router = _router(declared_capabilities=None)
    result = router.handle("sess-1", "volume 50", language="en")
    assert result is not None and result.ok is True


def test_an_unknown_session_id_is_rejected() -> None:
    with pytest.raises(ValueError, match="invalid session id"):
        _router().handle("bad session id!", "volume 50", language="en")


def test_an_empty_session_id_becomes_anonymous() -> None:
    result = _router().handle("", "volume 50", language="en")
    assert result is not None and result.ok is True


# --------------------------------------------------------------------------- #
# Confirmation protocol
# --------------------------------------------------------------------------- #
def test_a_sensitive_action_waits_for_confirmation() -> None:
    router = _router()
    result = router.handle(
        "sess-1", "send whatsapp to rahul saying hello bhai", language="en"
    )

    assert result is not None
    assert result.ok is True
    assert result.status == STATUS_AWAITING_CONFIRMATION
    assert result.action == "whatsapp_send"
    assert result.confirmation_id
    assert result.executed is False
    # The plan still reports the parameters it would hand over.
    assert result.params == {"to": "rahul", "body": "hello bhai"}


def test_a_phone_call_also_waits_for_confirmation() -> None:
    result = _router().handle("sess-1", "call amma", language="en")
    assert result is not None
    assert result.status == STATUS_AWAITING_CONFIRMATION
    assert result.params["to"] == "amma"


def test_confirming_hands_the_plan_over_without_executing_it() -> None:
    router = _router()
    router.handle("sess-1", "send whatsapp to rahul saying hello bhai", language="en")

    confirmed = router.handle("sess-1", "haan", language="en")

    assert confirmed is not None
    assert confirmed.ok is True
    assert confirmed.status == STATUS_PENDING
    assert confirmed.action == "whatsapp_send"
    assert confirmed.params == {"to": "rahul", "body": "hello bhai"}
    assert confirmed.executed is False


def test_a_confirmation_token_is_single_use() -> None:
    router = _router()
    router.handle("sess-1", "call amma", language="en")
    router.handle("sess-1", "haan", language="en")

    # The second "yes" has nothing pending, so it is an ordinary answer again.
    assert router.handle("sess-1", "haan", language="en") is None


def test_denying_an_action_dismisses_it() -> None:
    router = _router()
    router.handle("sess-1", "call amma", language="en")

    denied = router.handle("sess-1", "nahi", language="en")

    assert denied is not None
    assert denied.ok is True
    assert denied.status == STATUS_DISMISSED
    assert denied.action == "call"
    assert denied.executed is False
    assert router.handle("sess-1", "haan", language="en") is None


def test_yes_and_no_with_nothing_pending_are_ordinary_answers() -> None:
    router = _router()
    assert router.handle("sess-1", "haan", language="en") is None
    assert router.handle("sess-1", "nahi", language="en") is None


def test_a_new_request_replaces_the_previous_pending_one() -> None:
    router = _router()
    router.handle("sess-1", "call amma", language="en")
    second = router.handle("sess-1", "call papa", language="en")

    confirmed = router.handle("sess-1", "haan", language="en")

    assert second is not None
    assert confirmed is not None
    assert confirmed.params["to"] == "papa"


def test_one_session_cannot_confirm_another_sessions_action() -> None:
    router = _router()
    router.handle("sess-a", "call amma", language="en")

    assert router.handle("sess-b", "haan", language="en") is None
    # And the original session can still confirm its own.
    confirmed = router.handle("sess-a", "haan", language="en")
    assert confirmed is not None and confirmed.status == STATUS_PENDING


def test_confirmation_tokens_are_unique_and_not_predictable() -> None:
    router = _router()
    tokens = set()
    for index in range(20):
        result = router.handle(f"sess-{index}", "call amma", language="en")
        assert result is not None
        tokens.add(result.confirmation_id)
    assert len(tokens) == 20
    assert all(len(token) >= 16 for token in tokens)


def test_a_confirmation_expires(monkeypatch: pytest.MonkeyPatch) -> None:
    import backend.command_router as router_module

    class _Clock:
        def __init__(self) -> None:
            self.now = 1000.0

        def monotonic(self) -> float:
            return self.now

    clock = _Clock()
    monkeypatch.setattr(router_module, "time", clock)

    router = _router()
    router.handle("sess-1", "call amma", language="en")
    clock.now += 121.0

    result = router.handle("sess-1", "haan", language="en")

    assert result is not None
    assert result.ok is False
    assert result.code == CODE_CONFIRMATION_EXPIRED
    assert result.executed is False
    assert result.text, "an expired confirmation should still tell the user"


def test_an_expired_denial_is_reported_rather_than_silently_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import backend.command_router as router_module

    class _Clock:
        def __init__(self) -> None:
            self.now = 1000.0

        def monotonic(self) -> float:
            return self.now

    clock = _Clock()
    monkeypatch.setattr(router_module, "time", clock)

    router = _router()
    router.handle("sess-1", "call amma", language="en")
    clock.now += 121.0

    result = router.handle("sess-1", "nahi", language="en")
    assert result is not None
    assert result.status == STATUS_DISMISSED
    assert result.executed is False


def test_the_confirmation_store_is_bounded() -> None:
    store = ConfirmationStore(max_pending=3)
    for index in range(10):
        store.add(f"sess-{index}", "call", {"to": "x"}, "en")
    assert store.pending_count <= 3


def test_the_default_pending_cap_is_small() -> None:
    assert 1 <= MAX_PENDING_CONFIRMATIONS <= 128
    assert ConfirmationStore().pending_count == 0


def test_peek_reports_and_reset_clears() -> None:
    router = _router()
    router.handle("sess-1", "call amma", language="en")

    assert router.pending("sess-1") is not None
    assert router.reset_session("sess-1") is True
    assert router.pending("sess-1") is None
    assert router.reset_session("sess-1") is False


@pytest.mark.parametrize(
    "text", ["yes", "haan", "हाँ", "theek hai", "kar do", "ok", "confirm"]
)
def test_confirmations_are_recognised_in_all_three_languages(text: str) -> None:
    assert is_confirmation(text) is True


@pytest.mark.parametrize("text", ["no", "nahi", "नहीं", "mat karo", "cancel", "ruko"])
def test_denials_are_recognised_in_all_three_languages(text: str) -> None:
    assert is_denial(text) is True


@pytest.mark.parametrize("text", ["what is the capital of France", "yes please explain"])
def test_ordinary_speech_is_neither_a_confirmation_nor_a_denial(text: str) -> None:
    assert is_confirmation(text) is False
    assert is_denial(text) is False


# --------------------------------------------------------------------------- #
# A plan is never an execution
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "utterance",
    [u for u, _ in ROUTABLE] + ["yes", "haan", "nahi", "call amma"],
)
def test_executed_is_false_on_every_path(utterance: str) -> None:
    router = _router()
    router.handle("sess-1", "call amma", language="en")
    result = router.handle("sess-1", utterance, language="en")

    if result is not None:
        assert result.executed is False


def test_the_router_never_reports_a_status_it_did_not_reach() -> None:
    router = _router()
    allowed_statuses = {"", STATUS_PENDING, STATUS_AWAITING_CONFIRMATION, STATUS_DISMISSED}
    for utterance, _ in ROUTABLE:
        result = router.handle("sess-1", utterance, language="en")
        assert result is not None
        assert result.status in allowed_statuses


def test_replies_are_localised_and_deterministic() -> None:
    router = _router()
    english = router.handle("sess-1", "volume 50", language="en")
    hindi = router.handle("sess-1", "volume 50", language="hi")
    hinglish = router.handle("sess-1", "volume 50", language="hinglish")

    assert english is not None and hindi is not None and hinglish is not None
    assert english.text.strip() and hindi.text.strip() and hinglish.text.strip()
    assert english.text != hindi.text
    # The same request twice returns the same wording: no model, no variation.
    again = router.handle("sess-1", "volume 50", language="en")
    assert again is not None and again.text == english.text


def test_router_status_reports_no_secret_state() -> None:
    status = _router().status()
    assert status["actions"] == len(REGISTRY)
    assert status["device_dispatch"] is True
    assert set(status) == {"actions", "device_dispatch", "pending_confirmations"}


# --------------------------------------------------------------------------- #
# Engine integration
# --------------------------------------------------------------------------- #
def _settings(**overrides: object) -> Settings:
    params: dict[str, object] = {
        "_env_file": None,
        "llm_provider": "none",
        "memory_enabled": False,
        "ui_language": "en",
    }
    params.update(overrides)
    return Settings(**params)  # type: ignore[arg-type]


async def test_a_command_is_answered_without_a_provider_configured() -> None:
    """A device command must not need an LLM to be routed."""
    engine = AIEngine(_settings())

    result = await engine.ask("sess-1", "open spotify")

    assert result.ok is False
    assert result.code == CODE_CLIENT_UNSUPPORTED
    assert result.action == "open_app"
    assert result.source == "router"
    assert result.executed is False
    assert result.text == ""


async def test_a_command_plan_is_returned_when_dispatch_is_enabled() -> None:
    engine = AIEngine(_settings(command_device_dispatch=True))

    result = await engine.ask("sess-1", "volume 50")

    assert result.ok is True
    assert result.source == "router"
    assert result.status == STATUS_PENDING
    assert result.action == "set_volume"
    assert result.params == {"level": "50"}
    assert result.executed is False
    assert result.text.strip()


async def test_a_question_still_reaches_the_provider_gate() -> None:
    engine = AIEngine(_settings())

    result = await engine.ask("sess-1", "what is the capital of France")

    assert result.code == "llm_not_configured"
    assert result.source == "ai"
    assert result.action == ""
    assert result.executed is False


async def test_a_shell_request_is_blocked_through_the_engine() -> None:
    engine = AIEngine(_settings(command_device_dispatch=True))

    result = await engine.ask("sess-1", "run command ls")

    assert result.ok is False
    assert result.code == CODE_BLOCKED
    assert result.action == "shell_exec"
    assert result.executed is False
    assert result.text == ""


async def test_the_engine_confirmation_flow_carries_the_token() -> None:
    engine = AIEngine(_settings(command_device_dispatch=True))

    asked = await engine.ask("sess-1", "send whatsapp to rahul saying hello bhai")
    confirmed = await engine.ask("sess-1", "haan")

    assert asked.status == STATUS_AWAITING_CONFIRMATION
    assert asked.confirmation_id
    assert confirmed.status == STATUS_PENDING
    assert confirmed.action == "whatsapp_send"
    assert confirmed.params == {"to": "rahul", "body": "hello bhai"}
    assert confirmed.executed is False


async def test_a_memory_command_still_takes_precedence_over_routing() -> None:
    from backend.memory import MemoryStore

    store = MemoryStore(":memory:")
    engine = AIEngine(_settings(memory_enabled=True), memory=store)
    try:
        remembered = await engine.ask("sess-1", "yaad rakho mera naam Amit hai")
        recalled = await engine.ask("sess-1", "kya yaad hai")
    finally:
        store.close()

    assert remembered.source == "memory"
    assert recalled.source == "memory"
    assert "Amit" in recalled.text


async def test_an_injected_router_is_used_by_the_engine() -> None:
    custom = _router(declared_capabilities=frozenset({"device.audio"}))
    engine = AIEngine(_settings(), router=custom)

    allowed = await engine.ask("sess-1", "volume 10")
    refused = await engine.ask("sess-1", "open spotify")

    assert allowed.ok is True
    assert refused.code == CODE_CLIENT_UNSUPPORTED


# --------------------------------------------------------------------------- #
# HTTP contract
# --------------------------------------------------------------------------- #
def _client(**overrides: object) -> TestClient:
    params: dict[str, object] = {
        "_env_file": None,
        "llm_provider": "none",
        "memory_enabled": False,
        **ws_overrides(),
    }
    params.update(overrides)
    return AuthedClient(create_app(Settings(**params)))  # type: ignore[arg-type]


def test_a_blocked_command_is_403_not_a_gateway_error() -> None:
    """Regression: every command code fell through to 502, which says 'retry'."""
    with _client() as client:
        response = client.post("/api/v1/ai/chat", json={"message": "run command ls"})

    assert response.status_code == 403
    body = response.json()
    assert body["ok"] is False
    assert body["error_code"] == CODE_BLOCKED
    assert body["text"] == ""
    assert body["executed"] is False
    assert body["source"] == "router"


def test_a_command_with_no_device_is_409() -> None:
    with _client() as client:
        response = client.post("/api/v1/ai/chat", json={"message": "open spotify"})

    assert response.status_code == 409
    body = response.json()
    assert body["error_code"] == CODE_CLIENT_UNSUPPORTED
    assert body["executed"] is False
    assert body["text"] == ""


def test_a_plan_is_200_with_executed_false() -> None:
    with _client(command_device_dispatch=True) as client:
        response = client.post("/api/v1/ai/chat", json={"message": "volume 50"})

    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["status"] == STATUS_PENDING
    assert body["action"] == "set_volume"
    assert body["params"] == {"level": "50"}
    assert body["executed"] is False
    assert body["source"] == "router"


def test_the_http_chat_path_confirms_a_sensitive_action() -> None:
    with _client(command_device_dispatch=True) as client:
        asked = client.post(
            "/api/v1/ai/chat",
            json={"message": "send whatsapp to rahul saying hello bhai"},
        )
        assert asked.status_code == 200
        body = asked.json()
        assert body["status"] == STATUS_AWAITING_CONFIRMATION
        assert body["confirmation_id"]

        session_id = body["session_id"]
        confirmed = client.post(
            "/api/v1/ai/chat",
            json={"message": "haan", "session_id": session_id},
        )

    assert confirmed.status_code == 200
    confirmed_body = confirmed.json()
    assert confirmed_body["status"] == STATUS_PENDING
    assert confirmed_body["executed"] is False


def test_the_http_chat_path_reports_a_dismissal() -> None:
    with _client(command_device_dispatch=True) as client:
        asked = client.post("/api/v1/ai/chat", json={"message": "call amma"})
        session_id = asked.json()["session_id"]
        denied = client.post(
            "/api/v1/ai/chat", json={"message": "nahi", "session_id": session_id}
        )

    assert denied.status_code == 200
    assert denied.json()["status"] == STATUS_DISMISSED
    assert denied.json()["executed"] is False


def test_the_config_endpoint_states_whether_dispatch_is_enabled() -> None:
    with _client() as client:
        body = client.get("/api/v1/config").json()

    assert body["commands"]["device_dispatch"] is False
    assert body["commands"]["executes_on_backend"] is False


def test_commands_capability_is_always_advertised_but_dispatch_is_not() -> None:
    default = capabilities_for(llm_configured=False)
    enabled = capabilities_for(llm_configured=False, command_dispatch=True)

    assert "commands" in default
    assert "command_dispatch" not in default
    assert "command_dispatch" in enabled


def test_the_websocket_reply_frame_carries_the_plan_fields() -> None:
    hello = {
        "type": "hello",
        "protocol": PROTOCOL_VERSION,
        "client": {"platform": "web", "app_version": "1.0.0", "device_model": ""},
    }
    with _client(command_device_dispatch=True) as client:
        with client.websocket_connect("/ws/v1/jarvis") as socket:
            socket.send_json(hello)
            socket.receive_json()
            socket.send_json({"type": "transcript", "text": "volume 50"})
            frames = [socket.receive_json(), socket.receive_json()]

    reply = next(f for f in frames if f["type"] == "reply")
    assert reply["source"] == "router"
    assert reply["action"] == "set_volume"
    assert reply["status"] == STATUS_PENDING
    assert reply["params"] == {"level": "50"}
    assert reply["executed"] is False


def test_the_websocket_reports_a_refusal_as_an_error_frame() -> None:
    hello = {
        "type": "hello",
        "protocol": PROTOCOL_VERSION,
        "client": {"platform": "web", "app_version": "1.0.0", "device_model": ""},
    }
    with _client() as client:
        with client.websocket_connect("/ws/v1/jarvis") as socket:
            socket.send_json(hello)
            socket.receive_json()
            socket.send_json({"type": "transcript", "text": "run command ls"})
            frames = [socket.receive_json(), socket.receive_json()]

    error = next(f for f in frames if f["type"] == "error")
    assert error["code"] == CODE_BLOCKED
    assert "text" not in error


# --------------------------------------------------------------------------- #
# Vocabulary
# --------------------------------------------------------------------------- #
def test_every_command_code_is_a_stable_string() -> None:
    codes = {
        CODE_UNSUPPORTED,
        CODE_BLOCKED,
        CODE_NOT_PERMITTED,
        CODE_CLIENT_UNSUPPORTED,
        CODE_INVALID_PARAMS,
        CODE_CONFIRMATION_EXPIRED,
    }
    assert len(codes) == 6
    assert all(code.startswith("command_") for code in codes)


def test_every_command_code_is_translated_in_the_dashboard() -> None:
    """The client falls back to 'unknown backend error' for an untranslated code."""
    import json
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which("node")
    if node is None:  # pragma: no cover - same guard as tests/test_i18n.py
        pytest.skip("node is required to evaluate ui/i18n.js")

    script = (
        "globalThis.window = globalThis;\n"
        f"require({json.dumps(str(Path('ui/i18n.js').resolve()))});\n"
        "process.stdout.write(JSON.stringify(globalThis.JARVIS_I18N));\n"
    )
    completed = subprocess.run(
        [node, "-e", script], capture_output=True, text=True, timeout=60
    )
    assert completed.returncode == 0, completed.stderr
    tables = json.loads(completed.stdout)

    codes = (
        CODE_UNSUPPORTED,
        CODE_BLOCKED,
        CODE_NOT_PERMITTED,
        CODE_CLIENT_UNSUPPORTED,
        CODE_INVALID_PARAMS,
        CODE_CONFIRMATION_EXPIRED,
    )
    for language in ("en", "hi", "hinglish"):
        table = tables[language]
        missing = sorted(
            f"error.{code}" for code in codes if f"error.{code}" not in table
        )
        assert missing == [], f"{language} cannot describe {missing}"


# --------------------------------------------------------------------------- #
# Multi-step chaining
#
# The rule under test is unchanged: a chain is a list of *plans*, not a list of
# executions. Two invariants carry the weight here:
#
# * every step is ``executed is False``, because the backend cannot perform an
#   action at all;
# * a step the user asked for is never silently dropped - it is reported with
#   ``skipped`` and a reason, whether the chain stopped on a failure or on a
#   confirmation.
# --------------------------------------------------------------------------- #
BRIEF_CHAIN = "open youtube, search arijit singh, open the first result"


def _chain(utterance: str, session: str = "chain-1", language: str = "en"):
    """Route a compound utterance with device dispatch enabled."""
    return _router().handle(session, utterance, language=language)


@pytest.mark.parametrize(
    "separator",
    [",", ";", "then", "and then", "uske baad", "phir", "इसके बाद", "फिर"],
)
def test_split_chain_accepts_every_documented_separator(separator: str) -> None:
    assert split_chain(f"open youtube {separator} open settings") == [
        "open youtube",
        "open settings",
    ]


def test_split_chain_returns_nothing_for_blank_input() -> None:
    assert split_chain("") == []
    assert split_chain("   ") == []


def test_split_chain_does_not_invent_a_step() -> None:
    """No separator means one candidate, never a one-element chain."""
    assert split_chain("open youtube") == ["open youtube"]


def test_a_compound_utterance_plans_its_steps_in_order() -> None:
    result = _chain(BRIEF_CHAIN)

    assert result is not None
    assert result.ok is True
    assert result.status == STATUS_PENDING
    assert [step.index for step in result.steps] == [0, 1, 2]
    assert [step.action for step in result.steps] == [
        "open_app",
        "youtube_search",
        "select_result",
    ]
    assert [step.status for step in result.steps] == [STEP_PLANNED] * 3


def test_each_step_declares_the_step_before_it() -> None:
    """The dependency links are what let a client run the plan in order."""
    result = _chain(BRIEF_CHAIN)
    assert [step.depends_on for step in result.steps] == [-1, 0, 1]


def test_no_step_of_a_chain_is_ever_executed() -> None:
    result = _chain(BRIEF_CHAIN)

    assert result.executed is False
    assert all(step.executed is False for step in result.steps)
    assert all(entry["executed"] is False for entry in result.as_dict()["steps"])


def test_a_step_serialises_every_field_a_client_needs() -> None:
    step = _chain(BRIEF_CHAIN).steps[0]

    assert isinstance(step, ChainStep)
    assert set(step.as_dict()) == {
        "index",
        "action",
        "params",
        "status",
        "text",
        "code",
        "message",
        "depends_on",
        "executed",
    }


def test_the_steps_are_the_three_the_user_asked_for() -> None:
    result = _chain(BRIEF_CHAIN)

    assert dict(result.steps[0].params)["app"] == "youtube"
    assert dict(result.steps[1].params)["q"] == "arijit singh"
    assert dict(result.steps[2].params) == {
        "position": "1",
        "ordinal": "first",
        "of": "youtube_search",
        "of_step": "1",
    }


def test_a_chain_carries_a_localised_summary() -> None:
    for language in ("en", "hi", "hinglish"):
        result = _chain(BRIEF_CHAIN, session=f"chain-{language}", language=language)
        assert result.text.strip(), f"no summary for {language}"


# -- the step cap ----------------------------------------------------------- #
def test_the_cap_is_five_steps_and_the_refusal_names_it() -> None:
    assert MAX_CHAIN_STEPS == 5

    result = _chain(", ".join(["open youtube"] * (MAX_CHAIN_STEPS + 1)))

    assert result.ok is False
    assert result.code == CODE_INVALID_PARAMS
    assert str(MAX_CHAIN_STEPS) in result.message


def test_a_chain_longer_than_the_cap_plans_nothing() -> None:
    """The cap refuses the whole request; it does not plan a prefix of it."""
    result = _chain(", ".join(["open youtube"] * (MAX_CHAIN_STEPS + 1)))
    assert result.steps == ()


def test_a_chain_at_the_cap_is_accepted() -> None:
    result = _chain(", ".join(["open youtube"] * MAX_CHAIN_STEPS))

    assert result.ok is True
    assert len(result.steps) == MAX_CHAIN_STEPS


# -- select_result ordering and the ordinal map ------------------------------ #
def test_select_result_is_registered_before_open_app() -> None:
    """"open the first result" must not be read as an app named "first result".

    The ordering in the registry is load-bearing: open_app's generic
    "open <app>" pattern would otherwise match first.
    """
    names = list(REGISTRY)
    assert names.index("select_result") < names.index("open_app")


def test_open_the_first_result_is_a_selection_not_an_app_launch() -> None:
    result = _chain("open the first result")

    assert result is not None
    assert result.action == "select_result"


def test_a_selection_with_no_earlier_search_is_refused() -> None:
    """There is no result set to select from, so nothing is planned."""
    result = _chain("open the first result")

    assert result.ok is False
    assert result.code == CODE_INVALID_PARAMS
    assert "search" in result.message


@pytest.mark.parametrize(
    ("ordinal", "position"),
    [
        ("first", "1"),
        ("1st", "1"),
        ("1", "1"),
        ("second", "2"),
        ("2nd", "2"),
        ("third", "3"),
        ("3rd", "3"),
        ("pehla", "1"),
        ("doosra", "2"),
        ("teesra", "3"),
        ("पहला", "1"),
        ("दूसरा", "2"),
    ],
)
def test_the_ordinal_map_covers_english_hindi_and_devanagari(
    ordinal: str, position: str
) -> None:
    result = _chain(f"search xyz then open the {ordinal} result")

    assert result.ok is True, f"{ordinal!r} did not plan: {result.message}"
    assert dict(result.steps[1].params)["position"] == position


@pytest.mark.parametrize(
    "tail",
    [
        "open the second one",
        "play the 3rd video",
        "tap the second link",
        "first result kholo",
    ],
)
def test_selection_phrasings_bind_to_the_previous_search(tail: str) -> None:
    """A step selects from the search that a previous step asked for."""
    result = _chain(f"search xyz then {tail}")

    assert result.ok is True, f"{tail!r} did not plan: {result.message}"
    params = dict(result.steps[1].params)
    assert params["of"] == "web_search"
    assert params["of_step"] == "0"


def test_an_unknown_ordinal_fails_the_step_it_belongs_to() -> None:
    result = _chain("search xyz then open the banana result")

    assert result.ok is False
    assert result.status == STATUS_FAILED
    assert result.steps[1].status == STEP_FAILED


# -- a step that cannot be planned stops the chain --------------------------- #
def test_a_failed_step_marks_the_later_steps_skipped() -> None:
    result = _chain("open youtube, volume 500, open settings")

    assert result.ok is False
    assert result.status == STATUS_FAILED
    assert result.code == CODE_INVALID_PARAMS
    assert [step.status for step in result.steps] == [
        STEP_PLANNED,
        STEP_FAILED,
        STEP_SKIPPED,
    ]


def test_a_failed_step_does_not_erase_the_steps_before_it() -> None:
    result = _chain("open youtube, volume 500, open settings")
    assert result.steps[0].action == "open_app"


def test_an_unrecognised_step_stops_the_chain() -> None:
    result = _chain("open youtube, banana milkshake, open settings")

    assert result.ok is False
    assert result.code == CODE_UNSUPPORTED
    assert result.steps[1].status == STEP_FAILED
    assert result.steps[2].status == STEP_SKIPPED


@pytest.mark.parametrize(
    "utterance",
    ["open youtube, volume 500, open settings", "open youtube, banana milkshake, open settings"],
)
def test_a_stopped_chain_never_plans_a_later_step(utterance: str) -> None:
    result = _chain(utterance)
    assert all(step.executed is False for step in result.steps)
    assert result.steps[-1].status == STEP_SKIPPED


# -- a confirmation stops the chain ----------------------------------------- #
def test_a_confirmation_step_stops_the_chain() -> None:
    result = _chain("volume 50, call amma, open settings", session="chain-confirm")

    assert result.ok is True
    assert result.status == STATUS_AWAITING_CONFIRMATION
    assert result.confirmation_id
    assert result.steps[1].action == "call"
    assert result.steps[1].status == STEP_AWAITING_CONFIRMATION
    assert result.steps[1].executed is False


def test_the_step_behind_a_confirmation_is_reported_skipped() -> None:
    """A step the user asked for must not vanish because a chain stopped."""
    result = _chain("volume 50, call amma, open settings", session="chain-confirm-2")

    assert len(result.steps) == 3
    assert result.steps[2].status == STEP_SKIPPED
    assert "confirmation" in result.steps[2].message


def test_the_chain_does_not_plan_past_a_confirmation() -> None:
    result = _chain("call amma, open settings", session="chain-confirm-3")

    assert result.status == STATUS_AWAITING_CONFIRMATION
    assert result.steps[0].status == STEP_AWAITING_CONFIRMATION
    assert result.steps[1].action == ""


# -- context passing between steps ------------------------------------------ #
def test_a_bare_search_after_opening_youtube_becomes_a_youtube_search() -> None:
    """Otherwise the plan would contradict the step before it."""
    result = _chain("open youtube, search arijit singh")

    assert [step.action for step in result.steps] == ["open_app", "youtube_search"]


def test_a_search_with_no_youtube_before_it_stays_a_web_search() -> None:
    result = _chain("open settings, search arijit singh")

    assert [step.action for step in result.steps] == ["open_settings", "web_search"]


# -- regressions the splitter must not introduce ----------------------------- #
def test_a_greedy_search_payload_cannot_swallow_a_chain() -> None:
    """web_search's query pattern is greedy to end of string.

    Without the guard it would consume the separator and the command behind it,
    and "search X then open the first result" would become one web search for
    the whole sentence.
    """
    result = _chain("search arijit singh then open the first result")

    assert [step.action for step in result.steps] == ["web_search", "select_result"]
    assert dict(result.steps[0].params)["q"] == "arijit singh"


def test_a_greedy_hinglish_search_payload_cannot_swallow_a_chain() -> None:
    result = _chain(
        "youtube kholo, arijit singh search karo, pehla result kholo",
        language="hinglish",
    )

    assert [step.action for step in result.steps] == [
        "open_app",
        "youtube_search",
        "select_result",
    ]


def test_a_whatsapp_body_containing_a_comma_stays_one_step() -> None:
    """The whole-utterance match still wins when the split is not all commands."""
    result = _chain("send whatsapp to rahul saying hello, how are you")

    assert result.steps == ()
    assert result.status == STATUS_AWAITING_CONFIRMATION
    assert "hello, how are you" in the_only_payload(result)


def the_only_payload(result) -> str:
    """The message body of a single WhatsApp plan."""
    return dict(result.params).get("body", "")


def test_an_ordinary_sentence_with_commas_is_not_a_chain() -> None:
    assert _chain("hello, world, foo bar") is None


def test_a_chain_requires_dispatch_to_be_enabled() -> None:
    """With dispatch off the first step is refused, so nothing is planned."""
    router = CommandRouter(CommandPolicy(allow_device_dispatch=False))
    result = router.handle("chain-off", "open youtube, open settings", language="en")

    assert result is not None
    assert result.ok is False
    assert result.code == CODE_CLIENT_UNSUPPORTED
    assert result.steps[0].status == STEP_FAILED
    assert result.steps[1].status == STEP_SKIPPED
