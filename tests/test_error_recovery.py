"""Tests for Phase 9: error recovery and crash-proofing.

Four properties are pinned here, and nothing else:

* An unhandled failure never reaches the client as a traceback, a path or a
  secret. HTTP gets the one JSON error shape; WebSocket gets a 1011 close.
* A deadline is a deadline: an action that overruns raises ``ActionTimeout``
  instead of pinning a request open, and a retry loop is always finite.
* Only *transient* failures are retried. A cancellation never is.
* The graceful-fallback path returns ``ok=False`` with a stable code and never
  an invented success.
"""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.config import Settings
from backend.main import WS_INTERNAL_ERROR, _ws_guard, create_app
from backend.memory import (
    CODE_MEMORY_UNAVAILABLE,
    CODE_MEMORY_WRITE,
    MemoryStore,
    MemoryStoreError,
    _write_failure_is_transient,
)
from backend.resilience import (
    CODE_ACTION_FAILED,
    CODE_ACTION_TIMEOUT,
    CODE_INTERNAL_ERROR,
    CODE_REQUEST_INVALID,
    MAX_ATTEMPTS,
    MAX_DELAY_SECONDS,
    ActionError,
    ActionOutcome,
    ActionTimeout,
    RetryPolicy,
    error_body,
    is_transient,
    retry_transient,
    run_action,
    run_action_safely,
    run_blocking,
)
from backend.main import _ERROR_STATUS
from tests.ws_support import ws_overrides


class _Transient(Exception):
    """A failure that declares itself worth another attempt."""

    retryable = True


class _Permanent(Exception):
    """A failure that does not."""


class _Coded(Exception):
    """A failure carrying the attributes the engine's own errors carry."""

    code = "memory_write_failed"
    message = "the store could not be written"
    retryable = True


def _recorder() -> tuple[list[float], object]:
    delays: list[float] = []

    async def record(delay: float) -> None:
        delays.append(delay)

    return delays, record


async def _slow() -> None:
    """An action that overruns any tiny deadline."""
    await asyncio.sleep(5)


def _app(**overrides: object) -> object:
    params: dict[str, object] = {
        "_env_file": None,
        "llm_provider": "none",
        "memory_enabled": False,
        **ws_overrides(),
    }
    params.update(overrides)
    return create_app(Settings(**params))  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# The one error shape
# --------------------------------------------------------------------------- #
def test_error_body_can_never_be_mistaken_for_an_answer() -> None:
    body = error_body(CODE_ACTION_FAILED, "the action failed")

    assert body["ok"] is False
    assert body["text"] == ""
    assert body["error_code"] == CODE_ACTION_FAILED
    assert body["error_message"] == "the action failed"
    assert body["retryable"] is False


def test_error_body_merges_extra_fields_without_losing_the_contract() -> None:
    body = error_body(
        CODE_REQUEST_INVALID, "bad request", retryable=True, extra={"detail": [1]}
    )

    assert body["retryable"] is True
    assert body["detail"] == [1]
    assert body["ok"] is False and body["text"] == ""


# --------------------------------------------------------------------------- #
# Retry policy: always finite, always bounded
# --------------------------------------------------------------------------- #
def test_attempts_are_clamped_to_the_hard_ceiling() -> None:
    """A caller asking for a million attempts cannot spin forever."""
    assert RetryPolicy(attempts=10**6).clamped_attempts() == MAX_ATTEMPTS


def test_a_policy_of_zero_attempts_still_makes_one_attempt() -> None:
    assert RetryPolicy(attempts=0).clamped_attempts() == 1
    assert RetryPolicy(attempts=-4).clamped_attempts() == 1


def test_the_attempt_count_is_kept_when_it_is_already_sane() -> None:
    assert RetryPolicy(attempts=3).clamped_attempts() == 3


def test_backoff_doubles_from_the_base_delay() -> None:
    policy = RetryPolicy(attempts=5, base_delay=0.25, max_delay=MAX_DELAY_SECONDS)

    assert policy.delay_for(1) == 0.25
    assert policy.delay_for(2) == 0.5
    assert policy.delay_for(3) == 1.0


def test_backoff_is_capped_by_max_delay() -> None:
    policy = RetryPolicy(attempts=5, base_delay=10.0, max_delay=30.0)

    assert policy.delay_for(3) == 30.0


def test_a_non_positive_attempt_number_waits_nothing() -> None:
    policy = RetryPolicy(base_delay=0.25)

    assert policy.delay_for(0) == 0.0
    assert policy.delay_for(-3) == 0.0


def test_a_negative_base_delay_cannot_become_a_negative_wait() -> None:
    assert RetryPolicy(base_delay=-5.0).delay_for(1) == 0.0


# --------------------------------------------------------------------------- #
# Classification: what is worth retrying
# --------------------------------------------------------------------------- #
def test_a_timeout_is_transient() -> None:
    assert is_transient(asyncio.TimeoutError()) is True
    assert is_transient(TimeoutError()) is True


def test_an_error_that_declares_itself_retryable_is_transient() -> None:
    assert is_transient(_Transient("busy")) is True
    assert is_transient(ActionError("x", "y", retryable=True)) is True


def test_an_error_that_does_not_is_not() -> None:
    assert is_transient(_Permanent("no")) is False
    assert is_transient(ActionError("x", "y")) is False
    assert is_transient(ValueError("a bad argument")) is False


# --------------------------------------------------------------------------- #
# run_action: deadline plus bounded retries
# --------------------------------------------------------------------------- #
async def test_a_successful_action_returns_its_value() -> None:
    async def factory() -> str:
        return "done"

    assert await run_action(factory) == "done"


async def test_an_action_that_overruns_its_deadline_raises_a_timeout() -> None:
    with pytest.raises(ActionTimeout) as caught:
        await run_action(_slow, timeout=0.05)

    error = caught.value
    assert error.code == CODE_ACTION_TIMEOUT
    assert error.retryable is True
    assert error.timeout == 0.05


async def test_a_timeout_is_retried_up_to_the_policy_and_no_further() -> None:
    delays, record = _recorder()

    with pytest.raises(ActionTimeout) as caught:
        await run_action(
            _slow,
            policy=RetryPolicy(attempts=3, base_delay=0.01),
            timeout=0.05,
            sleep=record,
        )

    assert caught.value.attempts == 3
    # Two waits between three attempts, never three.
    assert delays == [0.01, 0.02]


async def test_a_transient_failure_is_retried_and_then_succeeds() -> None:
    calls = {"n": 0}
    delays, record = _recorder()

    async def factory() -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise _Transient("busy")
        return "ok"

    value = await run_action(
        factory, policy=RetryPolicy(attempts=3, base_delay=0.25), sleep=record
    )

    assert value == "ok"
    assert calls["n"] == 2
    assert delays == [0.25]


async def test_a_permanent_failure_is_not_retried_at_all() -> None:
    calls = {"n": 0}
    delays, record = _recorder()

    async def factory() -> str:
        calls["n"] += 1
        raise _Permanent("a refused credential")

    with pytest.raises(_Permanent):
        await run_action(
            factory, policy=RetryPolicy(attempts=4, base_delay=0.5), sleep=record
        )

    assert calls["n"] == 1
    assert delays == []


async def test_the_original_error_propagates_unchanged() -> None:
    """The provider's own error keeps its own code; it is not re-wrapped."""

    async def factory() -> str:
        raise _Coded()

    with pytest.raises(_Coded):
        await run_action(factory, policy=RetryPolicy(attempts=1))


async def test_the_retry_loop_stops_at_the_configured_attempt_count() -> None:
    calls = {"n": 0}
    delays, record = _recorder()

    async def factory() -> str:
        calls["n"] += 1
        raise _Transient("still busy")

    with pytest.raises(_Transient):
        await run_action(
            factory, policy=RetryPolicy(attempts=4, base_delay=0.1), sleep=record
        )

    assert calls["n"] == 4
    assert delays == [0.1, 0.2, 0.4]


async def test_cancellation_is_never_retried() -> None:
    """Cancelling is an instruction, not a failure to try again through."""
    calls = {"n": 0}
    delays, record = _recorder()

    async def factory() -> str:
        calls["n"] += 1
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await run_action(
            factory, policy=RetryPolicy(attempts=5, base_delay=0.1), sleep=record
        )

    assert calls["n"] == 1
    assert delays == []


# --------------------------------------------------------------------------- #
# run_action_safely: the graceful fallback
# --------------------------------------------------------------------------- #
async def test_a_guarded_success_is_reported_as_success() -> None:
    async def factory() -> int:
        return 42

    outcome = await run_action_safely(factory)

    assert isinstance(outcome, ActionOutcome)
    assert outcome.ok is True
    assert outcome.value == 42
    assert outcome.attempts == 1


async def test_a_guarded_timeout_becomes_an_outcome_not_an_exception() -> None:
    outcome = await run_action_safely(_slow, timeout=0.05)

    assert outcome.ok is False
    assert outcome.code == CODE_ACTION_TIMEOUT
    assert outcome.retryable is True
    assert outcome.attempts == 1


async def test_a_guarded_failure_keeps_the_error_code_it_arrived_with() -> None:
    async def factory() -> str:
        raise _Coded()

    outcome = await run_action_safely(factory)

    assert outcome.ok is False
    assert outcome.code == "memory_write_failed"
    assert outcome.message == "the store could not be written"
    assert outcome.retryable is True


async def test_a_failure_with_no_code_or_message_uses_the_fallback() -> None:
    async def factory() -> str:
        raise _Permanent()

    outcome = await run_action_safely(factory, fallback="nothing was done")

    assert outcome.ok is False
    assert outcome.code == CODE_ACTION_FAILED
    assert outcome.message == "nothing was done"


async def test_a_guarded_action_never_raises_and_never_invents_a_value() -> None:
    """The whole point: an exception in, a structured refusal out."""

    async def factory() -> str:
        raise ValueError("unexpected")

    outcome = await run_action_safely(factory)

    assert outcome.ok is False
    assert outcome.value is None


# --------------------------------------------------------------------------- #
# Blocking twin: SQLite and other sync calls
# --------------------------------------------------------------------------- #
def test_run_blocking_retries_a_transient_failure_then_succeeds() -> None:
    calls = {"n": 0}
    delays: list[float] = []

    def work() -> int:
        calls["n"] += 1
        if calls["n"] == 1:
            raise _Transient("locked")
        return 7

    value = run_blocking(
        work,
        policy=RetryPolicy(attempts=3, base_delay=0.05),
        sleep=delays.append,
    )

    assert value == 7
    assert calls["n"] == 2
    assert delays == [0.05]


def test_run_blocking_raises_the_original_error_after_exhaustion() -> None:
    calls = {"n": 0}

    def work() -> int:
        calls["n"] += 1
        raise _Transient("always locked")

    with pytest.raises(_Transient):
        run_blocking(
            work,
            policy=RetryPolicy(attempts=3, base_delay=0.0),
            sleep=lambda _d: None,
        )

    assert calls["n"] == 3


def test_run_blocking_does_not_retry_a_permanent_error() -> None:
    calls = {"n": 0}

    def work() -> int:
        calls["n"] += 1
        raise _Permanent("no")

    with pytest.raises(_Permanent):
        run_blocking(
            work,
            policy=RetryPolicy(attempts=5, base_delay=0.0),
            sleep=lambda _d: None,
        )

    assert calls["n"] == 1


def test_the_decorator_keeps_the_function_identity_and_retries() -> None:
    calls = {"n": 0}

    @retry_transient(
        RetryPolicy(attempts=3, base_delay=0.0),
        retry_on=lambda exc: isinstance(exc, _Transient),
    )
    def flaky() -> str:
        """A docstring that must survive the wrapper."""
        calls["n"] += 1
        if calls["n"] < 3:
            raise _Transient("not yet")
        return "done"

    assert flaky.__name__ == "flaky"
    assert flaky.__doc__ == "A docstring that must survive the wrapper."
    assert flaky() == "done"
    assert calls["n"] == 3


# --------------------------------------------------------------------------- #
# Memory writes: the retry that guards a locked database
# --------------------------------------------------------------------------- #
def test_only_a_failed_write_is_treated_as_transient() -> None:
    assert _write_failure_is_transient(
        MemoryStoreError(CODE_MEMORY_WRITE, "locked", retryable=True)
    ) is True
    assert _write_failure_is_transient(
        MemoryStoreError(CODE_MEMORY_UNAVAILABLE, "gone")
    ) is False
    assert _write_failure_is_transient(ValueError("nope")) is False


def test_a_preference_write_is_retried_when_the_store_is_locked_once(
    tmp_path: object,
) -> None:
    store = MemoryStore(tmp_path / "recovery-test.sqlite3")  # type: ignore[operator]
    calls = {"n": 0}
    original = store._open

    def flaky_open() -> object:
        calls["n"] += 1
        if calls["n"] == 1:
            raise MemoryStoreError(CODE_MEMORY_WRITE, "locked", retryable=True)
        return original()

    store._open = flaky_open  # type: ignore[method-assign]
    try:
        assert store.set_preference("sess-1", "reply_language", "hi") == "hi"
    finally:
        store._open = original  # type: ignore[method-assign]
        store.close()

    assert calls["n"] == 2


def test_a_clear_is_retried_when_the_store_is_locked_once(tmp_path: object) -> None:
    store = MemoryStore(tmp_path / "recovery-clear.sqlite3")  # type: ignore[operator]
    calls = {"n": 0}
    original = store._open

    def flaky_open() -> object:
        calls["n"] += 1
        if calls["n"] == 1:
            raise MemoryStoreError(CODE_MEMORY_WRITE, "locked", retryable=True)
        return original()

    store._open = flaky_open  # type: ignore[method-assign]
    try:
        removed = store.clear("sess-1")
    finally:
        store._open = original  # type: ignore[method-assign]
        store.close()

    assert calls["n"] == 2
    assert set(removed) == {"messages", "facts", "preferences"}


def test_a_validation_failure_is_not_retried(tmp_path: object) -> None:
    """Retrying a rejected key would only waste the caller's time."""
    store = MemoryStore(tmp_path / "recovery-invalid.sqlite3")  # type: ignore[operator]
    calls = {"n": 0}
    original = store._open

    def counting_open() -> object:
        calls["n"] += 1
        return original()

    store._open = counting_open  # type: ignore[method-assign]
    try:
        with pytest.raises(MemoryStoreError):
            store.set_preference("sess-1", "not_a_preference", "x")
    finally:
        store._open = original  # type: ignore[method-assign]
        store.close()

    assert calls["n"] == 0


# --------------------------------------------------------------------------- #
# HTTP: the global handlers
# --------------------------------------------------------------------------- #
def test_a_rejected_payload_is_422_with_a_translatable_code() -> None:
    with TestClient(_app()) as client:  # type: ignore[arg-type]
        response = client.post("/api/v1/ai/chat", json={"message": "x" * 1200})

    assert response.status_code == 422
    body = response.json()
    assert body["ok"] is False
    assert body["text"] == ""
    assert body["error_code"] == CODE_REQUEST_INVALID
    assert isinstance(body["detail"], list)
    assert body["detail"], "the offending field should be described"


def test_a_rejected_payload_never_echoes_the_submitted_input() -> None:
    marker = "MARKER-SHOULD-NOT-BE-ECHOED"
    with TestClient(_app()) as client:  # type: ignore[arg-type]
        response = client.post(
            "/api/v1/ai/chat", json={"message": "hi", "unexpected": marker}
        )

    assert response.status_code == 422
    assert response.json()["error_code"] == CODE_REQUEST_INVALID
    assert marker not in response.text


def test_each_validation_detail_carries_only_a_location_and_a_reason() -> None:
    with TestClient(_app()) as client:  # type: ignore[arg-type]
        response = client.post("/api/v1/ai/chat", json={"message": ""})

    detail = response.json()["detail"]
    for problem in detail:
        assert set(problem) == {"loc", "msg"}


def test_an_unhandled_error_is_a_clean_500_that_leaks_nothing() -> None:
    app = _app()

    class _Exploding:
        """An engine that fails the way an unexpected bug would."""

        def status(self) -> str:
            return "exploding"

        async def ask(self, session_id: str, message: str) -> object:
            raise RuntimeError("/home/secvibe/private/key.txt SECRET-MARKER-12345")

    app.state.ai_engine = _Exploding()  # type: ignore[attr-defined]

    with TestClient(app, raise_server_exceptions=False) as client:  # type: ignore[arg-type]
        response = client.post("/api/v1/ai/chat", json={"message": "hello"})

    assert response.status_code == 500
    body = response.json()
    assert body["ok"] is False
    assert body["text"] == ""
    assert body["error_code"] == CODE_INTERNAL_ERROR
    assert body["retryable"] is False
    assert "SECRET-MARKER-12345" not in response.text
    assert "/home/secvibe" not in response.text
    assert "Traceback" not in response.text


def test_a_deadline_expiring_maps_to_504_not_to_a_gateway_error() -> None:
    """Regression: an unmapped code fell through to 502, which says 'retry'."""
    assert _ERROR_STATUS[CODE_ACTION_TIMEOUT] == 504


def test_an_internal_failure_maps_to_500() -> None:
    assert _ERROR_STATUS[CODE_ACTION_FAILED] == 500


# --------------------------------------------------------------------------- #
# WebSocket: the guard around the handshake
# --------------------------------------------------------------------------- #
class _FakeSocket:
    """Just enough of a WebSocket to observe the close code."""

    def __init__(self, *, close_fails: bool = False) -> None:
        self.closed: list[int] = []
        self._close_fails = close_fails

    async def close(self, code: int = 1000) -> None:
        if self._close_fails:
            raise RuntimeError("already closed")
        self.closed.append(code)


async def test_the_websocket_guard_closes_with_1011_instead_of_escaping() -> None:
    async def endpoint(websocket: object) -> None:
        raise RuntimeError("handshake exploded")

    socket = _FakeSocket()
    await _ws_guard(endpoint)(socket)  # type: ignore[operator]

    assert socket.closed == [WS_INTERNAL_ERROR] == [1011]


async def test_the_websocket_guard_leaves_a_client_disconnect_alone() -> None:
    async def endpoint(websocket: object) -> None:
        raise WebSocketDisconnect(code=1000)

    socket = _FakeSocket()
    await _ws_guard(endpoint)(socket)  # type: ignore[operator]

    assert socket.closed == []


async def test_the_websocket_guard_survives_a_close_that_fails() -> None:
    """A socket that is already gone must not turn into a second exception."""

    async def endpoint(websocket: object) -> None:
        raise RuntimeError("handshake exploded")

    socket = _FakeSocket(close_fails=True)
    await _ws_guard(endpoint)(socket)  # type: ignore[operator]

    assert socket.closed == []


async def test_the_websocket_guard_does_not_swallow_a_clean_return() -> None:
    reached = {"n": 0}

    async def endpoint(websocket: object) -> None:
        reached["n"] += 1

    socket = _FakeSocket()
    await _ws_guard(endpoint)(socket)  # type: ignore[operator]

    assert reached["n"] == 1
    assert socket.closed == []
