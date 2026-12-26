"""Phase 9: crash-proofing and bounded retry for outbound work.

Two problems, one module:

* **An operation must not hang forever.** Every outbound action runs under a
  deadline, so a stalled provider or a wedged connection cannot pin a request
  open indefinitely (CWE-400).
* **A transient failure must not be reported as a permanent one.** Retries are
  bounded, backed off exponentially and applied only to failures that are
  explicitly transient.

Three rules hold everywhere in this module:

* ``asyncio.CancelledError`` is **never** retried. Cancelling means stop.
* A retry loop is always finite: the attempt count is clamped to
  :data:`MAX_ATTEMPTS`, so a bug calling this with ``attempts=10**6`` cannot
  spin forever.
* Nothing is swallowed. A failure is either retried or reported as an
  :class:`ActionError` (or re-raised untouched) carrying a stable code the
  client can translate. No exception message from a lower layer is echoed to a
  caller, because it can contain a URL, a key fragment or a file path.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Final, TypeVar

logger = logging.getLogger("jarvis.resilience")

# --------------------------------------------------------------------------- #
# Error codes (each one is translated in ui/i18n.js)
# --------------------------------------------------------------------------- #
CODE_INTERNAL_ERROR: Final = "internal_error"
CODE_REQUEST_INVALID: Final = "request_invalid"
CODE_ACTION_TIMEOUT: Final = "action_timeout"
CODE_ACTION_FAILED: Final = "action_failed"

#: Hard ceiling on attempts, whatever a caller asks for.
MAX_ATTEMPTS: Final = 5
#: Hard ceiling on one backoff delay, so a misconfigured policy stays bounded.
MAX_DELAY_SECONDS: Final = 30.0
#: A deadline below this is not a deadline, it is a bug.
MIN_TIMEOUT_SECONDS: Final = 0.05

T = TypeVar("T")


class ActionError(Exception):
    """A wrapped failure with a stable, translatable code."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        attempts: int = 0,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.attempts = attempts


class ActionTimeout(ActionError):
    """The action did not finish inside its deadline."""

    def __init__(self, timeout: float, attempts: int) -> None:
        super().__init__(
            CODE_ACTION_TIMEOUT,
            f"the action did not finish within {timeout:g} seconds",
            retryable=True,
            attempts=attempts,
        )
        self.timeout = timeout


@dataclass(frozen=True)
class RetryPolicy:
    """How many times to try, and how long to wait between tries."""

    attempts: int = 1
    base_delay: float = 0.25
    max_delay: float = MAX_DELAY_SECONDS

    def clamped_attempts(self) -> int:
        """At least one attempt, never more than :data:`MAX_ATTEMPTS`."""
        return max(1, min(int(self.attempts), MAX_ATTEMPTS))

    def delay_for(self, attempt: int) -> float:
        """Backoff before retry number ``attempt`` (1-based), clamped."""
        if attempt < 1:
            return 0.0
        raw = self.base_delay * (2 ** (attempt - 1))
        return max(0.0, min(self.max_delay, raw))


@dataclass(frozen=True)
class ActionOutcome:
    """The result of a guarded action: never an exception, always a code."""

    ok: bool
    value: Any = None
    code: str = ""
    message: str = ""
    attempts: int = 0
    retryable: bool = False


def is_transient(exc: BaseException) -> bool:
    """True only for failures worth another attempt.

    Three signals, and nothing else:

    * a timeout, which is by definition worth one more try,
    * an error that declares itself retryable (``LLMError.retryable``,
      ``MemoryStoreError.retryable``),
    * an :class:`ActionError` that says the same.

    Everything else - a bad argument, a refused credential, a validation
    error - is permanent, and retrying it would only waste the caller's time.
    """
    if isinstance(exc, ActionError):
        return exc.retryable
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return True
    return bool(getattr(exc, "retryable", False))


async def _execute(
    factory: Callable[[], Awaitable[T]],
    *,
    policy: RetryPolicy,
    timeout: float | None,
    retry_on: Callable[[BaseException], bool],
    sleep: Callable[[float], Awaitable[None]],
) -> tuple[T | None, BaseException | None, int]:
    """Run ``factory`` under the policy. Returns ``(value, error, attempts)``.

    Shared by :func:`run_action` and :func:`run_action_safely` so the two can
    never disagree about how many attempts were made.
    """
    attempts = policy.clamped_attempts()
    deadline = None if timeout is None else max(MIN_TIMEOUT_SECONDS, float(timeout))
    last: BaseException | None = None

    for attempt in range(1, attempts + 1):
        try:
            call = factory()
            if deadline is None:
                value = await call
            else:
                value = await asyncio.wait_for(call, timeout=deadline)
            return value, None, attempt
        except asyncio.CancelledError:
            # Cancelling is an instruction, not a failure. Never retry it.
            raise
        except Exception as exc:  # noqa: BLE001 - classified below
            last = exc
            if attempt >= attempts or not retry_on(exc):
                return None, exc, attempt
            delay = policy.delay_for(attempt)
            logger.warning(
                "action attempt %d/%d failed (%s); retrying in %.2fs",
                attempt,
                attempts,
                type(exc).__name__,
                delay,
            )
            if delay:
                await sleep(delay)

    return None, last, attempts  # pragma: no cover - loop always returns


async def run_action(
    factory: Callable[[], Awaitable[T]],
    *,
    policy: RetryPolicy | None = None,
    timeout: float | None = None,
    retry_on: Callable[[BaseException], bool] = is_transient,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    """Run one outbound action with a deadline and bounded retries.

    Returns the value on success. On failure raises:

    * :class:`ActionTimeout` when the deadline expired - the one case the
      caller could not have classified itself,
    * the original exception unchanged otherwise, so an ``LLMError`` keeps its
      own code and the caller's existing handling still works.
    """
    resolved = policy or RetryPolicy()
    value, error, attempts = await _execute(
        factory,
        policy=resolved,
        timeout=timeout,
        retry_on=retry_on,
        sleep=sleep,
    )
    if error is None:
        return value  # type: ignore[return-value]
    if isinstance(error, (asyncio.TimeoutError, TimeoutError)):
        raise ActionTimeout(
            max(MIN_TIMEOUT_SECONDS, float(timeout or 0.0)), attempts
        ) from error
    raise error


async def run_action_safely(
    factory: Callable[[], Awaitable[T]],
    *,
    policy: RetryPolicy | None = None,
    timeout: float | None = None,
    retry_on: Callable[[BaseException], bool] = is_transient,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    fallback: str = "",
) -> ActionOutcome:
    """Run an action and turn *any* failure into a structured outcome.

    This is the graceful-fallback path: the caller gets ``ok=False`` with a
    stable code and a message it can show, never an exception and never an
    invented success.
    """
    resolved = policy or RetryPolicy()
    value, error, attempts = await _execute(
        factory,
        policy=resolved,
        timeout=timeout,
        retry_on=retry_on,
        sleep=sleep,
    )
    if error is None:
        return ActionOutcome(ok=True, value=value, attempts=attempts)

    if isinstance(error, (asyncio.TimeoutError, TimeoutError)):
        deadline = max(MIN_TIMEOUT_SECONDS, float(timeout or 0.0))
        return ActionOutcome(
            ok=False,
            code=CODE_ACTION_TIMEOUT,
            message=fallback or f"the action did not finish within {deadline:g} seconds",
            attempts=attempts,
            retryable=True,
        )

    code = str(getattr(error, "code", "") or CODE_ACTION_FAILED)
    message = str(
        getattr(error, "message", "") or fallback or "the action failed"
    )
    return ActionOutcome(
        ok=False,
        code=code,
        message=message,
        attempts=attempts,
        retryable=bool(getattr(error, "retryable", False)),
    )


def run_blocking(
    func: Callable[..., T],
    *args: Any,
    policy: RetryPolicy | None = None,
    retry_on: Callable[[BaseException], bool] = is_transient,
    sleep: Callable[[float], None] = time.sleep,
    **kwargs: Any,
) -> T:
    """Blocking twin of :func:`run_action`, for SQLite and other sync calls.

    No deadline: a blocking call cannot be abandoned safely in Python, so this
    only bounds the *attempts*, not the duration.
    """
    resolved = policy or RetryPolicy()
    attempts = resolved.clamped_attempts()
    last: BaseException | None = None

    for attempt in range(1, attempts + 1):
        try:
            return func(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - classified below
            last = exc
            if attempt >= attempts or not retry_on(exc):
                raise
            delay = resolved.delay_for(attempt)
            logger.warning(
                "blocking action attempt %d/%d failed (%s); retrying in %.2fs",
                attempt,
                attempts,
                type(exc).__name__,
                delay,
            )
            if delay:
                sleep(delay)

    raise last  # type: ignore[misc]  # pragma: no cover - loop always returns


def retry_transient(
    policy: RetryPolicy | None = None,
    *,
    retry_on: Callable[[BaseException], bool] = is_transient,
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Decorator form of :func:`run_blocking`."""
    resolved = policy or RetryPolicy()

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            return run_blocking(
                func, *args, policy=resolved, retry_on=retry_on, **kwargs
            )

        return wrapper

    return decorator


def error_body(
    code: str,
    message: str,
    *,
    retryable: bool = False,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The one JSON shape every failure response uses.

    ``ok`` is always present and always ``False``, and ``text`` is always empty:
    an error response can never be mistaken for an answer.
    """
    body: dict[str, Any] = {
        "ok": False,
        "text": "",
        "error_code": code,
        "error_message": message,
        "retryable": retryable,
    }
    if extra:
        body.update(extra)
    return body
