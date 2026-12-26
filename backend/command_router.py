"""Phase 8: deterministic command router.

Scope, stated plainly so no caller can over-read this module:

* The backend **never executes a device action**. It has no access to the
  Android runtime and therefore cannot open an app, send a message, change the
  volume or lock the screen. What it does is validate an utterance against an
  action registry, apply a permission policy, and - for sensitive actions -
  require explicit confirmation. The output is a *plan* the client can execute.
  Every result carries ``executed=False`` because the backend genuinely did
  not execute anything; there is no code path in this module that sets it to
  True.
* Nothing here is produced by the language model. Commands are matched by
  anchored, deterministic patterns over the *user's* text. There is no code
  path from model output into the registry, so the classic
  "AI-generated command" injection route (CWE-77) is structurally absent
  rather than merely discouraged by a prompt.
* Shell-shaped utterances are refused outright by an explicit blocklist. The
  backend never has a shell to run them in, and refusing them explicitly means
  the refusal is observable in the logs and the tests instead of silent.

Wire flow, inside :meth:`backend.ai_engine.AIEngine.ask`::

    utterance -> memory command?  -> memory store answers (Phase 5)
              -> router handle()? -> this module answers (Phase 8)
              -> provider         -> the model answers (Phase 4)

The router is a sibling of the memory command handler on the same
pre-provider path, which is what makes a device command work even when no
provider is configured - and why its replies are marked ``source="router"``
so a client never presents a plan as a model answer.
"""

from __future__ import annotations

import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Final, Mapping

from .schemas import SESSION_ID_RE

# --------------------------------------------------------------------------- #
# Error codes (each one is translated in ui/i18n.js)
# --------------------------------------------------------------------------- #
CODE_UNSUPPORTED: Final = "command_unsupported"
CODE_BLOCKED: Final = "command_blocked"
CODE_NOT_PERMITTED: Final = "command_not_permitted"
CODE_CLIENT_UNSUPPORTED: Final = "command_client_unsupported"
CODE_INVALID_PARAMS: Final = "command_invalid_params"
CODE_CONFIRMATION_INVALID: Final = "command_confirmation_invalid"
CODE_CONFIRMATION_EXPIRED: Final = "command_confirmation_expired"

# --------------------------------------------------------------------------- #
# Action taxonomy
# --------------------------------------------------------------------------- #
#: ``backend`` means this module can really carry the action out. No such
#: action exists yet, and the constant is kept so a future one cannot silently
#: be filed under ``device`` and quietly mis-reported.
EXECUTOR_BACKEND: Final = "backend"
EXECUTOR_DEVICE: Final = "device"

#: No confirmation beyond having asked for it.
SENSITIVITY_SAFE: Final = "safe"
#: Requires the user to confirm before the plan is released to the client.
SENSITIVITY_CONFIRM: Final = "confirm"
#: Never dispatched, under any confirmation. Refused on sight.
SENSITIVITY_BLOCKED: Final = "blocked"

#: Result statuses. A client can branch on these without parsing the text.
STATUS_PENDING: Final = "pending_device"
STATUS_AWAITING_CONFIRMATION: Final = "awaiting_confirmation"
STATUS_DISMISSED: Final = "dismissed"
#: A compound request whose chain could not be planned all the way through.
STATUS_FAILED: Final = "failed"

#: Per-step statuses inside a chain.
STEP_PLANNED: Final = "planned"
STEP_AWAITING_CONFIRMATION: Final = "awaiting_confirmation"
STEP_FAILED: Final = "failed"
STEP_SKIPPED: Final = "skipped"

LANGUAGE_EN: Final = "en"
LANGUAGE_HI: Final = "hi"
LANGUAGE_HINGLISH: Final = "hinglish"

#: Bound on how much of a matched payload is echoed back or forwarded.
MAX_PARAM_CHARS: Final = 200
MAX_QUERY_CHARS: Final = 120
MAX_BODY_CHARS: Final = 300
MAX_INPUT_CHARS: Final = 1000

#: A compound utterance is split into at most this many steps, so a
#: pathological input cannot turn into unbounded planning work.
MAX_CHAIN_STEPS: Final = 5

#: Separators that join two commands. The comma is included because
#: "open youtube, search X" is how people write it, but a comma alone is not
#: trusted: the router prefers a single match on the whole utterance first, so
#: a WhatsApp body containing a comma stays one step.
_CHAIN_SEPARATOR: Final = re.compile(
    r"(?:;|,|\band\s+then\b|\bthen\b|\buske\s+baad\b|\bphir\b"
    r"|\bइसके\s+बाद\b|\bफिर\b)",
    re.IGNORECASE,
)

#: Bound on how much of a matched payload is echoed back or forwarded.
MAX_PARAM_CHARS: Final = 200

#: Confirmation entries are single-use, session-bound and short-lived.
CONFIRMATION_TTL_SECONDS: Final = 120.0
MAX_PENDING_CONFIRMATIONS: Final = 32

_CONTROL_RE: Final = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_WS_RE: Final = re.compile(r"\s+")

#: A payload that reads like a question is not a command. This is the guard
#: that keeps "open source kya hai" and "youtube kya hai" out of the router so
#: they still reach the model.
_QUESTION_RE: Final = re.compile(
    r"\b(?:kya|kyaa|kyun|kyu|kaise|kaisay|kab|kahan|kaha|kaun|kitna|kitne"
    r"|what|why|how|when|where|who|which|whose)\b",
    re.IGNORECASE,
)

#: A payload that is nothing but an "open" verb means the user is asking to
#: launch something ("youtube kholo"), not to search for the verb. Without
#: this guard the generic YouTube pattern turns that into a search for the
#: word "kholo".
_OPEN_VERB_RE: Final = re.compile(
    r"^(?:kholo|khol\s+do|khol\s+de|khol|open|launch|start|खोलो|खोल\s+दो)$",
    re.IGNORECASE,
)

#: Well-known Android package names. A *hint* only: an unresolved app leaves
#: ``package_hint`` empty and the client resolves by label. Inventing a package
#: for an unknown app would be the kind of fake detail this project bans.
PACKAGE_HINTS: Final[dict[str, str]] = {
    "youtube": "com.google.android.youtube",
    "whatsapp": "com.whatsapp",
    "settings": "com.android.settings",
    "chrome": "com.android.chrome",
    "gmail": "com.google.android.gm",
    "maps": "com.google.android.apps.maps",
    "google maps": "com.google.android.apps.maps",
    "play store": "com.android.vending",
    "camera": "com.android.camera2",
    "phone": "com.android.dialer",
    "dialer": "com.android.dialer",
    "messages": "com.google.android.apps.messaging",
    "spotify": "com.spotify.music",
    "instagram": "com.instagram.android",
    "calculator": "com.google.android.calculator",
    "clock": "com.google.android.deskclock",
    "contacts": "com.google.android.contacts",
    "files": "com.google.android.documentsui",
    "calendar": "com.google.android.calendar",
}


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Action:
    """One entry in the action registry.

    ``capability`` is the string a client must declare to be dispatched this
    action. It mirrors the Android permission the *device* will need - the
    backend cannot check an Android runtime permission from here, so it checks
    the client's declaration instead and says so in the message it returns.
    """

    name: str
    executor: str
    sensitivity: str
    capability: str
    description: str
    patterns: tuple[re.Pattern[str], ...]

    def __post_init__(self) -> None:
        if self.executor not in {EXECUTOR_BACKEND, EXECUTOR_DEVICE}:
            raise ValueError(f"unknown executor {self.executor!r}")
        if self.sensitivity not in {
            SENSITIVITY_SAFE,
            SENSITIVITY_CONFIRM,
            SENSITIVITY_BLOCKED,
        }:
            raise ValueError(f"unknown sensitivity {self.sensitivity!r}")


def _rx(pattern: str, *, flags: int = re.IGNORECASE) -> re.Pattern[str]:
    return re.compile(pattern, flags)


#: Payload shapes reused by several actions.
_APP = r"[A-Za-z0-9][A-Za-z0-9 ._+-]{0,39}"
_QUERY = r".{2,120}"
_TARGET = r".{1,60}"

#: Ordinal words accepted by ``select_result``, mapped to a 1-based position.
#: English, romanised Hindi and Devanagari, because the recogniser returns all
#: three depending on which locale the user is on.
_ORDINALS: Final[dict[str, int]] = {
    "first": 1, "1st": 1, "1": 1, "pehla": 1, "pehli": 1, "पहला": 1, "पहली": 1,
    "second": 2, "2nd": 2, "2": 2, "doosra": 2, "doosri": 2, "दूसरा": 2,
    "दूसरी": 2,
    "third": 3, "3rd": 3, "3": 3, "teesra": 3, "तीसरा": 3,
    "fourth": 4, "4th": 4, "4": 4, "chautha": 4, "चौथा": 4,
    "fifth": 5, "5th": 5, "5": 5, "panchwa": 5, "पाँचवाँ": 5,
}

_ORDINAL_TOKEN = r"[A-Za-z0-9\u0900-\u097f]{1,12}"


ACTIONS: Final[tuple[Action, ...]] = (
    # -- refused on sight, before any policy question ---------------------- #
    Action(
        name="shell_exec",
        executor=EXECUTOR_DEVICE,
        sensitivity=SENSITIVITY_BLOCKED,
        capability="",
        description="Arbitrary shell or system command execution (never permitted)",
        patterns=(
            _rx(r"^(?:run|execute|exec)\s+(?:the\s+)?"
                r"(?:command|shell|script|cmd|binary)\b.*$"),
            _rx(r"^(?:sudo|su|pkill|chmod|chown|mkfs)\b.*$"),
            _rx(r"^rm\s+-[a-z]*[rf].*$"),
            _rx(r"^(?:curl|wget|nc|netcat|ssh|scp|socat)\b.*$"),
            _rx(r"^(?:bash|sh|zsh|powershell)\b.*$"),
            _rx(r"^(?:shell|terminal)\s+command\b.*$"),
            _rx(r"^open\s+(?:the\s+|a\s+)?(?:terminal|shell)\b.*$"),
        ),
    ),
    # -- sensitive: confirmation required ---------------------------------- #
    Action(
        name="whatsapp_send",
        executor=EXECUTOR_DEVICE,
        sensitivity=SENSITIVITY_CONFIRM,
        capability="device.messaging",
        description="Compose and send a WhatsApp message",
        patterns=(
            _rx(r"^(?:send|compose)\s+(?:a\s+)?whatsapp(?:\s+message)?\s+"
                r"(?:to\s+(?P<to>.{1,60}?)\s+)?(?:saying|that|with|:)\s*"
                r"(?P<body>.{1,300})$"),
            _rx(r"^whatsapp\s+(?:message\s+)?to\s+(?P<to>.{1,60}?)\s+"
                r"(?:saying|that|:)\s*(?P<body>.{1,300})$"),
            _rx(r"^(?P<to>.{1,60}?)\s+ko\s+whatsapp\s+(?:pe\s+|par\s+)?"
                r"(?:message\s+)?(?:bhejo|bhej\s+do|karo|kar\s+do)\s*"
                r"[:,-]?\s*(?P<body>.*)$"),
            _rx(r"^(?P<to>.{1,60}?)\s+को\s+व्हाट्सएप\s+(?:मैसेज\s+)?"
                r"भेजो\s*[:,-]?\s*(?P<body>.*)$"),
        ),
    ),
    Action(
        name="call",
        executor=EXECUTOR_DEVICE,
        sensitivity=SENSITIVITY_CONFIRM,
        capability="device.telephony",
        description="Place a phone call",
        patterns=(
            _rx(r"^(?:call|dial|phone)\s+(?P<to>" + _TARGET + r")$"),
            _rx(r"^(?P<to>.{1,60}?)\s+ko\s+(?:call|phone)\s+"
                r"(?:karo|kar\s+do|lagao|lagaao)$"),
        ),
    ),
    Action(
        name="lock_screen",
        executor=EXECUTOR_DEVICE,
        sensitivity=SENSITIVITY_CONFIRM,
        capability="device.lock",
        description="Lock the device screen",
        patterns=(
            _rx(r"^(?:lock|lock\s+the)\s+(?:screen|phone|device)$"),
            _rx(r"^screen\s+lock$"),
            _rx(r"^(?:phone|screen)\s+lock\s+(?:karo|kar\s+do)$"),
            _rx(r"^लॉक\s+स्क्रीन$"),
        ),
    ),
    # -- safe device actions ---------------------------------------------- #
    Action(
        name="youtube_search",
        executor=EXECUTOR_DEVICE,
        sensitivity=SENSITIVITY_SAFE,
        capability="device.intent",
        description="Search YouTube for a query",
        patterns=(
            _rx(r"^(?:search|find)\s+(?P<q>" + _QUERY + r")\s+on\s+youtube$"),
            _rx(r"^(?:play|chalao|bajao)\s+(?P<q>.{2,120}?)\s+on\s+youtube$"),
            # The verb-bearing form is listed before the generic one: the
            # generic pattern is greedy to the end of the string and would
            # otherwise swallow the trailing "chalao" into the query.
            _rx(r"^youtube\s+(?:pe\s+|par\s+)(?P<q>.{2,120}?)\s+"
                r"(?:chalao|bajao|play\s+karo|dhundo)$"),
            _rx(r"^youtube\s+(?:pe\s+|par\s+|me\s+)?(?:search\s+)?"
                r"(?P<q>.{2,120})$"),
        ),
    ),
    Action(
        name="open_website",
        executor=EXECUTOR_DEVICE,
        sensitivity=SENSITIVITY_SAFE,
        capability="device.intent",
        description="Open a web address",
        patterns=(
            _rx(r"^open\s+(?:the\s+)?(?:website|site|url)\s+(?P<url>\S+)$"),
            _rx(r"^open\s+(?P<url>(?:https?://)?[A-Za-z0-9-]+"
                r"(?:\.[A-Za-z0-9-]+)+(?:/\S*)?)$"),
            _rx(r"^(?P<url>(?:https?://)?[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"
                r"(?:/\S*)?)\s+(?:kholo|खोलो)$"),
        ),
    ),
    Action(
        name="web_search",
        executor=EXECUTOR_DEVICE,
        sensitivity=SENSITIVITY_SAFE,
        capability="device.intent",
        description="Run a web search",
        patterns=(
            _rx(r"^(?:search|look\s+up)\s+(?:for\s+)?(?P<q>" + _QUERY + r")$"),
            _rx(r"^(?P<q>.{2,120}?)\s+(?:search\s+karo|dhundo|khojo)$"),
            _rx(r"^(?P<q>.{2,120}?)\s+खोजो$"),
        ),
    ),
    Action(
        name="whatsapp_open",
        executor=EXECUTOR_DEVICE,
        sensitivity=SENSITIVITY_SAFE,
        capability="device.intent",
        description="Open WhatsApp",
        patterns=(
            _rx(r"^open\s+whatsapp$"),
            _rx(r"^whatsapp\s+(?:kholo|खोलो)$"),
        ),
    ),
    Action(
        name="set_volume",
        executor=EXECUTOR_DEVICE,
        sensitivity=SENSITIVITY_SAFE,
        capability="device.audio",
        description="Set the media volume",
        patterns=(
            _rx(r"^(?:set\s+)?volume\s+(?:to\s+)?(?P<level>\d{1,3})\s*%?$"),
            _rx(r"^volume\s+(?P<dir>up|down)$"),
            _rx(r"^(?:awaaz|आवाज़)\s+(?P<level>\d{1,3})\s*%?$"),
        ),
    ),
    Action(
        name="set_brightness",
        executor=EXECUTOR_DEVICE,
        sensitivity=SENSITIVITY_SAFE,
        capability="device.display",
        description="Set the screen brightness",
        patterns=(
            _rx(r"^(?:set\s+)?brightness\s+(?:to\s+)?(?P<level>\d{1,3})\s*%?$"),
            _rx(r"^brightness\s+(?P<dir>up|down)$"),
        ),
    ),
    Action(
        name="toggle_flashlight",
        executor=EXECUTOR_DEVICE,
        sensitivity=SENSITIVITY_SAFE,
        capability="device.flashlight",
        description="Turn the flashlight on or off",
        patterns=(
            _rx(r"^(?:turn|switch)\s+(?P<state>on|off)\s+(?:the\s+)?"
                r"(?:flashlight|torch|light)$"),
            _rx(r"^(?:flashlight|torch)\s+(?P<state>on|off)$"),
            _rx(r"^(?:flashlight|torch)\s+(?P<state>on|off)\s+(?:karo|kar\s+do)$"),
        ),
    ),
    Action(
        name="open_settings",
        executor=EXECUTOR_DEVICE,
        sensitivity=SENSITIVITY_SAFE,
        capability="device.intent",
        description="Open an Android settings pane",
        patterns=(
            _rx(r"^open\s+(?:the\s+)?(?:android\s+|system\s+)?"
                r"(?P<pane>settings|wifi|wi-fi|bluetooth|sound|display|battery)$"),
            _rx(r"^(?:settings|wifi|bluetooth)\s+(?:kholo|खोलो)$"),
        ),
    ),
    # -- only meaningful inside a chain, bound by context ---------------- #
    # Listed *before* open_app on purpose: open_app's generic "open <app>"
    # pattern would otherwise read "open the first result" as an app named
    # "first result".
    Action(
        name="select_result",
        executor=EXECUTOR_DEVICE,
        sensitivity=SENSITIVITY_SAFE,
        capability="device.intent",
        description=(
            "Open the nth result of the search a previous step asked for"
        ),
        patterns=(
            _rx(r"^(?:open|tap|click|select|play)\s+(?:the\s+)?"
                r"(?P<ordinal>" + _ORDINAL_TOKEN + r")"
                r"\s+(?:result|results|one|video|link|item)$"),
            _rx(r"^(?P<ordinal>" + _ORDINAL_TOKEN + r")"
                r"\s+(?:result|results|one|video|link|item)\s+"
                r"(?:kholo|chalao|open\s+karo|खोलो)$"),
        ),
    ),
    Action(
        name="open_app",
        executor=EXECUTOR_DEVICE,
        sensitivity=SENSITIVITY_SAFE,
        capability="device.intent",
        description="Launch an installed application",
        patterns=(
            _rx(r"^open\s+(?:the\s+)?(?P<app>" + _APP + r")$"),
            _rx(r"^(?:launch|start)\s+(?:the\s+)?(?P<app>" + _APP + r")$"),
            _rx(r"^(?P<app>" + _APP + r")\s+(?:ko\s+)?kholo$"),
            _rx(r"^(?P<app>" + _APP + r")\s+(?:को\s+)?खोलो$"),
        ),
    ),
)

REGISTRY: Final[dict[str, Action]] = {action.name: action for action in ACTIONS}

#: Named groups that are structural, not payload - they are lifted into the
#: plan's params but are not free text the user typed.
_STRUCTURAL_GROUPS: Final[frozenset[str]] = frozenset({"state", "dir", "level", "pane"})


def action_names() -> tuple[str, ...]:
    return tuple(REGISTRY)


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
def _normalise(text: str) -> str:
    """Strip control characters and collapse whitespace runs."""
    if not isinstance(text, str):
        return ""
    return _WS_RE.sub(" ", _CONTROL_RE.sub("", text)).strip()


def _clean_value(value: str, limit: int = MAX_PARAM_CHARS) -> str:
    cleaned = _normalise(value)[:limit].strip(" .,;:-")
    return cleaned


def _looks_like_question(payload: str) -> bool:
    return bool(_QUESTION_RE.search(payload or ""))


def _valid_session(session_id: str) -> str:
    """One definition of a legal session id, shared with the rest of the app."""
    candidate = session_id if isinstance(session_id, str) else ""
    if not SESSION_ID_RE.match(candidate):
        raise ValueError("invalid session id")
    return candidate or "anonymous"


def package_hint(app: str) -> str:
    """Best-effort package name for an app, or empty when unknown."""
    return PACKAGE_HINTS.get((app or "").strip().lower(), "")


# --------------------------------------------------------------------------- #
# Permission policy
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CommandPolicy:
    """What this deployment is willing to dispatch, and to whom.

    ``allow_device_dispatch`` is False by default and that default is the
    honest one: no Android client is attached to this build, so a device
    action cannot be carried out by anything. The browser dashboard declares
    no device capability either. With the default policy a recognised device
    command is refused with the reason, rather than being reported as done.
    """

    allow_device_dispatch: bool = False
    #: ``None`` means the client declared nothing. A deployment that sets
    #: ``allow_device_dispatch=True`` without declaring capabilities accepts
    #: any action in the registry; a client that declares capabilities gets
    #: the per-action check below.
    declared_capabilities: frozenset[str] | None = None
    #: Extra names removed from dispatch even if the registry has them.
    denied_actions: frozenset[str] = frozenset()
    #: Restrict dispatch further to an explicit allowlist. Empty means
    #: "everything the other checks permit".
    allowed_actions: frozenset[str] = frozenset()


def check_permission(action: Action, policy: CommandPolicy) -> tuple[str, str] | None:
    """Return ``(code, message)`` when this action may not be dispatched.

    Checked in this order on purpose: the blocklist comes first so a shell
    request is refused for being a shell request, not for a policy detail.
    """
    if action.sensitivity == SENSITIVITY_BLOCKED:
        return (
            CODE_BLOCKED,
            f"'{action.name}' is permanently refused: JARVIS never executes "
            "shell or system commands.",
        )
    if action.name in policy.denied_actions:
        return (
            CODE_NOT_PERMITTED,
            f"'{action.name}' is disabled by this deployment's policy.",
        )
    if policy.allowed_actions and action.name not in policy.allowed_actions:
        return (
            CODE_NOT_PERMITTED,
            f"'{action.name}' is not on this deployment's allowlist.",
        )
    if action.executor == EXECUTOR_DEVICE:
        if not policy.allow_device_dispatch:
            return (
                CODE_CLIENT_UNSUPPORTED,
                (
                    f"'{action.name}' needs a device that can run it. The "
                    "backend has no access to the Android runtime, and the "
                    "connected client has not declared device-control "
                    "capability, so nothing was executed."
                ),
            )
        if (
            policy.declared_capabilities is not None
            and action.capability not in policy.declared_capabilities
        ):
            return (
                CODE_CLIENT_UNSUPPORTED,
                (
                    f"'{action.name}' requires the '{action.capability}' "
                    "capability, which the connected client did not declare."
                ),
            )
    return None


# --------------------------------------------------------------------------- #
# Confirmation store
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Confirmation:
    """A sensitive action held until the user says yes."""

    token: str
    session_id: str
    action: str
    params: Mapping[str, str]
    language: str
    expires_at: float

    def expired(self, now: float | None = None) -> bool:
        return (now if now is not None else time.monotonic()) >= self.expires_at


class ConfirmationStore:
    """Session id -> at most one pending confirmation, bounded and thread-safe.

    One pending entry per session keeps the "did you mean yes?" question
    unambiguous: a user can only ever be confirming the thing they were last
    asked about. Tokens are single-use.
    """

    def __init__(
        self,
        *,
        ttl_seconds: float = CONFIRMATION_TTL_SECONDS,
        max_pending: int = MAX_PENDING_CONFIRMATIONS,
    ) -> None:
        self._ttl = max(1.0, float(ttl_seconds))
        self._max = max(1, int(max_pending))
        self._items: dict[str, Confirmation] = {}
        self._lock = threading.Lock()

    def _purge_locked(self, now: float) -> None:
        for key in [k for k, v in self._items.items() if v.expired(now)]:
            self._items.pop(key, None)

    def add(
        self,
        session_id: str,
        action: str,
        params: Mapping[str, str],
        language: str,
    ) -> Confirmation:
        now = time.monotonic()
        item = Confirmation(
            token=secrets.token_urlsafe(16),
            session_id=session_id,
            action=action,
            params=dict(params),
            language=language,
            expires_at=now + self._ttl,
        )
        with self._lock:
            self._purge_locked(now)
            # A new request replaces the old one: there is only ever one thing
            # to confirm per session.
            self._items.pop(session_id, None)
            while len(self._items) >= self._max:
                oldest = min(self._items, key=lambda k: self._items[k].expires_at)
                self._items.pop(oldest, None)
            self._items[session_id] = item
        return item

    def peek(self, session_id: str) -> Confirmation | None:
        with self._lock:
            item = self._items.get(session_id)
            if item is None:
                return None
            if item.expired():
                self._items.pop(session_id, None)
                return None
            return item

    def take(self, session_id: str) -> tuple[Confirmation | None, bool]:
        """Pop the pending entry.

        Returns ``(item, expired)``. ``item`` is None when there was nothing
        pending; ``expired`` is True when something was pending but its TTL had
        already run out, so the caller can say so rather than pretending the
        user never asked.
        """
        with self._lock:
            item = self._items.pop(session_id, None)
        if item is None:
            return None, False
        if item.expired():
            return None, True
        return item, False

    def drop(self, session_id: str) -> bool:
        with self._lock:
            return self._items.pop(session_id, None) is not None

    @property
    def pending_count(self) -> int:
        with self._lock:
            self._purge_locked(time.monotonic())
            return len(self._items)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ChainStep:
    """One step of a compound utterance, in the order the user asked for.

    ``executed`` is False here for the same reason it is False on
    :class:`RouterResult`: this backend plans, it does not perform.
    """

    index: int
    action: str = ""
    params: Mapping[str, str] = field(default_factory=dict)
    status: str = STEP_PLANNED
    text: str = ""
    code: str = ""
    message: str = ""
    #: Index of the step that must succeed first, or -1 for the first step.
    depends_on: int = -1
    executed: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "action": self.action,
            "params": dict(self.params),
            "status": self.status,
            "text": self.text,
            "code": self.code,
            "message": self.message,
            "depends_on": self.depends_on,
            "executed": self.executed,
        }


@dataclass(frozen=True)
class RouterResult:
    """Outcome of one router decision.

    ``executed`` is always False. The backend has no way to run a device
    action, and this module refuses to report otherwise; the field exists so
    that fact is explicit in the contract rather than implied by a comment.
    """

    ok: bool
    status: str = ""
    action: str = ""
    text: str = ""
    code: str = ""
    message: str = ""
    params: Mapping[str, str] = field(default_factory=dict)
    confirmation_id: str = ""
    executed: bool = False
    language: str = LANGUAGE_EN
    source: str = "router"
    #: Ordered plan for a compound utterance. Empty for a single action, which
    #: is described by ``action``/``params`` directly.
    steps: tuple[ChainStep, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "status": self.status,
            "action": self.action,
            "text": self.text,
            "code": self.code,
            "message": self.message,
            "params": dict(self.params),
            "confirmation_id": self.confirmation_id,
            "executed": self.executed,
            "language": self.language,
            "source": self.source,
            "steps": [step.as_dict() for step in self.steps],
        }


def split_chain(text: str) -> list[str]:
    """Split a compound utterance into candidate steps.

    The result is a *candidate* split: the caller still has to check that the
    segments are commands. An empty list means there was nothing to split.
    """
    cleaned = _normalise(text)
    if not cleaned:
        return []
    parts = [_normalise(part.strip(" ,;:-")) for part in _CHAIN_SEPARATOR.split(cleaned)]
    return [part for part in parts if part]


def _match_holds_separator(matched: tuple[Action, dict[str, str]]) -> bool:
    """True when a match's own payload contains a chain separator.

    A greedy query pattern (``search <anything>``, ``youtube <anything>``) will
    happily consume the rest of a compound sentence, separator and all:
    ``search Arijit Singh then open the first result`` matches ``web_search``
    with the whole tail as the query. Such a match is treated as suspect and
    the sentence is re-read as a chain of steps instead.
    """
    _action, groups = matched
    return any(_CHAIN_SEPARATOR.search(value) for value in groups.values() if value)


# --------------------------------------------------------------------------- #
# Localised deterministic replies
# --------------------------------------------------------------------------- #
_REPLIES: Final[dict[str, dict[str, str]]] = {
    "pending_device": {
        LANGUAGE_EN: (
            "Validated and handed to your device. The backend cannot control "
            "your phone itself, so nothing has been executed yet - your device "
            "must carry this out and report back."
        ),
        LANGUAGE_HI: (
            "मान्य हो गया और आपके डिवाइस को सौंप दिया गया। बैकएंड स्वयं आपके फ़ोन "
            "को नियंत्रित नहीं कर सकता, इसलिए अभी कुछ भी निष्पादित नहीं हुआ - "
            "आपका डिवाइस इसे पूरा करके बताएगा।"
        ),
        LANGUAGE_HINGLISH: (
            "Validate ho gaya aur aapke device ko de diya gaya. Backend khud "
            "aapka phone control nahi kar sakta, isliye abhi kuch bhi execute "
            "nahi hua - aapka device ise karega aur batayega."
        ),
    },
    "awaiting_confirmation": {
        LANGUAGE_EN: (
            "This needs your confirmation before anything is handed over. "
            "Say 'yes' to proceed or 'no' to cancel."
        ),
        LANGUAGE_HI: (
            "कुछ भी सौंपने से पहले इसके लिए आपकी पुष्टि चाहिए। आगे बढ़ने के लिए "
            "'हाँ' कहें या रद्द करने के लिए 'नहीं'।"
        ),
        LANGUAGE_HINGLISH: (
            "Kuch bhi aage badhne se pehle aapki confirmation chahiye. Aage "
            "badhne ke liye 'yes' bolein ya cancel karne ke liye 'no'."
        ),
    },
    "confirmed_pending": {
        LANGUAGE_EN: (
            "Confirmed and handed to your device. The backend has still not "
            "executed it - your device must carry this out."
        ),
        LANGUAGE_HI: (
            "पुष्टि हो गई और आपके डिवाइस को सौंप दिया गया। बैकएंड ने इसे अभी भी "
            "निष्पादित नहीं किया - आपका डिवाइस इसे पूरा करेगा।"
        ),
        LANGUAGE_HINGLISH: (
            "Confirm ho gaya aur aapke device ko de diya gaya. Backend ne ise "
            "abhi bhi execute nahi kiya - aapka device ise karega."
        ),
    },
    "dismissed": {
        LANGUAGE_EN: (
            "Cancelled. Nothing was handed to your device and nothing was "
            "executed."
        ),
        LANGUAGE_HI: (
            "रद्द कर दिया गया। आपके डिवाइस को कुछ नहीं भेजा गया और कुछ भी "
            "निष्पादित नहीं हुआ।"
        ),
        LANGUAGE_HINGLISH: (
            "Cancel kar diya. Aapke device ko kuch nahi bheja gaya aur kuch bhi "
            "execute nahi hua."
        ),
    },
    "nothing_pending": {
        LANGUAGE_EN: "There is nothing waiting for confirmation.",
        LANGUAGE_HI: "पुष्टि के लिए कुछ भी लंबित नहीं है।",
        LANGUAGE_HINGLISH: "Confirm karne ke liye kuch bhi pending nahi hai.",
    },
    "expired": {
        LANGUAGE_EN: (
            "That confirmation request had already expired, so nothing was "
            "handed over. Please ask again."
        ),
        LANGUAGE_HI: (
            "वह पुष्टि अनुरोध की अवधि समाप्त हो चुकी थी, इसलिए कुछ नहीं भेजा गया। "
            "कृपया दोबारा कहें।"
        ),
        LANGUAGE_HINGLISH: (
            "Wo confirmation request expire ho chuka tha, isliye kuch nahi "
            "bheja gaya. Kripya dobara bolein."
        ),
    },
    "chain_pending": {
        LANGUAGE_EN: (
            "Planned {count} steps in the order you asked for and handed the "
            "list to your device. The backend cannot control your phone "
            "itself, so nothing has been executed yet."
        ),
        LANGUAGE_HI: (
            "आपके कहे क्रम में {count} चरण तैयार कर आपके डिवाइस को सौंप दिए गए। "
            "बैकएंड स्वयं आपके फ़ोन को नियंत्रित नहीं कर सकता, इसलिए अभी कुछ भी "
            "निष्पादित नहीं हुआ।"
        ),
        LANGUAGE_HINGLISH: (
            "Aapke kram me {count} steps plan karke aapke device ko de diye "
            "gaye. Backend khud aapka phone control nahi kar sakta, isliye abhi "
            "kuch bhi execute nahi hua."
        ),
    },
    "chain_awaiting_confirmation": {
        LANGUAGE_EN: (
            "Planned up to step {index}, which needs your confirmation before "
            "it can be released. Say 'yes' to confirm that step or 'no' to "
            "cancel. The later steps were not planned - ask again once this "
            "one is settled."
        ),
        LANGUAGE_HI: (
            "चरण {index} तक योजना बनी, जिसे सौंपने से पहले आपकी पुष्टि चाहिए। "
            "उस चरण की पुष्टि के लिए 'हाँ' कहें या रद्द करने के लिए 'नहीं'। "
            "बाद के चरण तैयार नहीं किए गए - यह तय होने पर दोबारा कहें।"
        ),
        LANGUAGE_HINGLISH: (
            "Step {index} tak plan bana, jise aage bhejne se pehle aapki "
            "confirmation chahiye. Us step ko confirm karne ke liye 'yes' "
            "bolein ya cancel ke liye 'no'. Baad ke steps plan nahi kiye gaye "
            "- yeh tay hone par dobara bolein."
        ),
    },
    "chain_failed": {
        LANGUAGE_EN: (
            "Step {index} could not be planned, so the request stopped there. "
            "Nothing was handed to your device for that step or for the "
            "{remaining} step(s) after it. Reason: {reason}"
        ),
        LANGUAGE_HI: (
            "चरण {index} की योजना नहीं बन सकी, इसलिए अनुरोध वहीं रुक गया। उस "
            "चरण के लिए या उसके बाद के {remaining} चरणों के लिए आपके डिवाइस को "
            "कुछ नहीं भेजा गया। कारण: {reason}"
        ),
        LANGUAGE_HINGLISH: (
            "Step {index} plan nahi ho saka, isliye request wahin ruk gayi. Us "
            "step ke liye ya uske baad ke {remaining} step ke liye aapke device "
            "ko kuch nahi bheja gaya. Kaaran: {reason}"
        ),
    },
}


def chain_reply(key: str, language: str = LANGUAGE_EN, **fields: object) -> str:
    """Localised reply with ``{placeholders}`` filled in.

    Falls back to the unfilled template rather than raising if a field is
    missing: a plan must still be describable.
    """
    template = router_reply(key, language)
    try:
        return template.format(**fields)
    except (KeyError, IndexError, ValueError):
        return template


def router_reply(key: str, language: str = LANGUAGE_EN) -> str:
    """Localised deterministic reply text for a router status."""
    table = _REPLIES.get(key)
    if table is None:
        return _REPLIES["pending_device"][LANGUAGE_EN]
    return table.get(language, table[LANGUAGE_EN])


# --------------------------------------------------------------------------- #
# Confirmation / denial utterances
# --------------------------------------------------------------------------- #
_CONFIRM_RE: Final = re.compile(
    r"^(?:yes|yeah|yep|yup|ok|okay|sure|confirm|proceed|go\s+ahead|do\s+it"
    r"|haan|ha|han|ji\s+haan|theek\s+hai|thik\s+hai|kar\s+do|karo"
    r"|हाँ|हां|ठीक\s+है|करो)[\s.!]*$",
    re.IGNORECASE,
)

_DENY_RE: Final = re.compile(
    r"^(?:no|nope|nah|stop|cancel|abort|don'?t|do\s+not|never"
    r"|nahi|nahin|mat\s+karo|ruko|rehne\s+do"
    r"|नहीं|मत\s+करो|रद्द)[\s.!]*$",
    re.IGNORECASE,
)


def is_confirmation(text: str) -> bool:
    return bool(_CONFIRM_RE.match(_normalise(text)))


def is_denial(text: str) -> bool:
    return bool(_DENY_RE.match(_normalise(text)))


# --------------------------------------------------------------------------- #
# Router
# --------------------------------------------------------------------------- #
class CommandRouter:
    """Matches an utterance against the registry and returns a plan.

    It never executes anything. See the module docstring.
    """

    def __init__(
        self,
        policy: CommandPolicy | None = None,
        confirmations: ConfirmationStore | None = None,
    ) -> None:
        self.policy = policy or CommandPolicy()
        self.confirmations = confirmations or ConfirmationStore()

    # ------------------------------------------------------------ matching ---
    def _match(self, text: str) -> tuple[Action, dict[str, str]] | None:
        """First registry match, with a payload that does not read as a question."""
        for action in ACTIONS:
            for pattern in action.patterns:
                found = pattern.match(text)
                if found is None:
                    continue
                groups = {
                    key: (value or "")
                    for key, value in found.groupdict().items()
                }
                payload = groups.get("q") or groups.get("app") or ""
                if payload and _looks_like_question(payload):
                    continue
                if payload and _OPEN_VERB_RE.match(payload):
                    # "youtube kholo" is a launch request, not a search whose
                    # query happens to be the word "kholo". Drop this action
                    # so a later one (open_app) can claim the utterance.
                    continue
                return action, groups
        return None

    def _build_params(
        self, action: Action, groups: Mapping[str, str]
    ) -> tuple[dict[str, str], tuple[str, str] | None]:
        """Clean the matched groups into plan params, or report bad input."""
        params: dict[str, str] = {}

        for name, raw in groups.items():
            value = _clean_value(raw)
            if not value and name not in _STRUCTURAL_GROUPS:
                continue
            params[name] = value

        if action.name == "whatsapp_send":
            params.setdefault("to", "")
            params.setdefault("body", "")
            if not params["to"]:
                return {}, (
                    CODE_INVALID_PARAMS,
                    "a WhatsApp message needs a recipient; no message can be "
                    "prepared for an unverified recipient.",
                )
            if not params["body"]:
                return {}, (
                    CODE_INVALID_PARAMS,
                    "a WhatsApp message needs a body; nothing was prepared.",
                )
            params["body"] = params["body"][:MAX_BODY_CHARS]

        elif action.name == "call":
            params.setdefault("to", "")
            if not params["to"]:
                return {}, (CODE_INVALID_PARAMS, "a call needs a recipient.")

        elif action.name == "open_app":
            app = params.get("app", "")
            if not app:
                return {}, (CODE_INVALID_PARAMS, "no application was named.")
            params["package_hint"] = package_hint(app)

        elif action.name in {"set_volume", "set_brightness"}:
            if "level" in params:
                try:
                    level = int(params["level"])
                except ValueError:  # pragma: no cover - regex guarantees digits
                    return {}, (CODE_INVALID_PARAMS, "the level was not a number.")
                if not 0 <= level <= 100:
                    return {}, (
                        CODE_INVALID_PARAMS,
                        "the level must be between 0 and 100.",
                    )
                params["level"] = str(level)
            elif "dir" not in params:
                return {}, (CODE_INVALID_PARAMS, "no level or direction was given.")

        elif action.name == "web_search" or action.name == "youtube_search":
            query = params.get("q", "")
            if not query:
                return {}, (CODE_INVALID_PARAMS, "no search query was given.")
            params["q"] = query[:MAX_QUERY_CHARS]

        elif action.name == "open_website":
            url = params.get("url", "")
            if not url:
                return {}, (CODE_INVALID_PARAMS, "no web address was given.")

        elif action.name == "toggle_flashlight":
            if params.get("state") not in {"on", "off"}:
                return {}, (
                    CODE_INVALID_PARAMS,
                    "the flashlight state must be 'on' or 'off'.",
                )

        elif action.name == "select_result":
            raw = (params.get("ordinal") or "").strip().lower()
            position = _ORDINALS.get(raw)
            if position is None:
                return {}, (
                    CODE_INVALID_PARAMS,
                    "the position must be an ordinal such as 'first' or "
                    "'second'; nothing was planned.",
                )
            # Replace the groups wholesale so the raw ordinal word never
            # travels to the client as free text.
            params = {"position": str(position), "ordinal": raw}

        return params, None

    def _apply_context(
        self,
        matched: tuple[Action, dict[str, str]],
        context: Mapping[str, str],
    ) -> tuple[Action, dict[str, str]]:
        """Let an earlier step change how the next one is read.

        One rule today: a bare "search X" that follows a step which opened
        YouTube is a YouTube search. Without it, "open YouTube, search Arijit
        Singh" would hand the client a web search that contradicts the step
        before it.
        """
        action, groups = matched
        if action.name == "web_search" and context.get("app") == "youtube":
            query = groups.get("q", "")
            if query:
                return REGISTRY["youtube_search"], {"q": query}
        return action, groups

    def _plan_chain(
        self, session: str, segments: list[str], language: str
    ) -> RouterResult:
        """Plan a compound utterance as an ordered list of steps.

        Steps are planned in the order asked for and the chain stops at the
        first step that cannot be planned; the steps after it are reported as
        ``skipped`` rather than silently dropped or silently attempted.
        """
        steps: list[ChainStep] = []
        context: dict[str, str] = {}
        planned_through = -1
        failure: tuple[int, str, str] | None = None
        pending: Confirmation | None = None
        awaiting_index = -1

        for index, segment in enumerate(segments):
            matched = self._match(segment)
            if matched is None:
                failure = (
                    index,
                    CODE_UNSUPPORTED,
                    f"'{segment[:60]}' is not a command this backend "
                    "recognises, so it was not planned.",
                )
                break

            action, groups = self._apply_context(matched, context)
            params, invalid = self._build_params(action, groups)
            if invalid is not None:
                failure = (index, invalid[0], invalid[1])
                break

            if action.name == "select_result":
                if "search" not in context:
                    failure = (
                        index,
                        CODE_INVALID_PARAMS,
                        "there is no earlier search in this request for that "
                        "result to come from, so nothing was planned.",
                    )
                    break
                params = dict(params)
                params["of"] = context["search"]
                params["of_step"] = context["search_step"]

            refusal = check_permission(action, self.policy)
            if refusal is not None:
                failure = (index, refusal[0], refusal[1])
                break

            depends_on = index - 1 if index > 0 else -1

            if action.sensitivity == SENSITIVITY_CONFIRM:
                # One pending confirmation per session, so the chain cannot
                # carry on behind it. It stops here and says so.
                pending = self.confirmations.add(
                    session, action.name, params, language
                )
                awaiting_index = index
                steps.append(
                    ChainStep(
                        index=index,
                        action=action.name,
                        params=params,
                        status=STEP_AWAITING_CONFIRMATION,
                        text=router_reply("awaiting_confirmation", language),
                        depends_on=depends_on,
                    )
                )
                planned_through = index
                break

            steps.append(
                ChainStep(
                    index=index,
                    action=action.name,
                    params=params,
                    status=STEP_PLANNED,
                    text=router_reply("pending_device", language),
                    depends_on=depends_on,
                )
            )
            planned_through = index

            if action.name == "open_app":
                context["app"] = (params.get("app") or "").lower()
            elif action.name in {"youtube_search", "web_search"}:
                context["search"] = action.name
                context["search_step"] = str(index)

        if failure is not None:
            failed_index, failed_code, failed_message = failure
            steps.append(
                ChainStep(
                    index=failed_index,
                    status=STEP_FAILED,
                    code=failed_code,
                    message=failed_message,
                    text=failed_message,
                    depends_on=failed_index - 1 if failed_index > 0 else -1,
                )
            )
            remaining = len(segments) - failed_index - 1
            for index in range(failed_index + 1, len(segments)):
                steps.append(
                    ChainStep(
                        index=index,
                        status=STEP_SKIPPED,
                        message="not planned: an earlier step failed.",
                        depends_on=index - 1,
                    )
                )
            return RouterResult(
                ok=False,
                status=STATUS_FAILED,
                code=failed_code,
                message=failed_message,
                text=chain_reply(
                    "chain_failed",
                    language,
                    index=failed_index + 1,
                    remaining=remaining,
                    reason=failed_message,
                ),
                language=language,
                steps=tuple(steps),
            )

        if pending is not None:
            # The chain stops at the confirmation, and the steps behind it are
            # reported as skipped for the same reason the failure path reports
            # them: a step the user asked for must never vanish silently.
            for index in range(awaiting_index + 1, len(segments)):
                steps.append(
                    ChainStep(
                        index=index,
                        status=STEP_SKIPPED,
                        message=(
                            "not planned: an earlier step is waiting for "
                            "confirmation."
                        ),
                        depends_on=index - 1,
                    )
                )
            return RouterResult(
                ok=True,
                status=STATUS_AWAITING_CONFIRMATION,
                text=chain_reply(
                    "chain_awaiting_confirmation",
                    language,
                    index=awaiting_index + 1,
                ),
                confirmation_id=pending.token,
                language=language,
                steps=tuple(steps),
            )

        return RouterResult(
            ok=True,
            status=STATUS_PENDING,
            text=chain_reply("chain_pending", language, count=planned_through + 1),
            language=language,
            steps=tuple(steps),
        )

    # -------------------------------------------------------------- public ---
    def handle(
        self,
        session_id: str,
        text: str,
        *,
        language: str = LANGUAGE_EN,
    ) -> RouterResult | None:
        """Route one utterance, or return None to let the model answer.

        Returns None when the text is not a command at all. That is not an
        error: "what is the capital of France" belongs to the model, and this
        module must not swallow it.
        """
        session = _valid_session(session_id)
        cleaned = _normalise(text)
        if not cleaned:
            return None
        if len(cleaned) > MAX_INPUT_CHARS:
            cleaned = cleaned[:MAX_INPUT_CHARS].rstrip()

        # A pending confirmation outranks everything: yes/no answers a question
        # this module already asked.
        if is_confirmation(cleaned):
            return self._confirm(session, language)
        if is_denial(cleaned):
            return self._deny(session, language)

        # A single match on the *whole* utterance wins, and that ordering is
        # load-bearing: it is what keeps a WhatsApp body containing a comma
        # ("send whatsapp to rahul saying hello, how are you") one step
        # instead of being split into a message and a second bogus command.
        #
        # The one exception is a match whose payload swallowed a chain
        # separator, which is what a greedy query pattern does: "search X then
        # open the first result" matches web_search with the whole rest of the
        # sentence as the query. Such a match is only kept if the split does
        # not produce an all-commands chain.
        matched = self._match(cleaned)
        if matched is not None and not _match_holds_separator(matched):
            return self._single(session, matched, language)

        segments = split_chain(cleaned)

        # A compound request wins only when *every* segment is itself a
        # command, so an ordinary sentence with commas in it - or a WhatsApp
        # body that happens to contain one - is never turned into a chain of
        # guesses. The length check bounds the extra matching work.
        if 2 <= len(segments) <= MAX_CHAIN_STEPS and all(
            self._match(segment) is not None for segment in segments
        ):
            return self._plan_chain(session, segments, language)

        if matched is not None:
            return self._single(session, matched, language)

        # Only then consider a compound request, and only when its first
        # segment is itself a command - otherwise an ordinary sentence with
        # commas in it would be answered with a command error.
        if len(segments) < 2 or self._match(segments[0]) is None:
            return None
        if len(segments) > MAX_CHAIN_STEPS:
            return RouterResult(
                ok=False,
                code=CODE_INVALID_PARAMS,
                message=(
                    f"a compound request may contain at most {MAX_CHAIN_STEPS} "
                    "steps; nothing was planned."
                ),
                language=language,
            )
        return self._plan_chain(session, segments, language)

    def _single(
        self,
        session: str,
        matched: tuple[Action, dict[str, str]],
        language: str,
    ) -> RouterResult:
        """Plan exactly one action (the Phase 8 path, unchanged)."""
        action, groups = matched
        params, invalid = self._build_params(action, groups)
        if invalid is not None:
            code, message = invalid
            return RouterResult(
                ok=False,
                action=action.name,
                code=code,
                message=message,
                language=language,
            )

        if action.name == "select_result":
            # "open the first result" on its own names no result set.
            return RouterResult(
                ok=False,
                action=action.name,
                code=CODE_INVALID_PARAMS,
                message=(
                    "there is no search in this request for that result to "
                    "come from; ask for the search first, or say it as one "
                    "request such as 'search X then open the first result'."
                ),
                language=language,
            )

        refusal = check_permission(action, self.policy)
        if refusal is not None:
            code, message = refusal
            return RouterResult(
                ok=False,
                action=action.name,
                code=code,
                message=message,
                language=language,
            )

        if action.sensitivity == SENSITIVITY_CONFIRM:
            pending = self.confirmations.add(
                session, action.name, params, language
            )
            return RouterResult(
                ok=True,
                status=STATUS_AWAITING_CONFIRMATION,
                action=action.name,
                text=router_reply("awaiting_confirmation", language),
                params=params,
                confirmation_id=pending.token,
                language=language,
            )

        return RouterResult(
            ok=True,
            status=STATUS_PENDING,
            action=action.name,
            text=router_reply("pending_device", language),
            params=params,
            language=language,
        )

    # ------------------------------------------------------- confirmation ---
    def _confirm(self, session_id: str, language: str) -> RouterResult | None:
        item, expired = self.confirmations.take(session_id)
        if item is None:
            if expired:
                return RouterResult(
                    ok=False,
                    code=CODE_CONFIRMATION_EXPIRED,
                    message=(
                        "the confirmation request had expired; nothing was "
                        "handed to the device"
                    ),
                    text=router_reply("expired", language),
                    language=language,
                )
            # "yes" with nothing pending is an ordinary answer; let the model
            # deal with it rather than inventing a plan.
            return None

        return RouterResult(
            ok=True,
            status=STATUS_PENDING,
            action=item.action,
            text=router_reply("confirmed_pending", language),
            params=dict(item.params),
            confirmation_id=item.token,
            language=language,
        )

    def _deny(self, session_id: str, language: str) -> RouterResult | None:
        item, expired = self.confirmations.take(session_id)
        if item is None and not expired:
            return None
        return RouterResult(
            ok=True,
            status=STATUS_DISMISSED,
            action=item.action if item is not None else "",
            text=router_reply("dismissed", language),
            language=language,
        )

    # ------------------------------------------------------------ helpers ---
    def pending(self, session_id: str) -> Confirmation | None:
        return self.confirmations.peek(_valid_session(session_id))

    def reset_session(self, session_id: str) -> bool:
        return self.confirmations.drop(_valid_session(session_id))

    def status(self) -> dict[str, object]:
        """Non-secret view of the router, for diagnostics."""
        return {
            "actions": len(REGISTRY),
            "device_dispatch": self.policy.allow_device_dispatch,
            "pending_confirmations": self.confirmations.pending_count,
        }
