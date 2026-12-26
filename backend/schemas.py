"""Wire protocol shared by the JARVIS backend and the Android client.

Every message is a JSON object with a ``type`` discriminator. Unknown fields
are rejected (``extra="forbid"``) so a client cannot smuggle state through
unexpected keys, and every string has an explicit length bound to keep a
malicious peer from allocating unbounded memory (CWE-400).
"""

from __future__ import annotations

import json
import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from . import PROTOCOL_VERSION
from .voice import VoiceLocaleError, resolve_locale

MAX_PROTOCOL_ERROR_DETAIL = 160


class ProtocolError(Exception):
    """Raised when an inbound frame violates the wire contract."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail[:MAX_PROTOCOL_ERROR_DETAIL]


# --------------------------------------------------------------------------- #
# Client -> server
# --------------------------------------------------------------------------- #
class _Inbound(BaseModel):
    model_config = ConfigDict(extra="forbid")


#: ``android`` is the native Kotlin client; ``web`` is the browser dashboard that
#: this backend serves at ``/``. Both speak the same protocol, and neither is
#: granted extra trust by its self-declared platform - the value is only used
#: for logging and for capability gating later on.
Platform = Literal["android", "web"]


class ClientInfo(_Inbound):
    platform: Platform
    app_version: Annotated[str, Field(min_length=1, max_length=32)]
    device_model: Annotated[str, Field(default="", max_length=64)]


class ClientHello(_Inbound):
    type: Literal["hello"]
    protocol: Annotated[int, Field(ge=1, le=PROTOCOL_VERSION)]
    client: ClientInfo


class ClientPing(_Inbound):
    type: Literal["ping"]


class ClientTranscript(_Inbound):
    """A speech-to-text result produced on-device by SpeechRecognizer."""

    type: Literal["transcript"]
    text: Annotated[str, Field(min_length=1, max_length=1000)]
    language: Annotated[str, Field(max_length=16)] = "en-IN"
    final: bool = True

    @field_validator("text")
    @classmethod
    def _no_control_chars(cls, value: str) -> str:
        return _clean_message(value)

    @field_validator("language")
    @classmethod
    def _supported_locale(cls, value: str) -> str:
        """The tag reaches a speech engine, so it is allowlisted, not echoed.

        ``hi`` / ``en`` are the only accepted aliases; anything else is
        rejected here rather than being forwarded to the client.
        """
        try:
            return resolve_locale(value)
        except VoiceLocaleError as exc:
            raise ValueError(str(exc)) from exc


class ClientCancel(_Inbound):
    type: Literal["cancel"]


ClientMessage = ClientHello | ClientPing | ClientTranscript | ClientCancel

_CLIENT_MODELS: dict[str, type[_Inbound]] = {
    "hello": ClientHello,
    "ping": ClientPing,
    "transcript": ClientTranscript,
    "cancel": ClientCancel,
}


def parse_client_message(raw: str) -> ClientMessage:
    """Validate one inbound frame, or raise :class:`ProtocolError`."""
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ProtocolError("malformed_json", "frame is not valid JSON") from exc

    if not isinstance(payload, dict):
        raise ProtocolError("malformed_json", "frame must be a JSON object")

    kind = payload.get("type")
    if not isinstance(kind, str):
        raise ProtocolError("missing_type", "frame requires a string 'type' field")

    model = _CLIENT_MODELS.get(kind)
    if model is None:
        raise ProtocolError("unknown_type", f"unsupported message type: {kind[:32]}")

    try:
        return model.model_validate(payload)  # type: ignore[return-value]
    except ValidationError as exc:
        raise ProtocolError("invalid_payload", _summarise(exc)) from exc


def _summarise(exc: ValidationError) -> str:
    """First error, field path + reason, with no echo of the client payload."""
    first = exc.errors()[0]
    location = ".".join(str(part) for part in first.get("loc", ())) or "frame"
    message = str(first.get("msg", "invalid value"))
    return f"{location}: {message}"[:MAX_PROTOCOL_ERROR_DETAIL]


# --------------------------------------------------------------------------- #
# Server -> client
# --------------------------------------------------------------------------- #
class ServerReady(BaseModel):
    type: Literal["ready"] = "ready"
    protocol: int = PROTOCOL_VERSION
    session_id: str
    capabilities: list[str]
    llm_configured: bool
    speech: dict[str, object]


class ServerPong(BaseModel):
    type: Literal["pong"] = "pong"


class ServerAck(BaseModel):
    type: Literal["ack"] = "ack"
    of: Literal["ping", "transcript", "cancel"]


class ServerReply(BaseModel):
    """A real answer produced by the AI engine.

    Sent only when a configured provider actually returned text. A failure is
    reported with :class:`ServerError` instead - this frame never carries a
    placeholder or an apology standing in for a model answer.
    """

    type: Literal["reply"] = "reply"
    id: str
    text: str
    language: str = "en"
    provider: str = ""
    model: str = ""
    #: ``ai`` for a model answer, ``memory`` for a deterministic memory
    #: confirmation produced by the store (Phase 5), ``router`` for a command
    #: plan (Phase 8). Kept explicit so a client never presents a memory
    #: acknowledgement or a plan as a model answer.
    source: str = "ai"
    #: Phase 8: which registered action the utterance mapped to. Empty when the
    #: reply is not a command plan.
    action: str = ""
    #: Phase 8: ``pending_device`` / ``awaiting_confirmation`` / ``dismissed``.
    status: str = ""
    #: Phase 8: validated parameters for the client to act on.
    params: dict[str, str] = Field(default_factory=dict)
    #: Phase 8: confirmation token, when a sensitive action is waiting.
    confirmation_id: str = ""
    #: Phase 8: whether anything was really carried out. Always False from this
    #: backend: it has no Android runtime, so it can plan an action but never
    #: perform one. A client that ran the plan reports that separately.
    executed: bool = False
    #: Ordered plan for a compound utterance (multi-step chaining). Empty for a
    #: single action, which is described by ``action``/``params`` instead. Each
    #: entry is ``{index, action, params, status, code, depends_on, executed}``
    #: and carries ``executed: false`` for the same reason as the frame above.
    steps: list[dict[str, Any]] = Field(default_factory=list)


class ServerError(BaseModel):
    type: Literal["error"] = "error"
    code: str
    message: str
    retryable: bool = False


#: Capabilities the backend can actually serve right now. Anything absent here
#: must be reported to the user as unavailable - never simulated.
CAPABILITIES: list[str] = [
    "health",
    "config",
    "transcript_intake",
]


def capabilities_for(
    *,
    llm_configured: bool,
    memory_enabled: bool = False,
    command_dispatch: bool = False,
) -> list[str]:
    """Capabilities for this deployment.

    ``ai_chat`` is advertised only when a provider is really wired up, and
    ``memory`` only when durable storage is switched on, so a client never
    shows a ready indicator that would then fail.

    ``commands`` means the router can validate a command and answer with a
    plan. ``command_dispatch`` means a device may act on that plan; it is
    advertised only when the deployment switched device dispatch on, because
    with it off a device command is refused and a client should not offer the
    control at all.
    """
    capabilities = list(CAPABILITIES)
    capabilities.append("commands")
    if llm_configured:
        capabilities.append("ai_chat")
    if memory_enabled:
        capabilities.append("memory")
    if command_dispatch:
        capabilities.append("command_dispatch")
    return capabilities


# --------------------------------------------------------------------------- #
# HTTP chat contract (Phase 4)
# --------------------------------------------------------------------------- #
#: Session ids are opaque and client-supplied on the HTTP path, so they are
#: restricted to a URL/file-safe alphabet; anything else could become a store
#: key that a future persistence layer writes into a path.
SESSION_ID_RE = re.compile(r"\A[A-Za-z0-9_-]{0,64}\Z")

MAX_CHAT_MESSAGE_CHARS = 1000


def _clean_message(value: str) -> str:
    """Shared validator body for a user utterance."""
    stripped = value.strip()
    if not stripped:
        raise ValueError("message must contain at least one non-whitespace character")
    if any(ord(ch) < 0x20 and ch not in "\t\n" for ch in stripped):
        raise ValueError("message contains unsupported control characters")
    return stripped


class ChatRequest(BaseModel):
    """Body of ``POST /api/v1/ai/chat``."""

    model_config = ConfigDict(extra="forbid")

    message: Annotated[str, Field(min_length=1, max_length=MAX_CHAT_MESSAGE_CHARS)]
    #: Empty means "start a new conversation"; the server allocates an id and
    #: returns it so the caller can continue the thread.
    session_id: Annotated[str, Field(default="", max_length=64)] = ""
    #: Recognition locale from the client, used only as a hint.
    language: Annotated[str, Field(default="", max_length=16)] = ""

    @field_validator("message")
    @classmethod
    def _check_message(cls, value: str) -> str:
        return _clean_message(value)

    @field_validator("session_id")
    @classmethod
    def _check_session_id(cls, value: str) -> str:
        if not SESSION_ID_RE.match(value):
            raise ValueError(
                "session_id must be 0-64 characters of A-Z, a-z, 0-9, '_' or '-'"
            )
        return value

    @field_validator("language")
    @classmethod
    def _check_language(cls, value: str) -> str:
        if not value:
            return ""
        try:
            return resolve_locale(value)
        except VoiceLocaleError as exc:
            raise ValueError(str(exc)) from exc


class ChatResponse(BaseModel):
    """Reply to ``POST /api/v1/ai/chat``.

    Mirrors :class:`~backend.ai_engine.AIResult`. On failure ``ok`` is False and
    ``text`` is always empty - the client cannot mistake an error for an answer.
    """

    ok: bool
    text: str = ""
    session_id: str
    language: str = ""
    provider: str = ""
    model: str = ""
    error_code: str = ""
    error_message: str = ""
    retryable: bool = False
    source: str = "ai"
    #: Phase 8: the command plan, when the utterance mapped to an action.
    action: str = ""
    status: str = ""
    params: dict[str, str] = Field(default_factory=dict)
    confirmation_id: str = ""
    #: Phase 8: always False from this backend - it can plan, not perform.
    executed: bool = False
    #: Multi-step chaining: the ordered plan for a compound utterance. Empty for
    #: a single action. Every step carries ``executed: false``.
    steps: list[dict[str, Any]] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Memory contract (Phase 5)
# --------------------------------------------------------------------------- #
MAX_FACT_REQUEST_CHARS = 300


class MemoryFactRequest(BaseModel):
    """Body of ``POST /api/v1/memory/facts`` - "remember this"."""

    model_config = ConfigDict(extra="forbid")

    session_id: Annotated[str, Field(min_length=1, max_length=64)]
    value: Annotated[str, Field(min_length=1, max_length=MAX_FACT_REQUEST_CHARS)]
    key: Annotated[str, Field(default="", max_length=48)] = ""

    @field_validator("session_id")
    @classmethod
    def _check_session_id(cls, value: str) -> str:
        if not SESSION_ID_RE.match(value):
            raise ValueError(
                "session_id must be 0-64 characters of A-Z, a-z, 0-9, '_' or '-'"
            )
        return value

    @field_validator("value")
    @classmethod
    def _check_value(cls, value: str) -> str:
        return _clean_message(value)


class MemoryPreferenceRequest(BaseModel):
    """Body of ``PUT /api/v1/memory/preferences``.

    The key is validated against the store's allowlist, so an unknown key is a
    400 rather than a silently stored row.
    """

    model_config = ConfigDict(extra="forbid")

    session_id: Annotated[str, Field(min_length=1, max_length=64)]
    key: Annotated[str, Field(min_length=1, max_length=32)]
    value: Annotated[str, Field(min_length=1, max_length=64)]

    @field_validator("session_id")
    @classmethod
    def _check_session_id(cls, value: str) -> str:
        if not SESSION_ID_RE.match(value):
            raise ValueError(
                "session_id must be 0-64 characters of A-Z, a-z, 0-9, '_' or '-'"
            )
        return value
