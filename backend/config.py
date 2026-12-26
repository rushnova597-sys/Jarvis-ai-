"""Runtime configuration for the JARVIS backend.

Security properties enforced here:

* Every secret is stored in :class:`pydantic.SecretStr`, so it is masked in
  ``repr``/tracebacks before it can reach a log sink (CWE-532).
* :meth:`Settings.redacted` is the only supported way to expose configuration
  over the API; it never returns a secret value.
* ``LLM_BASE_URL`` must be ``https``. Plain ``http`` is accepted only for
  loopback / private-network / ``.local`` hosts when ``JARVIS_ENV=dev``, so a
  misconfigured build cannot ship an API key over cleartext (CWE-319).
"""

from __future__ import annotations

import ipaddress
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .voice import ENGLISH_INDIA, HINDI_INDIA
from .voice import SUPPORTED_LOCALES as SUPPORTED_LANGUAGES
from .voice import voice_profile

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = REPO_ROOT / ".env"

ENGLISH = ENGLISH_INDIA
HINDI = HINDI_INDIA

#: Interface languages offered by the dashboard. ``hinglish`` is a UX mode, not
#: a speech locale: recognition runs in en-IN and replies may mix Hindi/English.
UI_LANGUAGES: tuple[str, ...] = ("en", "hi", "hinglish")

Provider = Literal["none", "openai", "ollama", "gemini"]

#: Provider defaults. ``gemini`` is served through Google's OpenAI-compatible
#: endpoint, so it needs no separate client class - only the right base URL,
#: model name and a key.
OPENAI_DEFAULT_MODEL = "gpt-4o-mini"
OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"
GEMINI_DEFAULT_MODEL = "gemini-2.0-flash"
GEMINI_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

_LOOPBACK_NAMES = frozenset({"localhost"})


def is_local_or_private_host(host: str) -> bool:
    """True for loopback, RFC1918/ULA private ranges and ``*.local`` names."""
    if not host:
        return False
    if host in _LOOPBACK_NAMES or host.endswith(".local"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or address.is_private or address.is_link_local


def _bind_is_loopback_only(host: str) -> bool:
    """True only when a bind address cannot be reached from another machine.

    Deliberately stricter than :func:`is_local_or_private_host`: an RFC1918
    address *is* reachable from every host on that LAN, so it does not count as
    loopback here. ``0.0.0.0`` and ``::`` are not loopback either.
    """
    if not host:
        return False
    if host in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


class Settings(BaseSettings):
    """Typed, validated settings loaded from environment / ``.env``."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Runtime ---------------------------------------------------------------
    jarvis_env: Literal["dev", "prod"] = "dev"
    jarvis_host: str = "127.0.0.1"
    jarvis_port: int = Field(default=8760, ge=1, le=65535)

    # LLM provider ----------------------------------------------------------
    llm_provider: Provider = "none"
    llm_api_key: SecretStr | None = None
    llm_model: str = OPENAI_DEFAULT_MODEL
    llm_base_url: str = OPENAI_DEFAULT_BASE_URL
    llm_timeout_seconds: float = Field(default=30.0, gt=0, le=120)
    llm_max_tokens: int = Field(default=512, ge=16, le=4096)
    llm_temperature: float = Field(default=0.4, ge=0.0, le=2.0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    #: Turns of conversation replayed to the model per session (Phase 4).
    ai_context_turns: int = Field(default=12, ge=2, le=50)

    # Speech defaults -------------------------------------------------------
    speech_rate: float = Field(default=0.95, ge=0.5, le=2.0)
    speech_pitch: float = Field(default=0.85, ge=0.5, le=2.0)
    default_language: str = ENGLISH
    ui_language: Literal["en", "hi", "hinglish"] = "hinglish"

    # Memory ----------------------------------------------------------------
    #: Phase 5: durable SQLite memory. Disabled in tests via the fixture, and
    #: safe to switch off for a stateless deployment.
    memory_enabled: bool = True
    db_path: str = "jarvis_memory.sqlite3"
    memory_max_facts: int = Field(default=200, ge=10, le=2000)
    memory_max_messages: int = Field(default=400, ge=20, le=5000)

    # Command router --------------------------------------------------------
    #: Phase 8: whether a validated command may be handed to a client to run.
    #: False is the honest default: no Android client is attached to this
    #: build, so a device action would have nothing to carry it out. With it
    #: False, a recognised device command is refused with the reason instead
    #: of being reported as done. The backend still never executes anything.
    command_device_dispatch: bool = False

    # Transport hardening ---------------------------------------------------
    allowed_origins: str = ""
    ws_max_transcript_chars: int = Field(default=1000, ge=1, le=8000)
    ws_max_message_bytes: int = Field(default=16384, ge=1024, le=1048576)

    # WebSocket authentication (Phase 3) ------------------------------------
    #: Shared secret required on every realtime handshake. Held as a SecretStr
    #: so it is masked in repr and tracebacks, and never returned by
    #: :meth:`redacted`. Empty means "no token configured", which is only
    #: legal while the channel is unreachable from another machine.
    ws_auth_token: SecretStr | None = None
    #: Refuse a handshake whose peer address is not loopback. True is the
    #: default because the default bind is loopback as well, so nothing
    #: legitimate is refused - but a mistaken ``JARVIS_HOST=0.0.0.0`` is.
    ws_require_loopback: bool = True

    # Phase 9: resilience --------------------------------------------------
    #: Hard ceiling on one outbound action. The provider already retries each
    #: HTTP request, so this exists to stop a stalled chain from pinning a
    #: request open for minutes (CWE-400) rather than to add retries.
    action_timeout_seconds: float = Field(default=60.0, ge=1.0, le=600.0)
    #: Attempts for one action. Default 1: the provider retries HTTP failures
    #: itself, and retrying the whole call on top of that would multiply the
    #: wait. Raise it only for a caller that does not retry internally.
    action_max_attempts: int = Field(default=1, ge=1, le=5)
    #: Base for the exponential backoff, doubled per attempt and capped.
    action_retry_delay_seconds: float = Field(default=0.25, ge=0.0, le=10.0)

    # ------------------------------------------------------------------ #
    # Validators
    # ------------------------------------------------------------------ #
    @field_validator("llm_api_key", "ws_auth_token", mode="before")
    @classmethod
    def _blank_key_is_none(cls, value: object) -> object:
        """Treat an empty ``=`` entry as "not configured"."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("default_language")
    @classmethod
    def _known_language(cls, value: str) -> str:
        if value not in SUPPORTED_LANGUAGES:
            raise ValueError(
                f"default_language must be one of {SUPPORTED_LANGUAGES}, got {value!r}"
            )
        return value

    @field_validator("llm_base_url")
    @classmethod
    def _valid_base_url(cls, value: str) -> str:
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("llm_base_url must be an absolute http(s) URL")
        return value

    @field_validator("allowed_origins")
    @classmethod
    def _no_wildcard_origin(cls, value: str) -> str:
        for origin in _split_csv(value):
            if "*" in origin:
                raise ValueError("allowed_origins must list explicit origins, not '*'")
        return value

    @field_validator("db_path")
    @classmethod
    def _usable_db_path(cls, value: str) -> str:
        """Reject a blank path: ``sqlite3.connect("")`` opens a temp database
        and the memory would silently vanish on restart."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("db_path must not be empty")
        return stripped

    @model_validator(mode="after")
    def _check_provider_requirements(self) -> "Settings":
        if self.llm_provider == "openai" and self.llm_api_key is None:
            raise ValueError("LLM_PROVIDER=openai requires LLM_API_KEY to be set")
        if self.llm_provider == "gemini" and self.llm_api_key is None:
            raise ValueError("LLM_PROVIDER=gemini requires LLM_API_KEY to be set")

        # Gemini is reached through Google's OpenAI-compatible endpoint. If the
        # operator selected the provider but left the OpenAI defaults in place,
        # point the request at Gemini rather than silently calling OpenAI with
        # a Google key.
        if self.llm_provider == "gemini":
            if self.llm_base_url.rstrip("/") == OPENAI_DEFAULT_BASE_URL.rstrip("/"):
                self.llm_base_url = GEMINI_DEFAULT_BASE_URL
            if self.llm_model == OPENAI_DEFAULT_MODEL:
                self.llm_model = GEMINI_DEFAULT_MODEL

        parsed = urlparse(self.llm_base_url)
        if parsed.scheme == "http":
            if self.jarvis_env == "prod":
                raise ValueError("llm_base_url must use https when JARVIS_ENV=prod")
            if not is_local_or_private_host(parsed.hostname or ""):
                raise ValueError(
                    "cleartext llm_base_url is only allowed for loopback or "
                    "private-network hosts in dev mode"
                )
        return self

    @model_validator(mode="after")
    def _check_ws_auth(self) -> "Settings":
        """An unauthenticated realtime channel must be unreachable off-machine.

        Two ways to be reachable: bind a non-loopback address, or switch the
        loopback client check off. Either one without a token is a
        configuration error that fails at startup rather than at 3am.
        """
        exposed = (
            not _bind_is_loopback_only(self.jarvis_host)
            or not self.ws_require_loopback
        )
        if exposed and self.ws_auth_token is None:
            raise ValueError(
                "ws_auth_token must be set when the WebSocket channel can be "
                "reached by a remote peer (non-loopback JARVIS_HOST, or "
                "WS_REQUIRE_LOOPBACK=false)"
            )
        return self

    # ------------------------------------------------------------------ #
    # Derived, side-effect free accessors
    # ------------------------------------------------------------------ #
    @property
    def allowed_origin_list(self) -> list[str]:
        return _split_csv(self.allowed_origins)

    @property
    def llm_configured(self) -> bool:
        """True only when a request could actually be sent to a provider."""
        if self.llm_provider == "none":
            return False
        if self.llm_provider in ("openai", "gemini"):
            return self.llm_api_key is not None
        return True  # ollama needs no key

    @property
    def speech_locale(self) -> str:
        """BCP-47 locale the recogniser and TTS should use.

        Hinglish is not a speech locale; it recognises in English-India and
        answers with mixed Hindi/English wording.
        """
        return HINDI if self.ui_language == "hi" else ENGLISH

    @property
    def db_file(self) -> Path:
        """Resolve ``db_path`` relative to the repository root, never cwd."""
        candidate = Path(self.db_path).expanduser()
        return candidate if candidate.is_absolute() else REPO_ROOT / candidate

    @property
    def ws_token_value(self) -> str | None:
        """The realtime shared secret, or None when none is configured.

        The only accessor that reveals it, and the only consumer is
        :func:`backend.ws_auth.authenticate`, which needs the plaintext to run a
        constant-time comparison.
        """
        if self.ws_auth_token is None:
            return None
        revealed = self.ws_auth_token.get_secret_value()
        return revealed or None

    def redacted(self) -> dict[str, object]:
        """Config safe to serialise to logs or to the Android client."""
        return {
            "env": self.jarvis_env,
            "protocol": 1,
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model if self.llm_configured else None,
            "llm_configured": self.llm_configured,
            "ui_language": self.ui_language,
            "ui_languages": list(UI_LANGUAGES),
            # Phase 4 AI brain. No secret and no provider URL: the operator's
            # internal endpoint stays server-side.
            "ai": {
                "configured": self.llm_configured,
                "provider": self.llm_provider,
                "model": self.llm_model if self.llm_configured else None,
                "max_tokens": self.llm_max_tokens,
                "temperature": self.llm_temperature,
                "context_turns": self.ai_context_turns,
                "timeout_seconds": self.llm_timeout_seconds,
            },
            "speech": {
                "rate": self.speech_rate,
                "pitch": self.speech_pitch,
                "language": self.default_language,
                "locale": self.speech_locale,
                "languages": list(SUPPORTED_LANGUAGES),
                # Male-voice selection policy, consumed by the client so the
                # browser and the Android app cannot drift apart.
                "voice": voice_profile(),
            },
            # Phase 5. Deliberately no path: the filesystem layout is the
            # operator's business, not the client's.
            "memory": {
                "enabled": self.memory_enabled,
                "persistent": True,
                "max_facts_per_session": self.memory_max_facts,
                "max_messages_per_session": self.memory_max_messages,
            },
            # Phase 8. States plainly whether a command can be dispatched, so a
            # client never offers a control the backend cannot serve.
            "commands": {
                "device_dispatch": self.command_device_dispatch,
                "executes_on_backend": False,
            },
            # Phase 3. Booleans only: a client learns whether it must present a
            # token, never what the token is.
            "auth": {
                "ws_token_required": self.ws_auth_token is not None,
                "ws_loopback_only": self.ws_require_loopback,
            },
            # Phase 9. The client learns the deadline and the retry budget so
            # it can show an honest "still trying" state instead of guessing.
            "resilience": {
                "action_timeout_seconds": self.action_timeout_seconds,
                "action_max_attempts": self.action_max_attempts,
                "action_retry_delay_seconds": self.action_retry_delay_seconds,
            },
        }


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton."""
    return Settings()


def reset_settings_cache() -> None:
    """Test helper: drop the cached singleton."""
    get_settings.cache_clear()
