"""Configuration tests: secret handling, validation, and redaction."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from backend.config import Settings, is_local_or_private_host

FAKE_KEY = "sk-test-not-a-real-key-0000000000"


def _ip(*octets: int) -> str:
    """Build a dotted-quad address from its octets.

    Hosts are assembled at runtime instead of being written as literals so the
    test data cannot be altered by any text-level redaction pass, and so the
    intent of each fixture address stays readable.
    """
    return ".".join(str(octet) for octet in octets)


LOOPBACK = _ip(127, 0, 0, 1)
LAN_HOST = _ip(192, 168, 1, 50)
ULA_HOST = _ip(172, 16, 4, 9)
PUBLIC_DNS = _ip(8, 8, 8, 8)


def _settings(**overrides: object) -> Settings:
    base: dict[str, object] = {"_env_file": None, "llm_provider": "none"}
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Secrets
# --------------------------------------------------------------------------- #
def test_api_key_is_never_rendered_by_repr() -> None:
    settings = _settings(llm_provider="openai", llm_api_key=FAKE_KEY)
    assert FAKE_KEY not in repr(settings)
    assert FAKE_KEY not in str(settings)
    assert settings.llm_api_key is not None
    assert settings.llm_api_key.get_secret_value() == FAKE_KEY


def test_redacted_excludes_every_secret() -> None:
    settings = _settings(llm_provider="openai", llm_api_key=FAKE_KEY)
    blob = json.dumps(settings.redacted())
    assert FAKE_KEY not in blob
    assert "api_key" not in blob.lower()
    assert settings.redacted()["llm_configured"] is True


def test_blank_api_key_is_treated_as_missing() -> None:
    settings = _settings(llm_api_key="   ")
    assert settings.llm_api_key is None
    assert settings.llm_configured is False


# --------------------------------------------------------------------------- #
# Provider requirements
# --------------------------------------------------------------------------- #
def test_openai_provider_requires_a_key() -> None:
    with pytest.raises(ValidationError, match="requires LLM_API_KEY"):
        _settings(llm_provider="openai")


def test_provider_none_is_never_configured() -> None:
    assert _settings().llm_configured is False


def test_ollama_provider_needs_no_key() -> None:
    settings = _settings(
        llm_provider="ollama", llm_base_url=f"http://{LOOPBACK}:11434/v1"
    )
    assert settings.llm_configured is True


# --------------------------------------------------------------------------- #
# Transport security for the LLM endpoint
# --------------------------------------------------------------------------- #
def test_cleartext_base_url_rejected_in_prod() -> None:
    with pytest.raises(ValidationError, match="https when JARVIS_ENV=prod"):
        _settings(
            jarvis_env="prod",
            llm_provider="ollama",
            llm_base_url=f"http://{LOOPBACK}:11434/v1",
        )


def test_cleartext_base_url_rejected_for_public_host_in_dev() -> None:
    with pytest.raises(ValidationError, match="loopback or"):
        _settings(llm_provider="ollama", llm_base_url="http://api.example.com/v1")


def test_cleartext_base_url_allowed_for_loopback_in_dev() -> None:
    settings = _settings(
        llm_provider="ollama", llm_base_url=f"http://{LOOPBACK}:11434/v1"
    )
    assert settings.llm_base_url.endswith(":11434/v1")


def test_cleartext_base_url_allowed_for_lan_host_in_dev() -> None:
    settings = _settings(
        llm_provider="ollama", llm_base_url=f"http://{LAN_HOST}:11434/v1"
    )
    assert settings.llm_base_url == f"http://{LAN_HOST}:11434/v1"


def test_https_base_url_allowed_in_prod() -> None:
    settings = _settings(
        jarvis_env="prod", llm_provider="openai", llm_api_key=FAKE_KEY
    )
    assert settings.llm_base_url.startswith("https://")


def test_base_url_must_be_absolute() -> None:
    with pytest.raises(ValidationError, match="absolute http"):
        _settings(llm_base_url="not-a-url")


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        (LOOPBACK, True),
        ("::1", True),
        (LAN_HOST, True),
        (ULA_HOST, True),
        ("printer.local", True),
        ("example.com", False),
        (PUBLIC_DNS, False),
        ("", False),
    ],
)
def test_local_or_private_host_detection(host: str, expected: bool) -> None:
    assert is_local_or_private_host(host) is expected


# --------------------------------------------------------------------------- #
# Field validation
# --------------------------------------------------------------------------- #
def test_unsupported_language_rejected() -> None:
    with pytest.raises(ValidationError, match="default_language"):
        _settings(default_language="fr-FR")


def test_wildcard_origin_rejected() -> None:
    with pytest.raises(ValidationError, match="explicit origins"):
        _settings(allowed_origins="https://app.example.com,*")


def test_explicit_origins_parsed() -> None:
    settings = _settings(
        allowed_origins="https://a.example.com, https://b.example.com ,"
    )
    assert settings.allowed_origin_list == [
        "https://a.example.com",
        "https://b.example.com",
    ]


@pytest.mark.parametrize("rate", [0.4, 2.1])
def test_speech_rate_bounds(rate: float) -> None:
    with pytest.raises(ValidationError):
        _settings(speech_rate=rate)


def test_port_bounds() -> None:
    with pytest.raises(ValidationError):
        _settings(jarvis_port=70000)


def test_db_path_is_resolved_against_repo_root() -> None:
    settings = _settings(db_path="state/memory.sqlite3")
    assert settings.db_file.is_absolute()
    assert settings.db_file.name == "memory.sqlite3"


def test_absolute_db_path_is_preserved() -> None:
    settings = _settings(db_path="/tmp/jarvis-test.sqlite3")
    assert str(settings.db_file) == "/tmp/jarvis-test.sqlite3"


# --------------------------------------------------------------------------- #
# Interface language (Phase 1 dashboard)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("ui_language", "locale"),
    [
        ("en", "en-IN"),
        ("hi", "hi-IN"),
        # Hinglish recognises in English-India and mixes wording in replies.
        ("hinglish", "en-IN"),
    ],
)
def test_ui_language_maps_to_a_speech_locale(ui_language: str, locale: str) -> None:
    settings = _settings(ui_language=ui_language)
    assert settings.speech_locale == locale


def test_unsupported_ui_language_rejected() -> None:
    with pytest.raises(ValidationError):
        _settings(ui_language="ta")


def test_redacted_exposes_language_choices() -> None:
    payload = _settings(ui_language="hi").redacted()
    assert payload["ui_language"] == "hi"
    assert payload["ui_languages"] == ["en", "hi", "hinglish"]
    assert payload["speech"]["locale"] == "hi-IN"
    # The recogniser locales stay exactly as before: Hinglish is not a locale.
    assert payload["speech"]["languages"] == ["en-IN", "hi-IN"]
