"""Guards that ``.env.example`` stays in sync with :class:`backend.config.Settings`.

``Settings`` is declared with ``extra="ignore"``, so a typo in the template or a
newly added field would otherwise fail silently: the operator would set a key
that nothing reads. These tests make that drift a hard failure.
"""

from __future__ import annotations

import re
from pathlib import Path

from backend.config import Settings

TEMPLATE = Path(__file__).resolve().parents[1] / ".env.example"

#: A setting is credential-bearing when one of its ``_``-separated segments is
#: one of these. Segment matching, not substring matching: ``LLM_MAX_TOKENS``
#: is a numeric limit, and a substring test on "TOKEN" would flag it.
_CREDENTIAL_SEGMENTS = frozenset(
    {"KEY", "SECRET", "TOKEN", "PASSWORD", "PASSWD", "PIN", "CREDENTIAL", "CREDENTIALS"}
)

#: Provider key shapes that must never appear as a value, whatever the key name.
_PROVIDER_KEY_RE = re.compile(
    r"\b(?:sk|pk|rk|ghp|gho|xoxb|xoxp)[-_][A-Za-z0-9_-]{16,}\b"
)


def _template_keys() -> list[str]:
    """Every ``KEY=value`` entry in the template, in file order."""
    keys: list[str] = []
    for raw_line in TEMPLATE.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        keys.append(line.split("=", 1)[0].strip())
    return keys


def test_template_exists() -> None:
    assert TEMPLATE.is_file()


def test_every_template_key_is_a_real_setting() -> None:
    fields = {name.upper() for name in Settings.model_fields}
    unknown = [key for key in _template_keys() if key not in fields]
    assert unknown == [], f"template documents unknown settings: {unknown}"


def test_every_setting_is_documented() -> None:
    documented = set(_template_keys())
    fields = {name.upper() for name in Settings.model_fields}
    missing = sorted(fields - documented)
    assert missing == [], f"settings missing from .env.example: {missing}"


def test_template_has_no_duplicate_keys() -> None:
    keys = _template_keys()
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    assert duplicates == []


def test_template_loads_as_valid_settings() -> None:
    """The shipped defaults must boot, and must not enable an LLM by accident."""
    settings = Settings(_env_file=str(TEMPLATE))
    assert settings.llm_configured is False
    assert settings.llm_provider == "none"
    assert settings.llm_api_key is None
    assert settings.ui_language in {"en", "hi", "hinglish"}


def test_template_contains_no_secret_value() -> None:
    """A committed template must never carry a usable credential.

    Two independent checks, because a name-based check alone catches the wrong
    things:

    * every credential-*named* setting must ship empty, and
    * no value anywhere in the file may look like a provider key, whatever the
      setting is called.

    Segmentation matters: ``LLM_MAX_TOKENS`` holds a numeric limit, so a plain
    substring match on "TOKEN" would reject a legitimate setting while telling
    us nothing about real secrets.
    """
    entries: list[tuple[str, str]] = []
    for line in TEMPLATE.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = (part.strip() for part in stripped.split("=", 1))
        entries.append((key.upper(), value))

    credential_entries = [
        (key, value)
        for key, value in entries
        if set(key.split("_")) & _CREDENTIAL_SEGMENTS
    ]
    # Guard against the check passing vacuously by matching nothing at all.
    assert any(key == "LLM_API_KEY" for key, _ in credential_entries)

    leaked = sorted(key for key, value in credential_entries if value)
    assert leaked == [], f"{leaked} must ship empty in the template"

    for key, value in entries:
        assert not _PROVIDER_KEY_RE.search(value), (
            f"{key} looks like a live credential; the template must never carry one"
        )


def test_template_defaults_to_loopback_bind() -> None:
    """A dev default must not expose the backend on every interface."""
    settings = Settings(_env_file=str(TEMPLATE))
    assert settings.jarvis_host != "0.0.0.0"
    assert settings.jarvis_env == "dev"
