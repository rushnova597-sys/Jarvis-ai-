"""Coverage tests for the trilingual dashboard strings.

``ui/i18n.js`` is a dependency-free IIFE meant for the browser, so the tests
evaluate it with Node and inspect the resulting dictionaries. If Node is absent
the module is skipped rather than reporting a false pass.

The point of these tests is to prove three concrete claims:

1. English, Hindi and Hinglish carry the *same* key set, so no language falls
   back to a raw key at runtime.
2. Every key the markup or the client script references exists.
3. Every error code the backend can actually emit has a human-readable message
   in all three languages - including codes added after the strings were first
   written.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess

import pytest

from backend.main import UI_DIR

NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(
    NODE is None, reason="node is required to evaluate ui/i18n.js"
)

LANGUAGES = ("en", "hi", "hinglish")

#: Keys that are intentionally empty: the meter note is cleared when idle.
EMPTY_ALLOWED = frozenset({"meter.idle"})


@pytest.fixture(scope="module")
def dicts() -> dict[str, dict[str, str]]:
    script = (
        "globalThis.window = globalThis;\n"
        f"require({json.dumps(str(UI_DIR / 'i18n.js'))});\n"
        "process.stdout.write(JSON.stringify(globalThis.JARVIS_I18N));\n"
    )
    completed = subprocess.run(
        [NODE, "-e", script], capture_output=True, text=True, timeout=60
    )
    assert completed.returncode == 0, completed.stderr
    raw = json.loads(completed.stdout)
    return {lang: raw[lang] for lang in LANGUAGES}


# --------------------------------------------------------------------------- #
# Structural integrity
# --------------------------------------------------------------------------- #
def test_all_languages_expose_the_same_keys(
    dicts: dict[str, dict[str, str]],
) -> None:
    english = set(dicts["en"])
    for lang in LANGUAGES[1:]:
        missing = sorted(english - set(dicts[lang]))
        extra = sorted(set(dicts[lang]) - english)
        assert missing == [], f"{lang} is missing {missing}"
        assert extra == [], f"{lang} defines unknown keys {extra}"


def test_no_value_is_empty_or_a_raw_key(dicts: dict[str, dict[str, str]]) -> None:
    for lang, table in dicts.items():
        for key, value in table.items():
            if key in EMPTY_ALLOWED:
                continue
            assert value.strip(), f"{lang}:{key} is empty"
            assert value != key, f"{lang}:{key} renders its own key"


def test_hindi_and_hinglish_are_actually_translated(
    dicts: dict[str, dict[str, str]],
) -> None:
    """Guards against a language table filled by copying English."""
    english = dicts["en"]
    for lang in LANGUAGES[1:]:
        differing = sum(
            1 for key, value in dicts[lang].items() if value != english[key]
        )
        share = differing / len(english)
        assert share > 0.6, f"{lang} only differs from English on {share:.0%} of keys"


def test_hindi_uses_devanagari(dicts: dict[str, dict[str, str]]) -> None:
    hindi_values = "".join(dicts["hi"].values())
    devanagari = sum(1 for ch in hindi_values if "\u0900" <= ch <= "\u097f")
    assert devanagari > 500, "Hindi table contains almost no Devanagari text"


# --------------------------------------------------------------------------- #
# Every referenced key resolves
# --------------------------------------------------------------------------- #
def _markup_keys() -> set[str]:
    html = (UI_DIR / "index.html").read_text(encoding="utf-8")
    return set(re.findall(r'data-i18n(?:-aria|-placeholder)?="([^"]+)"', html))


def _script_keys() -> set[str]:
    source = (UI_DIR / "app.js").read_text(encoding="utf-8")
    keys: set[str] = set()
    # t("key") - the lookbehind keeps getContext("2d") from matching.
    keys |= set(re.findall(r'(?<![A-Za-z0-9_$.])t\(\s*"([^"]+)"\s*[,)]', source))
    keys |= set(re.findall(r'addNotice\(\s*"([^"]+)"', source))
    keys |= set(
        re.findall(r'setChip\(\s*"[a-z]+"\s*,\s*"[a-z]+"\s*,\s*"([^"]+)"', source)
    )
    # Drop dynamic prefixes such as "state." that are concatenated at runtime.
    return {key for key in keys if not key.endswith(".") and "." in key}


def test_markup_keys_are_translated(dicts: dict[str, dict[str, str]]) -> None:
    keys = _markup_keys()
    assert len(keys) >= 20, "expected the dashboard markup to use the i18n layer"
    for lang, table in dicts.items():
        missing = sorted(k for k in keys if k not in table)
        assert missing == [], f"{lang} does not translate {missing}"


def test_client_script_keys_are_translated(dicts: dict[str, dict[str, str]]) -> None:
    keys = _script_keys()
    assert len(keys) >= 25, "expected the client script to reference i18n keys"
    for lang, table in dicts.items():
        missing = sorted(k for k in keys if k not in table)
        assert missing == [], f"{lang} does not translate {missing}"


def test_every_client_state_has_a_label(dicts: dict[str, dict[str, str]]) -> None:
    """The reactor label is built as t("state." + appState)."""
    source = (UI_DIR / "app.js").read_text(encoding="utf-8")
    block = re.search(r"var State = \{(.*?)\};", source, re.S)
    assert block is not None, "State enum not found"
    states = re.findall(r':\s*"([a-z]+)"', block.group(1))
    assert states, "no states parsed"
    for lang, table in dicts.items():
        missing = sorted(f"state.{state}" for state in states if f"state.{state}" not in table)
        assert missing == [], f"{lang} has no label for {missing}"


# --------------------------------------------------------------------------- #
# Server error codes must be human readable on the client
# --------------------------------------------------------------------------- #
def _server_error_codes() -> set[str]:
    codes: set[str] = set()
    for path in sorted(UI_DIR.parent.joinpath("backend").glob("*.py")):
        source = path.read_text(encoding="utf-8")
        codes |= set(re.findall(r'code="([a-z_]+)"', source))
        codes |= set(re.findall(r'ProtocolError\(\s*"([a-z_]+)"', source))
        # Phase 4 reports most failures through module-level constants
        # (CODE_NOT_CONFIGURED, CODE_SENSITIVE_INPUT, ...). Without this pass
        # the test would only see the handful of literal call sites and let an
        # untranslated code reach the user as "unknown backend error".
        codes |= set(
            re.findall(r'^CODE_[A-Z_]+[^=\n]*=\s*"([a-z_]+)"', source, re.MULTILINE)
        )
    return codes


def test_server_error_codes_are_all_translated(
    dicts: dict[str, dict[str, str]],
) -> None:
    codes = _server_error_codes()
    assert len(codes) >= 5, f"expected the backend to emit error codes, got {codes}"
    for lang, table in dicts.items():
        missing = sorted(f"error.{code}" for code in codes if f"error.{code}" not in table)
        assert missing == [], (
            f"{lang} cannot describe {missing}; the client would fall back to "
            "the generic 'unknown backend error' text"
        )


def test_fallback_language_is_english(dicts: dict[str, dict[str, str]]) -> None:
    script = (
        "globalThis.window = globalThis;\n"
        f"require({json.dumps(str(UI_DIR / 'i18n.js'))});\n"
        "process.stdout.write(globalThis.JARVIS_I18N.fallback);\n"
    )
    completed = subprocess.run(
        [NODE, "-e", script], capture_output=True, text=True, timeout=60
    )
    assert completed.stdout == "en"
    assert set(dicts) == set(LANGUAGES)
