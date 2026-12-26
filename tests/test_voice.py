"""Tests for the JARVIS voice engine.

Two halves, because the voice engine has two halves:

* ``backend/voice.py`` - the policy the browser and the Android client share
  (locale allowlist, male-voice hints, Hinglish rotation, noise threshold).
* ``ui/voice.js`` - the pure client logic (wake word, error table, locale
  scheduler, confidence gate, voice selection, chunking, backoff budget).

The JavaScript is evaluated with Node, exactly like ``tests/test_i18n.py``, so
every claim about client behaviour is checked against the real code rather than
against a description of it. What these tests can *not* cover is audio itself:
the microphone and the speaker live in the browser and in the Android
recogniser, and no headless browser is available here. That boundary is stated
rather than papered over.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from typing import Any

import pytest

from backend.main import UI_DIR
from backend.voice import (
    CONFIDENCE_THRESHOLD,
    FEMALE_VOICE_HINTS,
    HINGLISH_ROTATION,
    MALE_VOICE_HINTS,
    SUPPORTED_LOCALES,
    VoiceLocaleError,
    resolve_locale,
    voice_profile,
)

NODE = shutil.which("node")

requires_node = pytest.mark.skipif(
    NODE is None, reason="node is required to evaluate ui/voice.js"
)


# --------------------------------------------------------------------------- #
# Node bridge
# --------------------------------------------------------------------------- #
def run_js(expression: str) -> Any:
    """Evaluate ``expression`` with ui/voice.js loaded, and return its JSON.

    ``V`` is the exported policy object and ``require`` is the CommonJS path the
    module supports, so the tests exercise the same file the browser loads.
    """
    script = (
        "globalThis.window = globalThis;\n"
        f"require({json.dumps(str(UI_DIR / 'voice.js'))});\n"
        "const V = globalThis.JARVIS_VOICE;\n"
        f"process.stdout.write(JSON.stringify({expression}));\n"
    )
    completed = subprocess.run(
        [NODE, "-e", script], capture_output=True, text=True, timeout=60
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


# --------------------------------------------------------------------------- #
# Python policy
# --------------------------------------------------------------------------- #
def test_resolve_locale_maps_aliases() -> None:
    assert resolve_locale("hi") == "hi-IN"
    assert resolve_locale("HI_in") == "hi-IN"
    assert resolve_locale("en") == "en-IN"
    assert resolve_locale("hi-IN") == "hi-IN"
    assert resolve_locale(None) == "en-IN"
    assert resolve_locale("   ") == "en-IN"


def test_resolve_locale_rejects_unknown_tags() -> None:
    """The language field is forwarded to a speech engine, so it is an
    allowlist, not free text (CWE-20)."""
    for bad in ("fr-FR", "javascript:alert(1)", "en-US", "x" * 40, "<script>"):
        with pytest.raises(VoiceLocaleError):
            resolve_locale(bad)


def test_voice_profile_contains_no_secret_and_all_policy_keys() -> None:
    profile = voice_profile()
    assert profile["gender"] == "male"
    assert profile["locales"] == list(SUPPORTED_LOCALES)
    assert profile["max_speak_chars"] > 0
    assert profile["hinglish_rotation"] == list(HINGLISH_ROTATION)
    assert profile["confidence_threshold"] == CONFIDENCE_THRESHOLD
    assert profile["android_max_session_ms"] > 0
    assert set(profile["ui_language_modes"]) == {"en", "hi", "hinglish"}
    # Nothing that looks like a credential may appear in a public policy blob.
    blob = json.dumps(profile).lower()
    for needle in ("key", "token", "secret", "password", "bearer"):
        assert needle not in blob


def test_female_hint_list_covers_the_substring_trap() -> None:
    """\"male\" is a substring of \"female\", so the female list must exist and
    must contain an Indian female voice name that the desktop engine ships."""
    assert "swara" in FEMALE_VOICE_HINTS
    assert "male" in MALE_VOICE_HINTS
    assert "hemant" in MALE_VOICE_HINTS


# --------------------------------------------------------------------------- #
# Backend/client parity - the two sides must not drift apart
# --------------------------------------------------------------------------- #
@requires_node
def test_client_and_server_agree_on_locales_and_hints() -> None:
    result = run_js(
        "({locales: V.SUPPORTED_LOCALES, male: V.MALE_VOICE_HINTS,"
        " female: V.FEMALE_VOICE_HINTS, rotation: V.HINGLISH_ROTATION,"
        " threshold: V.CONFIDENCE_THRESHOLD, maxChars: V.MAX_SPEAK_CHARS})"
    )
    assert result["locales"] == list(SUPPORTED_LOCALES)
    assert result["male"] == list(MALE_VOICE_HINTS)
    assert result["female"] == list(FEMALE_VOICE_HINTS)
    assert result["rotation"] == list(HINGLISH_ROTATION)
    assert result["threshold"] == CONFIDENCE_THRESHOLD


# --------------------------------------------------------------------------- #
# Wake word
# --------------------------------------------------------------------------- #
@requires_node
def test_wake_word_is_stripped_in_latin_and_devanagari() -> None:
    result = run_js(
        "({latin: V.stripWakeWord('Hey JARVIS open YouTube'),"
        " lower: V.stripWakeWord('ok jarvis, play music'),"
        " hindi: V.stripWakeWord('हे जार्विस व्हाट्सएप खोलो'),"
        " missing: V.stripWakeWord('open YouTube'),"
        " only: V.stripWakeWord('Hey JARVIS')})"
    )
    assert result["latin"] == "open YouTube"
    assert result["lower"] == "play music"
    assert result["hindi"] == "व्हाट्सएप खोलो"
    # No wake word -> None, so the utterance is reported as not sent.
    assert result["missing"] is None
    # Wake word alone -> empty command, acknowledged but never sent.
    assert result["only"] == ""


# --------------------------------------------------------------------------- #
# Script detection and the Hinglish locale scheduler
# --------------------------------------------------------------------------- #
@requires_node
def test_detect_script_distinguishes_hindi_english_and_hinglish() -> None:
    result = run_js(
        "({hi: V.detectScript('आज मौसम कैसा है'),"
        " en: V.detectScript('what is the weather'),"
        " mix: V.detectScript('aaj मौसम kaisa hai'),"
        " none: V.detectScript('123 456'),"
        " empty: V.detectScript('')})"
    )
    assert result["hi"] == "devanagari"
    assert result["en"] == "latin"
    assert result["mix"] == "mixed"
    assert result["none"] == "none"
    assert result["empty"] == "none"


@requires_node
def test_hinglish_mode_rotates_between_both_locales() -> None:
    """The recogniser has no Hinglish model, so rotation is how both languages
    get covered across sessions."""
    result = run_js(
        "(function () {"
        "  var s = V.createLocaleScheduler({mode: 'hinglish'});"
        "  return [s.pick(), s.pick(), s.pick(), s.pick()];"
        "})()"
    )
    assert result == ["en-IN", "hi-IN", "en-IN", "hi-IN"]


@requires_node
def test_devanagari_transcript_pins_the_hindi_locale() -> None:
    result = run_js(
        "(function () {"
        "  var s = V.createLocaleScheduler({mode: 'hinglish'});"
        "  s.observe('आज मौसम कैसा है', false);"
        "  return {pinned: s.pinned(), pick1: s.pick(), pick2: s.pick()};"
        "})()"
    )
    assert result["pinned"] == "hi-IN"
    # Pinning wins over the rotation, so the proven locale is reused.
    assert result["pick1"] == "hi-IN"
    assert result["pick2"] == "hi-IN"


@requires_node
def test_latin_transcript_pins_the_english_locale() -> None:
    result = run_js(
        "(function () {"
        "  var s = V.createLocaleScheduler({mode: 'hinglish'});"
        "  s.observe('aaj mausam kaisa hai', false);"
        "  return s.pick();"
        "})()"
    )
    assert result == "en-IN"


@requires_node
def test_repeated_failures_fall_back_to_the_other_locale() -> None:
    """A device with no Hindi model must not loop on hi-IN forever."""
    result = run_js(
        "(function () {"
        "  var s = V.createLocaleScheduler({mode: 'hi', maxFailures: 3});"
        "  var before = s.pick();"
        "  s.observe('', true); s.observe('', true);"
        "  var midway = s.pick();"
        "  s.observe('', true);"
        "  return {before: before, midway: midway, after: s.pick(),"
        "          exhausted: s.exhausted()};"
        "})()"
    )
    assert result["before"] == "hi-IN"
    assert result["midway"] == "hi-IN"  # budget not spent yet
    assert result["after"] == "en-IN"  # fell back after three failures
    assert result["exhausted"] is True


@requires_node
def test_a_real_transcript_clears_the_failure_count() -> None:
    result = run_js(
        "(function () {"
        "  var s = V.createLocaleScheduler({mode: 'hi', maxFailures: 2});"
        "  s.observe('', true); s.observe('', true);"
        "  var failed = s.exhausted();"
        "  s.observe('नमस्ते', false);"
        "  return {failed: failed, after: s.failures(), pick: s.pick()};"
        "})()"
    )
    assert result["failed"] is True
    assert result["after"] == 0
    assert result["pick"] == "hi-IN"


@requires_node
def test_english_mode_never_rotates() -> None:
    result = run_js(
        "(function () {"
        "  var s = V.createLocaleScheduler({mode: 'en'});"
        "  return [s.pick(), s.pick(), s.pick()];"
        "})()"
    )
    assert result == ["en-IN", "en-IN", "en-IN"]


# --------------------------------------------------------------------------- #
# Noise handling: the confidence gate
# --------------------------------------------------------------------------- #
@requires_node
def test_confidence_gate_rejects_quiet_room_noise() -> None:
    result = run_js(
        "V.shouldAcceptTranscript('mm hmm', 0.2, {threshold: 0.5})"
    )
    assert result["accept"] is False
    assert result["reason"] == "low_confidence"


@requires_node
def test_confidence_gate_accepts_a_missing_or_zero_confidence() -> None:
    """Chrome on Android reports 0 for genuine results and some engines report
    nothing at all; rejecting those would discard real speech."""
    result = run_js(
        "({zero: V.shouldAcceptTranscript('open YouTube', 0),"
        " missing: V.shouldAcceptTranscript('open YouTube', null),"
        " undef: V.shouldAcceptTranscript('open YouTube'),"
        " high: V.shouldAcceptTranscript('open YouTube', 0.92)})"
    )
    for key in ("zero", "missing", "undef", "high"):
        assert result[key]["accept"] is True, key
        assert result[key]["reason"] == "ok"


@requires_node
def test_confidence_gate_rejects_blank_text() -> None:
    result = run_js("V.shouldAcceptTranscript('   ', 0.99)")
    assert result["accept"] is False
    assert result["reason"] == "empty"


# --------------------------------------------------------------------------- #
# Male Indian voice selection
# --------------------------------------------------------------------------- #
@requires_node
def test_male_voice_is_preferred_over_an_earlier_female_voice() -> None:
    voices = [
        {"name": "Microsoft Swara", "lang": "hi-IN"},
        {"name": "Microsoft Hemant", "lang": "hi-IN"},
    ]
    result = run_js(
        f"V.selectVoice({json.dumps(voices)}, 'hi-IN')"
    )
    assert result["voice"]["name"] == "Microsoft Hemant"
    assert result["matchedGender"] is True
    assert result["localeMatched"] is True


@requires_node
def test_female_hint_wins_over_the_substring_male_match() -> None:
    """\"female\" contains \"male\"; picking by naive substring would rate a
    female voice as male. Only \"Google हिन्दी\" has no female hint here."""
    voices = [
        {"name": "Microsoft Swara", "lang": "hi-IN"},
        {"name": "Google हिन्दी", "lang": "hi-IN"},
    ]
    result = run_js(f"V.selectVoice({json.dumps(voices)}, 'hi-IN')")
    assert result["voice"]["name"] == "Google हिन्दी"
    assert result["matchedGender"] is False


@requires_node
def test_voice_selection_falls_back_to_an_installed_locale() -> None:
    voices = [{"name": "Microsoft Hemant", "lang": "hi-IN"}]
    result = run_js(f"V.selectVoice({json.dumps(voices)}, 'en-IN')")
    assert result["voice"]["name"] == "Microsoft Hemant"
    assert result["localeMatched"] is False


@requires_node
def test_voice_selection_reports_null_when_no_voice_exists() -> None:
    result = run_js("V.selectVoice([], 'en-IN')")
    assert result["voice"] is None


# --------------------------------------------------------------------------- #
# Speech output shaping
# --------------------------------------------------------------------------- #
@requires_node
def test_speech_is_chunked_and_markdown_is_removed() -> None:
    text = (
        "Here is the plan. "
        "```python\nprint('hello')\n``` "
        "See https://example.com for details. "
        "This sentence is deliberately long so that it has to be split because "
        "the engine should never be handed one enormous utterance."
    )
    result = run_js(
        f"V.chunkSpeech({json.dumps(text)}, 60, {{codePlaceholder: 'Code omitted.'}})"
    )
    assert result, "expected at least one chunk"
    assert all(len(chunk) <= 60 for chunk in result)
    joined = " ".join(result)
    assert "```" not in joined
    assert "https://" not in joined
    assert "Code omitted." in joined


@requires_node
def test_speech_chunking_never_loses_plain_text() -> None:
    text = "JARVIS is online. Systems are working."
    result = run_js(f"V.chunkSpeech({json.dumps(text)}, 220)")
    assert " ".join(result) == text


# --------------------------------------------------------------------------- #
# Bounded retry
# --------------------------------------------------------------------------- #
@requires_node
def test_backoff_budget_is_finite_and_grows() -> None:
    result = run_js(
        "(function () {"
        "  var b = V.createBudget({max: 4, baseMs: 250, capMs: 1000});"
        "  return {delays: [b.next(), b.next(), b.next(), b.next(), b.next()],"
        "          exhausted: b.exhausted(), remaining: b.remaining()};"
        "})()"
    )
    assert result["delays"] == [250, 500, 1000, 1000, None]
    assert result["exhausted"] is True
    assert result["remaining"] == 0


@requires_node
def test_budget_reset_restores_the_allowance() -> None:
    result = run_js(
        "(function () {"
        "  var b = V.createBudget({max: 1});"
        "  b.next();"
        "  var spent = b.exhausted();"
        "  b.reset();"
        "  return {spent: spent, after: b.exhausted(), next: b.next()};"
        "})()"
    )
    assert result["spent"] is True
    assert result["after"] is False
    assert result["next"] is not None


# --------------------------------------------------------------------------- #
# Android compatibility
# --------------------------------------------------------------------------- #
@requires_node
def test_android_profile_reports_the_engine_quirks() -> None:
    android = (
        "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Mobile Safari/537.36"
    )
    desktop = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120.0.0.0"
    result = run_js(
        f"({{android: V.createPlatformProfile({json.dumps(android)}),"
        f"  desktop: V.createPlatformProfile({json.dumps(desktop)})}})"
    )
    assert result["android"]["isAndroid"] is True
    # Android ends a session on silence, so the client recycles proactively.
    assert result["android"]["maxSessionMs"] == 45000
    assert result["android"]["voicesLoadAsync"] is True
    assert result["desktop"]["isAndroid"] is False
    assert result["desktop"]["maxSessionMs"] == 0


# --------------------------------------------------------------------------- #
# Recognition error table
# --------------------------------------------------------------------------- #
@requires_node
def test_fatal_and_recoverable_errors_are_classified_correctly() -> None:
    result = run_js(
        "({denied: V.classifyRecognitionError('not-allowed'),"
        "  nospeech: V.classifyRecognitionError('no-speech'),"
        "  audio: V.classifyRecognitionError('audio-capture'),"
        "  aborted: V.classifyRecognitionError('aborted'),"
        "  unknown: V.classifyRecognitionError('something-new')})"
    )
    assert result["denied"]["fatal"] is True
    assert result["audio"]["fatal"] is True
    # Silence is normal in a quiet room: not fatal, and not counted as a fault.
    assert result["nospeech"]["fatal"] is False
    assert result["nospeech"]["silent"] is True
    assert result["nospeech"]["counts"] is False
    # "aborted" is self-inflicted (our own stop), so it shows no notice.
    assert result["aborted"]["noticeKey"] is None
    assert result["unknown"]["fatal"] is False


@requires_node
def test_every_recognition_notice_key_exists_in_all_three_languages() -> None:
    """A notice key with no translation would render as a raw key to the user."""
    codes = [
        "aborted",
        "no-speech",
        "not-allowed",
        "service-not-allowed",
        "audio-capture",
        "language-not-supported",
        "network",
        "unknown-code",
    ]
    script = (
        "globalThis.window = globalThis;\n"
        f"require({json.dumps(str(UI_DIR / 'voice.js'))});\n"
        f"require({json.dumps(str(UI_DIR / 'i18n.js'))});\n"
        "const V = globalThis.JARVIS_VOICE, I = globalThis.JARVIS_I18N;\n"
        f"const codes = {json.dumps(codes)};\n"
        "const missing = [];\n"
        "for (const code of codes) {\n"
        "  const key = V.classifyRecognitionError(code).noticeKey;\n"
        "  if (!key) continue;\n"
        "  for (const lang of ['en', 'hi', 'hinglish']) {\n"
        "    if (!(key in I[lang])) missing.push(lang + ':' + key);\n"
        "  }\n"
        "}\n"
        "process.stdout.write(JSON.stringify(missing));\n"
    )
    completed = subprocess.run(
        [NODE, "-e", script], capture_output=True, text=True, timeout=60
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == []


# --------------------------------------------------------------------------- #
# Static wiring checks
# --------------------------------------------------------------------------- #
def test_dashboard_loads_the_voice_engine_before_the_client() -> None:
    """The engine is inert unless index.html loads it, and it must load first:
    app.js reads window.JARVIS_VOICE at evaluation time."""
    html = (UI_DIR / "index.html").read_text(encoding="utf-8")
    voice_at = html.find('src="./voice.js"')
    app_at = html.find('src="./app.js"')
    i18n_at = html.find('src="./i18n.js"')
    assert voice_at != -1, "index.html does not load ui/voice.js"
    assert app_at != -1
    assert voice_at < app_at, "voice.js must be loaded before app.js"
    assert i18n_at < app_at


def test_client_uses_the_tested_voice_module() -> None:
    """Guards against the client re-implementing the logic inline, which would
    make the Node tests above vacuous."""
    source = (UI_DIR / "app.js").read_text(encoding="utf-8")
    for symbol in (
        "shouldAcceptTranscript",
        "createLocaleScheduler",
        "createPlatformProfile",
        "classifyRecognitionError",
        "stripWakeWord",
        "chunkSpeech",
        "createBudget",
        "selectVoice",
    ):
        assert symbol in source, f"app.js does not call VOICE.{symbol}"


def test_client_has_no_html_injection_sinks() -> None:
    source = (UI_DIR / "app.js").read_text(encoding="utf-8")
    stripped = re.sub(r"/\*.*?\*/", "", source, flags=re.S)
    stripped = re.sub(r"//[^\n]*", "", stripped)
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write",
                 "eval(", "new Function"):
        assert sink not in stripped, f"app.js must not use {sink}"


def test_background_listening_is_wired_to_visibility() -> None:
    source = (UI_DIR / "app.js").read_text(encoding="utf-8")
    assert "visibilitychange" in source
    assert "Recognition.pause()" in source
    assert "Recognition.resume()" in source


def test_permission_preflight_uses_the_permissions_api_safely() -> None:
    source = (UI_DIR / "app.js").read_text(encoding="utf-8")
    assert 'name: "microphone"' in source
    # The descriptor is missing on some Android builds, so the call is guarded.
    assert "typeof perms.query" in source
