"""Voice policy shared by the web dashboard and the (future) Kotlin client.

Only the *policy* lives here. The audio itself is captured and played on the
device - ``SpeechRecognizer`` / ``TextToSpeech`` on Android,
``SpeechRecognition`` / ``SpeechSynthesis`` in the browser - because the
microphone and the speaker are not reachable from the backend, and this project
never pretends otherwise.

Two decisions belong on the server so that every client picks the same one:

* which BCP-47 locales are allowed to reach a speech engine, and
* how a male voice is chosen, because the platform voice lists expose only
  names (``Microsoft Hemant``, ``Google UK English Male``, ...) and no gender
  field.

Why validate the locale at all: ``ClientTranscript.language`` is forwarded to
the browser's recogniser. Accepting an arbitrary string would let a client
choose any tag, so :func:`resolve_locale` maps a small alias set onto an
allowlist and rejects everything else.
"""

from __future__ import annotations

from typing import Any, Final

ENGLISH_INDIA: Final = "en-IN"
HINDI_INDIA: Final = "hi-IN"

#: Locales this build can actually recognise and speak.
SUPPORTED_LOCALES: Final[tuple[str, ...]] = (ENGLISH_INDIA, HINDI_INDIA)

DEFAULT_LOCALE: Final = ENGLISH_INDIA

#: Preferred order when the requested locale has no voice at all. Hindi first
#: for a Hindi/Hinglish user, because a Hindi reply read by an English voice is
#: unintelligible.
LOCALE_FALLBACK_ORDER: Final[tuple[str, ...]] = (HINDI_INDIA, ENGLISH_INDIA)

#: Longest single utterance handed to a speech engine. Longer replies are split
#: by the client so a single ``speak()`` call never stalls for seconds and the
#: 12 second client guard stays meaningful.
MAX_SPEAK_CHARS: Final = 220

#: Substrings that identify a male voice on the platforms we target. Matched
#: case-insensitively against the voice name.
MALE_VOICE_HINTS: Final[tuple[str, ...]] = (
    "male",
    "hemant",
    "madhur",
    "prabhat",
    "ravi",
    "arjun",
    "rishi",
)

#: Checked *before* the male hints, because "female" contains "male".
FEMALE_VOICE_HINTS: Final[tuple[str, ...]] = (
    "female",
    "swara",
    "kalpana",
    "neerja",
    "heera",
    "aditi",
    "woman",
)

#: The voice gender the assistant asks for. JARVIS is a male persona.
VOICE_GENDER: Final = "male"

#: SpeechRecognition accepts one locale per session and ships no Hinglish
#: model, so a Hinglish session rotates between the two locales and pins the
#: one the last transcript's script proved. Mirrored by HINGLISH_ROTATION in
#: ui/voice.js; a test asserts the two stay identical.
HINGLISH_ROTATION: Final[tuple[str, ...]] = (ENGLISH_INDIA, HINDI_INDIA)

#: Minimum recogniser confidence accepted as speech rather than noise. Only a
#: *positive* value below this is rejected: Chrome on Android reports 0 for
#: many genuine results, and discarding those would drop real speech.
CONFIDENCE_THRESHOLD: Final = 0.5

#: Interface language -> the recognition mode it implies. ``hinglish`` is a UX
#: mode, not a locale, so it maps to rotation rather than to a single tag.
UI_LANGUAGE_MODES: Final[dict[str, str]] = {
    "en": "en",
    "hi": "hi",
    "hinglish": "hinglish",
}

#: Android ends a recognition session on silence regardless of the continuous
#: flag, so the client recycles the session before the engine cuts it. Mirrored
#: by createPlatformProfile() in ui/voice.js.
ANDROID_MAX_SESSION_MS: Final = 45000

_ALIASES: Final[dict[str, str]] = {
    "en": ENGLISH_INDIA,
    "en-in": ENGLISH_INDIA,
    "hi": HINDI_INDIA,
    "hi-in": HINDI_INDIA,
}

#: Guards against a pathological tag being logged or echoed back.
MAX_LOCALE_LENGTH: Final = 16


class VoiceLocaleError(ValueError):
    """Raised when a language tag is not one this build can speak."""


def resolve_locale(value: str | None, *, default: str = DEFAULT_LOCALE) -> str:
    """Normalise ``value`` to a supported locale, or raise.

    Empty/``None`` yields ``default``. Aliases (``"hi"``, ``"en"``) are mapped
    onto the full India tags. Any other value raises :class:`VoiceLocaleError`
    instead of being passed through to a speech engine.
    """
    if value is None:
        return default
    if not isinstance(value, str):
        raise VoiceLocaleError("language must be a string")

    candidate = value.strip().lower().replace("_", "-")
    if not candidate:
        return default
    if len(candidate) > MAX_LOCALE_LENGTH:
        raise VoiceLocaleError("language tag is too long")

    resolved = _ALIASES.get(candidate)
    if resolved is None:
        raise VoiceLocaleError(
            f"unsupported language {value[:MAX_LOCALE_LENGTH]!r}; "
            f"supported: {', '.join(SUPPORTED_LOCALES)}"
        )
    return resolved


def voice_profile() -> dict[str, Any]:
    """The voice-selection policy, safe to serialise to any client.

    Contains no secret and no device data: only the rules both the browser
    dashboard and the Android client apply when they choose a locale and a
    voice.
    """
    return {
        "gender": VOICE_GENDER,
        "locales": list(SUPPORTED_LOCALES),
        "locale_fallback": list(LOCALE_FALLBACK_ORDER),
        "male_hints": list(MALE_VOICE_HINTS),
        "female_hints": list(FEMALE_VOICE_HINTS),
        "max_speak_chars": MAX_SPEAK_CHARS,
        "hinglish_rotation": list(HINGLISH_ROTATION),
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "ui_language_modes": dict(UI_LANGUAGE_MODES),
        "android_max_session_ms": ANDROID_MAX_SESSION_MS,
    }
