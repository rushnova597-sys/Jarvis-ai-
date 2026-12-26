/* ==========================================================================
   JARVIS voice engine policy - pure logic, no DOM, no speech APIs.

   Loaded before app.js and exposed as window.JARVIS_VOICE. Every decision the
   voice engine makes lives here so it can be unit tested with Node, without a
   browser and without a microphone:

     resolveLocale           allowlist a BCP-47 tag
     stripWakeWord           "Hey JARVIS" / "हे जार्विस" prefix parsing
     classifyRecognitionError  map a SpeechRecognition error to a UI notice
     selectVoice             pick a male voice for a locale
     chunkSpeech             make markdown-safe, length-bounded utterances
     createBudget            bounded exponential backoff

   The caller keeps ownership of the DOM, the state machine and the actual
   SpeechRecognition / SpeechSynthesis objects.
   ========================================================================== */
(function (root) {
  "use strict";

  var SUPPORTED_LOCALES = ["en-IN", "hi-IN"];
  var DEFAULT_LOCALE = "en-IN";

  /* Mirrors backend/voice.py: alias -> canonical India tag. */
  var LOCALE_ALIASES = {
    en: "en-IN",
    "en-in": "en-IN",
    hi: "hi-IN",
    "hi-in": "hi-IN"
  };

  /* Fallback order when the requested locale has no installed voice.
     Mirrors LOCALE_FALLBACK_ORDER in backend/voice.py. */
  var LOCALE_FALLBACK = ["hi-IN", "en-IN"];

  /* Mirrors MALE_VOICE_HINTS / FEMALE_VOICE_HINTS in backend/voice.py. The
     backend ships the same lists in speech.voice, and a test asserts the two
     stay identical so the browser and the Android app cannot drift apart. */
  var MALE_VOICE_HINTS = ["male", "hemant", "madhur", "prabhat", "ravi", "arjun", "rishi"];
  var FEMALE_VOICE_HINTS = ["female", "swara", "kalpana", "neerja", "heera", "aditi", "woman"];

  var MAX_SPEAK_CHARS = 220;

  /* "Hey JARVIS", "ok jarvis,", "हे जार्विस" ... Case-insensitive, and the
     Devanagari transliterations are matched because Hindi recognition returns
     them instead of the Latin spelling. */
  var WAKE_PATTERN = /^(?:hey|ok|okay|हे|ओके)?[\s,]*(?:jarvis|जार्विस|जार्वीस)[\s,;:!.\-]*/i;

  function normalise(tag) {
    return String(tag === null || tag === undefined ? "" : tag)
      .toLowerCase()
      .replace(/_/g, "-")
      .trim();
  }

  /* ---------------------------------------------------------------- locale --- */
  function resolveLocale(value, fallback) {
    var preferred = fallback || DEFAULT_LOCALE;
    if (typeof value !== "string") return preferred;
    var resolved = LOCALE_ALIASES[normalise(value)];
    return resolved || preferred;
  }

  function isSupportedLocale(value) {
    return typeof value === "string" && SUPPORTED_LOCALES.indexOf(normalise(value)) !== -1;
  }

  /* ------------------------------------------------------------- wake word --- */
  function stripWakeWord(text) {
    if (typeof text !== "string") return null;
    var match = WAKE_PATTERN.exec(text);
    if (!match) return null;
    return text.slice(match[0].length).trim();
  }

  /* ------------------------------------------------------ error classification ---
     SpeechRecognition reports a fixed set of error codes. Each one needs a
     different response, and the important distinction is between "stop, this
     will never work" (fatal) and "tell the user, then keep listening". */
  var RECOGNITION_ERRORS = {
    aborted: { noticeKey: null, fatal: false, silent: false, counts: false },
    "no-speech": { noticeKey: "notice.noSpeech", fatal: false, silent: true, counts: false },
    "not-allowed": { noticeKey: "notice.micDenied", fatal: true, silent: false, counts: true },
    "service-not-allowed": {
      noticeKey: "notice.micDenied",
      fatal: true,
      silent: false,
      counts: true
    },
    "audio-capture": {
      noticeKey: "notice.micUnavailable",
      fatal: true,
      silent: false,
      counts: true
    },
    "language-not-supported": {
      noticeKey: "notice.languageNotSupported",
      fatal: true,
      silent: false,
      counts: true
    },
    network: {
      noticeKey: "notice.recognitionNetwork",
      fatal: false,
      silent: false,
      counts: true
    }
  };

  var DEFAULT_RECOGNITION_ERROR = {
    noticeKey: "notice.recogniserUnavailable",
    fatal: false,
    silent: false,
    counts: true
  };

  function classifyRecognitionError(code) {
    var entry = RECOGNITION_ERRORS[normalise(code)] || DEFAULT_RECOGNITION_ERROR;
    /* Copy: a caller must not be able to mutate the table. */
    return {
      code: normalise(code) || "unknown",
      noticeKey: entry.noticeKey,
      fatal: entry.fatal,
      silent: entry.silent,
      counts: entry.counts
    };
  }

  /* ------------------------------------------------------- voice selection --- */
  function nameMatches(name, hints) {
    if (!hints || !hints.length) return false;
    var lower = normalise(name);
    for (var i = 0; i < hints.length; i++) {
      var hint = normalise(hints[i]);
      if (hint && lower.indexOf(hint) !== -1) return true;
    }
    return false;
  }

  function voicesForLocale(voices, tier) {
    var exact = [];
    var prefix = [];
    var language = tier.split("-")[0];

    for (var i = 0; i < voices.length; i++) {
      var voice = voices[i];
      if (!voice) continue;
      var lang = normalise(voice.lang);
      if (!lang) continue;
      if (lang === tier) exact.push(voice);
      else if (language && lang.split("-")[0] === language) prefix.push(voice);
    }
    return exact.length ? exact : prefix;
  }

  function pickByGender(candidates, gender, maleHints, femaleHints) {
    var i;
    var voice;

    if (gender === "female") {
      for (i = 0; i < candidates.length; i++) {
        voice = candidates[i];
        if (nameMatches(voice.name, femaleHints) && !nameMatches(voice.name, maleHints)) {
          return { voice: voice, matchedGender: true };
        }
      }
      for (i = 0; i < candidates.length; i++) {
        voice = candidates[i];
        if (!nameMatches(voice.name, maleHints)) return { voice: voice, matchedGender: false };
      }
      return { voice: candidates[0], matchedGender: false };
    }

    /* Default: male. The female check comes first because the substring
       "male" is contained in "female". */
    for (i = 0; i < candidates.length; i++) {
      voice = candidates[i];
      if (nameMatches(voice.name, maleHints) && !nameMatches(voice.name, femaleHints)) {
        return { voice: voice, matchedGender: true };
      }
    }
    for (i = 0; i < candidates.length; i++) {
      voice = candidates[i];
      if (!nameMatches(voice.name, femaleHints)) return { voice: voice, matchedGender: false };
    }
    return { voice: candidates[0], matchedGender: false };
  }

  /* Returns {voice, localeMatched, matchedGender}. ``voice`` is null when the
     device exposes no voice at all, which the caller must report rather than
     silently fall back to an unknown default. */
  function selectVoice(voices, locale, policy) {
    var result = { voice: null, localeMatched: false, matchedGender: false };
    if (!voices || !voices.length) return result;

    var options = policy || {};
    var gender = options.gender === "female" ? "female" : "male";
    var maleHints = options.male_hints || MALE_VOICE_HINTS;
    var femaleHints = options.female_hints || FEMALE_VOICE_HINTS;
    var fallbacks = options.locale_fallback || LOCALE_FALLBACK;

    var tiers = [resolveLocale(locale)];
    for (var i = 0; i < fallbacks.length; i++) {
      var tier = normalise(fallbacks[i]);
      if (tier && tiers.indexOf(tier) === -1) tiers.push(tier);
    }

    for (var t = 0; t < tiers.length; t++) {
      var candidates = voicesForLocale(voices, tiers[t]);
      if (!candidates.length) continue;
      var picked = pickByGender(candidates, gender, maleHints, femaleHints);
      result.voice = picked.voice;
      result.localeMatched = t === 0;
      result.matchedGender = picked.matchedGender;
      return result;
    }
    return result;
  }

  /* ------------------------------------------------------------- chunking --- */
  function cleanForSpeech(text, codePlaceholder) {
    var out = String(text === null || text === undefined ? "" : text);
    var placeholder = typeof codePlaceholder === "string" ? codePlaceholder : "";

    out = out.replace(/\r\n?/g, "\n");
    /* Fenced code is not readable aloud; replace it with a spoken marker. */
    out = out.replace(/```[\s\S]*?```/g, function () {
      return placeholder;
    });
    /* [label](url) -> label */
    out = out.replace(/\[([^\]]*)\]\([^)]*\)/g, "$1");
    /* A bare URL read character by character is useless. */
    out = out.replace(/\bhttps?:\/\/[^\s]+/gi, "");
    /* `code` -> code */
    out = out.replace(/`([^`]*)`/g, "$1");
    /* Headings, quotes, list markers, table pipes. */
    out = out.replace(/^[ \t]*#{1,6}[ \t]+/gm, "");
    out = out.replace(/^[ \t]*>[ \t]?/gm, "");
    out = out.replace(/^[ \t]*[-*+][ \t]+/gm, "");
    out = out.replace(/^[ \t]*\|[ \t]*/gm, "");
    /* Emphasis markers. */
    out = out.replace(/[*_~]/g, "");
    /* Control characters that a speech engine would choke on. */
    out = out.replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f]/g, " ");
    out = out.replace(/[ \t\u00a0]+/g, " ");
    out = out.replace(/\n{2,}/g, "\n");
    return out.trim();
  }

  function splitSentences(text) {
    /* split() with two capture groups returns triples, so nothing is lost. */
    var raw = text.split(/([.!?\u0964]+["')\]]*)(\s+)/);
    var sentences = [];
    for (var i = 0; i < raw.length; i += 3) {
      var piece = (raw[i] || "") + (raw[i + 1] || "") + (raw[i + 2] || "");
      piece = piece.replace(/\s+/g, " ").trim();
      if (piece) sentences.push(piece);
    }
    return sentences;
  }

  function splitLong(unit, limit) {
    var words = unit.split(/\s+/);
    var chunks = [];
    var current = "";

    for (var i = 0; i < words.length; i++) {
      var word = words[i];
      if (!word) continue;

      if (word.length > limit) {
        if (current) {
          chunks.push(current);
          current = "";
        }
        for (var j = 0; j < word.length; j += limit) {
          chunks.push(word.slice(j, j + limit));
        }
        continue;
      }

      var candidate = current ? current + " " + word : word;
      if (candidate.length <= limit) {
        current = candidate;
      } else {
        chunks.push(current);
        current = word;
      }
    }
    if (current) chunks.push(current);
    return chunks;
  }

  /* Split text into utterances no longer than ``maxChars``. Guarantees: no
     chunk is empty, no chunk exceeds the limit, and concatenating the chunks
     loses nothing except the markdown that was deliberately removed. */
  function chunkSpeech(text, maxChars, options) {
    var limit = typeof maxChars === "number" && maxChars >= 20 ? Math.floor(maxChars) : MAX_SPEAK_CHARS;
    var opts = options || {};
    var cleaned = cleanForSpeech(text, opts.codePlaceholder);
    if (!cleaned) return [];

    var units = [];
    var sentences = splitSentences(cleaned);
    for (var s = 0; s < sentences.length; s++) {
      if (sentences[s].length > limit) {
        units = units.concat(splitLong(sentences[s], limit));
      } else {
        units.push(sentences[s]);
      }
    }

    var chunks = [];
    var current = "";
    for (var u = 0; u < units.length; u++) {
      var candidate = current ? current + " " + units[u] : units[u];
      if (candidate.length <= limit) {
        current = candidate;
      } else {
        if (current) chunks.push(current);
        current = units[u];
      }
    }
    if (current) chunks.push(current);

    return chunks.filter(function (chunk) {
      return chunk.length > 0;
    });
  }

  /* -------------------------------------------------------------- budget ---
     Bounded exponential backoff. next() returns a delay in ms, or null once the
     budget is spent - which is what stops every retry loop in the client from
     becoming an infinite one. */
  function createBudget(options) {
    var opts = options || {};
    var max = typeof opts.max === "number" && opts.max > 0 ? Math.floor(opts.max) : 5;
    var base = typeof opts.baseMs === "number" && opts.baseMs > 0 ? opts.baseMs : 250;
    var cap = typeof opts.capMs === "number" && opts.capMs > 0 ? opts.capMs : 4000;
    var jitter = typeof opts.jitterMs === "number" && opts.jitterMs >= 0 ? opts.jitterMs : 0;
    var used = 0;

    return {
      next: function () {
        if (used >= max) return null;
        var delay = Math.min(cap, base * Math.pow(2, used));
        used += 1;
        if (jitter) delay += Math.floor(Math.random() * jitter);
        return Math.round(delay);
      },
      reset: function () {
        used = 0;
      },
      used: function () {
        return used;
      },
      remaining: function () {
        return max - used;
      },
      exhausted: function () {
        return used >= max;
      },
      max: function () {
        return max;
      }
    };
  }

  /* -------------------------------------------------------------- script ---
     Which script a transcript is written in. Hindi arrives in Devanagari,
     Hinglish arrives in Latin ("aaj mausam kaisa hai"), so the script is the
     most reliable signal for which recogniser locale will transcribe better.
     SpeechRecognition accepts exactly one locale per session, so this is what
     drives the per-session locale choice below. */
  function detectScript(text) {
    if (typeof text !== "string" || !text) return "none";
    var devanagari = 0;
    var latin = 0;
    for (var i = 0; i < text.length; i++) {
      var code = text.charCodeAt(i);
      if (code >= 0x0900 && code <= 0x097f) devanagari += 1;
      else if ((code >= 0x41 && code <= 0x5a) || (code >= 0x61 && code <= 0x7a)) latin += 1;
    }
    if (!devanagari && !latin) return "none";
    if (devanagari && latin) {
      var smaller = Math.min(devanagari, latin);
      return smaller / (devanagari + latin) >= 0.25 ? "mixed" : devanagari > latin ? "devanagari" : "latin";
    }
    return devanagari ? "devanagari" : "latin";
  }

  /* --------------------------------------------------- locale scheduler ---
     The browser recogniser takes one locale at a time and has no Hinglish
     model. The honest way to cover Hinglish is therefore to choose the locale
     per session: rotate between the two locales so both are tried, and pin the
     one that the last transcript's script proves worked.

     observe() is called with the real final transcript, or with failed=true
     when the session produced an error, so the schedule reacts to evidence
     instead of guessing. */
  var HINGLISH_ROTATION = ["en-IN", "hi-IN"];

  function createLocaleScheduler(options) {
    var opts = options || {};
    var mode = opts.mode === "hi" ? "hi" : opts.mode === "en" ? "en" : "hinglish";
    var base = resolveLocale(opts.base);
    var maxFailures =
      typeof opts.maxFailures === "number" && opts.maxFailures > 0
        ? Math.floor(opts.maxFailures)
        : 3;

    var index = 0;
    var pinned = null;
    var failures = 0;

    function other(locale) {
      return locale === HINGLISH_ROTATION[0] ? HINGLISH_ROTATION[1] : HINGLISH_ROTATION[0];
    }

    function preferred() {
      if (mode === "hi") return "hi-IN";
      if (mode === "en") return "en-IN";
      /* hinglish: alternate so both locales get a turn */
      var picked = HINGLISH_ROTATION[index % HINGLISH_ROTATION.length];
      index += 1;
      return picked;
    }

    return {
      /* Locale for the next recognition session. */
      pick: function () {
        var primary = pinned || preferred();
        /* Repeated failures on one locale means this device has no model for
           it - try the other one rather than looping on a broken locale. */
        if (failures >= maxFailures) return other(primary);
        return primary;
      },
      /* Script of the last accepted transcript. */
      observe: function (text, failed) {
        if (failed) {
          failures += 1;
          pinned = null;
          return;
        }
        failures = 0;
        var script = detectScript(text);
        if (script === "devanagari") pinned = "hi-IN";
        /* Latin and mixed both point at en-IN: the en-IN model transcribes
           romanised Hindi ("aaj mausam kaisa hai") better than hi-IN
           transcribes English. */
        else if (script === "latin" || script === "mixed") pinned = "en-IN";
        else pinned = null;
      },
      /* Clear the pin, e.g. when the user switches mode or locale by hand. */
      reset: function () {
        index = 0;
        pinned = null;
        failures = 0;
      },
      mode: function () {
        return mode;
      },
      base: function () {
        return base;
      },
      failures: function () {
        return failures;
      },
      pinned: function () {
        return pinned;
      },
      exhausted: function () {
        return failures >= maxFailures;
      },
      maxFailures: function () {
        return maxFailures;
      }
    };
  }

  /* --------------------------------------------------------- noise gate ---
     SpeechRecognition exposes a confidence on each alternative, and a quiet
     room with a fan on will happily produce a low-confidence transcript. Only
     a *positive* number below the threshold counts as evidence of noise:
     Chrome on Android reports 0 for many genuine results and some engines
     report nothing, and rejecting those would throw away real speech. */
  var CONFIDENCE_THRESHOLD = 0.5;

  function shouldAcceptTranscript(text, confidence, options) {
    var opts = options || {};
    var threshold =
      typeof opts.threshold === "number" && opts.threshold >= 0
        ? opts.threshold
        : CONFIDENCE_THRESHOLD;
    var cleaned = typeof text === "string" ? text.trim() : "";
    if (!cleaned) return { accept: false, reason: "empty" };
    if (typeof confidence === "number" && confidence > 0 && confidence < threshold) {
      return { accept: false, reason: "low_confidence" };
    }
    return { accept: true, reason: "ok" };
  }

  /* ------------------------------------------------------ platform quirks ---
     Android Chrome differs from the desktop engine in ways that matter:
     it ignores continuous=true and ends the session on silence, it populates
     getVoices() asynchronously and often only after the first user gesture,
     and navigator.permissions may not know the "microphone" descriptor. */
  function createPlatformProfile(userAgent) {
    var ua = typeof userAgent === "string" ? userAgent : "";
    var android = /Android/i.test(ua);
    return {
      isAndroid: android,
      isChrome: /Chrome\/|CriOS\//i.test(ua),
      isFirefox: /Firefox\/|FxiOS\//i.test(ua),
      /* 0 means "no cap": the engine tells us when the session ended.
         On Android a long session can be cut by the engine at any time, so the
         client recycles it proactively before that happens. */
      maxSessionMs: android ? 45000 : 0,
      /* getVoices() may be empty until the first gesture. */
      voicesLoadAsync: android,
      /* navigator.permissions may lack "microphone", so the probe is optional. */
      permissionsApiOptional: android
    };
  }

  var api = {
    SUPPORTED_LOCALES: SUPPORTED_LOCALES,
    DEFAULT_LOCALE: DEFAULT_LOCALE,
    LOCALE_FALLBACK: LOCALE_FALLBACK,
    MALE_VOICE_HINTS: MALE_VOICE_HINTS,
    FEMALE_VOICE_HINTS: FEMALE_VOICE_HINTS,
    MAX_SPEAK_CHARS: MAX_SPEAK_CHARS,
    WAKE_PATTERN: WAKE_PATTERN,
    HINGLISH_ROTATION: HINGLISH_ROTATION,
    CONFIDENCE_THRESHOLD: CONFIDENCE_THRESHOLD,
    resolveLocale: resolveLocale,
    isSupportedLocale: isSupportedLocale,
    stripWakeWord: stripWakeWord,
    classifyRecognitionError: classifyRecognitionError,
    selectVoice: selectVoice,
    cleanForSpeech: cleanForSpeech,
    chunkSpeech: chunkSpeech,
    createBudget: createBudget,
    detectScript: detectScript,
    createLocaleScheduler: createLocaleScheduler,
    shouldAcceptTranscript: shouldAcceptTranscript,
    createPlatformProfile: createPlatformProfile
  };

  root.JARVIS_VOICE = api;

  /* CommonJS export so the Node test suite can require() this file directly. */
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
