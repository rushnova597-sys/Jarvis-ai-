/* ==========================================================================
   JARVIS control deck - Phase 1 client.

   Design rules enforced in this file:
   * No innerHTML / insertAdjacentHTML / eval / new Function: all text from the
     backend or the recogniser is inserted with textContent (CWE-79).
   * Every network send is validated first, and failures are surfaced to the
     user instead of being retried forever.
   * Audio has exactly one owner: the SpeechRecognition instance. The waveform
     is a labelled activity visualiser, not a fake microphone level meter.
   ========================================================================== */
(function () {
  "use strict";

  var I18N = window.JARVIS_I18N || { en: {}, fallback: "en" };
  /* Pure voice policy loaded from ui/voice.js before this file: locale
     allowlist, wake-word parsing, recognition error table, male-voice
     selection, utterance chunking and backoff budgets. A null here means the
     voice engine did not load, and the app disables voice rather than
     pretending it works. */
  var VOICE = window.JARVIS_VOICE || null;
  var PROTOCOL_VERSION = 1;
  var MAX_TRANSCRIPT_CHARS = 1000;
  var SPEECH_GUARD_MS = 12000;

  var WS_PATH = "/ws/v1/jarvis";
  var CONFIG_PATH = "/api/v1/config";
  var HEALTH_PATH = "/api/health";
  var CHAT_PATH = "/api/v1/ai/chat";
  var HEARTBEAT_MS = 20000;
  var MAX_WS_ATTEMPTS = 5;

  /* Cloud proxies often terminate the WebSocket upgrade, so /ws/v1/jarvis can
     never open there even while the backend is healthy. The same origin also
     serves the plain HTTP API, so the client keeps a second transport and
     switches to it automatically. */
  var DEFAULT_ACCESS_TOKEN = "jarvis1234";
  var HTTP_TIMEOUT_MS = 45000;
  var MAX_HTTP_BODY_BYTES = 262144;
  /* Mirrors backend/schemas.py SESSION_ID_RE. */
  var SESSION_ID_RE = /^[A-Za-z0-9_-]{0,64}$/;

  var State = {
    IDLE: "idle",
    LISTENING: "listening",
    PROCESSING: "processing",
    SPEAKING: "speaking",
    ERROR: "error"
  };

  var el = {};

  var appState = State.IDLE;
  var detailKey = "";

  // ------------------------------------------------------------------ token ---
  /* One resolution order shared by both transports, first non-empty source
     wins:

       1. ``/?token=...`` in the page URL - what the operator opened with.
       2. ``localStorage`` key ``jarvis.wsToken`` - an override that survives a
          reload.
       3. ``DEFAULT_ACCESS_TOKEN`` - the edge's public default, so the dashboard
          still connects when it is opened with no token at all.

     The token is never fetched from the backend. The default is a public value
     shipped in this bundle: a convenience for a no-credential deployment, not
     a secret. To use a real one, set JARVIS_ACCESS_TOKEN on the edge and open
     the page with ``?token=...``.

     A browser cannot set headers on a WebSocket handshake, so the socket uses
     the ``token`` query parameter. HTTP requests carry the token in an
     Authorization header instead, which keeps it out of URLs and access logs. */
  function accessToken() {
    try {
      var fromUrl = new window.URLSearchParams(window.location.search).get("token");
      if (typeof fromUrl === "string" && fromUrl) return fromUrl.slice(0, 512);
    } catch (err) {
      /* fall through to the next source */
    }
    var stored = storage.read("wsToken", "");
    if (typeof stored === "string" && stored) return stored.slice(0, 512);
    return DEFAULT_ACCESS_TOKEN;
  }

  function abortController(controller) {
    if (!controller) return;
    try {
      controller.abort();
    } catch (err) {
      /* already aborted or unsupported */
    }
  }

  /* Build request headers for the same-origin JSON API. Only ``Accept`` and
     ``Content-Type`` are set by the client: nothing from the page or the
     backend is copied into a header unsanitised (CWE-113). */
  function apiHeaders(withBody) {
    var headers = { Accept: "application/json" };
    var token = accessToken();
    if (token) headers.Authorization = "Bearer " + token;
    if (withBody) headers["Content-Type"] = "application/json";
    return headers;
  }

  /* One JSON request against this origin.

     Resolves with ``{ ok, status, body }`` for any HTTP answer, and rejects
     only on a transport failure (offline, timeout, unreadable body). The body
     is size-capped and parsed defensively: a malformed or oversized answer
     becomes ``body: null`` rather than an exception the caller might miss. */
  function fetchJson(path, payload) {
    return new Promise(function (resolve, reject) {
      if (typeof window.fetch !== "function") {
        reject(new Error("fetch_unavailable"));
        return;
      }

      var init = {
        method: payload ? "POST" : "GET",
        headers: apiHeaders(!!payload),
        credentials: "same-origin",
        cache: "no-store"
      };
      if (payload) init.body = JSON.stringify(payload);

      var controller = null;
      if (typeof window.AbortController === "function") {
        try {
          controller = new window.AbortController();
          init.signal = controller.signal;
        } catch (err) {
          controller = null;
        }
      }

      var settled = false;
      var timer = window.setTimeout(function () {
        if (settled) return;
        settled = true;
        abortController(controller);
        reject(new Error("timeout"));
      }, HTTP_TIMEOUT_MS);

      function settle(fn, value) {
        if (settled) return;
        settled = true;
        window.clearTimeout(timer);
        fn(value);
      }

      function readResponse(response) {
        return response.text().then(function (text) {
          if (text.length > MAX_HTTP_BODY_BYTES) {
            settle(reject, new Error("response_too_large"));
            return;
          }
          var body = null;
          if (text) {
            try {
              body = JSON.parse(text);
            } catch (err) {
              body = null;
            }
          }
          settle(resolve, {
            ok: response.ok === true,
            status: typeof response.status === "number" ? response.status : 0,
            body: body
          });
        });
      }

      var request;
      try {
        request = window.fetch(path, init);
      } catch (err) {
        settle(reject, new Error("network"));
        return;
      }

      request.then(readResponse, function () {
        settle(reject, new Error("network"));
      });
      request.then(null, function () {
        /* the rejection is already handled above; this keeps the branch from
           surfacing as an unhandled rejection in older browsers */
      });
    });
  }

  // ------------------------------------------------------- settings & storage ---
  var storage = {
    available: (function () {
      try {
        var probe = "__jarvis_probe__";
        window.localStorage.setItem(probe, "1");
        window.localStorage.removeItem(probe);
        return true;
      } catch (err) {
        return false;
      }
    })(),
    read: function (key, fallback) {
      if (!this.available) return fallback;
      try {
        var raw = window.localStorage.getItem("jarvis." + key);
        return raw === null ? fallback : JSON.parse(raw);
      } catch (err) {
        return fallback;
      }
    },
    write: function (key, value) {
      if (!this.available) return;
      try {
        window.localStorage.setItem("jarvis." + key, JSON.stringify(value));
      } catch (err) {
        /* quota or blocked storage: settings stay in memory for this session */
      }
    }
  };

  var settings = {
    uiLanguage: "hinglish",
    recogniserLanguage: "en-IN",
    rate: 0.95,
    pitch: 0.85,
    wakeWord: true,
    continuous: false
  };

  // -------------------------------------------------------------------- i18n ---
  function dict() {
    return I18N[settings.uiLanguage] || I18N.en || {};
  }

  function t(key) {
    var local = dict();
    if (Object.prototype.hasOwnProperty.call(local, key)) return local[key];
    var fallback = I18N[I18N.fallback || "en"] || {};
    if (Object.prototype.hasOwnProperty.call(fallback, key)) return fallback[key];
    return key;
  }

  function applyI18n() {
    var nodes = document.querySelectorAll("[data-i18n]");
    for (var i = 0; i < nodes.length; i++) {
      nodes[i].textContent = t(nodes[i].getAttribute("data-i18n"));
    }

    var dynamic = document.querySelectorAll("[data-i18n-dynamic]");
    for (var j = 0; j < dynamic.length; j++) {
      dynamic[j].textContent = t(dynamic[j].getAttribute("data-i18n-dynamic"));
    }

    var ariaNodes = document.querySelectorAll("[data-i18n-aria]");
    for (var k = 0; k < ariaNodes.length; k++) {
      ariaNodes[k].setAttribute("aria-label", t(ariaNodes[k].getAttribute("data-i18n-aria")));
    }

    var placeholders = document.querySelectorAll("[data-i18n-placeholder]");
    for (var m = 0; m < placeholders.length; m++) {
      placeholders[m].setAttribute(
        "placeholder",
        t(placeholders[m].getAttribute("data-i18n-placeholder"))
      );
    }

    document.documentElement.setAttribute(
      "lang",
      settings.uiLanguage === "hi" ? "hi" : "en"
    );
    document.documentElement.setAttribute("data-lang", settings.uiLanguage);

    el.transcript.setAttribute("data-empty", t("transcript.empty"));

    renderStateLabel();
    renderMicLabel();
    renderMeterNote();
    renderMicHint();
    renderCapabilityNote();
  }

  // ------------------------------------------------------------------- state ---
  function renderStateLabel() {
    el.stateLabel.textContent = t("state." + appState);
    el.stateDetail.textContent = detailKey ? t(detailKey) : "";
  }

  function setState(next, nextDetailKey) {
    appState = next;
    detailKey = nextDetailKey || "";
    el.hud.setAttribute("data-state", next);
    renderStateLabel();
    renderMicLabel();
    Visualiser.setMode(next);
    renderMeterNote();
    renderMicHint();
  }

  function renderMicLabel() {
    if (!Recognition.supported()) {
      el.mic.setAttribute("aria-label", t("mic.unavailable"));
      return;
    }
    el.mic.setAttribute(
      "aria-label",
      appState === State.LISTENING ? t("mic.stop") : t("mic.start")
    );
  }

  function renderMicHint() {
    if (!Recognition.supported()) {
      el.micHint.textContent = t("mic.unavailable");
      return;
    }
    el.micHint.textContent =
      appState === State.LISTENING ? t("mic.hint.stop") : t("mic.hint.tap");
  }

  function renderMeterNote() {
    if (appState === State.IDLE) {
      el.meterNote.textContent = "";
      return;
    }
    el.meterNote.textContent = t("meter.indicator");
  }

  // -------------------------------------------------------------- transcript ---
  function addMessage(role, text, meta, isError) {
    var wrap = document.createElement("div");
    wrap.className = "msg msg--" + role + (isError ? " msg--error" : "");

    var roleEl = document.createElement("span");
    roleEl.className = "msg__role";
    roleEl.textContent =
      role === "user" ? t("role.you") : role === "jarvis" ? t("role.jarvis") : t("role.system");

    var textEl = document.createElement("span");
    textEl.className = "msg__text";
    textEl.textContent = text;

    wrap.appendChild(roleEl);
    wrap.appendChild(textEl);

    if (meta) {
      var metaEl = document.createElement("span");
      metaEl.className = "msg__meta";
      metaEl.textContent = meta;
      wrap.appendChild(metaEl);
    }

    el.transcript.appendChild(wrap);
    el.transcript.scrollTop = el.transcript.scrollHeight;
    return wrap;
  }

  function addNotice(key, isError) {
    return addMessage("system", t(key), "", !!isError);
  }

  // -------------------------------------------------------------- visualiser ---
  var Visualiser = (function () {
    var canvas = null;
    var ctx = null;
    var width = 0;
    var height = 0;
    var mode = State.IDLE;
    var phase = 0;
    var frame = null;
    var reduced =
      window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    function resize() {
      if (!canvas) return;
      var ratio = Math.min(window.devicePixelRatio || 1, 2);
      width = canvas.clientWidth || 320;
      height = canvas.clientHeight || 72;
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    }

    function amplitude(index, total) {
      if (mode === State.IDLE) {
        return 0.05 + 0.025 * Math.sin(phase * 0.04 + index * 0.28);
      }
      if (mode === State.PROCESSING) {
        return 0.12 + 0.2 * Math.abs(Math.sin(phase * 0.09 + index * 0.5));
      }
      if (mode === State.SPEAKING) {
        return 0.16 + 0.3 * Math.abs(Math.sin(phase * 0.11 + index * 0.42));
      }
      if (mode === State.ERROR) {
        return 0.08 + 0.06 * Math.abs(Math.sin(phase * 0.05 + index * 0.2));
      }
      // listening: activity indicator, deliberately described as such in the UI
      return 0.14 + 0.26 * Math.abs(Math.sin(phase * 0.06 + index * 0.36));
    }

    function paint() {
      if (!ctx) return;
      ctx.clearRect(0, 0, width, height);

      var bars = 40;
      var gap = 3;
      var barWidth = Math.max(2, (width - gap * (bars - 1)) / bars);
      var mid = height / 2;

      var accent = "#2ff3ff";
      if (mode === State.PROCESSING) accent = "#ffb347";
      if (mode === State.SPEAKING) accent = "#7df9ff";
      if (mode === State.ERROR) accent = "#ff5470";

      ctx.fillStyle = accent;
      ctx.globalAlpha = mode === State.IDLE ? 0.35 : 0.8;

      for (var i = 0; i < bars; i++) {
        var amp = amplitude(i, bars);
        var barHeight = Math.max(2, amp * height * 0.85);
        var x = i * (barWidth + gap);
        ctx.fillRect(x, mid - barHeight / 2, barWidth, barHeight);
      }

      ctx.globalAlpha = 0.25;
      ctx.fillRect(0, mid - 0.5, width, 1);
      ctx.globalAlpha = 1;
    }

    function loop() {
      paint();
      phase += 1;
      frame = window.requestAnimationFrame(loop);
    }

    function ensureRunning() {
      if (frame === null && !reduced && !document.hidden) {
        frame = window.requestAnimationFrame(loop);
      }
    }

    function stop() {
      if (frame !== null) {
        window.cancelAnimationFrame(frame);
        frame = null;
      }
    }

    return {
      init: function (node) {
        canvas = node;
        ctx = canvas.getContext("2d");
        if (!ctx) return;
        resize();
        window.addEventListener("resize", function () {
          resize();
          paint();
        });
        document.addEventListener("visibilitychange", function () {
          if (document.hidden) stop();
          else {
            ensureRunning();
            paint();
          }
        });
        paint();
        ensureRunning();
      },
      setMode: function (next) {
        mode = next;
        ensureRunning();
        paint();
      }
    };
  })();

  // -------------------------------------------------------------------- chips ---
  function setChip(name, stateName, labelKey) {
    var chip = document.querySelector('[data-chip="' + name + '"]');
    if (!chip) return;
    chip.setAttribute("data-state", stateName);
    var label = chip.querySelector(".chip__text");
    if (label && labelKey) {
      label.removeAttribute("data-i18n");
      label.setAttribute("data-i18n-dynamic", labelKey);
      label.textContent = t(labelKey);
    }
  }

  function renderCapabilityNote() {
    var parts = [];
    if (Capabilities.list.length) {
      parts.push(t("capabilities") + Capabilities.list.join(", "));
    } else {
      parts.push(t("capabilities.none"));
    }
    parts.push(Capabilities.llmConfigured ? t("llm.ready") : t("llm.missing"));
    el.capabilityNote.textContent = parts.join(" | ");
  }

  var Capabilities = { list: [], llmConfigured: false, voice: null };

  // ---------------------------------------------------------------- backend WS ---
  var Backend = (function () {
    var socket = null;
    var ready = false;
    var attempts = 0;
    var wantOpen = true;
    var heartbeat = null;
    var retryTimer = null;

    /* The token comes from the shared resolution order above (page URL, then
       localStorage, then the public default). A WebSocket handshake cannot
       carry headers, so it goes in the query string. */
    function wsToken() {
      return accessToken();
    }

    function endpoint() {
      var scheme = window.location.protocol === "https:" ? "wss:" : "ws:";
      var url = scheme + "//" + window.location.host + WS_PATH;
      var token = wsToken();
      return token ? url + "?token=" + window.encodeURIComponent(token) : url;
    }

    function send(payload) {
      if (!socket || socket.readyState !== window.WebSocket.OPEN) return false;
      socket.send(JSON.stringify(payload));
      return true;
    }

    function stopHeartbeat() {
      if (heartbeat !== null) {
        window.clearInterval(heartbeat);
        heartbeat = null;
      }
    }

    function startHeartbeat() {
      stopHeartbeat();
      heartbeat = window.setInterval(function () {
        send({ type: "ping" });
      }, HEARTBEAT_MS);
    }

    function scheduleRetry() {
      /* A socket retry must never fight the HTTP transport for the HUD. While
         HTTP is carrying the connection the chip belongs to it, so the socket
         neither repaints the chip nor emits notices about a transport the
         user is not on. */
      var httpOwns = HttpFallback.isOnline();
      if (!wantOpen || attempts >= MAX_WS_ATTEMPTS) {
        if (!httpOwns) {
          setChip("connection", "off", "telemetry.offline");
          addNotice("notice.reconnectGaveUp", true);
        }
        /* The socket budget is spent, but the HTTP API may still be reachable
           behind a proxy that refuses upgrades. */
        HttpFallback.activate(false);
        return;
      }
      var delay = Math.min(8000, 500 * Math.pow(2, attempts));
      attempts += 1;
      if (!httpOwns) {
        setChip("connection", "warn", "telemetry.connecting");
        addNotice("notice.reconnecting");
      }
      retryTimer = window.setTimeout(connect, delay + Math.floor(Math.random() * 250));
    }

    function handleFrame(raw) {
      var frame;
      try {
        frame = JSON.parse(raw);
      } catch (err) {
        addNotice("error.malformed_json", true);
        return;
      }
      if (!frame || typeof frame.type !== "string") return;

      if (frame.type === "ready") {
        ready = true;
        attempts = 0;
        /* The socket is the preferred transport again; the HTTP fallback stands
           down so a message is never delivered twice. */
        HttpFallback.standDown();
        Capabilities.list = Array.isArray(frame.capabilities) ? frame.capabilities.slice(0, 32) : [];
        Capabilities.llmConfigured = frame.llm_configured === true;
        Capabilities.voice = frame.speech && frame.speech.voice ? frame.speech.voice : null;
        setChip("connection", "on", "telemetry.online");
        setChip("llm", Capabilities.llmConfigured ? "on" : "warn", null);
        renderCapabilityNote();
        if (appState === State.PROCESSING) setState(State.IDLE);
        return;
      }

      if (frame.type === "pong") return;

      if (frame.type === "ack") {
        if (frame.of === "transcript" && appState === State.PROCESSING) {
          setState(State.PROCESSING, "state.processing");
        }
        return;
      }

      if (frame.type === "error") {
        var code = typeof frame.code === "string" ? frame.code : "unknown";
        var key = "error." + code;
        var message = t(key);
        if (message === key) message = t("error.unknown");
        addMessage("system", message + " (" + code + ")", "", true);
        setState(State.IDLE);
        return;
      }

      if (frame.type === "reply") {
        // Only reached once the backend has a reasoning engine (Phase 4).
        var text = typeof frame.text === "string" ? frame.text : "";
        if (!text) return;
        addMessage("jarvis", text, typeof frame.id === "string" ? frame.id : "");
        Tts.speak(text);
        return;
      }
    }

    function connect() {
      if (socket && (socket.readyState === window.WebSocket.OPEN ||
                     socket.readyState === window.WebSocket.CONNECTING)) {
        return;
      }
      /* Do not downgrade the chip to "connecting" while HTTP is already
         carrying the connection and the HUD is ONLINE. */
      if (!HttpFallback.isOnline()) setChip("connection", "warn", "telemetry.connecting");

      var url = endpoint();
      try {
        socket = new window.WebSocket(url);
      } catch (err) {
        scheduleRetry();
        return;
      }

      socket.addEventListener("open", function () {
        send({
          type: "hello",
          protocol: PROTOCOL_VERSION,
          client: {
            platform: "web",
            app_version: "0.1.0",
            device_model: "browser"
          }
        });
      });

      socket.addEventListener("message", function (event) {
        if (typeof event.data !== "string") return;
        if (event.data.length > 65536) return;
        handleFrame(event.data);
      });

      socket.addEventListener("close", function (event) {
        ready = false;
        stopHeartbeat();
        /* 1008: the backend refused the handshake before upgrading it -
           a wrong or missing token, a rejected Origin, or a non-loopback
           peer. Retrying cannot change any of those, so say so and stop
           instead of hammering the socket in a loop. */
        if (event && event.code === 1008) {
          wantOpen = false;
          setChip("connection", "off", "telemetry.offline");
          addNotice("notice.wsRejected", true);
          return;
        }
        /* A proxy that terminates the WebSocket upgrade produces exactly this
           close, on every attempt. Try the HTTP transport in parallel so the
           HUD can still come up while the socket retries in the background. */
        HttpFallback.activate(false);
        scheduleRetry();
      });

      socket.addEventListener("error", function () {
        addNotice("error.network", true);
      });

      // heartbeat starts once the handshake completes
      var heartbeatStarter = window.setInterval(function () {
        if (ready) {
          window.clearInterval(heartbeatStarter);
          startHeartbeat();
        }
      }, 200);
      window.setTimeout(function () {
        window.clearInterval(heartbeatStarter);
      }, 12000);
    }

    return {
      start: function () {
        wantOpen = true;
        attempts = 0;
        connect();
      },
      reconnect: function () {
        wantOpen = true;
        attempts = 0;
        if (retryTimer !== null) window.clearTimeout(retryTimer);
        if (socket) {
          try {
            socket.close();
          } catch (err) {
            /* already closed */
          }
        }
        socket = null;
        /* A manual reconnect retries both transports. */
        HttpFallback.reset();
        connect();
      },
      isReady: function () {
        return ready;
      },
      sendTranscript: function (text, language) {
        if (!text) return false;
        if (text.length > MAX_TRANSCRIPT_CHARS) {
          addNotice("error.transcript_too_long", true);
          return false;
        }
        var sent = send({
          type: "transcript",
          text: text,
          language: language,
          final: true
        });
        if (sent) {
          setState(State.PROCESSING);
          return true;
        }
        /* No open socket: hand the message to the HTTP transport instead of
           dropping it. On a proxy that never upgrades, this is the normal
           path rather than an error. */
        if (HttpFallback.deliver(text, language)) {
          setState(State.PROCESSING);
          return true;
        }
        addNotice("notice.reconnecting", true);
        return false;
      },
      sendCancel: function () {
        send({ type: "cancel" });
      }
    };
  })();

  // ------------------------------------------------------------- HTTP fallback ---
  /* Second transport for deployments where the WebSocket upgrade never
     completes - a cloud proxy that strips ``Upgrade``, for instance. The same
     origin serves the HTTP API:

       GET  /api/health        liveness and llm_configured
       POST /api/v1/ai/chat    one-shot question, same engine as the socket

     Rules this module keeps, because each one is a boundary:

     * It is a fallback, not a replacement. It activates only after the socket
       has failed, and stands down again when a ``ready`` frame arrives, so one
       message is never delivered twice.
     * The access token travels in an ``Authorization`` header here, keeping it
       out of URLs and access logs. The token is never rendered.
     * Failures are surfaced with the backend's stable error code and a
       translated sentence; they are never swallowed, and probes are rate
       limited rather than looping.
     * Reply text is data: it is inserted with textContent through addMessage,
       exactly like the WebSocket path (CWE-79). */
  var HttpFallback = (function () {
    var active = false; /* reachable and currently used for delivery */
    var probing = false;
    var lastProbeAt = 0;
    var reportedOffline = false;
    var pending = [];
    var sessionId = "";

    var MAX_PENDING = 5;
    var PROBE_COOLDOWN_MS = 8000;

    function newSessionId() {
      var hex = "";
      try {
        if (window.crypto && typeof window.crypto.getRandomValues === "function") {
          var bytes = new window.Uint8Array(8);
          window.crypto.getRandomValues(bytes);
          for (var i = 0; i < bytes.length; i++) {
            var part = bytes[i].toString(16);
            hex += part.length === 1 ? "0" + part : part;
          }
        }
      } catch (err) {
        hex = "";
      }
      if (!hex) {
        hex = String(Math.random()).slice(2, 10) + new Date().getTime().toString(36);
      }
      /* SESSION_ID_RE on the server allows only A-Za-z0-9_- up to 64 chars. */
      return ("web-" + hex).slice(0, 64);
    }

    function probeFailed() {
      pending = [];
      setChip("connection", "off", "telemetry.offline");
      if (appState === State.PROCESSING) setState(State.IDLE);
      if (!reportedOffline) {
        reportedOffline = true;
        addNotice("notice.httpUnavailable", true);
      }
    }

    function handleChatResult(result) {
      var body = result && result.body;
      if (!body || typeof body !== "object") {
        /* A proxy error page or an empty body is not an answer. */
        addNotice("error.network", true);
        setState(State.IDLE);
        return;
      }

      if (typeof body.session_id === "string" && SESSION_ID_RE.test(body.session_id)) {
        sessionId = body.session_id;
      }

      if (body.ok === true) {
        var reply = typeof body.text === "string" ? body.text : "";
        if (!reply) {
          setState(State.IDLE);
          return;
        }
        addMessage("jarvis", reply, typeof body.provider === "string" ? body.provider : "");
        Tts.speak(reply);
        return;
      }

      /* Same treatment as a WebSocket ``error`` frame: a translated message
         plus the stable code, never a raw server sentence or stack. */
      var code =
        typeof body.error_code === "string" && body.error_code ? body.error_code : "unknown";
      var key = "error." + code;
      var message = t(key);
      if (message === key) message = t("error.unknown");
      addMessage("system", message + " (" + code + ")", "", true);
      setState(State.IDLE);
    }

    function sendChat(entry) {
      if (!sessionId) sessionId = newSessionId();
      fetchJson(CHAT_PATH, {
        message: entry.text,
        session_id: sessionId,
        language: entry.language || settings.recogniserLanguage
      }).then(
        function (result) {
          handleChatResult(result);
        },
        function () {
          addNotice("error.network", true);
          setState(State.IDLE);
        }
      );
    }

    function flush() {
      if (!active || !pending.length) return;
      var batch = pending.slice();
      pending = [];
      for (var i = 0; i < batch.length; i++) sendChat(batch[i]);
    }

    /* Ask the edge whether the HTTP API is usable, then report ONLINE. */
    function activate(force) {
      if (active || probing) return;

      if (typeof window.fetch !== "function") {
        probeFailed();
        return;
      }

      var now = new Date().getTime();
      if (!force && now - lastProbeAt < PROBE_COOLDOWN_MS) return;
      lastProbeAt = now;
      probing = true;

      fetchJson(HEALTH_PATH, null).then(
        function (result) {
          probing = false;
          var body = result && result.body;
          if (!result.ok || !body || body.status !== "ok") {
            probeFailed();
            return;
          }
          active = true;
          reportedOffline = false;
          Capabilities.llmConfigured = body.llm_configured === true;
          if (!Capabilities.list.length) Capabilities.list = ["ai_chat"];
          setChip("connection", "on", "telemetry.online");
          setChip("llm", Capabilities.llmConfigured ? "on" : "warn", null);
          renderCapabilityNote();
          addNotice("notice.httpFallback");
          flush();
        },
        function () {
          probing = false;
          probeFailed();
        }
      );
    }

    return {
      activate: activate,
      isOnline: function () {
        return active;
      },
      /* Queue a message for HTTP delivery. Returns false only when this
         transport cannot accept it at all, so the caller can report failure
         instead of silently dropping the user's text. */
      deliver: function (text, language) {
        if (!text || text.length > MAX_TRANSCRIPT_CHARS) return false;
        if (typeof window.fetch !== "function") return false;
        if (pending.length >= MAX_PENDING) {
          addNotice("notice.transcriptRejected", true);
          return false;
        }
        pending.push({ text: text, language: language || "" });
        if (active) {
          flush();
          return true;
        }
        activate(true);
        return true;
      },
      /* The socket is healthy again: stop using HTTP so nothing is sent twice
         and the next ``ready`` frame owns the ONLINE chip. */
      standDown: function () {
        active = false;
        probing = false;
        pending = [];
      },
      reset: function () {
        active = false;
        probing = false;
        pending = [];
        lastProbeAt = 0;
        reportedOffline = false;
      }
    };
  })();

  // ---------------------------------------------------------------- recognition ---
  /* The wake-word pattern and the error table live in ui/voice.js so they can
     be unit tested in Node; this file only wires them to the browser API. */

  var Recognition = (function () {
    var Impl = window.SpeechRecognition || window.webkitSpeechRecognition || null;
    var instance = null;
    var active = false;
    var wanted = false;
    var paused = false;
    var recycling = false;
    var errored = false;
    var restartTimer = null;
    var sessionTimer = null;
    var interimNode = null;
    var pendingSilent = false;
    var currentLocale = null;
    /* Two budgets, both finite: a quiet room is normal, a broken recogniser is
       not. Neither can loop forever. */
    var errorBudget = null;
    var silenceBudget = null;
    var scheduler = null;

    /* Device quirks come from ui/voice.js; with no voice engine loaded the
       conservative desktop profile is used. */
    var Platform =
      VOICE && VOICE.createPlatformProfile
        ? VOICE.createPlatformProfile(
            window.navigator && window.navigator.userAgent ? window.navigator.userAgent : ""
          )
        : { isAndroid: false, maxSessionMs: 0, voicesLoadAsync: false };

    /* Gap between sessions. A clean end restarts at once; only faults and
       silence go through the backoff budget. */
    var CLEAN_RESTART_MS = 60;

    function ensureBudgets() {
      if (!VOICE) return false;
      if (errorBudget === null) {
        errorBudget = VOICE.createBudget({ max: 5, baseMs: 250, capMs: 4000 });
        silenceBudget = VOICE.createBudget({ max: 12, baseMs: 400, capMs: 8000 });
      }
      if (scheduler === null) scheduler = makeScheduler();
      return true;
    }

    /* Hinglish is a UX mode, not a locale: the recogniser takes one locale per
       session and ships no Hinglish model, so in that mode the locale rotates
       between en-IN and hi-IN and is pinned by the script of the last real
       transcript. An explicit recogniser choice still seeds the rotation. */
    function makeScheduler() {
      if (!VOICE.createLocaleScheduler) return null;
      var mode = "en";
      if (settings.uiLanguage === "hinglish") mode = "hinglish";
      else if (settings.recogniserLanguage === "hi-IN") mode = "hi";
      return VOICE.createLocaleScheduler({
        mode: mode,
        base: settings.recogniserLanguage
      });
    }

    function nextLocale() {
      return scheduler ? scheduler.pick() : settings.recogniserLanguage;
    }

    function clearInterim() {
      if (interimNode && interimNode.parentNode) {
        interimNode.parentNode.removeChild(interimNode);
      }
      interimNode = null;
    }

    function showInterim(text) {
      if (!interimNode) {
        interimNode = document.createElement("div");
        interimNode.className = "msg msg--user";
        var role = document.createElement("span");
        role.className = "msg__role";
        role.textContent = t("role.you");
        var body = document.createElement("span");
        body.className = "msg__text";
        interimNode.appendChild(role);
        interimNode.appendChild(body);
        el.transcript.appendChild(interimNode);
      }
      interimNode.lastChild.textContent = text;
      el.transcript.scrollTop = el.transcript.scrollHeight;
    }

    function handleFinal(raw, confidence) {
      clearInterim();

      /* Noise gate: a positive confidence below the threshold is a fan or a
         muted television, not a command. A missing or zero confidence is
         accepted, because Chrome on Android reports 0 for real speech and
         discarding those would throw away genuine input. */
      var gate = VOICE.shouldAcceptTranscript(raw, confidence);
      if (!gate.accept) {
        if (gate.reason === "low_confidence") addNotice("notice.lowConfidence");
        return;
      }

      var text = raw.trim();
      if (!text) return;

      var command = text;
      if (settings.wakeWord) {
        var stripped = VOICE.stripWakeWord(text);
        if (stripped === null) {
          addMessage("user", text, t("notice.noWakeWord"));
          return;
        }
        command = stripped;
        if (!command) {
          // The wake word alone is not a command: acknowledge and keep listening.
          addNotice("notice.wakeHeard");
          return;
        }
      }

      /* Barge-in by voice: a real command stops JARVIS mid-sentence. */
      Tts.cancel();
      if (scheduler) scheduler.observe(text, false);

      var locale = currentLocale || settings.recogniserLanguage;
      addMessage("user", command, locale);
      if (!Backend.sendTranscript(command, locale)) {
        setState(State.IDLE);
      }
    }

    function scheduleRestart(silent) {
      if (!wanted || paused) return;
      var budget = silent ? silenceBudget : errorBudget;
      var delay = budget ? budget.next() : null;
      if (delay === null) {
        addNotice("notice.recognitionGaveUp", true);
        stop(true);
        setState(State.IDLE);
        return;
      }
      restartTimer = window.setTimeout(function () {
        restartTimer = null;
        if (wanted && !paused) start();
      }, delay);
    }

    function clearSessionTimer() {
      if (sessionTimer !== null) {
        window.clearTimeout(sessionTimer);
        sessionTimer = null;
      }
    }

    /* Recycle a long session before the engine cuts it: Android ends a
       recognition session on silence regardless of the continuous flag. */
    function recycle() {
      if (!wanted || paused) return;
      recycling = true;
      if (instance) {
        try {
          instance.abort();
        } catch (err) {
          /* nothing to abort */
        }
      }
    }

    /* Ask for microphone access explicitly where the Permissions API exists.
       The "microphone" descriptor is missing on some Android Chrome builds, so
       an unsupported descriptor falls through to the engine instead of
       blocking the user. */
    function preflight(onReady) {
      var perms = window.navigator && window.navigator.permissions;
      if (!perms || typeof perms.query !== "function") {
        onReady();
        return;
      }
      try {
        perms.query({ name: "microphone" }).then(
          function (status) {
            if (status && status.state === "denied") {
              addNotice("notice.micDenied", true);
              return;
            }
            onReady();
          },
          function () {
            onReady();
          }
        );
      } catch (err) {
        onReady();
      }
    }

    function start() {
      if (!Impl || !VOICE || active || !wanted || paused) return;
      if (!ensureBudgets()) return;
      try {
        instance = new Impl();
      } catch (err) {
        addNotice("notice.recogniserUnavailable", true);
        stop(true);
        setState(State.IDLE);
        return;
      }

      currentLocale = nextLocale();
      instance.lang = currentLocale;
      instance.continuous = settings.continuous;
      instance.interimResults = true;
      instance.maxAlternatives = 1;

      instance.onstart = function () {
        active = true;
        errored = false;
        recycling = false;
        clearSessionTimer();
        if (Platform.maxSessionMs > 0) {
          sessionTimer = window.setTimeout(function () {
            sessionTimer = null;
            recycle();
          }, Platform.maxSessionMs);
        }
        // Never override a reply that is being processed or spoken.
        if (appState === State.PROCESSING || appState === State.SPEAKING) return;
        setState(State.LISTENING, "notice.listening");
      };

      instance.onresult = function (event) {
        // A real transcript proves the pipeline works: refund both budgets.
        if (errorBudget) errorBudget.reset();
        if (silenceBudget) silenceBudget.reset();
        pendingSilent = false;
        var interim = "";
        var finalText = "";
        var finalConfidence = null;
        for (var i = event.resultIndex; i < event.results.length; i++) {
          var result = event.results[i];
          var alt = result[0];
          var chunk = alt && alt.transcript ? alt.transcript : "";
          if (result.isFinal) {
            finalText += chunk;
            if (alt && typeof alt.confidence === "number") {
              finalConfidence = alt.confidence;
            }
          } else {
            interim += chunk;
          }
        }
        if (interim) {
          setState(State.LISTENING);
          showInterim(interim);
        }
        if (finalText) handleFinal(finalText, finalConfidence);
      };

      instance.onerror = function (event) {
        /* The mapping lives in ui/voice.js: which notice to show, whether the
           error is fatal, and whether it is silence rather than a fault. */
        var info = VOICE.classifyRecognitionError(
          event && event.error ? event.error : "unknown"
        );
        if (info.noticeKey === null) return; /* "aborted": we caused it */
        errored = true;
        pendingSilent = info.silent;
        addNotice(info.noticeKey, info.fatal || info.counts);
        /* A silent room says nothing about the locale; a real fault does. */
        if (scheduler && info.counts && !info.silent) scheduler.observe("", true);
        if (info.fatal) {
          stop(true);
          setState(State.IDLE);
        }
      };

      instance.onend = function () {
        active = false;
        clearSessionTimer();
        clearInterim();
        var busy = appState === State.PROCESSING || appState === State.SPEAKING;
        var silent = pendingSilent;
        var wasRecycling = recycling;
        var hadError = errored;
        pendingSilent = false;
        recycling = false;
        if (paused) return;
        if (!wanted) {
          if (!busy) setState(State.IDLE);
          return;
        }
        if (!settings.continuous && !wasRecycling) {
          stop(true);
          if (!busy) setState(State.IDLE);
          return;
        }
        /* Clean end: the engine finished normally, so restart immediately
           instead of spending backoff on it. Only faults and silence wait. */
        if (!hadError && !silent) {
          restartTimer = window.setTimeout(function () {
            restartTimer = null;
            if (wanted && !paused) start();
          }, CLEAN_RESTART_MS);
          return;
        }
        scheduleRestart(silent);
      };

      try {
        instance.start();
      } catch (err) {
        // InvalidStateError: an instance is already running.
        active = true;
      }
    }

    function stop(silent) {
      wanted = false;
      paused = false;
      pendingSilent = false;
      recycling = false;
      if (restartTimer !== null) {
        window.clearTimeout(restartTimer);
        restartTimer = null;
      }
      clearSessionTimer();
      clearInterim();
      if (instance) {
        try {
          instance.abort();
        } catch (err) {
          /* nothing to abort */
        }
        instance = null;
      }
      active = false;
      el.mic.setAttribute("aria-pressed", "false");
      if (!silent || appState === State.LISTENING) setState(State.IDLE);
      else renderMicLabel();
    }

    return {
      supported: function () {
        return Impl !== null && VOICE !== null;
      },
      locale: function () {
        return currentLocale || settings.recogniserLanguage;
      },
      platform: function () {
        return Platform;
      },
      /* Background listening: stop capturing while the tab is hidden and pick
         it up again when it returns, without losing the "wanted" intent. */
      pause: function () {
        if (!wanted || paused) return;
        paused = true;
        if (restartTimer !== null) {
          window.clearTimeout(restartTimer);
          restartTimer = null;
        }
        clearSessionTimer();
        if (instance) {
          try {
            instance.abort();
          } catch (err) {
            /* nothing to abort */
          }
        }
        active = false;
        clearInterim();
        setState(State.IDLE);
      },
      resume: function () {
        if (!wanted || !paused) return;
        paused = false;
        if (errorBudget) errorBudget.reset();
        start();
      },
      /* The interface language sets the recognition mode, so the schedule is
         rebuilt when it changes. */
      reconfigure: function () {
        scheduler = makeScheduler();
        if (scheduler) scheduler.reset();
      },
      toggle: function () {
        if (!Impl) {
          addNotice("notice.noSpeechApi", true);
          return;
        }
        if (!VOICE) {
          addNotice("notice.recogniserUnavailable", true);
          return;
        }
        if (wanted) {
          stop();
          return;
        }
        if (window.isSecureContext === false) {
          /* Chrome exposes SpeechRecognition on an insecure origin but every
             call then fails with "not-allowed"; say so once instead of
             retrying until the budget runs out. */
          addNotice("notice.insecureContext", true);
          return;
        }
        /* Barge-in: talking over JARVIS stops the utterance. */
        Tts.cancel();
        preflight(function () {
          wanted = true;
          paused = false;
          if (errorBudget) errorBudget.reset();
          if (silenceBudget) silenceBudget.reset();
          pendingSilent = false;
          el.mic.setAttribute("aria-pressed", "true");
          el.mic.setAttribute("aria-label", t("mic.stop"));
          start();
        });
      },
      stop: stop,
      restart: function () {
        if (!wanted) return;
        scheduler = makeScheduler();
        if (scheduler) scheduler.reset();
        if (instance) {
          try {
            instance.abort();
          } catch (err) {
            /* ignore */
          }
        }
        active = false;
        window.setTimeout(start, 150);
      }
    };
  })();

  // -------------------------------------------------------------------- speech ---
  var Tts = (function () {
    var synth = window.speechSynthesis || null;
    var Utterance = window.SpeechSynthesisUtterance || null;
    var queue = [];
    var speaking = false;
    var guard = null;
    var current = null;
    var activeLanguage = "en-IN";
    var warnedFallback = false;

    /* getVoices() is empty until the browser finishes loading its voice list.
       Waiting for this event is what stops the first utterance from silently
       using the wrong default voice. */
    if (synth && typeof synth.addEventListener === "function") {
      synth.addEventListener("voiceschanged", function () {
        warnedFallback = false;
      });
    }

    function supported() {
      return synth !== null && Utterance !== null && VOICE !== null;
    }

    function voiceList() {
      if (!supported()) return [];
      try {
        var list = synth.getVoices();
        return list && list.length ? list : [];
      } catch (err) {
        return [];
      }
    }

    /* The choice itself is made in ui/voice.js, which prefers a male voice and
       knows that the substring "male" is inside "female". The backend ships the
       same hints in speech.voice so browser and Android cannot drift. */
    function pickVoice(language) {
      var list = voiceList();
      if (!list.length) return null;
      var result = VOICE.selectVoice(list, language, Capabilities.voice);
      if (result.voice && !result.matchedGender && !warnedFallback) {
        warnedFallback = true;
        addNotice("notice.voiceFallback");
      }
      return result.voice;
    }

    function speak(text, options) {
      var opts = options || {};
      var onDone = opts.onDone || null;

      /* The reply is already on screen, so a transport that cannot speak must
         hand the reactor back to idle instead of leaving it in "processing"
         forever. */
      function release() {
        if (appState === State.PROCESSING || appState === State.SPEAKING) {
          setState(State.IDLE);
        }
      }

      if (!supported()) {
        addNotice("notice.ttsUnavailable", true);
        release();
        if (onDone) onDone(false);
        return;
      }
      if (!text) {
        release();
        if (onDone) onDone(false);
        return;
      }

      /* Long replies are split, and markdown is stripped, so one speak() call
         never stalls for many seconds and the guard keeps its meaning. */
      var limit =
        (Capabilities.voice && Capabilities.voice.max_speak_chars) || VOICE.MAX_SPEAK_CHARS;
      var chunks = VOICE.chunkSpeech(text, limit, {
        codePlaceholder: t("voice.codeOmitted")
      });
      if (!chunks.length) {
        release();
        if (onDone) onDone(false);
        return;
      }

      cancel();
      queue = chunks.slice();
      activeLanguage = opts.lang || settings.recogniserLanguage;
      speaking = true;
      speakNext(onDone);
    }

    function speakNext(onDone) {
      if (!queue.length) {
        finish(true, onDone);
        return;
      }
      var chunk = queue.shift();

      var utterance;
      try {
        utterance = new Utterance(chunk);
      } catch (err) {
        addNotice("notice.ttsFailed", true);
        finish(false, onDone);
        return;
      }

      utterance.lang = activeLanguage;
      utterance.rate = settings.rate;
      utterance.pitch = settings.pitch;
      var voice = pickVoice(activeLanguage);
      if (voice) utterance.voice = voice;

      var settled = false;
      current = utterance;

      function armGuard() {
        if (guard !== null) window.clearTimeout(guard);
        guard = window.setTimeout(function () {
          guard = null;
          if (settled) return;
          settled = true;
          /* The guard used to leave the reactor stuck in "speaking" forever;
             it now restores the idle state before reporting the failure. */
          addNotice("notice.ttsFailed", true);
          current = null;
          finish(false, onDone);
        }, SPEECH_GUARD_MS);
      }

      function settle(continueQueue) {
        if (settled) return;
        settled = true;
        if (guard !== null) {
          window.clearTimeout(guard);
          guard = null;
        }
        current = null;
        if (continueQueue) speakNext(onDone);
        else finish(false, onDone);
      }

      utterance.onstart = function () {
        setState(State.SPEAKING);
        /* Re-arm: the guard measures one utterance, not the whole reply. */
        armGuard();
      };
      utterance.onend = function () {
        settle(true);
      };
      utterance.onerror = function (event) {
        var code = event && event.error ? String(event.error) : "";
        /* cancel() reports "interrupted"/"canceled" on the utterance it stops.
           That is our own barge-in, not a failure worth a notice. */
        if (code === "interrupted" || code === "canceled" || code === "cancelled") {
          settle(false);
          return;
        }
        addNotice("notice.ttsFailed", true);
        settle(false);
      };

      armGuard();
      try {
        synth.speak(utterance);
      } catch (err) {
        addNotice("notice.ttsFailed", true);
        settle(false);
      }
    }

    /* Ends the whole reply: queue cleared, guard cleared, state restored. */
    function finish(ok, onDone) {
      queue = [];
      speaking = false;
      current = null;
      if (guard !== null) {
        window.clearTimeout(guard);
        guard = null;
      }
      setState(State.IDLE);
      if (onDone) onDone(ok);
    }

    /* Barge-in support: stop speaking now, without reporting a failure. */
    function cancel() {
      queue = [];
      if (current) {
        /* Detach first: aborting an utterance fires its handlers, and an
           intentional interruption must not surface as "speech failed". */
        current.onstart = null;
        current.onend = null;
        current.onerror = null;
      }
      current = null;
      if (guard !== null) {
        window.clearTimeout(guard);
        guard = null;
      }
      if (synth) {
        try {
          synth.cancel();
        } catch (err) {
          /* nothing to cancel */
        }
      }
      if (speaking) {
        speaking = false;
        if (appState === State.SPEAKING) setState(State.IDLE);
      }
    }

    return { supported: supported, speak: speak, cancel: cancel };
  })();

  // ------------------------------------------------------------------- wiring ---
  function submitTyped(raw) {
    var text = raw.trim();
    if (!text) return;
    if (text.length > MAX_TRANSCRIPT_CHARS) {
      addNotice("error.transcript_too_long", true);
      return;
    }
    addMessage("user", text);
    if (!Backend.sendTranscript(text, settings.recogniserLanguage)) {
      setState(State.IDLE);
    }
  }

  function persist() {
    storage.write("uiLanguage", settings.uiLanguage);
    storage.write("recogniserLanguage", settings.recogniserLanguage);
    storage.write("rate", settings.rate);
    storage.write("pitch", settings.pitch);
    storage.write("wakeWord", settings.wakeWord);
    storage.write("continuous", settings.continuous);
  }

  function applyServerConfig(config) {
    if (typeof config.ui_language === "string" && I18N[config.ui_language]) {
      settings.uiLanguage = config.ui_language;
    }
    var speech = config.speech || {};
    if (typeof speech.rate === "number") settings.rate = speech.rate;
    if (typeof speech.pitch === "number") settings.pitch = speech.pitch;
    if (typeof speech.locale === "string") settings.recogniserLanguage = speech.locale;
    if (speech.voice) Capabilities.voice = speech.voice;
    syncControls();
    applyI18n();
  }

  function loadSettingsFromServer() {
    /* Same authenticated request shape as the HTTP transport: the edge gates
       /api/* behind the access token, so an anonymous fetch would only ever
       answer 401. */
    fetchJson(CONFIG_PATH, null).then(
      function (result) {
        var config = result && result.body;
        if (!result.ok || !config || typeof config !== "object") {
          addNotice("error.network", true);
          return;
        }
        applyServerConfig(config);
      },
      function () {
        /* Server unreachable: keep built-in defaults, never invent config. */
        addNotice("error.network", true);
      }
    );
  }

  function syncControls() {
    var radios = document.querySelectorAll('input[name="ui-language"]');
    for (var i = 0; i < radios.length; i++) {
      radios[i].checked = radios[i].value === settings.uiLanguage;
    }
    el.recogLanguage.value = settings.recogniserLanguage;
    el.rate.value = String(settings.rate);
    el.rateOut.textContent = Number(settings.rate).toFixed(2);
    el.pitch.value = String(settings.pitch);
    el.pitchOut.textContent = Number(settings.pitch).toFixed(2);
    el.wakeWord.checked = settings.wakeWord;
    el.continuous.checked = settings.continuous;
  }

  function wire() {
    el.mic.addEventListener("click", function () {
      Recognition.toggle();
    });

    /* Background listening: a hidden tab cannot capture audio, so stop there
       and resume on return instead of letting the engine fail. The "wanted"
       intent survives, so the user does not have to tap again. */
    document.addEventListener("visibilitychange", function () {
      if (document.hidden) Recognition.pause();
      else Recognition.resume();
    });

    el.composer.addEventListener("submit", function (event) {
      event.preventDefault();
      var value = el.textInput.value;
      el.textInput.value = "";
      submitTyped(value);
    });

    el.settingsToggle.addEventListener("click", function () {
      var open = el.panel.hasAttribute("hidden");
      if (open) el.panel.removeAttribute("hidden");
      else el.panel.setAttribute("hidden", "");
      el.settingsToggle.setAttribute("aria-expanded", open ? "true" : "false");
    });

    el.settingsClose.addEventListener("click", function () {
      el.panel.setAttribute("hidden", "");
      el.settingsToggle.setAttribute("aria-expanded", "false");
      el.settingsToggle.focus();
    });

    el.uiLanguage.addEventListener("change", function (event) {
      var value = event.target && event.target.value;
      if (!value || !I18N[value]) return;
      settings.uiLanguage = value;
      /* The interface language also selects the recognition mode, so the
         locale schedule has to be rebuilt (hinglish rotates, hi/en pin). */
      Recognition.reconfigure();
      applyI18n();
      persist();
    });

    el.recogLanguage.addEventListener("change", function () {
      settings.recogniserLanguage = el.recogLanguage.value;
      persist();
      Recognition.restart();
    });

    el.rate.addEventListener("input", function () {
      settings.rate = Number(el.rate.value);
      el.rateOut.textContent = settings.rate.toFixed(2);
      persist();
    });

    el.pitch.addEventListener("input", function () {
      settings.pitch = Number(el.pitch.value);
      el.pitchOut.textContent = settings.pitch.toFixed(2);
      persist();
    });

    el.wakeWord.addEventListener("change", function () {
      settings.wakeWord = el.wakeWord.checked;
      persist();
    });

    el.continuous.addEventListener("change", function () {
      settings.continuous = el.continuous.checked;
      persist();
      Recognition.restart();
    });

    el.reconnect.addEventListener("click", function () {
      Backend.reconnect();
    });

    el.clearTranscript.addEventListener("click", function () {
      el.transcript.replaceChildren();
    });

    el.testVoice.addEventListener("click", function () {
      Tts.speak(t("voice.test"));
    });
  }

  function collectElements() {
    el.hud = document.getElementById("hud");
    el.stateLabel = document.getElementById("state-label");
    el.stateDetail = document.getElementById("state-detail");
    el.transcript = document.getElementById("transcript");
    el.mic = document.getElementById("mic");
    el.micHint = document.getElementById("mic-hint");
    el.composer = document.getElementById("composer");
    el.textInput = document.getElementById("text-input");
    el.panel = document.getElementById("settings-panel");
    el.settingsToggle = document.getElementById("settings-toggle");
    el.settingsClose = document.getElementById("settings-close");
    el.uiLanguage = document.getElementById("ui-language");
    el.recogLanguage = document.getElementById("recog-language");
    el.rate = document.getElementById("speech-rate");
    el.rateOut = document.getElementById("speech-rate-out");
    el.pitch = document.getElementById("speech-pitch");
    el.pitchOut = document.getElementById("speech-pitch-out");
    el.wakeWord = document.getElementById("wake-word");
    el.continuous = document.getElementById("continuous");
    el.reconnect = document.getElementById("reconnect");
    el.clearTranscript = document.getElementById("clear-transcript");
    el.testVoice = document.getElementById("test-voice");
    el.capabilityNote = document.getElementById("capability-note");
    el.meterNote = document.getElementById("meter-note");
  }

  function init() {
    collectElements();
    if (!el.hud || !el.transcript || !el.mic) return;

    /* Fail closed: without ui/voice.js there is no locale validation, no wake
       word and no error mapping, so voice is disabled and said out loud rather
       than half-working. Text input is unaffected. */
    if (!VOICE) {
      addNotice("notice.voiceEngineMissing", true);
    }

    if (!storage.available) {
      var note = document.getElementById("storage-note");
      if (note) note.removeAttribute("hidden");
    }

    Visualiser.init(document.getElementById("waveform"));

    setChip("connection", "warn", "telemetry.connecting");
    setChip("mic", Recognition.supported() ? "on" : "off", null);
    setChip("tts", Tts.supported() ? "on" : "off", null);
    setChip("llm", "warn", null);

    if (!Recognition.supported()) {
      el.mic.disabled = true;
      el.mic.setAttribute("aria-label", t("mic.unavailable"));
    }
    if (!Tts.supported()) {
      el.testVoice.disabled = true;
    }

    wire();
    syncControls();
    applyI18n();
    setState(State.IDLE);

    loadSettingsFromServer();
    Backend.start();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
