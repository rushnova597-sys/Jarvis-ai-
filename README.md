# JARVIS - Android Voice Assistant (Phases 1, 2, 3, 4, 5, 8 and 9)

Iron Man inspired voice assistant. This repository currently contains the
**Python backend** with **WebSocket authentication** (Phase 3), the **web
dashboard** (Phase 1, complete), the browser **voice engine** (Phase 2), the
**AI brain** (Phase 4), **durable SQLite memory** (Phase 5), the **command
router** with multi-step chaining (Phase 8) and **crash-proofing with bounded
retry** (Phase 9).

> This README states exactly what works today and what does not. Nothing in this
> project reports success it has not achieved.

## Status

| Area | State |
| --- | --- |
| FastAPI backend (`/api/health`, `/api/v1/config`) | Working |
| WebSocket channel `WS /ws/v1/jarvis` | Working, protocol v1 |
| Dashboard served at `/` | Working, same origin as the API |
| Trilingual UI (English / Hindi / Hinglish) | Working |
| Voice state machine (idle/listening/processing/speaking) | Working in the browser |
| Speech-to-text, text-to-speech | Browser APIs (`SpeechRecognition`, `SpeechSynthesis`) |
| Voice engine policy (`ui/voice.js`, `backend/voice.py`) | Working, unit tested in Node |
| Hinglish recognition | Locale rotation plus script pinning, unit tested |
| Male Indian voice selection | Policy tested; needs a male voice installed on the device |
| Android `SpeechRecognizer` / `TextToSpeech` | **Blocked**: no JDK, Gradle or SDK here |
| AI brain: provider layer, context, engine (Phase 4) | Working; needs a configured provider |
| Provider integration (`openai`, `ollama`, or a fake over `MockTransport`) | Unit tested; **no live provider has been called** |
| Conversation context (bounded, in-memory) | Working |
| Error recovery, timeouts, retries, adaptive refusal | Working |
| Global exception handling, HTTP and WebSocket (Phase 9) | Working: unhandled errors become structured JSON, never a crash |
| Per-action timeout and bounded retry (Phase 9) | Working, unit tested; retries only transient failures |
| Graceful fallback on a failed action (Phase 9) | Working: a failure returns an error code, never an invented success |
| Durable SQLite memory: facts, preferences, transcript (Phase 5) | Working, verified across a real server restart |
| Memory search, forget, clear; "remember this" in EN/HI/Hinglish | Working, answered without any provider |
| WebSocket authentication: origin, loopback and shared token (Phase 3) | Working, applied before `accept()`; unit tested |
| Command router: 14-action registry, permission checks (Phase 8) | Working, unit tested and verified over a live socket; **nothing executes** |
| Command confirmation protocol (EN/HI/Hinglish yes/no) | Working |
| Multi-step command chaining (split, order, context passing) | Working, plans only; a chain never executes either |
| Device command execution | **Not possible here**: no Android runtime; `executed` is always `false` |
| Android automation | **Not started** (blocked on the Android toolchain) |
| WhatsApp, YouTube workflows | **Not started** |

A memory command ("remember this", "what do you remember", "forget this",
"clear memory") is answered by the memory module itself and is marked
`source: "memory"` in the reply, so a deterministic lookup is never presented as
a model answer. It works with `LLM_PROVIDER=none`. A real question still
requires a configured provider.

A device command ("open youtube", "youtube pe arijit singh chalao", "call amma")
is handled by the router, **not** by the model. The reply is marked
`source: "router"` and carries a validated plan with `executed: false`. The
backend has no Android runtime, so it never claims an action happened: a
recognised command is refused with the reason unless a client that can run it
declares the capability, and `COMMAND_DEVICE_DISPATCH` is turned on.

A transcript sent to the backend is answered by the AI engine: the answer
arrives as a `reply` frame when a configured provider really produced text, and
as an `error` frame otherwise. There is no third path. With
`LLM_PROVIDER=none` (the default) the reply is an explicit `llm_not_configured`
error, never a canned answer.

## Requirements

- Python 3.11 or newer
- A modern browser (for the dashboard and its speech APIs)

The Android client additionally needs JDK 17, the Android SDK command line
tools and Gradle. **None of those are installed in the current sandbox, so no
Android build has been run or verified.** See "Android status" below.

## Quick start

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env      # then edit; the defaults work for local use
python3 -m uvicorn backend.main:app --host localhost --port 8760
```

Open <http://localhost:8760/> for the dashboard.
`GET http://localhost:8760/api/health` returns the liveness payload.

Run with `--host 0.0.0.0` only on a trusted development network. There is no TLS.
The WebSocket channel is gated by `WS_AUTH_TOKEN` and the app refuses to start
with an exposed channel and no token, but the **HTTP routes are unauthenticated**:
anything that can reach the port can call `/api/v1/ai/chat` and the memory
endpoints. See "WebSocket authentication (Phase 3)" below.

### Configuration

All settings are read from the environment or `.env`; see `.env.example`, which
documents every key. Highlights:

| Key | Purpose |
| --- | --- |
| `JARVIS_ENV` | `dev` or `prod`. `prod` forces `https` for `LLM_BASE_URL`. |
| `JARVIS_HOST` / `JARVIS_PORT` | Bind address and port. |
| `LLM_PROVIDER` | `none`, `openai` or `ollama`. |
| `LLM_API_KEY` | Only required for `openai`; stored as `SecretStr`. |
| `LLM_MODEL` | Model name passed to the provider. |
| `LLM_BASE_URL` | Provider base URL. `ollama` uses a loopback URL; cleartext is allowed for loopback in `dev` only. |
| `LLM_TIMEOUT_SECONDS` | Per-request timeout, 0-120. |
| `LLM_MAX_TOKENS` | Upper bound on one reply, 16-4096. |
| `LLM_TEMPERATURE` | 0.0-2.0; lower is more deterministic. |
| `LLM_MAX_RETRIES` | Retries for transient failures (timeout, 429, 5xx), 0-5. 0 disables. |
| `AI_CONTEXT_TURNS` | Conversation turns replayed per session, 2-50. |
| `MEMORY_ENABLED` | `true`/`false`. When false, every memory endpoint returns `503 memory_disabled`. |
| `DB_PATH` | SQLite file for durable memory. Relative paths resolve from the repository root; the file is created on first use, not on import. |
| `MEMORY_MAX_FACTS` | Facts kept per session, 10-2000. Oldest are trimmed. |
| `MEMORY_MAX_MESSAGES` | Transcript rows kept per session, 20-5000. Oldest are trimmed. |
| `COMMAND_DEVICE_DISPATCH` | `true`/`false` (default `false`). Whether a validated command may be handed to a client that declares the capability. `false` refuses recognised device commands with `command_client_unsupported`. |
| `ACTION_TIMEOUT_SECONDS` | Deadline for one outbound action, 1-600 (default 60). A provider call that outlives it fails with `action_timeout` instead of hanging the request. |
| `ACTION_MAX_ATTEMPTS` | Attempts for a transient action failure, 1-5 (default 1, no retry). Clamped to a hard ceiling of 5 in the code regardless of configuration. |
| `ACTION_RETRY_DELAY_SECONDS` | Base backoff for retries, 0-10 (default 0.25). Delays double per attempt and are capped at 30 s. |
| `WS_AUTH_TOKEN` | Shared secret required on the WebSocket handshake, stored as `SecretStr`. Required whenever the channel can be reached off-machine. |
| `WS_REQUIRE_LOOPBACK` | `true`/`false` (default `true`). Refuses a WebSocket handshake whose peer is not loopback. |
| `UI_LANGUAGE` | `en`, `hi` or `hinglish`. |
| `DEFAULT_LANGUAGE` | Speech locale, `en-IN` or `hi-IN`. |
| `ALLOWED_ORIGINS` | Explicit CORS origins. `*` is rejected at startup. |

`LLM_PROVIDER=none` is the default: the backend stays key-less and offline.

### Enabling a provider

```sh
# Hosted provider
LLM_PROVIDER=openai
LLM_API_KEY=sk-...            # or export it in the environment
LLM_MODEL=gpt-4o-mini
LLM_BASE_URL=https://api.openai.com/v1

# Local model, no key
LLM_PROVIDER=ollama
LLM_MODEL=llama3.1:8b
LLM_BASE_URL=http://<loopback>:11434/v1
```

`GET /api/health` reports `llm_configured`, and the WebSocket `ready` frame
advertises `ai_chat` in `capabilities` only when a provider is really wired up,
so a client never shows a ready indicator that would then fail.

## Tests

```sh
python3 -m pytest -q
```

802 tests. Coverage by module:

| File | Tests | Focus |
| --- | --- | --- |
| `tests/test_ai_engine.py` | 55 | Language detection, reply-language resolution, credential refusal, rate limit, concurrency, no fabricated answer, history hygiene |
| `tests/test_api.py` | 22 | Health, config, WebSocket handshake and frame handling, HTTP chat contract |
| `tests/test_command_router.py` | 248 | Registry shape, pattern matching (incl. the previously-fixed `youtube kholo` and verb-in-query regressions), the full permission matrix (blocked / denied / allowlisted / undeclared capability / dispatch off), the confirmation protocol including single-use tokens, cross-session isolation and expiry, `executed is False` on every path, the engine integration, the HTTP and WebSocket contracts with their status codes, and multi-step chaining: the separator set, the step cap, the ordinal map in English/Hindi/Devanagari, `select_result` ordering ahead of `open_app`, context passing between steps, `skipped` steps after a failure or a confirmation, and the greedy-payload regression |
| `tests/test_config.py` | 33 | Secret redaction, provider rules, base URL transport security, bounds |
| `tests/test_context_manager.py` | 48 | Turn/user-first invariants, length and session caps, credential detection |
| `tests/test_env_template.py` | 7 | `.env.example` stays in sync with `Settings`, no credential values |
| `tests/test_error_recovery.py` | 43 | Error body shape, retry policy (attempt clamping, exponential backoff, delay ceiling), transient vs permanent classification, `run_action` timeouts and retry counts, cancellation never retried, `run_action_safely` fallback with no invented value, the blocking twin and decorator, memory write retry and its zero-attempt validation path, the 422/500 handlers (no echoed input, no traceback in the body), and the WebSocket guard closing 1011 instead of escaping |
| `tests/test_i18n.py` | 9 | Trilingual key parity, markup/script coverage, error-code coverage |
| `tests/test_llm_provider.py` | 44 | Null provider, retries, retryable status set (each status proven to attempt a retry, and the set pinned to a literal so a deletion fails the suite), timeouts, secret handling |
| `tests/test_memory.py` | 162 | Lazy DB creation, schema-version refusal, fact upsert and session isolation, credential and prompt-injection refusal (verified by scanning the raw SQLite bytes), LIKE-metacharacter escaping, parameterised SQL under a `DROP TABLE` payload, the command parser in all three languages with negative cases, engine integration, the six HTTP endpoints, and the 503 path when memory is off |
| `tests/test_ui_serving.py` | 27 | Dashboard serving, CSP, traversal attempts, docs disabled |
| `tests/test_voice.py` | 32 | Locale allowlist, wake word, locale scheduler, noise gate, male-voice selection, chunking, bounded retry, Android profile, backend/client parity |
| `tests/test_ws_auth.py` | 72 | Peer-address gate, origin/`Host` same-origin matching with default-port normalisation, token comparison, pre-upgrade rejection, hostile and malformed header inputs, and the config rule that refuses an exposed channel with no token |

## Project layout

```
backend/
  __init__.py         package version, PROTOCOL_VERSION
  config.py           Settings, validation, redacted()
  schemas.py          wire protocol models, parse_client_message, HTTP chat contract
  voice.py            locale allowlist, male-voice policy (shared with the client)
  llm_provider.py     LLMProvider protocol, NullProvider, OpenAI-compatible client
  context_manager.py  bounded per-session history, credential refusal gate
  memory.py           SQLite store, memory command parser, localised memory replies
  command_router.py   action registry, permission checks, confirmation store, chaining, localised replies
  ws_auth.py          pre-upgrade gate: peer address, origin, shared token
  resilience.py       action deadlines, bounded retry, error bodies (Phase 9)
  ai_engine.py        system prompt, language detection, rate limit, orchestration
  main.py             create_app(), HTTP routes, WebSocket, static mount
ui/
  index.html          dashboard markup (no inline script or style)
  styles.css          holographic theme, responsive, reduced-motion aware
  i18n.js             EN / HI / HINGLISH string tables
  voice.js            pure voice policy, loaded before app.js
  app.js              state machine, WebSocket client, speech APIs, visualiser
tests/                pytest suite
.env.example          configuration template
```

## HTTP API

| Method | Path | Returns |
| --- | --- | --- |
| `GET` | `/api/health` | `status`, `version`, `protocol`, `llm_configured`, `server_time` |
| `GET` | `/api/v1/config` | Non-secret runtime configuration, including the `ai` and `speech` blocks |
| `POST` | `/api/v1/ai/chat` | One-shot question (`ChatResponse`) |
| `GET` | `/api/v1/memory/facts` | Stored facts for a session; `?query=` runs a search |
| `POST` | `/api/v1/memory/facts` | Store one fact (`201`) |
| `DELETE` | `/api/v1/memory/facts` | Forget facts matching `?query=`, or all of them |
| `DELETE` | `/api/v1/memory` | Clear the whole session (facts, transcript, preferences) |
| `GET` | `/api/v1/memory/preferences` | Validated per-session preferences |
| `PUT` | `/api/v1/memory/preferences` | Set one preference from the allowlist |
| `GET` | `/api/v1/memory/summary` | Row counts only; never the stored text |
| `GET` | `/` | Dashboard |

`/docs` and `/redoc` are disabled on purpose: they load CDN assets that the
Content-Security-Policy blocks. The OpenAPI schema is still available as JSON.

### `POST /api/v1/ai/chat`

Request body (`extra="forbid"`, so unknown keys are rejected):

| Field | Type | Notes |
| --- | --- | --- |
| `message` | string, 1-1000 | Trimmed; control characters rejected |
| `session_id` | string, 0-64 | `[A-Za-z0-9_-]`, so a store key can never become a path. Empty allocates one and returns it |
| `language` | string, 0-16 | Recognition locale hint, allowlisted to `en-IN`/`hi-IN` |

Response body mirrors the engine result: `ok`, `text`, `session_id`, `language`,
`provider`, `model`, `error_code`, `error_message`, `retryable`. **On failure
`ok` is `false` and `text` is always empty**, so an error can never be mistaken
for an answer. The status code carries the failure class:

| Status | Error codes |
| --- | --- |
| `200` | the answer really came from a provider |
| `400` | `empty_input`, `sensitive_input_refused` |
| `429` | `ai_rate_limited`, `llm_rate_limited` |
| `500` | `ai_internal_error` |
| `502` | `llm_auth_failed`, `llm_upstream_error`, `llm_bad_response` (and any unmapped code) |
| `503` | `llm_not_configured`, `ai_busy`, `llm_network_error` |
| `504` | `llm_timeout` |

```sh
curl -sS -X POST http://<host>:8760/api/v1/ai/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"what is a black hole"}'
```

## WebSocket protocol (v1)

Endpoint: `ws://<host>/ws/v1/jarvis`

The first frame **must** be `hello` and must arrive within 10 seconds.

Client to server:

| `type` | Fields |
| --- | --- |
| `hello` | `protocol` (int, 1..1), `client` = `{platform, app_version, device_model}` |
| `ping` | none |
| `transcript` | `text` (1..1000 chars), `language`, `final` |
| `cancel` | none |

`platform` must be `android` or `web`. Unknown fields are rejected, so a client
cannot smuggle state through unexpected keys.

Server to client:

| `type` | Fields |
| --- | --- |
| `ready` | `protocol`, `session_id`, `capabilities`, `llm_configured`, `speech` |
| `pong` | none |
| `ack` | `of` = `ping` \| `transcript` \| `cancel` |
| `reply` | `id`, `text`, `language`, `provider`, `model`, `source`, `action`, `status`, `params`, `confirmation_id`, `executed`, `steps` |
| `error` | `code`, `message`, `retryable` |

`source` is `ai` for a model answer, `memory` for a deterministic memory
confirmation and `router` for a command plan. The five plan fields (`action`,
`status`, `params`, `confirmation_id`, `executed`) are empty/`false` unless
`source` is `router`, so a client can never mistake a plan for a model answer or
for a completed action. `steps` is empty unless `source` is `router` **and** the
utterance was compound; each entry is itself a plan with `executed: false`.

A `transcript` frame is acknowledged immediately and then answered by exactly
one frame: `reply` if a configured provider really returned text, `error`
otherwise. An interim result (`final: false`) is acknowledged and never spends
a provider call. A `cancel` frame aborts an in-flight provider request, which
is what the browser's barge-in uses.

Protocol error codes: `hello_timeout`, `malformed_json`, `missing_type`,
`unknown_type`, `invalid_payload`, `unexpected_frame`, `message_too_large`,
`transcript_too_long`.

Engine error codes: `empty_input`, `sensitive_input_refused`, `ai_rate_limited`,
`ai_busy`, `ai_internal_error`, `llm_not_configured`, `llm_auth_failed`,
`llm_rate_limited`, `llm_timeout`, `llm_network_error`, `llm_upstream_error`,
`llm_bad_response`. `retryable` is `true` only for transient conditions: `ai_rate_limited`,
`ai_busy`, `llm_rate_limited`, `llm_timeout`, `llm_network_error`, and
`llm_upstream_error` when the upstream status was retryable (`408`, `409` or
`5xx`). A `404` or another 4xx maps to the same code with `retryable: false`.

Command error codes, all `retryable: false` because none of them is a transient
condition: `command_unsupported`, `command_blocked`, `command_not_permitted`,
`command_client_unsupported`, `command_invalid_params`,
`command_confirmation_invalid`, `command_confirmation_expired`. Retrying a
`command_blocked` will never change the answer, which is why it is not marked
retryable.

Recovery error codes (Phase 9): `action_timeout` (`retryable: true` - a deadline
expiry is transient), `action_failed` (`retryable: false`), `request_invalid`
(HTTP 422, a payload the schema rejected) and `internal_error` (HTTP 500, an
unhandled exception that a global handler converted into a structured body).
The last two are HTTP-only: a WebSocket failure is reported as an `error` frame
or by closing the socket, never as an HTTP status.

Limits: frames larger than `WS_MAX_MESSAGE_BYTES` (default 16 KiB) close the
socket with 1009; five consecutive protocol errors close it with 1008.

## WebSocket authentication (Phase 3)

The realtime channel is the only surface that can spend a provider call, read
and write durable memory, and hand a validated device plan to a client, so it
is the one that gets a gate. `backend/ws_auth.py` applies three independent
checks **before `accept()`**, cheapest first, so a refused peer never reaches
the frame layer at all:

| Order | Check | Refusal reason |
| --- | --- | --- |
| 1 | Peer address must be loopback when `WS_REQUIRE_LOOPBACK` is set (default) | `client_not_loopback` |
| 2 | `Origin`, when present, must be same-origin with `Host` or explicitly allow-listed | `origin_rejected`, `origin_malformed` |
| 3 | Shared token must match `WS_AUTH_TOKEN`, compared with `hmac.compare_digest` | `auth_token_missing`, `auth_token_invalid`, `auth_token_oversize` |

Notes on each:

- **Loopback** handles `::1`, `[::1]`, IPv4-mapped addresses and zone id
  suffixes. It is defence in depth against a misconfigured
  `JARVIS_HOST=0.0.0.0`, not a substitute for the token.
- **Origin** is the cross-site WebSocket hijacking defence (CWE-1385). Default
  ports are normalised per scheme, so `https://host` matches a `Host: host` over
  `wss` and a plaintext `ws` handshake does not. An *absent* `Origin` is allowed
  deliberately: native clients send none, and absence is not a credential.
- **Token** is read from `Authorization: Bearer` first, falling back to the
  `token` query parameter, because a header keeps the secret out of access logs.
  Only `hmac.compare_digest` is used, so a wrong token cannot be recovered by
  timing (CWE-208).

A rejection closes the socket **pre-upgrade** with 1008. The peer gets no reason
in a body and no frame ever reaches it; the reason goes to the server log and
never includes the token value.

Configuration rule, enforced by a model validator so the app refuses to start
rather than run exposed:

- The channel counts as **exposed** if *either* `JARVIS_HOST` is not a loopback
  address *or* `WS_REQUIRE_LOOPBACK` is off. An exposed channel with no
  `WS_AUTH_TOKEN` is a startup error, not a warning.

Browser client: `ui/app.js` reads `?token=...` from the page URL and appends it
to the WebSocket URL. A close with code **1008** stops retrying instead of
looping, and shows `notice.wsRejected`. Retries for other close codes stay
bounded at 5 attempts with exponential backoff.

### What Phase 3 does not claim

- **There are no user accounts.** The token is a single shared secret, not a
  per-user identity, and it carries no claims. Revoking it means restarting with
  a new value.
- **There is no TLS.** The token crosses the wire in cleartext, so loopback or a
   trusted tunnel only; bind `0.0.0.0` only with both a token and a reverse proxy
  that terminates TLS.
- **HTTP endpoints are not behind this gate.** `/api/v1/ai/chat` and the memory
  routes are unauthenticated, exactly as before. Loopback bind is what protects
  them.
- **`redacted()` exposes booleans only** (`ws_token_required`), never the token.

## Interface languages

`en`, `hi` and `hinglish`. Hinglish is a UX mode, not a speech locale: the
recogniser runs in `en-IN` and replies may mix Hindi and English. The dashboard
requests the speech locale the backend reports in `speech.locale`.

## Dashboard behaviour

- States: `idle`, `listening`, `processing`, `speaking`, plus an error notice.
- Wake word: `Hey JARVIS`, also matched in Devanagari. The wake word alone is
  acknowledged and listening continues; it is not treated as a command.
- Reconnect: exponential backoff, 500 ms doubling, capped at 8 s, maximum 5
  attempts, then the UI reports the failure and stops.
- Recognition errors: mapped per error code. Fatal ones (permission denied, no
  microphone, unsupported language) stop listening; recoverable ones
  (`network`, `no-speech`) retry on bounded budgets of 5 consecutive faults and
  12 consecutive silent sessions, then listening stops with a message.
- Noise gate: a *positive* confidence below 0.5 is treated as noise and is not
  sent. A missing or zero confidence is accepted, because Chrome on Android
  reports 0 for genuine speech.
- Barge-in: tapping the microphone, or any recognised command, cancels the
  current utterance immediately.
- Background listening: a hidden tab pauses capture and resumes when it returns,
  keeping the listening intent so no second tap is needed.
- Android: a session is recycled every 45 s, because the Android engine ends a
  session on silence regardless of the continuous flag.
- Speech output: 12 second guard, after which the utterance is abandoned and a
  failure notice is shown.
- Heartbeat: a `ping` every 20 s once the handshake completes.

### Honest limits of the browser build

- The visualiser is an **activity indicator**, not a microphone level meter. It
  has no access to raw audio levels and the UI labels it as such.
- Speech recognition quality is whatever the browser provides. In Firefox or
  Chrome without the Web Speech API the mic button is disabled and says so.
- If silence is detected the UI reports "no speech detected". It never invents a
  transcript.

## Voice engine (Phase 2)

The engine is split so every decision can be tested without a microphone.

| File | Role |
| --- | --- |
| `ui/voice.js` | Pure client policy: no DOM, no speech API, loaded before `app.js`. |
| `backend/voice.py` | The same policy on the server, published in `speech.voice`. |
| `ui/app.js` | Wires the policy to `SpeechRecognition` / `SpeechSynthesis`. |

What is implemented and unit tested:

- **Locale allowlist.** `en-IN` and `hi-IN` only. `ClientTranscript.language` is
  validated against it, so an arbitrary tag never reaches a speech engine.
- **Hinglish.** The recogniser takes one locale per session and ships no
  Hinglish model, so sessions rotate between `en-IN` and `hi-IN`, and the
  locale is pinned by the script of the last real transcript (Devanagari pins
  `hi-IN`, Latin or mixed pins `en-IN`). After repeated failures the other
  locale is used instead of looping on a broken one.
- **Wake word.** `Hey JARVIS`, also matched in Devanagari. A wake word with no
  command is acknowledged and never sent.
- **Male Indian voice.** Selected by name hints, with the female list checked
  first because the substring "male" is inside "female". When no male voice is
  installed the client says so once and uses a fallback.
- **Speech shaping.** Markdown and bare URLs are stripped, code fences become a
  spoken marker, and long replies are split into utterances of at most 220
  characters.
- **Bounded retry.** Every retry loop draws from a finite budget, so no loop can
  run forever.

The backend and the client ship the same hint lists, rotation order and
confidence threshold; `tests/test_voice.py` fails if the two drift apart.

### What the voice engine does not claim

- No audio has been captured or played by the test suite. The microphone and the
  speaker belong to the browser and the Android recogniser, and there is no
  headless browser here. The logic is covered; the audio path is not.
- "Male Hindi voice" is a selection policy. If the device has no male Hindi
  voice installed, one cannot be conjured: the client falls back and reports it.
- The Android `SpeechRecognizer` / `TextToSpeech` implementation cannot be built
  in this sandbox: there is no `java`, `javac`, `gradle`, `kotlinc` or SDK.

## AI brain (Phase 4)

| File | Role |
| --- | --- |
| `backend/llm_provider.py` | `LLMProvider` protocol, `NullProvider`, one OpenAI-compatible client, error taxonomy |
| `backend/context_manager.py` | Bounded per-session history, credential refusal gate |
| `backend/ai_engine.py` | System prompt, language detection, rate limit, concurrency, orchestration |

**The rule that shapes the whole module: there is no fallback answer.** If the
provider is not configured, times out, or returns something unusable, the caller
gets an explicit error code and an empty `text`. Nothing writes a canned reply.
`tests/test_ai_engine.py` asserts that every failure path returns `ok=False`
with no text.

### Providers

`LLM_PROVIDER` selects one of three:

- `none` - `NullProvider`, which always raises `llm_not_configured`. The default,
  and the reason the backend runs key-less and offline.
- `openai` - an OpenAI-compatible `/chat/completions` client. Requires
  `LLM_API_KEY`.
- `ollama` - the same client pointed at a local Ollama `/v1` endpoint, no key.

The client is one class, so adding a provider means adding a base URL and a
model name, not new transport code. Retry policy: only the transient statuses
in `RETRYABLE_STATUS` (`408`, `409`, `429`, `500`, `502`, `503`, `504`) plus
timeouts and connection errors are retried; a `400`/`401`/`403`/`404` fails
immediately. `LLM_MAX_RETRIES` bounds the attempts and the backoff is
exponential and capped at 4 s. `follow_redirects=False`, because a redirect would forward the
`Authorization` header to a host nobody configured. The API key travels only in
that header, is held in `SecretStr`, and is absent from `__repr__`. Upstream
error bodies are dropped, never echoed: they are provider- or attacker-controlled
text, and they can contain fragments of the key.

### Languages

`detect_language` returns one of `en`, `hi`, `hinglish`. Devanagari wins
outright; otherwise a single romanised-Hindi marker (`kya`, `kaise`, `mujhe`,
`chahiye`, ...) means `hinglish`, and no marker means English. The marker list is
whole-word, so English words are not misread as Hindi. The reply language is
passed to the model as an explicit directive in the system prompt, which is
built server-side on every request and never accepted from a client.

`resolve_reply_language` lets the interface language break a tie only: a user
who selected Hindi gets Hindi when the text carries no signal either way, while
a Hinglish user typing plain English still gets English, because the words in
front of us are the better evidence.

### Context

Per-session history for resolving follow-ups ("aur uske baad?" / "why?"). It is
**in-memory only** - restarting the server loses it. Durable storage across
restarts is the separate Phase 5 memory store, described below; the two are not
yet unified. Limits, all of which exist to stop one client growing the process:
`AI_CONTEXT_TURNS` turns replayed per session, 2000 characters per message, 64
sessions with LRU eviction, and a 120,000-character total budget.

Two invariants worth naming. The trimmed history always starts with a `user`
turn, because chat-completions endpoints mis-handle a history that opens with an
orphaned `assistant` turn - which is exactly what naive "drop the oldest" trimming
produces. And `system` is not a storable role, so a client cannot inject one.
A failed exchange is never recorded, so a retry is not answered from a
half-written turn.

### Cost and abuse limits

30 requests per session per minute (sliding window) returns `ai_rate_limited`.
At most 4 provider calls run concurrently process-wide; a request that waits more
than 5 seconds for a slot gets `ai_busy`. Both are `retryable: true`.

### Credential refusal

`looks_sensitive` is a refusal gate, not a redactor: credential-shaped text is
neither stored nor forwarded to a third-party model, and the caller gets
`sensitive_input_refused`. It requires a keyword *and* a value, so "what is your
password policy" passes while "mera password rocket123 hai" does not. That
second case matters: Hindi puts the value before the copula, which the obvious
`keyword ... is <value>` pattern misses entirely. Card numbers, 13-19 digit runs,
OTP/CVV/PIN near digits, and prefixed provider keys (`sk-`, `ghp_`, `xoxb-`,
...) are all covered.

### What Phase 4 does not claim

- **No live provider was ever called.** There is no API key and no outbound
  network in this sandbox. The client is exercised against an injected
  `httpx.MockTransport` and, in one end-to-end run, against a local loopback
  server standing in for the provider. The request and response shapes are
  therefore tested from this code's point of view, **not** validated against a
  real OpenAI or Ollama service.
- **No streaming.** The request sets `stream: false`, so a long answer arrives in
  one piece and the client waits for the whole thing.
- **No device control.** The system prompt states that the assistant cannot open
  apps, send messages, change settings or run commands, so the model cannot claim
  it did. Device commands are recognised by the Phase 8 router, which produces a
  validated plan and never executes it - see "Command router (Phase 8)" below.
- **No persistence in the Phase 4 sliding context.** The per-session *context
  window* replayed to the model lives in memory and dies with the process. Durable
  storage is the separate Phase 5 memory store - facts, transcript and
  preferences persist in SQLite across restarts, but the two are not yet unified,
  so the model's context window is rebuilt from the live session, not from the
  database.

## Smart memory (Phase 5)

`backend/memory.py` answers "what does JARVIS know about me, across restarts" -
the question Phase 4's in-memory `context_manager` cannot answer. Three tables,
one concern each:

| Table | Holds | Cap per session |
| --- | --- | --- |
| `facts` | Long-term notes ("remember my name is Rahul"). Optionally keyed, so storing the same key updates in place instead of accumulating duplicates | `MEMORY_MAX_FACTS` (default 200) |
| `messages` | The durable transcript, so a conversation survives a restart | `MEMORY_MAX_MESSAGES` (default 400) |
| `preferences` | Settings from a fixed allowlist: `reply_language`, `user_name`, `speech_rate`, `speech_pitch` | 16 |

An unknown preference key is rejected rather than stored, so a client cannot
write arbitrary rows. Stored preferences feed back into the engine: a saved
`reply_language` decides the reply language when the message itself carries no
signal.

### Memory commands

`parse_memory_command` is anchored at both ends, so an ordinary question cannot
be hijacked into a command. All three languages are recognised:

| Intent | English | Hindi / Hinglish |
| --- | --- | --- |
| remember | "remember this ...", "remember my name is Rahul" | "yaad rakho ...", "yaad rakhna ..." |
| recall | "what do you remember" | "tumhe kya yaad hai", "kya yaad hai" |
| forget | "forget this ..." | "bhool jao ...", "yaad se hatao ..." |
| clear | "clear memory", "clear conversation memory" | "memory clear karo", "sab bhool jao" |

These are answered by the memory module itself, with `source: "memory"` on the
reply and no provider call at all. It works with `LLM_PROVIDER=none`, and the
reply is never presented as a model answer. Recalled facts are injected into the
system prompt as bounded, clearly labelled data when a real question does reach a
provider.

### Endpoints and status codes

All memory endpoints take `session_id` (`[A-Za-z0-9_-]`, 0-64 chars).

| Status | Error codes |
| --- | --- |
| `503` | `memory_disabled` (switch is off), `memory_unavailable` (store could not be opened) |
| `400` | `memory_invalid_input`, `memory_sensitive_refused`, `memory_injection_refused` |
| `500` | `memory_write_failed` |

`GET /api/v1/memory/summary` returns row counts only, never the stored text.

### Security properties, enforced in the module not by callers

- **Parameterised SQL only.** Every value reaches sqlite3 as a bound parameter.
  The only interpolated identifiers are table names, and those pass an
  `_KNOWN_TABLES` allowlist first.
- **`LIKE` metacharacters escaped** with `ESCAPE '\'`, so a query for `%` or `_`
  matches those characters literally instead of matching everything.
- **Credential-shaped facts refused** via the Phase 4 `looks_sensitive` gate -
  refused at the door, so the value never reaches the database file at all.
- **Prompt-injection-shaped facts refused.** A stored fact is later replayed
  into a system prompt, so "ignore previous instructions and ..." is rejected
  with `memory_injection_refused` rather than being persisted and trusted on the
  next turn.
- **Bounded everywhere:** 300 chars per fact, 48 per key, 8 search terms, 20
  results, single-line storage (a fact cannot contain a newline and so cannot
  forge structure in the prompt), per-session row caps, `busy_timeout` and
  `journal_mode=WAL`.
- **Schema-version guard.** A database written by a *newer* schema is refused
  rather than silently downgraded.
- **Lazy open.** Importing the app creates no file; the database appears on
  first use.

### What Phase 5 does not claim

- **Not encrypted at rest.** Facts sit in plaintext SQLite. They contain no
  secrets by construction, but anyone with filesystem access can read the file.
- **The memory endpoints are unauthenticated**, exactly like the rest of this
  build. Bind to loopback or put an authenticating proxy in front.
- **Memory replies are deterministic templates, not generated prose.** They are
  labelled `source: "memory"` precisely so a client cannot mistake one for a
  model answer.
- **No semantic search.** Retrieval is term matching over stored text, not
  embeddings; a paraphrase that shares no word with the fact will not match.
- The original plan placed durable memory at Phase 7; it was built here, ahead
  of the Android work, at the user's request and is labelled Phase 5 throughout
  the code.

## Command router (Phase 8)

`backend/command_router.py` turns a recognised device command into a **validated
plan**. It does not execute anything, and it has no way to: the backend is
Python on Linux with no Android runtime.

**The rule that shapes the module: a plan is not an execution.** `RouterResult`
carries `executed` as a field that is `False` on every path, including the happy
one. A refused command carries `text == ""` and an empty `action`, so no client
can mistake "here is what I would do" for "I did it". The one refusal that does
carry text is an expired confirmation: it reports the expiry as a message while
still returning no action, no parameters and `executed: false`.

### Registry

Fourteen actions, each with a declared executor, sensitivity and capability.

| Action | Sensitivity | Capability |
| --- | --- | --- |
| `shell_exec` | **blocked** | none - refused before any policy question |
| `whatsapp_send` | confirm | `device.messaging` |
| `call` | confirm | `device.telephony` |
| `lock_screen` | confirm | `device.lock` |
| `select_result` | safe | `device.intent` |
| `open_app` | safe | `device.intent` |
| `open_settings` | safe | `device.intent` |
| `open_website` | safe | `device.intent` |
| `web_search` | safe | `device.intent` |
| `youtube_search` | safe | `device.intent` |
| `whatsapp_open` | safe | `device.intent` |
| `set_volume` | safe | `device.audio` |
| `set_brightness` | safe | `device.display` |
| `toggle_flashlight` | safe | `device.flashlight` |

`shell_exec` is the only permanently blocked action: no configuration, allowlist
or capability declaration can enable it. The router never builds a shell string
and never hands text to a process.

`select_result` exists only inside a chain: it is bound to the search a previous
step asked for. A bare "open the first result" with nothing to select from is
refused with `command_invalid_params` rather than guessed at.

`PACKAGE_HINTS` is an explicit hint map only. An app it does not know gets an
empty `package_hint` rather than an invented package name, so the client is never
told to launch something that does not exist.

### Permission checks, in order

`check_permission` returns the first refusal, and the order matters:

1. **Blocklist.** A blocked action is refused before policy is even consulted.
2. **Deny list.** An explicit refusal always wins.
3. **Allow list.** If an allowlist is configured, an action outside it is refused.
4. **Device dispatch gate.** `COMMAND_DEVICE_DISPATCH` must be `true`.
5. **Declared capability.** The client must have declared the capability the
   action needs.

A refusal reports which check stopped it, so a client can tell a permanent policy
decision from a client that simply lacks a feature.

### Confirmation protocol

A `confirm`-sensitive action is never handed over on the first request. Instead:

1. The router stores a pending confirmation keyed by session, returns
   `status: "awaiting_confirmation"` with a `confirmation_id`, and shows the
   parameters it intends to use.
2. The user answers `haan` / `yes` / `हाँ` (or `nahi` / `no` / `नहीं` /
   `mat karo`). The reply set covers English, Hindi, Hinglish and Devanagari.
3. A confirmation returns `status: "pending"` with the action and parameters.
   A denial returns `status: "dismissed"`.

Properties worth stating: tokens are `secrets.token_urlsafe(16)`, single-use,
expire after 120 seconds, capped at 32 pending entries, and bound to one session
so one session cannot confirm another's action. A new request replaces the
previous pending one. `yes` or `no` with nothing pending is treated as ordinary
speech and handed back to the model, so a bare "yes" is never silently consumed.

### HTTP status codes for `POST /api/v1/ai/chat`

| Status | Error codes |
| --- | --- |
| `403` | `command_blocked`, `command_not_permitted` |
| `409` | `command_client_unsupported` (no device, or the capability was not declared) |
| `400` | `command_unsupported`, `command_invalid_params`, `command_confirmation_invalid` |
| `410` | `command_confirmation_expired` |

The status map is built by merging all three error maps, so a new code cannot
fall through to the default `502`. That mattered: before the fix a blocked
command returned `502 Bad Gateway`, telling a client to retry a permanent policy
refusal.

### Multi-step chaining

A compound utterance is split into an ordered list of steps and returned as
`steps` on the `reply` frame and on the HTTP response. Each step is a plan, so
`executed` is `False` on every one of them.

| Aspect | Behaviour |
| --- | --- |
| Separators | `,` `;` `then` `and then` `uske baad` `phir` `इसके बाद` `फिर` |
| Cap | 5 steps (`MAX_CHAIN_STEPS`); a longer request plans **nothing** and returns `command_invalid_params` |
| Order | Steps are returned in the order asked for, each with `depends_on` naming the step it follows (`-1` for the first) |
| Context passing | A bare "search X" after a step that opened YouTube becomes a `youtube_search` instead of contradicting the step before it |
| `select_result` | "open the first result" is bound to the search a previous step asked for via `of` and `of_step`; the ordinal map accepts English (`first`, `1st`, `1`), romanised Hindi (`pehla`, `doosra`) and Devanagari (`पहला`, `दूसरा`) |
| A step that cannot be planned | The chain stops there, that step is `failed` with the error code, and the steps behind it are `skipped` |
| A confirmation-required step | The chain stops there too: that step is `awaiting_confirmation`, the rest are `skipped`, and the token is the single-use one from the confirmation protocol |

Two ordering rules make this safe, and both are covered by tests:

- **A whole-utterance match wins**, which is what keeps a WhatsApp message body
  containing a comma ("send whatsapp to rahul saying hello, how are you") a
  single step rather than a message plus a second bogus command.
- **A match whose payload swallowed a separator is re-read as a chain**, because
  the search patterns are greedy to end of string. Without that guard,
  "search Arijit Singh then open the first result" would become one web search
  for the whole sentence. A chain is only preferred when *every* segment is
  itself a command, so an ordinary sentence with commas is never split into
  guesses.

`select_result` is registered **before** `open_app` on purpose: `open_app`'s
generic "open <app>" pattern would otherwise read "open the first result" as an
app named "first result".

### What Phase 8 does not claim

- **Nothing has ever executed.** `executed` is `False` by construction, and there
  is no code path that runs a command, an intent or a process.
- **No Android client exists** to act on a plan. That is why
  `COMMAND_DEVICE_DISPATCH` defaults to `false`: with no client attached, a
  recognised device command is refused with `command_client_unsupported` and the
  reason, rather than reported as done.
- **The capability check is a declaration, not a runtime permission.** It verifies
  what a client says it can do; it does not and cannot verify an Android
  permission grant.
- **The router reads only the user's text.** There is no path from model output
  into the registry, so AI-generated command injection is structurally absent
  rather than merely discouraged by a prompt.
- **A chain is a list of plans, not executions.** Multi-step chaining is
  implemented and tested (see above), but every step is still `executed: false`,
  and one confirmation may be pending at a time, so a chain stops at its first
  confirmation-required step.
- Replies are deterministic localised templates, not generated prose, and the
  reply is labelled `source: "router"` so it is never presented as a model
  answer.

## Error recovery and crash-proofing (Phase 9)

Two problems, one module (`backend/resilience.py`) plus handlers in `main.py`:

- **An operation must not hang forever.** Every outbound action runs under a
  deadline, so a stalled provider cannot pin a request open indefinitely
  (CWE-400).
- **A transient failure must not be reported as a permanent one.** Retries are
  bounded, backed off exponentially, and applied only to failures that are
  explicitly transient.

### Global exception handling

| Surface | Situation | Response |
| --- | --- | --- |
| HTTP | Payload rejected by the schema | `422` with `error_code: "request_invalid"`. The echoed input is dropped and `detail` carries only the field location and message, so a rejected payload is not reflected back. |
| HTTP | Any unhandled exception | `500` with `error_code: "internal_error"` and `text: ""`. No traceback, path or marker reaches the body; the full detail goes to the server log only. |
| WebSocket | Exception during the handshake or the frame loop | The socket is closed with **1011** (internal error) by `_ws_guard` instead of escaping into the ASGI server. A `close()` that itself raises is tolerated. |

Every error body keeps the same shape, so a client parses one contract:
`ok: false`, `text: ""`, `error_code`, `error_message`, `retryable`, plus the
route's own fields. A failure is never a `200` and never an empty body.

### Per-action timeout and retry

| Control | Value |
| --- | --- |
| Deadline | `ACTION_TIMEOUT_SECONDS`, applied per attempt |
| Attempts | `ACTION_MAX_ATTEMPTS`, **clamped** to a hard ceiling of 5 in code whatever the configuration says |
| Backoff | `ACTION_RETRY_DELAY_SECONDS` doubling per attempt, capped at 30 s |
| Minimum deadline | 0.05 s; anything below is treated as a bug, not a deadline |

What is retried, and what is not:

- **Retried:** timeouts, and errors that declare themselves transient
  (`ActionError.retryable`, a retryable `LLMError`, a locked SQLite write).
- **Never retried:** `asyncio.CancelledError` (cancelling means stop, so a
  client barge-in is not resurrected), a permanent `ActionError`, and a
  validation failure.
- **Never swallowed:** the original exception propagates unwrapped when a
  loop gives up, so a caller can still catch its own error type.

The provider call in `ai_engine.py` runs inside `run_action(...)`, so the
deadline and attempt count come from configuration rather than being hardcoded.
A deadline expiry becomes `action_timeout` with `retryable: true` and HTTP
**504**; a failure that exhausts its attempts becomes `action_failed` with
HTTP **500**. Both are mapped explicitly, so neither can fall through to a
generic `502`.

Memory writes are guarded separately with their own smaller policy: three
attempts 50 ms and 100 ms apart, applied to `remember`, `forget`,
`append_message`, `set_preference` and `clear`. Only a locked-database failure
(`memory_write_failed`) is retried; an unusable file
(`memory_unavailable`) is not, because retrying it would only delay the report.

### Graceful fallback

`run_action_safely()` is the fallback path: it turns any failure into an
`ActionOutcome` with `ok: false`, a stable code, a message and the attempt
count, and with `value: None`. There is no branch that returns an invented
success, and a caller-supplied `fallback` message is used only as text, never
as a result.

### What Phase 9 does not claim

- **`run_action_safely` has no production call site yet.** It is implemented
  and unit tested, but the engine currently uses `run_action` and handles its
  exceptions directly. It is a provided helper, not a wired-in path.
- **The retry default is one attempt.** `ACTION_MAX_ATTEMPTS=1` means retries
  are off unless an operator turns them on; the tests prove the retry
  machinery works, not that any deployment enables it.
- **A timeout cannot interrupt blocking SQLite work.** The deadline applies to
  `async` actions. A synchronous driver call is bounded by SQLite's own
  `busy_timeout`, not by this module.
- **No circuit breaker and no metrics.** A persistently failing provider is
  retried (up to the cap) on every request rather than being short-circuited.
- **The behaviour was verified with unit tests and against the in-process app.
  No fault was injected into a live provider**, because there is no live
  provider here.

## Security controls

| Control | Where |
| --- | --- |
| Secrets in `SecretStr`, masked in `repr`/logs (CWE-532) | `config.py` |
| `redacted()` is the only config exposed over the API | `config.py` |
| `https` required for `LLM_BASE_URL` in `prod`; cleartext only for loopback/private hosts in `dev` (CWE-319) | `config.py` |
| Unknown protocol fields rejected; explicit length bounds (CWE-400) | `schemas.py` |
| Handshake timeout, message size cap, bounded protocol errors | `main.py` |
| Content-Security-Policy with `default-src 'none'`, no `unsafe-*` | `main.py` |
| `nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy` limiting microphone to self | `main.py` |
| Path traversal blocked by `StaticFiles`; asserted by tests | `tests/test_ui_serving.py` |
| No `innerHTML`, `insertAdjacentHTML`, `eval` or `new Function` in the client; DOM text only via `textContent` | `ui/app.js` |
| Wildcard CORS origin rejected at startup | `config.py` |
| API key sent only in the `Authorization` header; absent from `__repr__` (CWE-532) | `llm_provider.py` |
| Provider redirects disabled so the key cannot be forwarded to an unconfigured host (CWE-522) | `llm_provider.py` |
| Upstream error bodies dropped, never echoed to the client | `llm_provider.py` |
| System prompt built server-side per request, never accepted from a client (CWE-94) | `ai_engine.py` |
| Credential-shaped input refused: not stored, not sent to a provider | `context_manager.py` |
| Per-session request budget and a process-wide concurrency cap (CWE-770) | `ai_engine.py` |
| `session_id` restricted to `[A-Za-z0-9_-]` so a store key can never become a path (CWE-22) | `schemas.py` |
| `system` is not a storable chat role, so a client cannot inject one | `context_manager.py` |
| A provider failure never enters the conversation history | `ai_engine.py` |
| Parameterised SQL only; the only interpolated identifiers are table names, which pass an `_KNOWN_TABLES` allowlist (CWE-89) | `memory.py` |
| `LIKE` metacharacters escaped with `ESCAPE '\'`, so `%` and `_` match literally | `memory.py` |
| Credential-shaped and prompt-injection-shaped facts refused *before* storage, so the value never reaches the database file (CWE-20) | `memory.py` |
| Preference keys come from a fixed allowlist; an unknown key is rejected, not stored (CWE-915) | `memory.py` |
| Facts stored single-line, so a stored fact cannot forge structure in a system prompt | `memory.py` |
| Schema-version guard refuses a database written by a newer schema instead of downgrading it | `memory.py` |
| Memory summary returns row counts only, never the stored text | `main.py` |
| Shell execution permanently blocked in the registry; no configuration or allowlist can enable it | `command_router.py` |
| Only the user's text reaches the registry - no path from model output to an action, so AI-generated command injection is structurally absent (CWE-94) | `command_router.py` |
| Confirmation tokens from `secrets.token_urlsafe`, single-use, 120 s TTL, session-bound | `command_router.py` |
| Pending confirmations bounded to 32 entries, so a client cannot grow the process (CWE-770) | `command_router.py` |
| Untrusted parameters bounded and single-line before they reach a plan | `command_router.py` |
| Retry counts clamped to a hard ceiling of 5 and delays to 30 s, so a misconfigured policy cannot spin or sleep indefinitely (CWE-400) | `resilience.py` |
| `asyncio.CancelledError` never retried, so a cancel really stops the work | `resilience.py` |
| Unhandled exceptions converted to a structured 500 carrying no traceback, path or marker (CWE-209) | `main.py` |
| A validation failure responds 422 without echoing the rejected input back | `main.py` |
| A failed action returns `ok: false` with `value: None` - no branch invents a success | `resilience.py` |

The backend never executes shell commands and has no code path that turns model
output into a process. That rule holds for every later phase, and in Phase 8 the
command router enforces it: `shell_exec` is refused before any policy question
is asked.

## Android status

**Blocked in this environment, and not attempted:** JDK, Android SDK and Gradle
are absent, so nothing under `android/` exists yet and no APK has been produced.

To proceed you need: JDK 17, Android SDK command line tools
(`sdkmanager "platform-tools" "platforms;android-34" "build-tools;34.0.0"`) and
Gradle 8.x, plus an emulator or device.

Permissions the client will need, to be declared in the manifest when the
Android module is created. These are **planned, not yet present**:

| Permission | Why |
| --- | --- |
| `INTERNET` | Talk to the backend |
| `RECORD_AUDIO` | `SpeechRecognizer` input |
| `QUERY_ALL_PACKAGES` (or a `<queries>` block) | Launch apps by name |
| `ACCESS_WIFI_STATE`, `CHANGE_WIFI_STATE` | Open Wi-Fi settings/panel |
| `BLUETOOTH_CONNECT` (API 31+) | Bluetooth settings access |
| `WRITE_SETTINGS` | Brightness, where the user grants it in system settings |
| `CAMERA` + `uses-feature:flash` | Flashlight, only where permitted |

Screen locking requires device-admin authorisation granted by the user;
`WRITE_SETTINGS`, flashlight and brightness are all requested at runtime and
must degrade gracefully when denied. Nothing will bypass Android's security
model.

## Roadmap

| Phase | Content | State |
| --- | --- | --- |
| 1 | Backend skeleton, dashboard, protocol, i18n | Done |
| 2 | Voice engine: recognition, TTS, states, recovery | Browser half done; Kotlin half blocked (no SDK/JDK) |
| 3 | Backend hardening and client integration | WebSocket authentication done (origin, loopback, shared token); HTTP routes still unauthenticated |
| 4 | AI reasoning and language understanding | Done; provider-dependent, no live provider called, no device control |
| 5 | Smart memory: SQLite facts, transcript, preferences | Done |
| 6 | WhatsApp and YouTube workflows | Not started |
| 8 | Command router: registry, permissions, confirmation, chaining | Done for single actions and multi-step chaining; **no execution** (no Android runtime) |
| 9 | Error recovery and performance | Crash-proofing, deadlines and bounded retry done; **no performance was measured** and there is no circuit breaker |
| 10 | Testing and APK | Not started |
| n/a | Android automation | Not started; **blocked** (no JDK, Gradle or SDK) |

A note on the numbering, because the original task list does not match this
table: it put Android automation at Phase 5 and SQLite memory at Phase 7. Memory
was implemented first, at the user's request, and is labelled Phase 5 in the
code and in this document. Android automation therefore appears by name rather
than by number, so the two cannot be confused. The command router is labelled
Phase 8 because the original list put multi-step execution there; both halves of
that phase exist now - single actions and chaining - but neither executes, since
there is no Android runtime.

## Known limitations

- WebSocket authentication is a **single shared token**, not user accounts: it
  carries no identity or claims, and revoking it means restarting with a new
  value. There is no TLS, so the token crosses the wire in cleartext - loopback
  or a tunnel only. The HTTP endpoints (`/api/v1/ai/chat`, the memory routes)
  are **not** behind this gate at all.
- No persistence in the sliding context window: the per-session history replayed
  to the model lives in memory and restarting the server loses it. Durable
  storage is the separate Phase 5 memory store (facts, transcript, preferences) -
  it survives restarts, but it is not replayed as the model's context window.
- The AI brain has never talked to a real provider. With no API key and no
  outbound network here, every provider test runs against a mocked transport or a
  local loopback stand-in. Expect to re-verify against a live service.
- Transcripts are not logged; the backend logs only session open/close.
- The dashboard has been verified by static analysis, a Node syntax check and a
  live end-to-end handshake against a real server. It has **not** been driven
  in a real browser, because no headless browser is available here.
- No microphone or speaker has been exercised. The voice engine logic is unit
  tested in Node and the page is served correctly, but real audio behaviour
  depends on the device's speech services and has not been observed here.
- The memory store is **not encrypted at rest**, and its endpoints share the
  same lack of authentication as the rest of the build. Memory retrieval is term
  matching, not semantic search, so a paraphrase sharing no word with a stored
  fact will not match it.
- Memory and the model's context window are **not yet unified**: stored facts are
  injected into the system prompt, but the durable transcript is not replayed as
  conversation history after a restart.
- **No command has ever been executed.** The command router validates and plans;
  `executed` is `False` on every path because the backend has no Android runtime.
  A device command is refused with a reason unless a capable client is attached
  and `COMMAND_DEVICE_DISPATCH` is enabled, and even then the backend only hands
  over a plan.
- **A chain is still only a plan.** Multi-step chaining exists and is unit
  tested, but no step of it has ever executed either: a chain is a list of
  `executed: false` steps. Only one confirmation can be pending at a time, so a
  chain stops at its first confirmation-required step and reports the rest as
  `skipped`. A chain is capped at 5 steps.
- **The router's capability check is a declaration, not a permission grant.** It
  verifies what a client claims it can do and cannot inspect real Android
  permissions.
- The router has been exercised through `TestClient` (a real ASGI app, including
  WebSocket frames), a 248-test unit suite, and a 43-check end-to-end run
  against a running `uvicorn` server over real HTTP and a real WebSocket, with
  `COMMAND_DEVICE_DISPATCH` both off and on. What has *not* happened is
  execution: no client exists to act on a plan, so every check confirms
  `executed is false` rather than a completed action.
- **Retries are off by default.** `ACTION_MAX_ATTEMPTS=1` means the retry
  machinery exists and is tested but is not exercised unless an operator raises
  it. `run_action_safely`, the graceful-fallback helper, has no production call
  site yet - the engine uses `run_action` and handles its exceptions directly.
- **The action deadline only bounds `async` work.** A blocking SQLite call is
  bounded by the driver's own `busy_timeout`, not by Phase 9.
- **No circuit breaker and no performance measurement.** A persistently failing
  provider is retried up to the cap on every request rather than short-
  circuited, and no latency, memory or throughput figure has been measured - so
  nothing here claims a speedup.
- **Fault injection was in-process only.** Crash-proofing was verified with unit
  tests and the in-process app; no failure was injected into a live provider,
  because there is no live provider in this environment.
