"""Tests for the automatic HTTP fallback in ``ui/app.js``.

``ui/app.js`` is a browser IIFE, so these tests read the source and assert the
properties that matter for security and for the fallback contract:

1. The fallback talks only to the same origin, over the documented ``/api/...``
   routes, and sends the access token in an ``Authorization`` header rather than
   in a URL (so it never lands in an access log).
2. The token keeps the documented resolution order and the documented default.
3. The fallback is a *fallback*: the WebSocket stays primary, the HTTP path is
   only entered after the socket fails, and it stands down when a ``ready``
   frame arrives so a message is never delivered twice.
4. Reply text from the HTTP path is still inserted as text, never as markup, and
   error bodies are reported with the backend's stable code.
"""

from __future__ import annotations

import re

from backend.main import UI_DIR

SOURCE = (UI_DIR / "app.js").read_text(encoding="utf-8")


def _strip_comments(source: str) -> str:
    stripped = re.sub(r"/\*.*?\*/", "", source, flags=re.S)
    return re.sub(r"//[^\n]*", "", stripped)


CODE = _strip_comments(SOURCE)


# --------------------------------------------------------------------------- #
# Routes and token handling
# --------------------------------------------------------------------------- #
def test_fallback_uses_the_same_origin_api_routes() -> None:
    assert 'HEALTH_PATH = "/api/health"' in SOURCE
    assert 'CHAT_PATH = "/api/v1/ai/chat"' in SOURCE
    assert 'CONFIG_PATH = "/api/v1/config"' in SOURCE


def test_default_access_token_is_the_documented_public_value() -> None:
    assert 'DEFAULT_ACCESS_TOKEN = "jarvis1234"' in SOURCE


def test_token_resolution_order_is_url_then_storage_then_default() -> None:
    body = re.search(r"function accessToken\(\) \{(.*?)\n  \}", CODE, re.S)
    assert body is not None, "accessToken() not found"
    text = body.group(1)
    url_at = text.find("URLSearchParams")
    storage_at = text.find("storage.read")
    default_at = text.find("DEFAULT_ACCESS_TOKEN")
    assert -1 not in (url_at, storage_at, default_at), "token sources missing"
    assert url_at < storage_at < default_at, "token resolution order changed"


def test_http_token_is_sent_as_a_header_not_a_query_parameter() -> None:
    """Only the WebSocket handshake may put the token in a URL."""
    headers = re.search(r"function apiHeaders\(.*?\n  \}", CODE, re.S)
    assert headers is not None, "apiHeaders() not found"
    assert 'Authorization = "Bearer " + token' in headers.group(0)

    # No HTTP request may append the token to the path.
    for path in ("HEALTH_PATH", "CHAT_PATH", "CONFIG_PATH"):
        for match in re.finditer(re.escape(path) + r"\s*\+", CODE):
            raise AssertionError(f"{path} is concatenated, which risks a token in the URL")
        for match in re.finditer(re.escape(path) + r"\s*\+\s*\"\?token", CODE):
            raise AssertionError(f"{path} puts the token in the query string")


def test_requests_are_same_origin_only() -> None:
    """A remote base URL would break ``connect-src 'self'`` and leak the token."""
    fetch_calls = re.findall(r"window\.fetch\(([^,]+),", CODE)
    assert fetch_calls, "expected the client to call window.fetch"
    for argument in fetch_calls:
        assert argument.strip() in {"path", "path "}, f"fetch target is not a local path: {argument}"


# --------------------------------------------------------------------------- #
# Fallback contract
# --------------------------------------------------------------------------- #
def test_the_socket_stays_primary_and_stands_the_fallback_down() -> None:
    ready = re.search(r'if \(frame\.type === "ready"\) \{(.*?)\n      \}', CODE, re.S)
    assert ready is not None, "ready frame handler not found"
    assert "HttpFallback.standDown()" in ready.group(1)

    # A live socket wins: the fallback is only consulted when send() fails.
    send_transcript = re.search(
        r"sendTranscript: function \(text, language\) \{(.*?)\n      \}", CODE, re.S
    )
    assert send_transcript is not None, "sendTranscript() not found"
    body = send_transcript.group(1)
    assert body.index("var sent = send(") < body.index("HttpFallback.deliver(")


def test_a_refused_handshake_does_not_fall_back_to_http() -> None:
    """1008 means the token or origin was rejected: HTTP would be rejected too."""
    close_handler = re.search(r'socket\.addEventListener\("close".*?\n      \}\);', CODE, re.S)
    assert close_handler is not None, "close handler not found"
    text = close_handler.group(0)
    rejected_at = text.index("event.code === 1008")
    activate_at = text.index("HttpFallback.activate(")
    assert rejected_at < activate_at, "HTTP fallback must not run on a refused handshake"
    # The early return keeps the fallback out of the 1008 branch.
    assert "return;" in text[rejected_at:activate_at]


def test_fallback_activates_on_general_socket_failure_and_on_budget_exhaustion() -> None:
    # 1. First close with any other code: try HTTP while the socket retries.
    close_handler = re.search(r'socket\.addEventListener\("close".*?\n      \}\);', CODE, re.S)
    assert close_handler is not None
    assert "HttpFallback.activate(false)" in close_handler.group(0)

    # 2. Retry budget exhausted: the socket gave up, HTTP is the last chance.
    retry = re.search(r"function scheduleRetry\(\) \{(.*?)\n    \}", CODE, re.S)
    assert retry is not None, "scheduleRetry() not found"
    gave_up = retry.group(1)
    assert "notice.reconnectGaveUp" in gave_up
    assert "HttpFallback.activate(false)" in gave_up


def test_manual_reconnect_retries_both_transports() -> None:
    reconnect = re.search(r"reconnect: function \(\) \{(.*?)\n      \},", CODE, re.S)
    assert reconnect is not None, "reconnect() not found"
    body = reconnect.group(1)
    assert "HttpFallback.reset()" in body
    assert "connect()" in body


# --------------------------------------------------------------------------- #
# Online state, replies and failures
# --------------------------------------------------------------------------- #
def test_a_healthy_probe_turns_the_hud_online() -> None:
    activate = re.search(r"function activate\(force\) \{(.*?)\n    \}", CODE, re.S)
    assert activate is not None, "activate() not found"
    body = activate.group(1)
    assert 'body.status !== "ok"' in body, "probe must not trust an arbitrary body"
    assert 'setChip("connection", "on", "telemetry.online")' in body
    assert "llm_configured" in body


def test_failed_probe_reports_offline_instead_of_claiming_a_connection() -> None:
    probe_failed = re.search(r"function probeFailed\(\) \{(.*?)\n    \}", CODE, re.S)
    assert probe_failed is not None, "probeFailed() not found"
    body = probe_failed.group(1)
    assert 'setChip("connection", "off", "telemetry.offline")' in body
    assert "notice.httpUnavailable" in body
    assert "pending = []" in body, "queued messages must not be kept after a failure"


def test_http_replies_are_inserted_as_text_and_errors_use_stable_codes() -> None:
    handler = re.search(r"function handleChatResult\(result\) \{(.*?)\n    \}", CODE, re.S)
    assert handler is not None, "handleChatResult() not found"
    body = handler.group(1)
    assert 'addMessage("jarvis", reply' in body
    assert "Tts.speak(reply)" in body
    assert 'var key = "error." + code' in body
    assert "t(key)" in body
    assert 't("error.unknown")' in body
    # Never render the server's own sentence or a stack trace.
    assert "error_message" not in body
    assert "body.detail" not in body


def test_queued_messages_are_bounded() -> None:
    """A dead backend must not turn the queue into unbounded memory use."""
    assert "MAX_PENDING = 5" in SOURCE
    deliver = re.search(r"deliver: function \(text, language\) \{(.*?)\n      \},", CODE, re.S)
    assert deliver is not None, "deliver() not found"
    assert "pending.length >= MAX_PENDING" in deliver.group(1)


def test_http_requests_are_rate_limited_and_bounded() -> None:
    assert "PROBE_COOLDOWN_MS = 8000" in SOURCE
    assert "HTTP_TIMEOUT_MS = 45000" in SOURCE
    assert "MAX_HTTP_BODY_BYTES" in SOURCE
    fetch_json = re.search(r"function fetchJson\(path, payload\) \{.*?\n  \}", CODE, re.S)
    assert fetch_json is not None, "fetchJson() not found"
    body = fetch_json.group(0)
    assert "AbortController" in body, "a hung request must be cancellable"
    assert "MAX_HTTP_BODY_BYTES" in body, "an oversized reply must be capped"
    assert "settled" in body, "the promise must settle exactly once"


def test_background_socket_retries_do_not_repaint_the_hud() -> None:
    """While HTTP carries the connection the socket must not touch the chip.

    A proxy that refuses the upgrade leaves the socket retrying in the
    background. Those retries must not flip an ONLINE HUD back to "connecting"
    or "offline", or the user loses the connection they actually have.
    """
    retry = re.search(r"function scheduleRetry\(\) \{(.*?)\n    \}", CODE, re.S)
    assert retry is not None, "scheduleRetry() not found"
    body = retry.group(1)
    guard_at = body.index("HttpFallback.isOnline()")
    assert guard_at < body.index('setChip("connection", "warn"'), "retry repaints the chip"
    assert guard_at < body.index('setChip("connection", "off"'), "give-up repaints the chip"
    assert guard_at < body.index("notice.reconnecting"), "retry notice bypasses the guard"

    connect_fn = re.search(r"function connect\(\) \{(.*?)\n      var url = endpoint", CODE, re.S)
    assert connect_fn is not None, "connect() not found"
    before_url = connect_fn.group(1)
    if 'setChip("connection", "warn"' in before_url:
        assert before_url.index("HttpFallback.isOnline()") < before_url.index(
            'setChip("connection", "warn"'
        ), "connect() repaints the chip while HTTP is online"


def test_session_id_is_generated_within_the_server_contract() -> None:
    assert "SESSION_ID_RE = /^[A-Za-z0-9_-]{0,64}$/" in SOURCE
    new_session = re.search(r"function newSessionId\(\) \{(.*?)\n    \}", CODE, re.S)
    assert new_session is not None, "newSessionId() not found"
    body = new_session.group(1)
    assert "getRandomValues" in body, "session ids should not be purely predictable"
    assert 'slice(0, 64)' in body, "the server rejects ids longer than 64 characters"
    # The id is remembered from the server's answer so a thread keeps context.
    handler = re.search(r"function handleChatResult\(result\) \{(.*?)\n    \}", CODE, re.S)
    assert handler is not None
    assert "SESSION_ID_RE.test(body.session_id)" in handler.group(1)
