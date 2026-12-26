"""HTTP + WebSocket contract tests for the Phase 1 backend."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import backend.main as main_module
from backend import PROTOCOL_VERSION
from backend.config import Settings
from backend.main import create_app
from tests.ws_support import AuthedClient, ws_overrides

HELLO = {
    "type": "hello",
    "protocol": PROTOCOL_VERSION,
    "client": {"platform": "android", "app_version": "1.0.0", "device_model": "pixel"},
}


def make_client(**overrides: object) -> TestClient:
    """Build a TestClient with overridable settings (later keys win).

    The realtime gate is cleared explicitly and a test token is presented, so
    these tests stay about the protocol; the gate itself is covered in
    ``tests/test_ws_auth.py``.
    """
    params: dict[str, object] = {
        "_env_file": None,
        "llm_provider": "none",
        **ws_overrides(),
    }
    params.update(overrides)
    return AuthedClient(create_app(Settings(**params)))  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
def test_health() -> None:
    with make_client() as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["protocol"] == PROTOCOL_VERSION
    assert body["llm_configured"] is False
    assert "server_time" in body


def test_config_endpoint_exposes_no_secret() -> None:
    with make_client(llm_provider="openai", llm_api_key="sk-test-LEAKCHECK") as client:
        response = client.get("/api/v1/config")
    assert response.status_code == 200
    blob = json.dumps(response.json())
    assert "sk-test-LEAKCHECK" not in blob
    assert response.json()["llm_configured"] is True
    assert response.json()["speech"]["languages"] == ["en-IN", "hi-IN"]


def test_unknown_route_is_404() -> None:
    with make_client() as client:
        assert client.get("/api/v1/does-not-exist").status_code == 404


# --------------------------------------------------------------------------- #
# WebSocket handshake
# --------------------------------------------------------------------------- #
def test_handshake_returns_ready_frame() -> None:
    with make_client() as client, client.websocket_connect("/ws/v1/jarvis") as ws:
        ws.send_text(json.dumps(HELLO))
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        assert ready["protocol"] == PROTOCOL_VERSION
        assert len(ready["session_id"]) == 32
        assert "health" in ready["capabilities"]
        assert ready["speech"]["language"] == "en-IN"


def test_first_frame_must_be_hello() -> None:
    with make_client() as client, client.websocket_connect("/ws/v1/jarvis") as ws:
        ws.send_text(json.dumps({"type": "ping"}))
        frame = ws.receive_json()
        assert frame["type"] == "error"
        assert frame["code"] == "unexpected_frame"
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()


def test_malformed_json_is_rejected() -> None:
    with make_client() as client, client.websocket_connect("/ws/v1/jarvis") as ws:
        ws.send_text("{not json")
        frame = ws.receive_json()
        assert frame["code"] == "malformed_json"


def test_non_object_frame_is_rejected() -> None:
    with make_client() as client, client.websocket_connect("/ws/v1/jarvis") as ws:
        ws.send_text(json.dumps([1, 2, 3]))
        assert ws.receive_json()["code"] == "malformed_json"


def test_unknown_protocol_version_is_rejected() -> None:
    bad = dict(HELLO, protocol=999)
    with make_client() as client, client.websocket_connect("/ws/v1/jarvis") as ws:
        ws.send_text(json.dumps(bad))
        assert ws.receive_json()["code"] == "invalid_payload"


def test_missing_hello_times_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main_module, "HELLO_TIMEOUT_SECONDS", 0.05)
    with make_client() as client, client.websocket_connect("/ws/v1/jarvis") as ws:
        frame = ws.receive_json()
        assert frame["code"] == "hello_timeout"


# --------------------------------------------------------------------------- #
# Post-handshake behaviour
# --------------------------------------------------------------------------- #
def test_ping_pong() -> None:
    with make_client() as client, client.websocket_connect("/ws/v1/jarvis") as ws:
        ws.send_text(json.dumps(HELLO))
        ws.receive_json()
        ws.send_text(json.dumps({"type": "ping"}))
        assert ws.receive_json() == {"type": "pong"}


def test_transcript_is_never_answered_by_a_fabricated_reply() -> None:
    """With no provider configured the client gets an error, not an answer.

    Phase 4 replaced the ``not_implemented`` placeholder with the AI engine.
    The invariant the old test guarded is unchanged and still asserted here:
    the backend must not emit a ``reply`` frame unless a model really answered.
    """
    with make_client() as client, client.websocket_connect("/ws/v1/jarvis") as ws:
        ws.send_text(json.dumps(HELLO))
        ws.receive_json()
        ws.send_text(
            json.dumps(
                {"type": "transcript", "text": "hey jarvis kya haal hai", "language": "hi-IN"}
            )
        )
        ack = ws.receive_json()
        outcome = ws.receive_json()
        assert ack == {"type": "ack", "of": "transcript"}
        assert outcome["type"] == "error"
        assert outcome["code"] == "llm_not_configured"
        # The failure frame carries no text field at all, so nothing downstream
        # can mistake the error for a model answer.
        assert "text" not in outcome


def test_whitespace_only_transcript_is_rejected() -> None:
    with make_client() as client, client.websocket_connect("/ws/v1/jarvis") as ws:
        ws.send_text(json.dumps(HELLO))
        ws.receive_json()
        ws.send_text(json.dumps({"type": "transcript", "text": "   "}))
        assert ws.receive_json()["code"] == "invalid_payload"


def test_oversized_transcript_is_rejected() -> None:
    with make_client(ws_max_transcript_chars=20) as client, client.websocket_connect(
        "/ws/v1/jarvis"
    ) as ws:
        ws.send_text(json.dumps(HELLO))
        ws.receive_json()
        ws.send_text(json.dumps({"type": "transcript", "text": "a" * 21}))
        assert ws.receive_json()["code"] == "transcript_too_long"


def test_extra_fields_are_refused() -> None:
    with make_client() as client, client.websocket_connect("/ws/v1/jarvis") as ws:
        ws.send_text(json.dumps(HELLO))
        ws.receive_json()
        ws.send_text(json.dumps({"type": "ping", "smuggled": "value"}))
        assert ws.receive_json()["code"] == "invalid_payload"


def test_cancel_is_acknowledged() -> None:
    with make_client() as client, client.websocket_connect("/ws/v1/jarvis") as ws:
        ws.send_text(json.dumps(HELLO))
        ws.receive_json()
        ws.send_text(json.dumps({"type": "cancel"}))
        assert ws.receive_json() == {"type": "ack", "of": "cancel"}


def test_connection_stays_usable_after_a_protocol_error() -> None:
    with make_client() as client, client.websocket_connect("/ws/v1/jarvis") as ws:
        ws.send_text(json.dumps(HELLO))
        ws.receive_json()
        ws.send_text(json.dumps({"type": "bogus"}))
        assert ws.receive_json()["code"] == "unknown_type"
        ws.send_text(json.dumps({"type": "ping"}))
        assert ws.receive_json() == {"type": "pong"}


def test_repeated_protocol_errors_close_the_socket() -> None:
    with make_client() as client, client.websocket_connect("/ws/v1/jarvis") as ws:
        ws.send_text(json.dumps(HELLO))
        ws.receive_json()
        for _ in range(main_module.MAX_PROTOCOL_ERRORS):
            ws.send_text(json.dumps({"type": "bogus"}))
            assert ws.receive_json()["code"] == "unknown_type"
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()


def test_oversized_frame_closes_the_socket() -> None:
    with make_client(ws_max_message_bytes=1024) as client, client.websocket_connect(
        "/ws/v1/jarvis"
    ) as ws:
        ws.send_text(json.dumps(HELLO))
        ws.receive_json()
        ws.send_text(json.dumps({"type": "transcript", "text": "a" * 2000}))
        assert ws.receive_json()["code"] == "message_too_large"
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()


# --------------------------------------------------------------------------- #
# Platform acceptance (the browser dashboard identifies itself as "web")
# --------------------------------------------------------------------------- #
def _hello(platform: str) -> dict[str, object]:
    return {
        "type": "hello",
        "protocol": PROTOCOL_VERSION,
        "client": {
            "platform": platform,
            "app_version": "1.0.0",
            "device_model": "test",
        },
    }


@pytest.mark.parametrize("platform", ["android", "web"])
def test_both_clients_can_complete_the_handshake(platform: str) -> None:
    """Regression: the dashboard posts ``platform: "web"`` but the schema only
    accepted ``"android"``, so every browser handshake failed with
    ``invalid_payload`` and the dashboard could never reach ``ready``."""
    with make_client() as client, client.websocket_connect("/ws/v1/jarvis") as ws:
        ws.send_text(json.dumps(_hello(platform)))
        ready = ws.receive_json()
    assert ready["type"] == "ready"
    assert ready["protocol"] == PROTOCOL_VERSION


def test_unknown_platform_is_still_rejected() -> None:
    with make_client() as client, client.websocket_connect("/ws/v1/jarvis") as ws:
        ws.send_text(json.dumps(_hello("windows-95")))
        frame = ws.receive_json()
    assert frame["type"] == "error"
    assert frame["code"] == "invalid_payload"


def test_web_session_can_ping_and_send_a_transcript() -> None:
    """A web client gets exactly the same (honest) behaviour as Android."""
    with make_client() as client, client.websocket_connect("/ws/v1/jarvis") as ws:
        ws.send_text(json.dumps(_hello("web")))
        ready = ws.receive_json()
        assert ready["type"] == "ready"

        ws.send_text(json.dumps({"type": "ping"}))
        assert ws.receive_json() == {"type": "pong"}

        ws.send_text(json.dumps({"type": "transcript", "text": "hey jarvis time kya hai"}))
        assert ws.receive_json() == {"type": "ack", "of": "transcript"}
        outcome = ws.receive_json()
        assert outcome["type"] == "error"
        assert outcome["code"] == "llm_not_configured"
