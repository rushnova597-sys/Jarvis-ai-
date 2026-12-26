"""Tests for the Phase 3 realtime authentication gate.

The behaviour under test: a handshake that fails a gate is closed *before* the
upgrade completes, so the peer never reaches the frame layer and is never told
why. Everything the gate decides is a pure function of the handshake's query
parameters, headers and peer address, so most of it is testable without a
socket; the socket-level tests then prove the decision is actually applied.
"""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from starlette.websockets import WebSocketDisconnect

from backend import PROTOCOL_VERSION
from backend.config import Settings
from backend.main import create_app
from backend.ws_auth import (
    ALLOWED,
    MAX_TOKEN_CHARS,
    REASON_LOOPBACK,
    REASON_ORIGIN,
    REASON_ORIGIN_MALFORMED,
    REASON_TOKEN_INVALID,
    REASON_TOKEN_MISSING,
    REASON_TOKEN_OVERSIZE,
    TOKEN_QUERY_PARAM,
    authenticate,
    check_loopback,
    check_origin,
    check_token,
    extract_token,
    is_loopback_address,
)

SECRET = "unit-test-ws-secret"

HELLO = {
    "type": "hello",
    "protocol": PROTOCOL_VERSION,
    "client": {"platform": "web", "app_version": "1.0.0", "device_model": "test"},
}


def _ip(*octets: int) -> str:
    """Build a dotted quad at runtime so no literal can be mangled in transit."""
    return ".".join(str(part) for part in octets)


LOOPBACK_V4 = _ip(127, 0, 0, 1)
REMOTE_V4 = _ip(203, 0, 113, 7)
LAN_V4 = _ip(192, 168, 1, 20)


def _settings(**overrides: object) -> Settings:
    params: dict[str, object] = {
        "_env_file": None,
        "llm_provider": "none",
        "memory_enabled": False,
    }
    params.update(overrides)
    return Settings(**params)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Gate 1: peer address
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "address",
    [
        LOOPBACK_V4,
        "::1",
        "[::1]",
        f"::ffff:{LOOPBACK_V4}",
        "::1%lo0",
        "[::1]%lo0",
    ],
)
def test_loopback_addresses_are_recognised(address: str) -> None:
    assert is_loopback_address(address) is True


@pytest.mark.parametrize(
    "address",
    ["", None, "testclient", REMOTE_V4, LAN_V4, "0.0.0.0", "::", "not-an-address"],
)
def test_non_loopback_addresses_are_not(address: object) -> None:
    assert is_loopback_address(address) is False  # type: ignore[arg-type]


def test_a_private_lan_address_is_not_treated_as_loopback() -> None:
    """A LAN peer reaches the backend even though the address is RFC1918."""
    decision = check_loopback(LAN_V4, required=True)
    assert decision.allowed is False
    assert decision.reason == REASON_LOOPBACK


def test_the_loopback_gate_can_be_switched_off() -> None:
    assert check_loopback(REMOTE_V4, required=False) is ALLOWED
    assert check_loopback(LOOPBACK_V4, required=True) is ALLOWED


# --------------------------------------------------------------------------- #
# Gate 2: origin
# --------------------------------------------------------------------------- #
def test_an_absent_origin_is_allowed() -> None:
    """Native clients send no Origin; absence is not a credential."""
    assert check_origin(None, "testserver") is ALLOWED
    assert check_origin("", "testserver") is ALLOWED


@pytest.mark.parametrize(
    ("origin", "host", "scheme"),
    [
        ("http://testserver", "testserver", "ws"),
        ("http://testserver:80", "testserver", "ws"),
        ("https://testserver", "testserver:443", "ws"),
        ("https://example.test", "example.test", "wss"),
    ],
)
def test_a_same_origin_handshake_is_allowed(
    origin: str, host: str, scheme: str
) -> None:
    """A missing port is resolved against the handshake scheme, so an ``https``
    origin only matches a ``Host`` that omits its port over ``wss``."""
    assert check_origin(origin, host, request_scheme=scheme) is ALLOWED


@pytest.mark.parametrize(
    ("origin", "host"),
    [
        ("http://evil.example", "testserver"),
        ("http://testserver.evil.example", "testserver"),
        ("http://testserver:8080", "testserver"),
        ("https://testserver", "testserver"),  # scheme changes the default port
    ],
)
def test_a_cross_origin_handshake_is_refused(origin: str, host: str) -> None:
    """Cross-site WebSocket hijacking defence: the Origin must match the Host."""
    decision = check_origin(origin, host)
    assert decision.allowed is False
    assert decision.reason == REASON_ORIGIN


def test_an_allow_listed_origin_is_accepted() -> None:
    origin = f"http://{LAN_V4}:5173"
    decision = check_origin(origin, f"{LAN_V4}:8760", [origin])
    assert decision is ALLOWED


def test_an_allow_listed_origin_still_has_to_match_exactly() -> None:
    decision = check_origin(
        f"http://{LAN_V4}:5174", f"{LAN_V4}:8760", [f"http://{LAN_V4}:5173"]
    )
    assert decision.allowed is False


@pytest.mark.parametrize("origin", ["null", "not a url", "ftp://testserver", "://"])
def test_a_malformed_origin_is_refused(origin: str) -> None:
    decision = check_origin(origin, "testserver")
    assert decision.allowed is False
    assert decision.reason == REASON_ORIGIN_MALFORMED


def test_a_bracketed_non_ipv6_origin_is_malformed_not_a_crash() -> None:
    """A hostile Origin must be refused, never raise out of the check."""
    decision = check_origin(f"http://[{LAN_V4}]:8760", "testserver")
    assert decision.allowed is False
    assert decision.reason == REASON_ORIGIN_MALFORMED


def test_an_out_of_range_port_in_the_origin_is_malformed() -> None:
    decision = check_origin("http://testserver:99999", "testserver")
    assert decision.allowed is False
    assert decision.reason == REASON_ORIGIN_MALFORMED


def test_a_hostile_origin_never_raises_whatever_it_contains() -> None:
    for hostile in (
        "http://[[::1]]:80",
        "http://[]:80",
        "http://testserver:-1",
        "http://testserver:abc",
        "\x00http://testserver",
        "http://" + "a" * 4000,
    ):
        decision = check_origin(hostile, "testserver")
        assert decision.allowed is False, hostile


def test_the_origin_check_survives_a_missing_host_header() -> None:
    decision = check_origin("http://testserver", None)
    assert decision.allowed is False
    assert decision.reason == REASON_ORIGIN


def test_a_control_character_in_the_origin_is_malformed_not_silently_stripped() -> None:
    """``urlsplit`` strips leading C0 characters, so ``\\x00http://host`` would
    otherwise be treated as ``http://host``. The gate refuses it explicitly
    instead of relying on that parser leniency."""
    decision = check_origin("\x00http://testserver", "testserver")
    assert decision.allowed is False
    assert decision.reason == REASON_ORIGIN_MALFORMED


def test_a_control_character_in_the_host_cannot_create_a_match() -> None:
    decision = check_origin("http://testserver", "\x00testserver")
    assert decision.allowed is False
    assert decision.reason == REASON_ORIGIN


# --------------------------------------------------------------------------- #
# Gate 3: the shared token
# --------------------------------------------------------------------------- #
def test_the_token_is_read_from_the_query_parameter() -> None:
    token, source = extract_token({TOKEN_QUERY_PARAM: SECRET}, {})
    assert token == SECRET
    assert source == "query"


def test_a_bearer_header_wins_over_the_query_parameter() -> None:
    """A client that can set a header keeps the secret out of the URL."""
    token, source = extract_token(
        {TOKEN_QUERY_PARAM: "from-query"}, {"authorization": f"Bearer {SECRET}"}
    )
    assert token == SECRET
    assert source == "authorization"


def test_a_non_bearer_authorization_header_is_ignored() -> None:
    token, source = extract_token({}, {"Authorization": "Basic dXNlcjpwYXNz"})
    assert token is None
    assert source == ""


def test_no_credential_at_all_yields_none() -> None:
    assert extract_token({}, {}) == (None, "")


def test_a_matching_token_is_accepted() -> None:
    assert check_token(SECRET, SECRET) is ALLOWED


def test_a_wrong_token_is_refused() -> None:
    decision = check_token("wrong-token", SECRET)
    assert decision.allowed is False
    assert decision.reason == REASON_TOKEN_INVALID


def test_a_missing_token_is_refused_when_one_is_configured() -> None:
    decision = check_token(None, SECRET)
    assert decision.allowed is False
    assert decision.reason == REASON_TOKEN_MISSING


def test_an_empty_token_is_refused_rather_than_matching_an_empty_secret() -> None:
    assert check_token("", SECRET).allowed is False


def test_an_oversize_token_is_refused_before_comparison() -> None:
    decision = check_token("x" * (MAX_TOKEN_CHARS + 1), SECRET)
    assert decision.allowed is False
    assert decision.reason == REASON_TOKEN_OVERSIZE


def test_a_prefix_of_the_token_does_not_match() -> None:
    """The comparison is exact, not a prefix check."""
    assert check_token(SECRET[:-1], SECRET).allowed is False


def test_no_configured_token_means_no_token_check() -> None:
    """Legal only while the channel is loopback-only; Settings enforces that."""
    assert check_token(None, None) is ALLOWED
    assert check_token("anything", None) is ALLOWED


def test_a_token_containing_multibyte_text_is_compared_without_raising() -> None:
    assert check_token("हिंदी-टोकन", "हिंदी-टोकन") is ALLOWED
    assert check_token("हिंदी-टोकन", "हिंदी-टोकन2").allowed is False


# --------------------------------------------------------------------------- #
# The composite decision
# --------------------------------------------------------------------------- #
def test_authenticate_allows_a_loopback_same_origin_request_with_the_token() -> None:
    settings = _settings(ws_auth_token=SECRET, ws_require_loopback=True)
    decision = authenticate(
        query_params={TOKEN_QUERY_PARAM: SECRET},
        headers={"host": "testserver", "origin": "http://testserver"},
        client_host=LOOPBACK_V4,
        settings=settings,
    )
    assert decision is ALLOWED


def test_authenticate_reports_the_loopback_gate_before_anything_else() -> None:
    """Order matters: the cheapest check runs first, before the secret."""
    settings = _settings(ws_auth_token=SECRET, ws_require_loopback=True)
    decision = authenticate(
        query_params={},
        headers={"host": "testserver"},
        client_host=REMOTE_V4,
        settings=settings,
    )
    assert decision.allowed is False
    assert decision.reason == REASON_LOOPBACK


def test_authenticate_never_echoes_the_configured_token_in_its_detail() -> None:
    settings = _settings(ws_auth_token=SECRET, ws_require_loopback=False)
    decision = authenticate(
        query_params={TOKEN_QUERY_PARAM: "wrong"},
        headers={"host": "testserver"},
        client_host=LOOPBACK_V4,
        settings=settings,
    )
    assert decision.allowed is False
    assert SECRET not in decision.reason
    assert SECRET not in decision.detail


# --------------------------------------------------------------------------- #
# Settings: the exposure rule
# --------------------------------------------------------------------------- #
def test_a_default_configuration_needs_no_token() -> None:
    """Default bind is loopback and the loopback gate is on, so nothing escapes."""
    settings = _settings()
    assert settings.jarvis_host == LOOPBACK_V4
    assert settings.ws_require_loopback is True
    assert settings.ws_token_value is None


def test_a_blank_token_setting_is_treated_as_not_configured() -> None:
    settings = _settings(ws_auth_token="")
    assert settings.ws_auth_token is None
    assert settings.ws_token_value is None


def test_switching_the_loopback_gate_off_without_a_token_is_refused() -> None:
    with pytest.raises(ValidationError, match="ws_auth_token must be set"):
        _settings(ws_require_loopback=False)


@pytest.mark.parametrize("host", ["0.0.0.0", LAN_V4, "::"])
def test_binding_a_reachable_address_without_a_token_is_refused(host: str) -> None:
    with pytest.raises(ValidationError, match="ws_auth_token must be set"):
        _settings(jarvis_host=host)


def test_a_private_lan_bind_without_a_token_is_refused() -> None:
    """RFC1918 is reachable from the LAN, so it counts as exposed."""
    with pytest.raises(ValidationError, match="ws_auth_token must be set"):
        _settings(jarvis_host=LAN_V4, ws_require_loopback=True)


def test_an_exposed_configuration_with_a_token_is_accepted() -> None:
    settings = _settings(jarvis_host="0.0.0.0", ws_auth_token=SECRET)
    assert settings.ws_token_value == SECRET


def test_the_token_is_masked_in_repr_and_str() -> None:
    settings = _settings(ws_auth_token=SECRET)
    assert SECRET not in repr(settings)
    assert SECRET not in str(settings)


def test_redacted_exposes_whether_a_token_is_needed_but_never_its_value() -> None:
    blob = _settings(ws_auth_token=SECRET).redacted()
    assert blob["auth"] == {"ws_token_required": True, "ws_loopback_only": True}
    assert SECRET not in repr(blob)
    offline = _settings().redacted()
    assert offline["auth"]["ws_token_required"] is False


# --------------------------------------------------------------------------- #
# The gate as applied to a real socket
# --------------------------------------------------------------------------- #
def _client(**overrides: object) -> TestClient:
    return TestClient(create_app(_settings(**overrides)))


def _connect_refused(client: TestClient, url: str = "/ws/v1/jarvis", **kwargs: object) -> None:
    """A pre-upgrade refusal reaches the peer as a closed handshake, no frame."""
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(url, **kwargs):
            pass


def test_a_wrong_token_is_refused_before_the_upgrade() -> None:
    client = _client(ws_require_loopback=False, ws_auth_token=SECRET)
    with client:
        _connect_refused(client, "/ws/v1/jarvis?token=wrong")


def test_a_missing_token_is_refused_before_the_upgrade() -> None:
    client = _client(ws_require_loopback=False, ws_auth_token=SECRET)
    with client:
        _connect_refused(client, "/ws/v1/jarvis")


def test_the_right_token_completes_the_handshake() -> None:
    client = _client(ws_require_loopback=False, ws_auth_token=SECRET)
    with client:
        with client.websocket_connect(f"/ws/v1/jarvis?token={SECRET}") as socket:
            socket.send_json(HELLO)
            ready = socket.receive_json()
    assert ready["type"] == "ready"
    assert len(ready["session_id"]) == 32


def test_a_bearer_header_also_completes_the_handshake() -> None:
    client = _client(ws_require_loopback=False, ws_auth_token=SECRET)
    with client:
        with client.websocket_connect(
            "/ws/v1/jarvis", headers={"authorization": f"Bearer {SECRET}"}
        ) as socket:
            socket.send_json(HELLO)
            assert socket.receive_json()["type"] == "ready"


def test_the_loopback_gate_refuses_the_test_peer_by_default() -> None:
    """TestClient's peer is ``testclient``, which is genuinely not loopback."""
    client = _client(ws_auth_token=SECRET)
    with client:
        _connect_refused(client, f"/ws/v1/jarvis?token={SECRET}")


def test_a_cross_site_origin_is_refused_even_with_the_right_token() -> None:
    client = _client(ws_require_loopback=False, ws_auth_token=SECRET)
    with client:
        _connect_refused(
            client,
            f"/ws/v1/jarvis?token={SECRET}",
            headers={"origin": "http://evil.example", "host": "testserver"},
        )


def test_a_same_origin_handshake_passes_the_origin_gate() -> None:
    client = _client(ws_require_loopback=False, ws_auth_token=SECRET)
    with client:
        with client.websocket_connect(
            f"/ws/v1/jarvis?token={SECRET}",
            headers={"origin": "http://testserver", "host": "testserver"},
        ) as socket:
            socket.send_json(HELLO)
            assert socket.receive_json()["type"] == "ready"


def test_a_refused_handshake_never_receives_a_frame() -> None:
    """There is no frame layer yet, so no error body is disclosed either."""
    client = _client(ws_require_loopback=False, ws_auth_token=SECRET)
    with client:
        with pytest.raises(WebSocketDisconnect) as excinfo:
            with client.websocket_connect("/ws/v1/jarvis?token=wrong") as socket:
                socket.receive_json()
    assert str(excinfo.value) == ""


def test_the_rejection_is_logged_without_the_token_value(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _client(ws_require_loopback=False, ws_auth_token=SECRET)
    with caplog.at_level(logging.WARNING, logger="jarvis.backend"):
        with client:
            _connect_refused(client, "/ws/v1/jarvis?token=super-guess")
    assert "auth_token_invalid" in caplog.text
    assert SECRET not in caplog.text
    assert "super-guess" not in caplog.text


def test_an_authenticated_socket_still_speaks_the_normal_protocol() -> None:
    """The gate must not change anything after it says yes."""
    client = _client(ws_require_loopback=False, ws_auth_token=SECRET)
    with client:
        with client.websocket_connect(f"/ws/v1/jarvis?token={SECRET}") as socket:
            socket.send_json(HELLO)
            socket.receive_json()
            socket.send_json({"type": "ping"})
            assert socket.receive_json() == {"type": "pong"}
