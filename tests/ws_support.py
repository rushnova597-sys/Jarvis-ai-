"""Shared test support for the authenticated realtime channel (Phase 3).

Two facts about the test harness, stated once here rather than in every test:

* ``TestClient`` connects from a peer address of ``testclient``, which is not a
  loopback address, so the default loopback gate refuses it. Tests that are
  about the *protocol* rather than about the gate switch that gate off
  explicitly - and :class:`AuthedClient` still presents a token, because
  ``Settings`` refuses to start with the gate off and no token at all.
* ``TestClient`` cannot set request headers on a WebSocket handshake, so the
  shared secret travels as the ``token`` query parameter - the same route the
  browser client uses, since a browser cannot set headers either.

The gate itself is exercised for real in ``tests/test_ws_auth.py`` and, over a
real socket, in the end-to-end check.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

#: The secret the test suite configures. Never a real credential.
WS_TEST_TOKEN = "unit-test-ws-token"


class AuthedClient(TestClient):
    """A ``TestClient`` that clears the loopback gate and presents a token."""

    token: str = WS_TEST_TOKEN

    def websocket_connect(self, url: str, *args: object, **kwargs: object):  # type: ignore[override]
        separator = "&" if "?" in url else "?"
        return super().websocket_connect(  # type: ignore[arg-type]
            f"{url}{separator}token={self.token}", *args, **kwargs
        )


def ws_overrides() -> dict[str, object]:
    """Settings overrides that make a ``TestClient`` able to open a socket."""
    return {"ws_require_loopback": False, "ws_auth_token": WS_TEST_TOKEN}
