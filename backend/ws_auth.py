"""Phase 3: authentication and origin checks for the realtime channel.

The WebSocket channel is the only surface that can spend a provider call, read
and write durable memory, and hand a validated device plan to a client. It is
therefore the one that gets a pre-upgrade gate.

Three independent checks, cheapest first, all applied *before* ``accept()`` so a
rejected peer never reaches the frame layer at all:

1. **Peer address** must be loopback when ``WS_REQUIRE_LOOPBACK`` is set. The
   default bind is loopback too, so this is defence in depth against a
   misconfigured ``JARVIS_HOST=0.0.0.0`` (CWE-284).
2. **Origin**, when present, must be same-origin with the ``Host`` header or be
   explicitly allow-listed. Browsers always send ``Origin`` on a WebSocket
   handshake, so this is the cross-site WebSocket hijacking defence
   (CWE-1385, OWASP A01:2021). A request with *no* ``Origin`` is not rejected:
   native clients and test harnesses send none, and absence of an ``Origin``
   header is not a credential - that is what the token is for.
3. **Shared token**, when configured, must match. Compared with
   :func:`hmac.compare_digest` so the comparison does not leak how many leading
   characters were right (CWE-208).

A rejection closes the socket with 1008 *before* the upgrade completes, which
the ASGI server turns into an HTTP 403. No JSON frame is sent, because there is
no frame layer yet and the reason must not be handed to an unauthenticated peer
in a response body. The reason goes to the server log instead - and the token
value itself is never logged, only whether it matched.
"""

from __future__ import annotations

import hmac
import ipaddress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping, Sequence
from urllib.parse import urlsplit

if TYPE_CHECKING:  # pragma: no cover - import cycle guard for type checkers
    from .config import Settings

#: Close code for every pre-upgrade rejection. 1008 is "policy violation": the
#: peer understood the protocol and was refused anyway.
WS_CLOSE_POLICY_VIOLATION = 1008

#: Reasons are server-side only. They are deliberately *not* named ``CODE_*``:
#: the translation guard in ``tests/test_i18n.py`` collects every ``CODE_*``
#: constant and requires a client-side translation for it, and a rejected
#: handshake has no frame in which such a code could travel.
REASON_LOOPBACK = "client_not_loopback"
REASON_ORIGIN_MALFORMED = "origin_malformed"
REASON_ORIGIN = "origin_rejected"
REASON_TOKEN_MISSING = "auth_token_missing"
REASON_TOKEN_INVALID = "auth_token_invalid"
REASON_TOKEN_OVERSIZE = "auth_token_oversize"

#: Cap on a presented token. ``compare_digest`` is cheap, but parsing and
#: logging an unbounded attacker-supplied string is not.
MAX_TOKEN_CHARS = 512

#: Query parameter and header names clients may use. The browser cannot set a
#: header on a WebSocket, so the dashboard passes the token as a query
#: parameter, which is why that route exists at all.
TOKEN_QUERY_PARAM = "token"


@dataclass(frozen=True)
class AuthDecision:
    """Result of a handshake check. ``detail`` is server-log only."""

    allowed: bool
    reason: str = ""
    detail: str = ""


#: The single "you may connect" value, shared rather than rebuilt per call.
ALLOWED = AuthDecision(True)


def _reject(reason: str, detail: str = "") -> AuthDecision:
    return AuthDecision(False, reason, detail)


def is_loopback_address(host: str | None) -> bool:
    """True for a loopback peer address.

    Accepts the bracketed IPv6 form and an IPv4-mapped IPv6 address, both of
    which can appear in ``websocket.client.host`` depending on the ASGI server.
    """
    if not host or not isinstance(host, str):
        return False
    # Order matters: a zone id sits *after* a bracket ("[::1]%lo0"), so the
    # zone has to be cut before the brackets are stripped.
    text = host.strip().split("%", 1)[0].strip("[]").strip()
    if not text:
        return False
    if text.lower().startswith("::ffff:"):
        text = text[7:]
    try:
        return ipaddress.ip_address(text).is_loopback
    except ValueError:
        return text.lower() in {"localhost"}


def check_loopback(peer: str | None, *, required: bool) -> AuthDecision:
    """Gate 1: refuse a non-loopback peer when the setting demands it."""
    if not required:
        return ALLOWED
    if is_loopback_address(peer):
        return ALLOWED
    return _reject(REASON_LOOPBACK, f"peer address {peer!r} is not loopback")


def _netloc_parts(netloc: str, scheme: str) -> tuple[str, int] | None:
    """``host:port`` -> ``(host, port)`` with the scheme's default port applied.

    Normalising both sides through here is what makes ``testserver`` and
    ``http://testserver`` the same origin, and ``host:80`` equal to ``host``.
    """
    if not netloc:
        return None
    try:
        parsed = urlsplit("//" + netloc)
        host = (parsed.hostname or "").lower()
        port = parsed.port
    except ValueError:
        # urlsplit rejects a bracketed non-IPv6 host and out-of-range ports by
        # raising. This text came from an unauthenticated peer, so it must be
        # treated as malformed input, never as an unhandled error.
        return None
    if not host:
        return None
    if port is None:
        port = 443 if scheme == "https" else 80
    return host, port


def _has_control_or_space(value: str) -> bool:
    """True if ``value`` holds a C0 control character or whitespace.

    ``urlsplit`` strips leading and trailing C0 control characters and spaces
    (WHATWG URL parsing), so ``"\\x00http://host"`` would otherwise be silently
    treated as ``"http://host"``. Relying on that leniency on attacker-supplied
    text is a parser-differential risk, and a serialized origin can never
    legitimately contain a NUL or a space. Reject it outright instead.
    """
    return any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in value)


def _request_http_scheme(request_scheme: str) -> str:
    """Map the ASGI WebSocket scheme onto its HTTP equivalent."""
    return "https" if str(request_scheme).lower() in {"wss", "https"} else "http"


def check_origin(
    origin: str | None,
    host: str | None,
    allowed_origins: Sequence[str] = (),
    request_scheme: str = "ws",
) -> AuthDecision:
    """Gate 2: same-origin or allow-listed.

    An absent ``Origin`` is allowed on purpose - see the module docstring.

    ``request_scheme`` is the ASGI scheme of the handshake (``ws``/``wss``). It
    is what a missing port on the ``Host`` header is resolved against, so
    ``https://host`` is not mistaken for a same-origin match with a cleartext
    ``Host: host``.
    """
    if not origin:
        return ALLOWED
    if _has_control_or_space(origin):
        return _reject(REASON_ORIGIN_MALFORMED, "Origin contains control characters")

    try:
        # urlsplit raises ValueError on a bracketed non-IPv6 host, which is
        # exactly what a hostile Origin looks like.
        parsed = urlsplit(origin)
    except ValueError:
        return _reject(REASON_ORIGIN_MALFORMED, f"unparseable Origin {origin!r}")
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return _reject(REASON_ORIGIN_MALFORMED, f"unparseable Origin {origin!r}")

    origin_parts = _netloc_parts(parsed.netloc, parsed.scheme)
    if origin_parts is None:
        return _reject(REASON_ORIGIN_MALFORMED, f"Origin {origin!r} has no host")

    # An explicitly allow-listed origin always wins; that is the documented
    # escape hatch for a dashboard served from a different port.
    origin_key = f"{parsed.scheme}://{parsed.netloc}".lower().rstrip("/")
    for allowed in allowed_origins:
        candidate = str(allowed).strip().lower().rstrip("/")
        if candidate and candidate == origin_key:
            return ALLOWED

    host_parts = None
    if host and not _has_control_or_space(host):
        host_parts = _netloc_parts(host, _request_http_scheme(request_scheme))
    if host_parts is not None and host_parts == origin_parts:
        return ALLOWED

    return _reject(
        REASON_ORIGIN,
        f"Origin {origin!r} does not match Host {host!r} and is not allow-listed",
    )


def extract_token(
    query_params: Mapping[str, str], headers: Mapping[str, str]
) -> tuple[str | None, str]:
    """Pull the presented token out of a handshake.

    ``Authorization: Bearer ...`` wins over the query parameter so a native
    client that can set a header does not have the secret land in an access
    log. Returns ``(token, source)``; ``source`` is for the log line only.
    """
    lowered = {str(key).lower(): value for key, value in headers.items()}
    authorization = lowered.get("authorization", "")
    if isinstance(authorization, str) and authorization.lower().startswith("bearer "):
        candidate = authorization[7:].strip()
        if candidate:
            return candidate, "authorization"
    presented = query_params.get(TOKEN_QUERY_PARAM)
    if presented:
        return str(presented), "query"
    return None, ""


def check_token(provided: str | None, expected: str | None) -> AuthDecision:
    """Gate 3: constant-time comparison against the configured secret."""
    if not expected:
        # No token configured means the channel is loopback-only; the exposure
        # rule in Settings makes that combination impossible off-machine.
        return ALLOWED
    if provided is None or provided == "":
        return _reject(REASON_TOKEN_MISSING, "no token was presented")
    if len(provided) > MAX_TOKEN_CHARS:
        return _reject(REASON_TOKEN_OVERSIZE, f"token longer than {MAX_TOKEN_CHARS}")
    if not hmac.compare_digest(
        provided.encode("utf-8"), expected.encode("utf-8")
    ):
        return _reject(REASON_TOKEN_INVALID, "presented token did not match")
    return ALLOWED


def authenticate(
    *,
    query_params: Mapping[str, str],
    headers: Mapping[str, str],
    client_host: str | None,
    settings: "Settings",
    request_scheme: str = "ws",
) -> AuthDecision:
    """Run all three gates for one incoming handshake.

    ``headers`` should be case-insensitive (Starlette's ``Headers`` is); a plain
    dict is accepted too, since every lookup normalises the key.
    """
    decision = check_loopback(client_host, required=settings.ws_require_loopback)
    if not decision.allowed:
        return decision

    lowered = {str(key).lower(): value for key, value in headers.items()}
    decision = check_origin(
        lowered.get("origin"),
        lowered.get("host"),
        settings.allowed_origin_list,
        request_scheme,
    )
    if not decision.allowed:
        return decision

    token, _source = extract_token(query_params, headers)
    return check_token(token, settings.ws_token_value)
