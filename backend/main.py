"""FastAPI entry point for the JARVIS backend.

Endpoints:

* ``GET  /api/health``        - liveness + protocol version.
* ``GET  /api/v1/config``     - non-secret runtime configuration.
* ``POST /api/v1/ai/chat``    - one-shot question over HTTP (Phase 4).
* ``WS   /ws/v1/jarvis``      - validated, bounded realtime channel.
* ``GET  /``                  - the dashboard (static assets from ``ui/``).

The dashboard is served from the same origin as the API so the browser client
never needs CORS, and every response carries a restrictive Content-Security-
Policy (see :data:`SECURITY_HEADERS`).

Phase 4 wiring: a ``transcript`` frame is answered by :class:`AIEngine`. The
answer arrives as a ``reply`` frame when a configured provider actually
produced text, and as an ``error`` frame otherwise. There is no third path: the
backend never emits a reply it did not really get from a model.

The AI call runs as a background task so the receive loop stays responsive: a
``cancel`` frame (the client's barge-in) therefore aborts an in-flight provider
request instead of queueing behind it. All frames are serialised through a
per-connection lock so concurrent sends cannot interleave.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import PROTOCOL_VERSION, __version__
from .ai_engine import (
    AIEngine,
    AIResult,
    CODE_BUSY,
    CODE_EMPTY_INPUT,
    CODE_INTERNAL,
    CODE_RATE_LIMITED as CODE_AI_RATE_LIMITED,
    CODE_SENSITIVE_INPUT,
)
from .config import Settings, get_settings
from .command_router import (
    CODE_BLOCKED as CODE_COMMAND_BLOCKED,
    CODE_CLIENT_UNSUPPORTED as CODE_COMMAND_CLIENT_UNSUPPORTED,
    CODE_CONFIRMATION_EXPIRED as CODE_COMMAND_CONFIRMATION_EXPIRED,
    CODE_CONFIRMATION_INVALID as CODE_COMMAND_CONFIRMATION_INVALID,
    CODE_INVALID_PARAMS as CODE_COMMAND_INVALID_PARAMS,
    CODE_NOT_PERMITTED as CODE_COMMAND_NOT_PERMITTED,
    CODE_UNSUPPORTED as CODE_COMMAND_UNSUPPORTED,
)
from .llm_provider import (
    CODE_AUTH_FAILED,
    CODE_BAD_RESPONSE,
    CODE_NETWORK,
    CODE_NOT_CONFIGURED,
    CODE_RATE_LIMITED as CODE_LLM_RATE_LIMITED,
    CODE_TIMEOUT,
    CODE_UPSTREAM,
)
from .memory import (
    CODE_MEMORY_DISABLED,
    CODE_MEMORY_INJECTION,
    CODE_MEMORY_INVALID,
    CODE_MEMORY_SENSITIVE,
    CODE_MEMORY_UNAVAILABLE,
    CODE_MEMORY_WRITE,
    MAX_SEARCH_RESULTS,
    MemoryStore,
    MemoryStoreError,
    PREFERENCE_VALIDATORS,
)
from .resilience import (
    CODE_ACTION_FAILED,
    CODE_ACTION_TIMEOUT,
    CODE_INTERNAL_ERROR,
    CODE_REQUEST_INVALID,
    error_body,
)
from .schemas import (
    ChatRequest,
    ChatResponse,
    ClientHello,
    ClientPing,
    ClientTranscript,
    MemoryFactRequest,
    MemoryPreferenceRequest,
    ProtocolError,
    ServerAck,
    ServerError,
    ServerPong,
    ServerReady,
    ServerReply,
    capabilities_for,
    parse_client_message,
)
from .ws_auth import authenticate as ws_authenticate

logger = logging.getLogger("jarvis.backend")

HELLO_TIMEOUT_SECONDS = 10.0
MAX_PROTOCOL_ERRORS = 5

WS_POLICY_VIOLATION = 1008
WS_MESSAGE_TOO_BIG = 1009
WS_INTERNAL_ERROR = 1011

#: Static dashboard assets, resolved from the module path so the app never
#: depends on the process working directory.
UI_DIR = Path(__file__).resolve().parents[1] / "ui"

#: The dashboard ships no inline scripts, inline styles, CDN assets, web fonts or
#: remote images, so every fetch directive can be denied by default (CWE-1021,
#: OWASP A05). ``connect-src 'self'`` covers the same-origin WebSocket because
#: CSP3 maps the ``ws``/``wss`` schemes onto ``'self'`` for a same-origin page;
#: ``img-src data:`` keeps data URIs usable for the canvas/SVG layer.
CONTENT_SECURITY_POLICY = "; ".join(
    (
        "default-src 'none'",
        "script-src 'self'",
        "style-src 'self'",
        "img-src 'self' data:",
        "connect-src 'self'",
        "base-uri 'none'",
        "form-action 'none'",
        "frame-ancestors 'none'",
        "object-src 'none'",
    )
)

SECURITY_HEADERS: dict[str, str] = {
    "Content-Security-Policy": CONTENT_SECURITY_POLICY,
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Cross-Origin-Opener-Policy": "same-origin",
    # Only the dashboard needs the microphone; everything else is denied.
    "Permissions-Policy": "microphone=(self), camera=(), geolocation=()",
}

#: Engine error code -> HTTP status for ``POST /api/v1/ai/chat``.
#: A failure is never reported as 200: a caller can rely on the status code.
CHAT_ERROR_STATUS: dict[str, int] = {
    CODE_NOT_CONFIGURED: 503,
    CODE_EMPTY_INPUT: 400,
    CODE_SENSITIVE_INPUT: 400,
    CODE_AI_RATE_LIMITED: 429,
    CODE_LLM_RATE_LIMITED: 429,
    CODE_BUSY: 503,
    CODE_TIMEOUT: 504,
    CODE_AUTH_FAILED: 502,
    CODE_UPSTREAM: 502,
    CODE_BAD_RESPONSE: 502,
    CODE_NETWORK: 503,
    CODE_INTERNAL: 500,
    # Phase 9: the deadline expiring is a gateway timeout, not a bad gateway.
    # 502 would tell the client the upstream answered badly and invite a retry
    # of something that never returned at all.
    CODE_ACTION_TIMEOUT: 504,
    CODE_ACTION_FAILED: 500,
}

#: Memory error code -> HTTP status, same rule: a failure is never reported as
#: 200, so a caller can rely on the status code alone.
MEMORY_ERROR_STATUS: dict[str, int] = {
    CODE_MEMORY_DISABLED: 503,
    CODE_MEMORY_UNAVAILABLE: 503,
    CODE_MEMORY_INVALID: 400,
    CODE_MEMORY_SENSITIVE: 400,
    CODE_MEMORY_INJECTION: 400,
    CODE_MEMORY_WRITE: 500,
}


#: Command router error code -> HTTP status. Same rule again: a refusal is
#: never reported as 200. These matter because a policy refusal is *permanent*:
#: returning 502 would tell a client "upstream failed, retry", which is exactly
#: the wrong signal for a blocked or unsupported action.
COMMAND_ERROR_STATUS: dict[str, int] = {
    CODE_COMMAND_BLOCKED: 403,
    CODE_COMMAND_NOT_PERMITTED: 403,
    CODE_COMMAND_CLIENT_UNSUPPORTED: 409,
    CODE_COMMAND_UNSUPPORTED: 400,
    CODE_COMMAND_INVALID_PARAMS: 400,
    CODE_COMMAND_CONFIRMATION_INVALID: 400,
    CODE_COMMAND_CONFIRMATION_EXPIRED: 410,
}

#: Every refusal code the engine can return, mapped to an HTTP status. Built
#: from the three maps above so a new code cannot silently default to 502.
_ERROR_STATUS: dict[str, int] = {
    **CHAT_ERROR_STATUS,
    **MEMORY_ERROR_STATUS,
    **COMMAND_ERROR_STATUS,
}


def _memory_error(exc: MemoryStoreError) -> JSONResponse:
    """Serialise a memory failure. The message is user-safe by construction."""
    return JSONResponse(
        status_code=MEMORY_ERROR_STATUS.get(exc.code, 500),
        content={
            "ok": False,
            "error_code": exc.code,
            "error_message": exc.message,
            "retryable": exc.retryable,
        },
    )


def _memory_unavailable() -> JSONResponse:
    """The single response used when memory is switched off."""
    return _memory_error(
        MemoryStoreError(
            CODE_MEMORY_DISABLED,
            "memory is disabled in this deployment (MEMORY_ENABLED=false)",
        )
    )


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    engine: AIEngine = app.state.ai_engine
    memory: MemoryStore | None = app.state.memory
    logger.info("jarvis backend starting: %s", settings.redacted())
    logger.info("ai engine: %s", engine.status())

    if memory is not None:
        try:
            memory.initialize()
            logger.info("memory store ready")
        except MemoryStoreError as exc:
            # Degrade instead of crashing: the assistant still answers, and
            # every memory operation reports memory_unavailable honestly.
            logger.warning("memory store unusable at startup: %s", exc.code)

    yield

    if memory is not None:
        memory.close()
    logger.info("jarvis backend stopped")


def _ws_guard(
    endpoint: object,
) -> object:
    """Phase 9: keep an unexpected WebSocket failure inside this process.

    FastAPI already wraps HTTP routes, and the receive loop guards its own
    body, but the handshake phase (authentication, the hello exchange, the
    ``ready`` frame) ran unguarded. An exception there would escape into the
    ASGI server and could take the worker down with it. The guard closes the
    socket with 1011 instead and logs the traceback server-side only - the
    client is told the connection ended, never why.
    """

    @functools.wraps(endpoint)  # type: ignore[arg-type]
    async def wrapper(websocket: WebSocket) -> None:
        try:
            await endpoint(websocket)  # type: ignore[operator]
        except WebSocketDisconnect:
            logger.debug("websocket closed by client during teardown")
        except Exception:
            logger.exception("websocket handler failed; closing the socket")
            try:
                await websocket.close(code=WS_INTERNAL_ERROR)
            except RuntimeError:
                # Already closed, or never accepted. Nothing left to do.
                logger.debug("websocket was already closed when the guard ran")

    return wrapper


class _Connection:
    """One WebSocket plus the lock that keeps frames from interleaving.

    AI answers are produced in background tasks, so two coroutines can want to
    send at the same time. Serialising here means the client always sees whole
    JSON frames.
    """

    def __init__(self, websocket: WebSocket) -> None:
        self._websocket = websocket
        self._lock = asyncio.Lock()

    async def send(self, payload: object) -> None:
        """Send a frame, never raising into the handler loop."""
        if self._websocket.client_state.name != "CONNECTED":
            return
        async with self._lock:
            try:
                await self._websocket.send_text(
                    payload.model_dump_json()  # type: ignore[union-attr]
                )
            except (WebSocketDisconnect, RuntimeError):
                logger.debug("dropped frame: client already gone")

    async def close(self, code: int) -> None:
        try:
            await self._websocket.close(code=code)
        except RuntimeError:
            pass


async def _answer(
    conn: _Connection,
    engine: AIEngine,
    session_id: str,
    message: ClientTranscript,
) -> None:
    """Run one AI request and deliver exactly one frame: reply or error."""
    try:
        result = await engine.ask(session_id, message.text)
    except asyncio.CancelledError:
        # Barge-in or disconnect. The caller already sent its own ack.
        raise
    except Exception:  # pragma: no cover - defensive
        logger.exception("answer task failed for session %s", session_id[:8])
        await conn.send(
            ServerError(
                code=CODE_INTERNAL,
                message="the AI engine failed unexpectedly; the question was not answered",
            )
        )
        return

    await conn.send(_result_to_frame(result, session_id))


def _result_to_frame(result: AIResult, session_id: str) -> object:
    """Turn an engine result into the one frame the client should receive."""
    if result.ok:
        return ServerReply(
            id=uuid.uuid4().hex,
            text=result.text,
            language=result.language,
            provider=result.provider,
            model=result.model,
            source=result.source,
            action=result.action,
            status=result.status,
            params=dict(result.params),
            confirmation_id=result.confirmation_id,
            executed=result.executed,
            steps=[dict(step) for step in result.steps],
        )
    logger.info(
        "session %s got no answer: %s", session_id[:8], result.code or "unknown"
    )
    return ServerError(
        code=result.code or CODE_INTERNAL,
        message=result.message or "the question was not answered",
        retryable=result.retryable,
    )


def create_app(
    settings: Settings | None = None,
    ai_engine: AIEngine | None = None,
    memory: MemoryStore | None = None,
) -> FastAPI:
    """Build the ASGI app. Settings, engine and memory are injectable for tests."""
    resolved = settings or get_settings()

    # One store shared by the engine and the HTTP routes, so a fact written
    # through either path is visible through both.
    if memory is not None:
        store: MemoryStore | None = memory
    elif resolved.memory_enabled:
        store = MemoryStore(
            resolved.db_file,
            max_facts=resolved.memory_max_facts,
            max_messages=resolved.memory_max_messages,
        )
    else:
        store = None

    app = FastAPI(
        title="JARVIS Backend",
        version=__version__,
        description="Realtime backend for the JARVIS Android assistant.",
        lifespan=_lifespan,
        # Swagger UI and ReDoc pull their scripts from a CDN, which the CSP
        # below blocks; the dashboard at ``/`` is the supported interface. The
        # OpenAPI schema stays available as JSON for local tooling.
        docs_url=None,
        redoc_url=None,
    )
    app.state.settings = resolved
    app.state.memory = store
    app.state.ai_engine = ai_engine or AIEngine(resolved, memory=store)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):  # type: ignore[no-untyped-def]
        response = await call_next(request)
        for header, value in SECURITY_HEADERS.items():
            # setdefault: a handler (or CORS) may already have set a header.
            response.headers.setdefault(header, value)
        return response

    # ------------------------------------------------------------ # Phase 9 errors
    @app.exception_handler(RequestValidationError)
    async def _validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """A rejected payload gets the same shape as every other failure.

        FastAPI's default body is ``{"detail": [...]}``: no stable code, and it
        echoes the submitted input back. Here the location and the reason are
        kept, the input is dropped, and the caller gets a code the dashboard
        can translate.
        """
        problems = []
        for problem in exc.errors()[:8]:
            location = (
                ".".join(str(part) for part in problem.get("loc", ())) or "body"
            )
            problems.append(
                {
                    "loc": location[:80],
                    "msg": str(problem.get("msg", "invalid value"))[:160],
                }
            )
        logger.info(
            "rejected %s %s: %d validation error(s)",
            request.method,
            request.url.path,
            len(exc.errors()),
        )
        return JSONResponse(
            status_code=422,
            content=error_body(
                CODE_REQUEST_INVALID,
                "the request was rejected: one or more fields are not acceptable",
                extra={"detail": problems},
            ),
        )

    @app.exception_handler(Exception)
    async def _unhandled_error(request: Request, exc: Exception) -> JSONResponse:
        """Last line of defence for HTTP.

        The traceback goes to the server log; the client gets a stable code and
        a fixed sentence. Echoing ``str(exc)`` here would leak file paths, URLs
        and possibly key fragments straight to the caller.
        """
        logger.exception(
            "unhandled error on %s %s", request.method, request.url.path
        )
        return JSONResponse(
            status_code=500,
            content=error_body(
                CODE_INTERNAL_ERROR,
                "the backend failed unexpectedly; the request was not completed",
            ),
        )

    origins = resolved.allowed_origin_list
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )

    # ------------------------------------------------------------------ # HTTP
    @app.get("/api/health")
    async def health() -> dict[str, object]:
        return {
            "status": "ok",
            "version": __version__,
            "protocol": PROTOCOL_VERSION,
            "llm_configured": resolved.llm_configured,
            "server_time": datetime.now(timezone.utc).isoformat(),
        }

    @app.get("/api/v1/config")
    async def config() -> dict[str, object]:
        # redacted() never contains a secret value.
        return resolved.redacted()

    @app.post("/api/v1/ai/chat", response_model=ChatResponse)
    async def ai_chat(payload: ChatRequest) -> JSONResponse:
        """One-shot question over HTTP.

        Same engine, same honesty rule as the WebSocket path. The status code
        carries the failure class so a caller cannot mistake an error body for
        an answer.
        """
        engine: AIEngine = app.state.ai_engine
        session_id = payload.session_id or uuid.uuid4().hex

        result = await engine.ask(session_id, payload.message)

        body = ChatResponse(
            ok=result.ok,
            text=result.text,
            session_id=session_id,
            language=result.language,
            provider=result.provider,
            model=result.model,
            error_code=result.code,
            error_message=result.message,
            retryable=result.retryable,
            source=result.source,
            action=result.action,
            status=result.status,
            params=dict(result.params),
            confirmation_id=result.confirmation_id,
            executed=result.executed,
            steps=[dict(step) for step in result.steps],
        )
        status_code = 200 if result.ok else _ERROR_STATUS.get(result.code, 502)
        return JSONResponse(status_code=status_code, content=body.model_dump())

    # ---------------------------------------------------------------- # Memory
    def _store() -> MemoryStore | None:
        return app.state.memory

    @app.get("/api/v1/memory/summary")
    async def memory_summary(session_id: str = "") -> JSONResponse:
        """Row counts for one session. Contains no stored text."""
        store = _store()
        if store is None:
            return _memory_unavailable()
        try:
            counts = store.stats(session_id)
            preferences = store.preferences(session_id)
        except MemoryStoreError as exc:
            return _memory_error(exc)
        return JSONResponse(
            status_code=200,
            content={
                "ok": True,
                "session_id": session_id or "anonymous",
                "counts": counts,
                "preferences": preferences,
            },
        )

    @app.get("/api/v1/memory/facts")
    async def memory_facts(session_id: str = "", query: str = "") -> JSONResponse:
        """List or search remembered facts.

        A ``query`` searches; an empty one lists the most recent facts.
        """
        store = _store()
        if store is None:
            return _memory_unavailable()
        if len(query) > 200:
            return _memory_error(
                MemoryStoreError(
                    CODE_MEMORY_INVALID, "query cannot exceed 200 characters"
                )
            )
        try:
            facts = (
                store.search(session_id, query, limit=MAX_SEARCH_RESULTS)
                if query.strip()
                else store.recall(session_id)
            )
        except MemoryStoreError as exc:
            return _memory_error(exc)
        return JSONResponse(
            status_code=200,
            content={"ok": True, "facts": [fact.as_dict() for fact in facts]},
        )

    @app.post("/api/v1/memory/facts")
    async def memory_remember(payload: MemoryFactRequest) -> JSONResponse:
        """Store a fact. Credential- and injection-shaped values are refused."""
        store = _store()
        if store is None:
            return _memory_unavailable()
        try:
            fact = store.remember(
                payload.session_id, payload.value, key=payload.key
            )
        except MemoryStoreError as exc:
            return _memory_error(exc)
        return JSONResponse(status_code=201, content={"ok": True, "fact": fact.as_dict()})

    @app.delete("/api/v1/memory/facts")
    async def memory_forget(session_id: str = "", query: str = "") -> JSONResponse:
        """Forget matching facts, or the most recent one when ``query`` is empty."""
        store = _store()
        if store is None:
            return _memory_unavailable()
        try:
            deleted = store.forget(session_id, query)
        except MemoryStoreError as exc:
            return _memory_error(exc)
        return JSONResponse(
            status_code=200, content={"ok": True, "deleted": deleted}
        )

    @app.delete("/api/v1/memory")
    async def memory_clear(
        session_id: str = "", scope: str = "all"
    ) -> JSONResponse:
        """Clear a session's memory. ``scope=conversation`` keeps long-term facts."""
        store = _store()
        if store is None:
            return _memory_unavailable()
        try:
            removed = store.clear(session_id, scope=scope)
        except MemoryStoreError as exc:
            return _memory_error(exc)
        # The working context must forget too, or the model keeps using it.
        app.state.ai_engine.reset_session(session_id)
        return JSONResponse(
            status_code=200,
            content={"ok": True, "removed": removed, "scope": scope},
        )

    @app.get("/api/v1/memory/preferences")
    async def memory_preferences(session_id: str = "") -> JSONResponse:
        store = _store()
        if store is None:
            return _memory_unavailable()
        try:
            preferences = store.preferences(session_id)
        except MemoryStoreError as exc:
            return _memory_error(exc)
        return JSONResponse(
            status_code=200,
            content={
                "ok": True,
                "preferences": preferences,
                "allowed_keys": sorted(PREFERENCE_VALIDATORS),
            },
        )

    @app.put("/api/v1/memory/preferences")
    async def memory_set_preference(payload: MemoryPreferenceRequest) -> JSONResponse:
        """Set one preference from the allowlist. Unknown keys are refused."""
        store = _store()
        if store is None:
            return _memory_unavailable()
        try:
            value = store.set_preference(
                payload.session_id, payload.key, payload.value
            )
        except MemoryStoreError as exc:
            return _memory_error(exc)
        return JSONResponse(
            status_code=200,
            content={"ok": True, "key": payload.key.lower(), "value": value},
        )

    # ------------------------------------------------------------------ # WebSocket
    @app.websocket("/ws/v1/jarvis")
    @_ws_guard
    async def jarvis_socket(websocket: WebSocket) -> None:
        # Phase 3: authenticate *before* accept(). A rejected peer is closed
        # pre-upgrade (the ASGI server turns that into HTTP 403), so it never
        # reaches the frame layer and no reason is disclosed in a body.
        decision = ws_authenticate(
            query_params=websocket.query_params,
            headers=websocket.headers,
            client_host=websocket.client.host if websocket.client else None,
            settings=resolved,
            # The ASGI scheme decides what a missing Host port means, so
            # https://host is never mistaken for cleartext Host: host.
            request_scheme=websocket.url.scheme,
        )
        if not decision.allowed:
            logger.warning(
                "websocket handshake rejected: %s (%s)", decision.reason, decision.detail
            )
            await websocket.close(code=WS_POLICY_VIOLATION)
            return

        await websocket.accept()
        conn = _Connection(websocket)
        session_id = uuid.uuid4().hex

        try:
            frame = await asyncio.wait_for(
                websocket.receive_text(), timeout=HELLO_TIMEOUT_SECONDS
            )
        except asyncio.TimeoutError:
            await conn.send(
                ServerError(
                    code="hello_timeout",
                    message="expected a hello frame within 10 seconds",
                )
            )
            await conn.close(WS_POLICY_VIOLATION)
            return
        except WebSocketDisconnect:
            return

        try:
            hello = parse_client_message(frame)
        except ProtocolError as exc:
            await conn.send(ServerError(code=exc.code, message=exc.detail))
            await conn.close(WS_POLICY_VIOLATION)
            return

        if not isinstance(hello, ClientHello):
            await conn.send(
                ServerError(
                    code="unexpected_frame",
                    message="the first frame must be a hello message",
                )
            )
            await conn.close(WS_POLICY_VIOLATION)
            return

        logger.info(
            "session %s opened by %s %s (protocol %d)",
            session_id,
            hello.client.platform,
            hello.client.app_version,
            hello.protocol,
        )

        await conn.send(
            ServerReady(
                session_id=session_id,
                capabilities=capabilities_for(
                    llm_configured=resolved.llm_configured,
                    memory_enabled=resolved.memory_enabled,
                    command_dispatch=resolved.command_device_dispatch,
                ),
                llm_configured=resolved.llm_configured,
                speech=dict(resolved.redacted()["speech"]),
            )
        )

        engine: AIEngine = app.state.ai_engine
        protocol_errors = 0
        pending: set[asyncio.Task[None]] = set()

        try:
            while True:
                raw = await websocket.receive_text()

                if len(raw.encode("utf-8")) > resolved.ws_max_message_bytes:
                    await conn.send(
                        ServerError(
                            code="message_too_large",
                            message="frame exceeds the configured size limit",
                        )
                    )
                    await conn.close(WS_MESSAGE_TOO_BIG)
                    return

                try:
                    message = parse_client_message(raw)
                except ProtocolError as exc:
                    protocol_errors += 1
                    await conn.send(ServerError(code=exc.code, message=exc.detail))
                    if protocol_errors >= MAX_PROTOCOL_ERRORS:
                        await conn.close(WS_POLICY_VIOLATION)
                        return
                    continue

                protocol_errors = 0

                if isinstance(message, ClientPing):
                    await conn.send(ServerPong())

                elif isinstance(message, ClientTranscript):
                    if len(message.text) > resolved.ws_max_transcript_chars:
                        await conn.send(
                            ServerError(
                                code="transcript_too_long",
                                message=(
                                    "transcript exceeds "
                                    f"{resolved.ws_max_transcript_chars} characters"
                                ),
                            )
                        )
                        continue

                    await conn.send(ServerAck(of="transcript"))

                    if not message.final:
                        # Interim recogniser result: acknowledge, never spend a
                        # provider call on a hypothesis the on-device engine is
                        # about to replace.
                        continue

                    task = asyncio.create_task(
                        _answer(conn, engine, session_id, message)
                    )
                    pending.add(task)
                    task.add_done_callback(pending.discard)

                else:  # ClientCancel - barge-in
                    for task in list(pending):
                        task.cancel()
                    pending.clear()
                    await conn.send(ServerAck(of="cancel"))

        except WebSocketDisconnect:
            logger.info("session %s closed by client", session_id)
        except Exception:  # pragma: no cover - defensive
            logger.exception("session %s failed", session_id)
            await conn.close(1011)
        finally:
            for task in list(pending):
                task.cancel()
            pending.clear()

    # ------------------------------------------------------------------ # Dashboard
    # Mounted last on purpose: Starlette matches routes in registration order,
    # so every API and WebSocket route above wins, and this only serves what is
    # left. StaticFiles(html=True) maps "/" to index.html and refuses any path
    # that escapes the directory.
    if UI_DIR.is_dir():
        app.mount("/", StaticFiles(directory=str(UI_DIR), html=True), name="ui")
    else:  # pragma: no cover - only if deployed without the ui/ directory
        logger.warning("dashboard assets not found at %s", UI_DIR)

    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    _settings = get_settings()
    uvicorn.run(
        "backend.main:app",
        host=_settings.jarvis_host,
        port=_settings.jarvis_port,
        log_level="info",
    )
