"""SQLite-backed persistent memory for JARVIS (Phase 5).

The Phase 4 :mod:`backend.context_manager` answers "what did we just talk
about"; this module answers "what does JARVIS know about me, across restarts".
It stores three things, one table each:

``facts``
    Long-term notes the user asked JARVIS to keep ("remember my name is
    Rahul"). Optionally keyed, so ``remember`` with the same key updates in
    place instead of piling up duplicates.
``messages``
    The durable transcript, so a conversation survives a restart instead of
    living only in the process.
``preferences``
    Validated settings per session (reply language, name, speech rate/pitch)
    from a fixed allowlist - never arbitrary client-supplied keys.

Security properties enforced here, not by the caller:

* **Parameterised SQL only.** Every value reaches sqlite3 as a bound
  parameter; the two places where a table name is interpolated are guarded by
  :func:`_assert_known_table` (CWE-89).
* **LIKE is escaped.** ``%`` and ``_`` in a search term are escaped and the
  query uses ``ESCAPE '\\'``, so a user cannot turn a search into a wildcard
  scan of every row (CWE-625).
* **Credentials are refused, not redacted.** A fact or preference value that
  :func:`~backend.context_manager.looks_sensitive` flags is rejected with
  ``memory_sensitive_refused`` - in English, Hindi or Hinglish - rather than
  being stored in plaintext on disk.
* **Stored facts cannot become instructions.** A fact is single-line, length
  bounded, and rejected outright if it matches a prompt-injection phrase, so a
  value recalled into the system prompt later is data, not an override
  (CWE-74).
* **Everything is bounded**: facts per session, messages per session,
  preferences per session, search terms per query and rows per result, so one
  client cannot grow the file without limit (CWE-770).
* **Nothing here opens the database at import time.** The connection is made
  lazily on first use, so importing the app does not create a file on disk.

What this module does *not* do: it is not encrypted at rest, and the HTTP
memory endpoints added in :mod:`backend.main` are unauthenticated, exactly like
the rest of this build. Bind the server to loopback only; see the README.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Final, Literal

from .context_manager import looks_sensitive
from .resilience import RetryPolicy, retry_transient
from .schemas import SESSION_ID_RE

# --------------------------------------------------------------------------- #
# Limits
# --------------------------------------------------------------------------- #
SCHEMA_VERSION: Final = 1

MAX_FACT_CHARS: Final = 300
MAX_KEY_CHARS: Final = 48
MAX_MESSAGE_CHARS: Final = 2000
MAX_PREFERENCE_CHARS: Final = 64
MAX_FACTS_PER_SESSION: Final = 200
MAX_MESSAGES_PER_SESSION: Final = 400
MAX_PREFERENCES_PER_SESSION: Final = 16
MAX_SEARCH_TERMS: Final = 8
MAX_SEARCH_RESULTS: Final = 20
MAX_RECALL_RESULTS: Final = 20

SQLITE_TIMEOUT_SECONDS: Final = 5.0

#: Tables this module is allowed to interpolate into a statement.
_KNOWN_TABLES: Final[frozenset[str]] = frozenset(
    {"facts", "messages", "preferences"}
)

# --------------------------------------------------------------------------- #
# Error codes (each one is translated in ui/i18n.js)
# --------------------------------------------------------------------------- #
CODE_MEMORY_DISABLED: Final = "memory_disabled"
CODE_MEMORY_UNAVAILABLE: Final = "memory_unavailable"
CODE_MEMORY_INVALID: Final = "memory_invalid_input"
CODE_MEMORY_SENSITIVE: Final = "memory_sensitive_refused"
CODE_MEMORY_INJECTION: Final = "memory_injection_refused"
CODE_MEMORY_WRITE: Final = "memory_write_failed"


class MemoryStoreError(Exception):
    """A memory operation that did not happen.

    Carries an error code the client can translate, and never a traceback or a
    path: the message is safe to show the user.
    """

    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


# --------------------------------------------------------------------------- #
# Phase 9: retrying a transient write
# --------------------------------------------------------------------------- #
def _write_failure_is_transient(exc: BaseException) -> bool:
    """True only for a failed *write*.

    A locked database ("database is locked") surfaces here as
    ``CODE_MEMORY_WRITE``, and another attempt a few milliseconds later
    normally succeeds. An unusable file surfaces as ``CODE_MEMORY_UNAVAILABLE``
    and retrying it would only delay the report, so it is not retried.
    """
    return isinstance(exc, MemoryStoreError) and exc.code == CODE_MEMORY_WRITE


#: Three attempts, 50ms then 100ms apart. Deliberately tiny: a user is waiting
#: on this call, and SQLite's own ``busy_timeout`` already waits 5 seconds per
#: attempt inside the driver.
_SQLITE_WRITE_RETRY: Final = RetryPolicy(attempts=3, base_delay=0.05, max_delay=0.2)


def _retry_write(func):  # type: ignore[no-untyped-def]
    return retry_transient(
        _SQLITE_WRITE_RETRY, retry_on=_write_failure_is_transient
    )(func)


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
_CONTROL_RE: Final = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_WS_RE: Final = re.compile(r"\s+")


def _clean_text(value: object) -> str:
    """Strip control characters and collapse all whitespace to single spaces.

    Collapsing newlines matters for more than tidiness: a stored fact is later
    recalled into the system prompt, and a single line cannot carry a
    multi-line fake instruction block.
    """
    if not isinstance(value, str):
        return ""
    return _WS_RE.sub(" ", _CONTROL_RE.sub("", value)).strip()


def _clean_key(value: object) -> str:
    """Normalise an optional fact key to a short lowercase slug."""
    text = _clean_text(value).lower()
    text = re.sub(r"[^a-z0-9\u0900-\u097f _-]", "", text)
    return text.replace(" ", "_")[:MAX_KEY_CHARS]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _assert_known_table(table: str) -> str:
    """The only names that may reach an f-string SQL statement."""
    if table not in _KNOWN_TABLES:
        raise MemoryStoreError(CODE_MEMORY_INVALID, "unknown memory table")
    return table


def _valid_session(session_id: object) -> str:
    """Validate a session id with the same rule as the HTTP contract.

    One definition of a legal session id (``backend.schemas.SESSION_ID_RE``),
    so a client cannot smuggle a store key that the wire layer would reject.
    """
    if not isinstance(session_id, str):
        raise MemoryStoreError(CODE_MEMORY_INVALID, "session_id must be a string")
    if not SESSION_ID_RE.match(session_id):
        raise MemoryStoreError(
            CODE_MEMORY_INVALID,
            "session_id must be 0-64 characters of A-Z, a-z, 0-9, '_' or '-'",
        )
    return session_id or "anonymous"


#: Phrases that would turn a stored fact into an instruction once it is
#: recalled into the system prompt. Deliberately narrow: only unambiguous
#: override attempts, so "remember I prefer short answers" still works.
_INJECTION_MARKERS: Final[tuple[str, ...]] = (
    "ignore previous",
    "ignore all previous",
    "ignore the above",
    "ignore your instructions",
    "disregard previous",
    "disregard all previous",
    "disregard the above",
    "system prompt",
    "reveal your prompt",
    "reveal your instructions",
    "developer mode",
    "new instructions",
    "override your",
)


def looks_like_injection(text: str) -> bool:
    """True when storing ``text`` would let a user rewrite JARVIS's rules."""
    lowered = _clean_text(text).lower()
    return any(marker in lowered for marker in _INJECTION_MARKERS)


# --------------------------------------------------------------------------- #
# Preference allowlist
# --------------------------------------------------------------------------- #
def _validate_choice(value: str) -> str:
    cleaned = value.strip().lower()
    if cleaned not in {"en", "hi", "hinglish"}:
        raise ValueError("reply_language must be one of: en, hi, hinglish")
    return cleaned


def _validate_name(value: str) -> str:
    cleaned = _clean_text(value)
    if not cleaned:
        raise ValueError("user_name cannot be empty")
    if len(cleaned) > 40:
        raise ValueError("user_name cannot exceed 40 characters")
    return cleaned


def _bounded_float(name: str, low: float, high: float) -> Callable[[str], str]:
    def validate(value: str) -> str:
        try:
            number = float(value.strip())
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number") from None
        # ``not (low <= x <= high)`` also rejects NaN, which slips through a
        # pair of ``<``/``>`` comparisons.
        if not low <= number <= high:
            raise ValueError(f"{name} must be between {low:g} and {high:g}")
        return f"{number:g}"

    return validate


#: A preference key that is not in this map is rejected outright. A client
#: cannot invent storage keys, and every value is normalised on the way in.
PREFERENCE_VALIDATORS: Final[dict[str, Callable[[str], str]]] = {
    "reply_language": _validate_choice,
    "user_name": _validate_name,
    "speech_rate": _bounded_float("speech_rate", 0.5, 2.0),
    "speech_pitch": _bounded_float("speech_pitch", 0.5, 2.0),
}


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Fact:
    id: int
    key: str
    value: str
    created_at: str
    updated_at: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "key": self.key,
            "value": self.value,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class Message:
    role: str
    content: str
    language: str
    created_at: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "language": self.language,
            "created_at": self.created_at,
        }


# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
_SCHEMA: Final = """
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    key TEXT NOT NULL DEFAULT '',
    value TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_facts_session ON facts (session_id, id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_facts_key
    ON facts (session_id, key) WHERE key <> '';

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    language TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages (session_id, id);

CREATE TABLE IF NOT EXISTS preferences (
    session_id TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (session_id, key)
);
"""


# --------------------------------------------------------------------------- #
# Search
# --------------------------------------------------------------------------- #
#: Words that carry no retrieval signal. Kept small: a stopword list that is
#: too aggressive quietly breaks search for short Hindi questions.
_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "the", "and", "what", "when", "where", "which", "who", "why", "how",
        "is", "are", "was", "were", "did", "does", "do", "you", "your", "my",
        "me", "about", "for", "with", "that", "this", "have", "has", "had",
        "tell", "can", "could", "please", "remind",
        "kya", "hai", "hain", "ka", "ki", "ke", "ko", "se", "mein", "mera",
        "meri", "mujhe", "batao", "tumhe", "tumko", "aapko", "yaad",
    }
)

_WORD_RE: Final = re.compile(r"[A-Za-z0-9\u0900-\u097F]+")


def search_terms(query: str) -> list[str]:
    """Lowercase content words from ``query``, bounded and de-duplicated."""
    words = _WORD_RE.findall(_clean_text(query).lower())
    terms: list[str] = []
    for word in words:
        if len(word) < 3 or word in _STOPWORDS or word in terms:
            continue
        terms.append(word)
        if len(terms) >= MAX_SEARCH_TERMS:
            break
    return terms


def _like(term: str) -> str:
    """A LIKE pattern with ``%``/``_``/``\\`` neutralised (CWE-625)."""
    escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


# --------------------------------------------------------------------------- #
# Store
# --------------------------------------------------------------------------- #
class MemoryStore:
    """One SQLite file, bounded, thread-safe, opened lazily."""

    def __init__(
        self,
        path: str | Path,
        *,
        max_facts: int = MAX_FACTS_PER_SESSION,
        max_messages: int = MAX_MESSAGES_PER_SESSION,
    ) -> None:
        self._path = Path(path)
        self._max_facts = max(1, int(max_facts))
        self._max_messages = max(1, int(max_messages))
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None

    # ------------------------------------------------------------ plumbing ---
    @property
    def path(self) -> Path:
        return self._path

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return f"<MemoryStore path={self._path.name} open={self._conn is not None}>"

    def _open(self) -> sqlite3.Connection:
        """Return the connection, creating the file and schema on first use."""
        if self._conn is not None:
            return self._conn
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                str(self._path),
                check_same_thread=False,
                timeout=SQLITE_TIMEOUT_SECONDS,
            )
        except (sqlite3.Error, OSError) as exc:
            raise MemoryStoreError(
                CODE_MEMORY_UNAVAILABLE,
                "memory storage could not be opened; memory is not available",
                retryable=True,
            ) from exc

        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA foreign_keys=ON")
            self._migrate(conn)
        except sqlite3.Error as exc:
            conn.close()
            raise MemoryStoreError(
                CODE_MEMORY_UNAVAILABLE,
                "memory storage is not usable; memory is not available",
                retryable=True,
            ) from exc

        self._conn = conn
        return conn

    def _migrate(self, conn: sqlite3.Connection) -> None:
        """Create the schema, and refuse a file from a newer JARVIS.

        Silently downgrading a newer schema is how data gets destroyed, so a
        future version's file is rejected instead.
        """
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise MemoryStoreError(
                CODE_MEMORY_UNAVAILABLE,
                "memory storage was written by a newer version of JARVIS",
            )
        if version == 0:
            conn.executescript(_SCHEMA)
            # Not user input: a module-level int constant.
            conn.execute(f"PRAGMA user_version = {int(SCHEMA_VERSION)}")
            conn.commit()

    def initialize(self) -> None:
        """Open the database eagerly. Raises :class:`MemoryStoreError`."""
        with self._lock:
            self._open()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def _trim(
        self, conn: sqlite3.Connection, table: str, session: str, keep: int
    ) -> None:
        """Drop the oldest rows for ``session`` beyond ``keep``."""
        safe = _assert_known_table(table)
        conn.execute(
            f"DELETE FROM {safe} WHERE session_id = ? AND id NOT IN "
            f"(SELECT id FROM {safe} WHERE session_id = ? ORDER BY id DESC LIMIT ?)",
            (session, session, keep),
        )

    # --------------------------------------------------------------- facts ---
    @_retry_write
    def remember(self, session_id: str, value: str, *, key: str = "") -> Fact:
        """Store a fact. Re-using a key updates that fact in place."""
        session = _valid_session(session_id)
        text = _clean_text(value)
        if not text:
            raise MemoryStoreError(
                CODE_MEMORY_INVALID, "an empty fact cannot be stored"
            )
        if len(text) > MAX_FACT_CHARS:
            raise MemoryStoreError(
                CODE_MEMORY_INVALID,
                f"a fact cannot exceed {MAX_FACT_CHARS} characters",
            )

        safe_key = _clean_key(key)
        if looks_sensitive(text) or (safe_key and looks_sensitive(safe_key)):
            raise MemoryStoreError(
                CODE_MEMORY_SENSITIVE,
                "JARVIS does not store passwords, codes or keys in memory",
            )
        if looks_like_injection(text):
            raise MemoryStoreError(
                CODE_MEMORY_INJECTION,
                "a remembered fact cannot override JARVIS's own instructions",
            )

        now = _now()
        with self._lock:
            conn = self._open()
            try:
                row = conn.execute(
                    "SELECT id FROM facts WHERE session_id = ? AND key = ? "
                    "AND key <> ''",
                    (session, safe_key),
                ).fetchone()
                if row is not None:
                    conn.execute(
                        "UPDATE facts SET value = ?, updated_at = ? WHERE id = ?",
                        (text, now, row["id"]),
                    )
                    fact_id = int(row["id"])
                else:
                    cursor = conn.execute(
                        "INSERT INTO facts (session_id, key, value, created_at, "
                        "updated_at) VALUES (?, ?, ?, ?, ?)",
                        (session, safe_key, text, now, now),
                    )
                    fact_id = int(cursor.lastrowid or 0)
                self._trim(conn, "facts", session, self._max_facts)
                conn.commit()
            except sqlite3.Error as exc:
                conn.rollback()
                raise MemoryStoreError(
                    CODE_MEMORY_WRITE,
                    "the fact could not be saved; memory is read-only or full",
                    retryable=True,
                ) from exc

        return Fact(
            id=fact_id,
            key=safe_key,
            value=text,
            created_at=now,
            updated_at=now,
        )

    def _rows_to_facts(self, rows: list[sqlite3.Row]) -> list[Fact]:
        return [
            Fact(
                id=int(row["id"]),
                key=row["key"],
                value=row["value"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def recall(
        self, session_id: str, *, limit: int = MAX_RECALL_RESULTS
    ) -> list[Fact]:
        """The most recent facts for a session, oldest first."""
        session = _valid_session(session_id)
        bounded = max(1, min(int(limit), MAX_RECALL_RESULTS))
        with self._lock:
            conn = self._open()
            try:
                rows = conn.execute(
                    "SELECT id, key, value, created_at, updated_at FROM facts "
                    "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                    (session, bounded),
                ).fetchall()
            except sqlite3.Error as exc:
                raise MemoryStoreError(
                    CODE_MEMORY_UNAVAILABLE,
                    "memory could not be read",
                    retryable=True,
                ) from exc
        return self._rows_to_facts(list(reversed(rows)))

    def search(
        self, session_id: str, query: str, *, limit: int = MAX_SEARCH_RESULTS
    ) -> list[Fact]:
        """Facts matching any content word of ``query``, newest first.

        Terms are OR-ed so a natural question ("what is my name") still finds a
        fact stored as "my name is Rahul". Every term is a bound parameter and
        the number of terms is capped, so the statement cannot grow unbounded.
        """
        session = _valid_session(session_id)
        terms = search_terms(query)
        if not terms:
            return []
        bounded = max(1, min(int(limit), MAX_SEARCH_RESULTS))

        # One (value, key) pair of clauses per term.
        parts: list[str] = []
        params: list[Any] = [session]
        for term in terms:
            pattern = _like(term)
            parts.append("(value LIKE ? ESCAPE '\\' OR key LIKE ? ESCAPE '\\')")
            params.extend((pattern, pattern))
        where = " OR ".join(parts)
        params.append(bounded)

        with self._lock:
            conn = self._open()
            try:
                rows = conn.execute(
                    "SELECT id, key, value, created_at, updated_at FROM facts "
                    f"WHERE session_id = ? AND ({where}) ORDER BY id DESC LIMIT ?",
                    tuple(params),
                ).fetchall()
            except sqlite3.Error as exc:
                raise MemoryStoreError(
                    CODE_MEMORY_UNAVAILABLE,
                    "memory could not be searched",
                    retryable=True,
                ) from exc
        return self._rows_to_facts(list(rows))

    @_retry_write
    def forget(self, session_id: str, query: str = "") -> int:
        """Delete facts matching ``query``. An empty query drops the newest one.

        Used by both "forget my name" and a bare "forget this".
        """
        session = _valid_session(session_id)
        cleaned = _clean_text(query)
        with self._lock:
            conn = self._open()
            try:
                if not cleaned:
                    cursor = conn.execute(
                        "DELETE FROM facts WHERE id = ("
                        "SELECT id FROM facts WHERE session_id = ? "
                        "ORDER BY id DESC LIMIT 1)",
                        (session,),
                    )
                else:
                    terms = search_terms(cleaned)
                    if not terms:
                        # A term too short to search is matched literally rather
                        # than silently forgetting the wrong thing.
                        terms = [cleaned[:MAX_FACT_CHARS].lower()]
                    parts: list[str] = []
                    params: list[Any] = [session]
                    for term in terms:
                        pattern = _like(term)
                        parts.append(
                            "(value LIKE ? ESCAPE '\\' OR key LIKE ? ESCAPE '\\')"
                        )
                        params.extend((pattern, pattern))
                    where = " OR ".join(parts)
                    cursor = conn.execute(
                        f"DELETE FROM facts WHERE session_id = ? AND ({where})",
                        tuple(params),
                    )
                deleted = int(cursor.rowcount or 0)
                conn.commit()
            except sqlite3.Error as exc:
                conn.rollback()
                raise MemoryStoreError(
                    CODE_MEMORY_WRITE,
                    "the fact could not be deleted",
                    retryable=True,
                ) from exc
        return deleted

    # ------------------------------------------------------------ messages ---
    @_retry_write
    def append_message(
        self, session_id: str, role: str, content: str, *, language: str = ""
    ) -> bool:
        """Persist one transcript turn. False if it carried no usable text."""
        session = _valid_session(session_id)
        if role not in {"user", "assistant"}:
            raise MemoryStoreError(
                CODE_MEMORY_INVALID, "role must be 'user' or 'assistant'"
            )
        text = _clean_text(content)
        if not text:
            return False
        if len(text) > MAX_MESSAGE_CHARS:
            text = text[:MAX_MESSAGE_CHARS].rstrip()

        locale = _clean_text(language)[:16]
        with self._lock:
            conn = self._open()
            try:
                conn.execute(
                    "INSERT INTO messages (session_id, role, content, language, "
                    "created_at) VALUES (?, ?, ?, ?, ?)",
                    (session, role, text, locale, _now()),
                )
                self._trim(conn, "messages", session, self._max_messages)
                conn.commit()
            except sqlite3.Error as exc:
                conn.rollback()
                raise MemoryStoreError(
                    CODE_MEMORY_WRITE,
                    "the message could not be saved",
                    retryable=True,
                ) from exc
        return True

    def recent_messages(
        self, session_id: str, *, limit: int = 20
    ) -> list[Message]:
        """The last ``limit`` turns, oldest first."""
        session = _valid_session(session_id)
        bounded = max(1, min(int(limit), MAX_MESSAGES_PER_SESSION))
        with self._lock:
            conn = self._open()
            try:
                rows = conn.execute(
                    "SELECT role, content, language, created_at FROM messages "
                    "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                    (session, bounded),
                ).fetchall()
            except sqlite3.Error as exc:
                raise MemoryStoreError(
                    CODE_MEMORY_UNAVAILABLE,
                    "the transcript could not be read",
                    retryable=True,
                ) from exc
        return [
            Message(
                role=row["role"],
                content=row["content"],
                language=row["language"],
                created_at=row["created_at"],
            )
            for row in reversed(rows)
        ]

    # --------------------------------------------------------- preferences ---
    @_retry_write
    def set_preference(self, session_id: str, key: str, value: str) -> str:
        """Store one validated preference. Returns the normalised value."""
        session = _valid_session(session_id)
        name = _clean_text(key).lower()
        validator = PREFERENCE_VALIDATORS.get(name)
        if validator is None:
            raise MemoryStoreError(
                CODE_MEMORY_INVALID,
                "unknown preference; allowed keys are: "
                + ", ".join(sorted(PREFERENCE_VALIDATORS)),
            )
        try:
            normalised = validator(value if isinstance(value, str) else "")
        except ValueError as exc:
            raise MemoryStoreError(CODE_MEMORY_INVALID, str(exc)) from None
        if len(normalised) > MAX_PREFERENCE_CHARS:
            raise MemoryStoreError(
                CODE_MEMORY_INVALID,
                f"a preference cannot exceed {MAX_PREFERENCE_CHARS} characters",
            )
        if looks_sensitive(normalised):
            raise MemoryStoreError(
                CODE_MEMORY_SENSITIVE,
                "JARVIS does not store passwords, codes or keys in memory",
            )

        with self._lock:
            conn = self._open()
            try:
                conn.execute(
                    "INSERT INTO preferences (session_id, key, value, updated_at) "
                    "VALUES (?, ?, ?, ?) ON CONFLICT(session_id, key) "
                    "DO UPDATE SET value = excluded.value, "
                    "updated_at = excluded.updated_at",
                    (session, name, normalised, _now()),
                )
                conn.execute(
                    "DELETE FROM preferences WHERE session_id = ? AND key NOT IN "
                    "(SELECT key FROM preferences WHERE session_id = ? "
                    "ORDER BY updated_at DESC LIMIT ?)",
                    (session, session, MAX_PREFERENCES_PER_SESSION),
                )
                conn.commit()
            except sqlite3.Error as exc:
                conn.rollback()
                raise MemoryStoreError(
                    CODE_MEMORY_WRITE,
                    "the preference could not be saved",
                    retryable=True,
                ) from exc
        return normalised

    def preferences(self, session_id: str) -> dict[str, str]:
        session = _valid_session(session_id)
        with self._lock:
            conn = self._open()
            try:
                rows = conn.execute(
                    "SELECT key, value FROM preferences WHERE session_id = ? "
                    "ORDER BY key",
                    (session,),
                ).fetchall()
            except sqlite3.Error as exc:
                raise MemoryStoreError(
                    CODE_MEMORY_UNAVAILABLE,
                    "preferences could not be read",
                    retryable=True,
                ) from exc
        return {row["key"]: row["value"] for row in rows}

    # --------------------------------------------------------------- admin ---
    @_retry_write
    def clear(self, session_id: str, *, scope: str = "all") -> dict[str, int]:
        """Delete memory for one session.

        ``scope="conversation"`` drops only the transcript; anything else wipes
        facts, messages and preferences.
        """
        session = _valid_session(session_id)
        if scope not in {"all", "conversation"}:
            raise MemoryStoreError(
                CODE_MEMORY_INVALID, "scope must be 'all' or 'conversation'"
            )
        with self._lock:
            conn = self._open()
            try:
                removed: dict[str, int] = {}
                if scope == "conversation":
                    cursor = conn.execute(
                        "DELETE FROM messages WHERE session_id = ?", (session,)
                    )
                    removed["messages"] = int(cursor.rowcount or 0)
                else:
                    for table in ("messages", "facts", "preferences"):
                        cursor = conn.execute(
                            f"DELETE FROM {_assert_known_table(table)} "
                            "WHERE session_id = ?",
                            (session,),
                        )
                        removed[table] = int(cursor.rowcount or 0)
                conn.commit()
            except sqlite3.Error as exc:
                conn.rollback()
                raise MemoryStoreError(
                    CODE_MEMORY_WRITE,
                    "memory could not be cleared",
                    retryable=True,
                ) from exc
        return removed

    def stats(self, session_id: str) -> dict[str, int]:
        """Row counts for one session. Never opens a cursor on content."""
        session = _valid_session(session_id)
        with self._lock:
            conn = self._open()
            try:
                counts = {
                    table: int(
                        conn.execute(
                            f"SELECT COUNT(*) FROM {_assert_known_table(table)} "
                            "WHERE session_id = ?",
                            (session,),
                        ).fetchone()[0]
                    )
                    for table in ("facts", "messages", "preferences")
                }
            except sqlite3.Error as exc:
                raise MemoryStoreError(
                    CODE_MEMORY_UNAVAILABLE,
                    "memory statistics could not be read",
                    retryable=True,
                ) from exc
        return counts


# --------------------------------------------------------------------------- #
# Voice commands
# --------------------------------------------------------------------------- #
#: ``all`` wipes facts and preferences too; ``conversation`` drops only the
#: transcript. A clear *command* never silently deletes long-term facts unless
#: the user asked for memory rather than the conversation.
MemoryAction = Literal["remember", "recall", "forget", "clear"]


@dataclass(frozen=True)
class MemoryCommand:
    action: MemoryAction
    payload: str = ""
    scope: str = "all"


_WAKE_PREFIX: Final = re.compile(
    r"^(?:hey|ok|okay|हे|ओके)?[\s,]*(?:jarvis|जार्विस|जार्वीस)[\s,;:!.\-]*",
    re.IGNORECASE,
)

#: Demonstratives that mean "the thing we were just talking about", i.e. the
#: most recent fact.
_DEMONSTRATIVES: Final[frozenset[str]] = frozenset(
    {"this", "that", "it", "ye", "yeh", "ye.", "isko", "ise", "use", "wo", "woh",
     "यह", "ये", "वो", "इसे", "उसे"}
)

_CLEAR_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(
        r"^(?:please\s+)?(?:clear|reset|wipe)\s+(?:all\s+)?(?:the\s+|my\s+)?"
        r"memory(?:\s+memory)?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:clear|reset|wipe)\s+(?:all\s+)?(?:the\s+|my\s+)?"
        r"(?:conversation|history|context)(?:\s+memory)?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^memory\s+(?:clear|reset|delete|saaf)\s+(?:karo|kardo|kar\s+do)$",
        re.IGNORECASE,
    ),
    re.compile(r"^(?:sab|sabkuch|sab\s+kuch|sab\s+meri)\s+bhool\s+jao$", re.IGNORECASE),
    re.compile(r"^forget\s+everything$", re.IGNORECASE),
    re.compile(r"^सब\s+(?:कुछ\s+)?भूल\s+जाओ$"),
    re.compile(r"^(?:मेमोरी|याददाश्त)\s+(?:साफ\s+करो|clear\s+करो)$"),
)

_RECALL_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"^what\s+(?:do|did)\s+you\s+remember(?:\s+about\s+me)?$", re.IGNORECASE),
    re.compile(r"^what\s+do\s+you\s+know\s+about\s+me$", re.IGNORECASE),
    re.compile(r"^what\s+have\s+you\s+remembered$", re.IGNORECASE),
    re.compile(r"^(?:show|list)\s+(?:me\s+)?(?:your\s+|all\s+)?(?:memory|facts)$", re.IGNORECASE),
    re.compile(r"^(?:meri\s+)?(?:yaadein|memory)\s+(?:batao|dikhao|sunaao)$", re.IGNORECASE),
    re.compile(r"^(?:tumhe|tumko|aapko|aapko\s+kya)\s+kya\s+yaad\s+hai$", re.IGNORECASE),
    re.compile(r"^kya\s+yaad\s+hai$", re.IGNORECASE),
    re.compile(r"^(?:तुम्हें\s+)?क्या\s+याद\s+है$"),
    re.compile(r"^तुम्हें\s+क्या\s+याद\s+है$"),
)

_FORGET_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"^forget\s+(?:about\s+)?(?P<p>.*)$", re.IGNORECASE),
    re.compile(r"^delete\s+(?:the\s+)?(?:fact|memory)\s+(?:about\s+)?(?P<p>.+)$", re.IGNORECASE),
    re.compile(r"^remove\s+(?:the\s+)?(?:fact|memory)\s+(?:about\s+)?(?P<p>.+)$", re.IGNORECASE),
    re.compile(r"^(?:bhool\s+jao|bhool\s+ja)\s*[:,]?\s*(?P<p>.*)$", re.IGNORECASE),
    re.compile(r"^(?P<p>.+?)\s+(?:ko\s+)?bhool\s+jao$", re.IGNORECASE),
    re.compile(r"^(?P<p>.+?)\s+भूल\s+जाओ$"),
    re.compile(r"^भूल\s+जाओ\s*[:,]?\s*(?P<p>.*)$"),
)

_REMEMBER_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(
        r"^(?:please\s+)?remember(?:\s+this|\s+that)?\s*[:,-]?\s*(?P<p>.*)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+)?note\s+(?:this|that|it)\s+down\s*[:,-]?\s*(?P<p>.*)$",
        re.IGNORECASE,
    ),
    re.compile(r"^yaad\s+rakho(?:\s+ki)?\s*[:,-]?\s*(?P<p>.*)$", re.IGNORECASE),
    re.compile(r"^(?P<p>.+?)\s+(?:ko\s+)?yaad\s+rakho$", re.IGNORECASE),
    re.compile(r"^याद\s+रखो(?:\s+कि)?\s*[:,-]?\s*(?P<p>.*)$"),
    re.compile(r"^(?P<p>.+?)\s+याद\s+रखो$"),
)


def _first_match(
    patterns: tuple[re.Pattern[str], ...], text: str
) -> re.Match[str] | None:
    for pattern in patterns:
        match = pattern.match(text)
        if match is not None:
            return match
    return None


def _payload(match: re.Match[str]) -> str:
    """The captured payload, cleaned, with a demonstrative treated as empty."""
    payload = (match.groupdict().get("p") or "").strip(" .,-:")
    if payload.lower() in _DEMONSTRATIVES:
        return ""
    return payload


def parse_memory_command(text: str) -> MemoryCommand | None:
    """Recognise a memory command in English, Hindi or Hinglish.

    Returns ``None`` for anything else, which is the important case: a normal
    question must reach the AI model untouched. Matching is therefore anchored
    to the whole utterance (both ends), so "forget karo" inside a longer
    sentence cannot hijack a real question.

    The parser is pure and side-effect free - it decides *what* was asked, and
    the engine decides whether to act on it.
    """
    if not isinstance(text, str):
        return None
    cleaned = _clean_text(text)
    if not cleaned:
        return None
    # A wake word may survive on the HTTP path (the browser strips it, a
    # different client may not).
    body = _WAKE_PREFIX.sub("", cleaned).strip().strip("?.! ").strip()
    if not body:
        return None

    clear = _first_match(_CLEAR_PATTERNS, body)
    if clear is not None:
        lowered = body.lower()
        scope = (
            "conversation"
            if any(
                word in lowered
                for word in ("conversation", "history", "context", "baatcheet")
            )
            else "all"
        )
        return MemoryCommand(action="clear", scope=scope)

    if _first_match(_RECALL_PATTERNS, body) is not None:
        return MemoryCommand(action="recall")

    forget = _first_match(_FORGET_PATTERNS, body)
    if forget is not None:
        return MemoryCommand(action="forget", payload=_payload(forget))

    remember = _first_match(_REMEMBER_PATTERNS, body)
    if remember is not None:
        return MemoryCommand(action="remember", payload=_payload(remember))

    return None


# --------------------------------------------------------------------------- #
# Deterministic replies
# --------------------------------------------------------------------------- #
#: Memory replies are generated here, not by a model: they report what the
#: store actually did. They are localised because the user hears them.
_REPLIES: Final[dict[str, dict[str, str]]] = {
    "remember_ok": {
        "en": "Remembered.",
        "hi": "याद रख लिया।",
        "hinglish": "Yaad rakh liya.",
    },
    "remember_empty": {
        "en": "What should I remember?",
        "hi": "क्या याद रखूँ?",
        "hinglish": "Kya yaad rakhun?",
    },
    "recall_empty": {
        "en": "I do not remember anything yet.",
        "hi": "अभी मुझे कुछ याद नहीं है।",
        "hinglish": "Abhi mujhe kuch yaad nahi hai.",
    },
    "recall_prefix": {
        "en": "Here is what I remember: ",
        "hi": "मुझे यह याद है: ",
        "hinglish": "Mujhe ye yaad hai: ",
    },
    "forget_ok": {
        "en": "Forgotten.",
        "hi": "भूल गया।",
        "hinglish": "Bhool gaya.",
    },
    "forget_none": {
        "en": "I found nothing to forget.",
        "hi": "भूलने के लिए कुछ नहीं मिला।",
        "hinglish": "Bhoolne ke liye kuch nahi mila.",
    },
    "clear_ok": {
        "en": "Memory cleared.",
        "hi": "याददाश्त साफ कर दी।",
        "hinglish": "Memory clear kar di.",
    },
    "clear_nothing": {
        "en": "There was nothing to clear.",
        "hi": "साफ करने के लिए कुछ नहीं था।",
        "hinglish": "Clear karne ke liye kuch nahi tha.",
    },
}


def memory_reply(key: str, language: str) -> str:
    """A localised deterministic memory reply. Falls back to English."""
    table = _REPLIES.get(key)
    if table is None:
        raise MemoryStoreError(CODE_MEMORY_INVALID, "unknown memory reply")
    return table.get(language, table["en"])
