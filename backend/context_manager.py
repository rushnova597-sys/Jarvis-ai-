"""Bounded, per-session conversation context.

This is the Phase 4 half of "smart memory": just enough history for the model
to resolve a follow-up ("aur uske baad?" / "why?") to the turn it refers to.
Durable, cross-session memory on SQLite is Phase 7 and is not attempted here.

Every limit in this module exists to stop one client from growing the process:

* ``max_turns`` caps the history replayed to the model per session,
* ``MAX_MESSAGE_CHARS`` caps a single stored message,
* ``max_sessions`` caps how many sessions are held at once, with LRU eviction,
* ``MAX_STORED_CHARS`` caps the total text held in memory.

Two correctness details that are easy to get wrong:

* The trimmed history always starts with a ``user`` turn. Chat-completions
  endpoints reject, or silently mis-handle, a history whose first message is an
  orphaned ``assistant`` turn - which is what naive "drop the oldest message"
  trimming produces.
* :func:`looks_sensitive` is a refusal gate, not a redactor. Credential-shaped
  text is never stored *and* never forwarded to the provider.
"""

from __future__ import annotations

import re
import threading
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Final

#: Chat roles that may be stored. ``system`` is built per request by the engine
#: and is deliberately not storable, so a client cannot inject one.
VALID_ROLES: Final[frozenset[str]] = frozenset({"user", "assistant"})

DEFAULT_MAX_TURNS: Final = 12
MAX_MESSAGE_CHARS: Final = 2000
MAX_SESSIONS: Final = 64
MAX_STORED_CHARS: Final = 120_000

#: Control characters other than tab/newline, plus the C1 range.
_CONTROL_RE: Final = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def _clean(text: str) -> str:
    """Strip control characters and collapse runs of whitespace."""
    if not isinstance(text, str):
        return ""
    return re.sub(r"[ \t]+", " ", _CONTROL_RE.sub("", text)).strip()


@dataclass(frozen=True)
class Turn:
    role: str
    content: str

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


class ConversationContext:
    """History for exactly one session."""

    def __init__(self, session_id: str, max_turns: int = DEFAULT_MAX_TURNS) -> None:
        self.session_id = session_id
        self._max_turns = max(1, int(max_turns))
        self._turns: deque[Turn] = deque()

    def add(self, role: str, content: str) -> bool:
        """Append a turn. Returns False if it carried no usable text."""
        if role not in VALID_ROLES:
            raise ValueError(f"role must be one of {sorted(VALID_ROLES)}, got {role!r}")

        text = _clean(content)
        if not text:
            return False
        if len(text) > MAX_MESSAGE_CHARS:
            text = text[:MAX_MESSAGE_CHARS].rstrip()

        self._turns.append(Turn(role=role, content=text))
        self._trim()
        return True

    def _trim(self) -> None:
        while len(self._turns) > self._max_turns:
            self._turns.popleft()
        # A transcript must open with a user turn; drop orphaned assistant
        # messages left at the head by the length cap above.
        while self._turns and self._turns[0].role != "user":
            self._turns.popleft()

    def snapshot(self) -> list[Turn]:
        """Copy of the stored turns, oldest first."""
        return list(self._turns)

    def clear(self) -> None:
        self._turns.clear()

    def char_count(self) -> int:
        return sum(len(turn.content) for turn in self._turns)

    def __len__(self) -> int:
        return len(self._turns)

    def __repr__(self) -> str:
        return f"<ConversationContext session={self.session_id[:8]} turns={len(self._turns)}>"


class ContextStore:
    """Session id -> :class:`ConversationContext`, bounded and thread-safe.

    The lock is a plain :class:`threading.Lock` rather than an asyncio one so
    the store stays safe when the test client drives the app from another
    thread, and because no ``await`` ever happens while it is held.
    """

    def __init__(
        self,
        *,
        max_turns: int = DEFAULT_MAX_TURNS,
        max_sessions: int = MAX_SESSIONS,
    ) -> None:
        self._max_turns = max_turns
        self._max_sessions = max(1, int(max_sessions))
        self._contexts: "OrderedDict[str, ConversationContext]" = OrderedDict()
        self._lock = threading.Lock()

    def for_session(self, session_id: str) -> ConversationContext:
        """Get or create the context for ``session_id``, marking it recent."""
        key = session_id or "anonymous"
        with self._lock:
            context = self._contexts.get(key)
            if context is None:
                while len(self._contexts) >= self._max_sessions:
                    self._contexts.popitem(last=False)
                context = ConversationContext(key, self._max_turns)
                self._contexts[key] = context
            else:
                self._contexts.move_to_end(key)
            self._enforce_char_budget(keep=key)
            return context

    def _enforce_char_budget(self, keep: str) -> None:
        """Evict the oldest sessions until the store is under its char cap.

        The caller must already hold ``self._lock``. ``keep`` is never evicted,
        so a request can never lose the history it is about to use. The check
        runs on access rather than on every :meth:`ConversationContext.add`
        because the context does not know about the store.
        """
        total = sum(ctx.char_count() for ctx in self._contexts.values())
        for old_key in list(self._contexts):
            if total <= MAX_STORED_CHARS:
                break
            if old_key == keep:
                continue
            total -= self._contexts[old_key].char_count()
            self._contexts.pop(old_key, None)

    def reset(self, session_id: str) -> bool:
        """Drop one session's history. True if there was any."""
        with self._lock:
            return self._contexts.pop(session_id, None) is not None

    def clear(self) -> None:
        with self._lock:
            self._contexts.clear()

    @property
    def session_count(self) -> int:
        with self._lock:
            return len(self._contexts)

    def total_chars(self) -> int:
        with self._lock:
            return sum(ctx.char_count() for ctx in self._contexts.values())


# --------------------------------------------------------------------------- #
# Credential detection
# --------------------------------------------------------------------------- #
# Each pattern needs a keyword *and* something that looks like a value. "what is
# your password policy" must pass through; "mera password rocket123 hai" must
# not. That is why the patterns demand a separator or a digit run.
_SECRET_VALUE = r"(?:\bis\b|\bare\b|\bhai\b|\bhain\b|है|हैं|=|:|->)\s*\S+"

_SENSITIVE_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(
        r"\b(?:password|passwd|pwd|passcode|passphrase|पासवर्ड)\b[^\n]{0,20}?"
        + _SECRET_VALUE,
        re.IGNORECASE,
    ),
    # Hindi word order puts the value *before* the copula: "mera password
    # rocket123 hai". The pattern above requires the separator first, so it
    # never matches the most natural way a Hindi or Hinglish speaker states a
    # password. Here the token immediately before the copula must contain a
    # digit, which keeps questions like "password policy kya hai" out while
    # catching "password rocket123 hai".
    re.compile(
        r"\b(?:password|passwd|pwd|passcode|passphrase|पासवर्ड)\b[^\n]{0,20}?"
        r"\s\d*[^\s]*\d[^\s]*\s+(?:hai|hain|है|हैं)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:api[\s_-]?key|secret[\s_-]?key|access[\s_-]?token|auth[\s_-]?token|"
        r"refresh[\s_-]?token|private[\s_-]?key|bearer|credential|credentials)\b"
        r"[^\n]{0,20}?" + _SECRET_VALUE,
        re.IGNORECASE,
    ),
    # Same Hindi word order as above, for keys: "mera api key abc123 hai".
    re.compile(
        r"\b(?:api[\s_-]?key|secret[\s_-]?key|access[\s_-]?token|auth[\s_-]?token|"
        r"refresh[\s_-]?token|private[\s_-]?key|bearer|credential|credentials)\b"
        r"[^\n]{0,20}?\s\d*[^\s]*\d[^\s]*\s+(?:hai|hain|है|हैं)\b",
        re.IGNORECASE,
    ),
    # A one-time code, CVV or PIN. The keyword must be followed closely by the
    # digits, so "pin code 110001" (a postcode) is not treated as a secret.
    re.compile(r"\b(?:otp|cvv|pin|mpin|upi[\s_-]?pin)\b\s*(?:is|hai|=|:|number)?\s*\d{3,8}\b", re.IGNORECASE),
    # Card-like digit runs, with or without separators.
    re.compile(r"\b\d{4}[\s-]\d{4}[\s-]\d{4}[\s-]\d{4}\b"),
    re.compile(r"\b\d{13,19}\b"),
    # Provider-style prefixed keys.
    re.compile(r"\b(?:sk|pk|rk|ghp|gho|xoxb|xoxp)[-_][A-Za-z0-9_-]{16,}\b"),
)


def looks_sensitive(text: str) -> bool:
    """True when ``text`` appears to carry a credential.

    Used as a refusal gate by the AI engine: JARVIS neither stores such text
    nor forwards it to a third-party model.
    """
    if not isinstance(text, str) or not text:
        return False
    normalised = _clean(text)
    if not normalised:
        return False
    return any(pattern.search(normalised) for pattern in _SENSITIVE_PATTERNS)
