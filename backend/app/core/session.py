from __future__ import annotations
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from .challenge import ChallengeEngine
from .decision import TemporalDecision


def same_subject(prev, cur) -> bool:
    """Cheap continuity check between consecutive boxes (guards against a face swap mid-session)."""
    px, py, pw, ph = prev
    cx, cy, cw, ch = cur
    dist = ((px + pw / 2 - cx - cw / 2) ** 2 + (py + ph / 2 - cy - ch / 2) ** 2) ** 0.5
    ratio = max(pw, cw) / max(1, min(pw, cw))
    return dist < 1.2 * max(pw, cw) and ratio < 1.7


@dataclass
class Session:
    id: str
    temporal: TemporalDecision
    challenge: ChallengeEngine | None
    owner: str | None = None
    created: float = field(default_factory=time.monotonic)
    last_seen: float = field(default_factory=time.monotonic)
    last_box: tuple | None = None
    frames: int = 0
    trace: deque = field(default_factory=lambda: deque(maxlen=60))
    lock: threading.Lock = field(default_factory=threading.Lock)


class SessionStore:
    def __init__(self, ttl_s: float, max_sessions: int, window: int, require_challenge: bool,
                 steps: int, timeout_s: float, max_per_owner: int = 10, max_age_s: float = 600.0):
        self.ttl_s, self.max_sessions, self.window = ttl_s, max_sessions, window
        self.max_per_owner, self.max_age_s = max_per_owner, max_age_s
        self.require_challenge, self.steps, self.timeout_s = require_challenge, steps, timeout_s
        self._items: dict[str, Session] = {}
        self._lock = threading.Lock()

    def new_challenge(self) -> ChallengeEngine | None:
        return ChallengeEngine.new(self.steps, self.timeout_s) if self.require_challenge else None

    def create(self, owner: str | None = None) -> Session:
        with self._lock:
            self._purge()
            if owner is not None and self.max_per_owner > 0:
                # a client over its quota only ever evicts its OWN oldest sessions, never other users'
                mine = sorted((s for s in self._items.values() if s.owner == owner), key=lambda s: s.last_seen)
                for old in mine[: max(0, len(mine) - self.max_per_owner + 1)]:
                    self._items.pop(old.id, None)
            if len(self._items) >= self.max_sessions:       # drop the oldest rather than refuse service
                oldest = min(self._items.values(), key=lambda s: s.last_seen)
                self._items.pop(oldest.id, None)
            s = Session(secrets.token_urlsafe(16), TemporalDecision(self.window), self.new_challenge(), owner=owner)
            self._items[s.id] = s
            return s

    def get(self, sid: str | None) -> Session | None:
        if not sid:
            return None
        with self._lock:
            self._purge()
            s = self._items.get(sid)
            if s:
                s.last_seen = time.monotonic()
            return s

    def restart(self, s: Session) -> Session:
        with s.lock:
            s.temporal.reset()
            s.challenge = self.new_challenge()
            s.last_box = None
            s.trace.clear()
        return s

    def _purge(self):
        now = time.monotonic()
        for sid in [k for k, v in self._items.items()
                    if now - v.last_seen > self.ttl_s or (self.max_age_s > 0 and now - v.created > self.max_age_s)]:
            self._items.pop(sid, None)

    def __len__(self):
        return len(self._items)
