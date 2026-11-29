from __future__ import annotations
import hmac
import threading
import time
from fastapi import HTTPException, Request
from . import config as C


class RateLimiter:
    """In-memory token bucket per client IP. Use a shared store (Redis) behind multiple workers."""
    def __init__(self, per_minute: int):
        self.rate = per_minute / 60.0
        self.cap = float(max(1, per_minute))
        self._b: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if self.rate <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            tokens, last = self._b.get(key, (self.cap, now))
            tokens = min(self.cap, tokens + (now - last) * self.rate)
            ok = tokens >= 1.0
            self._b[key] = (tokens - 1.0 if ok else tokens, now)
            if len(self._b) > 10000:
                self._b.clear()
            return ok


limiter = RateLimiter(C.RATE_LIMIT_PER_MIN)


def key_ok(provided: str | None) -> bool:
    return (not C.API_KEY) or (provided is not None and hmac.compare_digest(provided, C.API_KEY))


def guard(request: Request):
    """Dependency: API key (when configured) + per-IP rate limit."""
    if not key_ok(request.headers.get("x-api-key")):
        raise HTTPException(401, "Invalid or missing API key.")
    ip = request.client.host if request.client else "unknown"
    if not limiter.allow(ip):
        raise HTTPException(429, "Rate limit exceeded.")


def admin_guard(request: Request):
    """Destructive endpoints require a configured API key, even in dev."""
    if not C.API_KEY:
        raise HTTPException(403, "Set API_KEY to enable administrative endpoints.")
    guard(request)
