from __future__ import annotations
import hmac
import ipaddress
import threading
import time
from fastapi import HTTPException, Request
from starlette.requests import HTTPConnection
from . import config as C


class RateLimiter:
    """
    In-memory token bucket per client key. Use a shared store (Redis) behind multiple workers.

    Memory is bounded without ever resetting active buckets: when the table is full, idle buckets
    (already refilled, so they carry no state) are dropped first, then the least recently seen ones.
    """
    def __init__(self, per_minute: int, max_keys: int = 10000):
        self.rate = per_minute / 60.0
        self.cap = float(max(1, per_minute))
        self.max_keys = max_keys
        self._b: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def _tokens(self, key: str, now: float) -> float:
        t, last = self._b[key]
        return min(self.cap, t + (now - last) * self.rate)

    def _evict(self, now: float):
        for k in [k for k in self._b if self._tokens(k, now) >= self.cap]:      # idle: identical to "absent"
            del self._b[k]
        if len(self._b) > self.max_keys:
            # Still full: forget the buckets closest to full capacity (least constrained clients) and keep the
            # most depleted ones, so flooding the table with fresh keys cannot wash out a throttled client.
            by_slack = sorted(self._b, key=lambda k: self._tokens(k, now), reverse=True)
            for k in by_slack[: len(self._b) - int(self.max_keys * 0.9)]:
                del self._b[k]

    def allow(self, key: str) -> bool:
        if self.rate <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            tokens, last = self._b.get(key, (self.cap, now))
            tokens = min(self.cap, tokens + (now - last) * self.rate)
            ok = tokens >= 1.0
            self._b[key] = (tokens - 1.0 if ok else tokens, now)
            if len(self._b) > self.max_keys:
                self._evict(now)
            return ok


limiter = RateLimiter(C.RATE_LIMIT_PER_MIN)


# --- client address / scheme behind a reverse proxy ---------------------------------------------
def _networks(specs):
    nets = []
    for s in specs:
        try:
            nets.append(ipaddress.ip_network(s, strict=False))
        except ValueError:
            pass            # ignore malformed entries rather than trusting everything
    return nets


_TRUSTED = _networks(C.TRUSTED_PROXIES)


def _in(nets, addr: str) -> bool:
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return False
    return any(ip in n for n in nets)


def _bucket(addr: str) -> str:
    """One IPv6 /64 is one client (a single host can rotate through millions of addresses inside it)."""
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return addr
    if ip.version == 6:
        return str(ipaddress.ip_network(f"{ip}/64", strict=False).network_address) + "/64"
    return addr


def client_ip(conn: HTTPConnection, trusted=None) -> str:
    """
    The TCP peer, unless that peer is a trusted proxy - then the right-most X-Forwarded-For entry that is
    not itself a trusted proxy. With no TRUSTED_PROXIES configured the header is ignored, so a client
    cannot pick its own rate-limit bucket.
    """
    nets = _TRUSTED if trusted is None else _networks(trusted)
    peer = conn.client.host if conn.client else "unknown"
    if not nets or not _in(nets, peer):
        return _bucket(peer)
    xff = [p.strip() for p in conn.headers.get("x-forwarded-for", "").split(",") if p.strip()]
    for hop in reversed(xff):
        if not _in(nets, hop):
            return _bucket(hop)
    return _bucket(xff[0] if xff else peer)


def is_secure(conn: HTTPConnection, trusted=None) -> bool:
    """HTTPS/WSS as seen by the client (X-Forwarded-Proto honoured only from a trusted proxy)."""
    nets = _TRUSTED if trusted is None else _networks(trusted)
    peer = conn.client.host if conn.client else ""
    if nets and _in(nets, peer):
        proto = conn.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
        if proto:
            return proto in ("https", "wss")
    return conn.url.scheme in ("https", "wss")


# --- dependencies -------------------------------------------------------------------------------
def key_ok(provided: str | None) -> bool:
    return (not C.API_KEY) or (provided is not None and hmac.compare_digest(provided, C.API_KEY))


def guard(request: Request):
    """Dependency: API key (when configured) + per-client rate limit."""
    if not key_ok(request.headers.get("x-api-key")):
        raise HTTPException(401, "Invalid or missing API key.")
    if not limiter.allow(client_ip(request)):
        raise HTTPException(429, "Rate limit exceeded.")


def admin_guard(request: Request):
    """Destructive endpoints require a configured API key, even in dev."""
    if not C.API_KEY:
        raise HTTPException(403, "Set API_KEY to enable administrative endpoints.")
    guard(request)
