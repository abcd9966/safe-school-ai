"""Bellek ici istek sinirlama (token bucket), API anahtari veya IP basina.

Tek surecli API icin yeterlidir; anahtarin kendisi bellekte tutulmaz, yalnizca
hash'i kova anahtari olarak kullanilir. Saglik uclari sinira dahil degildir
(izleme sistemleri ve container saglik kontrolleri engellenmesin).
"""

from __future__ import annotations

import hashlib
import math
import threading
import time
from collections.abc import Awaitable, Callable

from fastapi import Request, Response
from fastapi.responses import JSONResponse

EXEMPT_PATHS: frozenset[str] = frozenset({"/health", "/health/ready"})
# Uzun sure gorulmeyen kovalar bu araliktan sonra silinir (bellek sinirli kalsin).
_IDLE_EVICT_S = 600.0


class TokenBucketLimiter:
    def __init__(self, per_minute: int, burst: int = 0) -> None:
        if per_minute <= 0:
            raise ValueError("per_minute pozitif olmali")
        self._rate = per_minute / 60.0
        # Kova: 1 saniyelik hak + izin verilen patlama; sonra surekli hiz gecerli.
        self._capacity = max(1.0, self._rate + burst)
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()
        self._last_evict = time.monotonic()

    def allow(self, key: str, now: float | None = None) -> tuple[bool, float]:
        """(izin, beklenecek sn) dondurur."""
        now = time.monotonic() if now is None else now
        with self._lock:
            tokens, updated = self._buckets.get(key, (self._capacity, now))
            tokens = min(self._capacity, tokens + (now - updated) * self._rate)
            if tokens >= 1.0:
                self._buckets[key] = (tokens - 1.0, now)
                allowed, retry_after = True, 0.0
            else:
                self._buckets[key] = (tokens, now)
                allowed, retry_after = False, (1.0 - tokens) / self._rate
            if now - self._last_evict > _IDLE_EVICT_S:
                self._buckets = {
                    k: v for k, v in self._buckets.items() if now - v[1] < _IDLE_EVICT_S
                }
                self._last_evict = now
        return allowed, retry_after


def client_key(request: Request) -> str:
    key = request.headers.get("x-api-key")
    auth = request.headers.get("authorization", "")
    if not key and auth.lower().startswith("bearer "):
        key = auth[7:].strip()
    if key:
        return "key:" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    host = request.client.host if request.client else "unknown"
    return f"ip:{host}"


def rate_limit_middleware(
    limiter: TokenBucketLimiter,
) -> Callable[[Request, Callable[[Request], Awaitable[Response]]], Awaitable[Response]]:
    async def middleware(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.url.path in EXEMPT_PATHS:
            return await call_next(request)
        allowed, retry_after = limiter.allow(client_key(request))
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": "Cok fazla istek; lutfen biraz sonra tekrar deneyin"},
                headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
            )
        return await call_next(request)

    return middleware
