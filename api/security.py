"""
api/security.py
─────────────────────────────────────────────────────────────────────────────
Security controls for the API:
  - API-key authentication for state-changing endpoints (constant-time compare)
  - Per-client fixed-window rate limiting (in-process)
  - Request body size limit
  - Standard security response headers
"""

from __future__ import annotations

import hmac
import threading
import time
from collections import defaultdict

from fastapi import HTTPException, Request, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from api.settings import Settings


def require_api_key(request: Request) -> None:
    """Dependency: reject the request unless a valid X-API-Key header is present."""
    settings: Settings = request.app.state.settings
    if not settings.api_key:
        # Secure default: no key configured means write access is switched off.
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Write endpoints are disabled. Set DQF_API_KEY to enable them.",
        )
    supplied = request.headers.get("x-api-key", "")
    if not hmac.compare_digest(supplied.encode(), settings.api_key.encode()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )


def client_ip(request: Request, trusted_proxy: bool) -> str:
    if trusted_proxy:
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


class RateLimiter:
    """Fixed-window counter per key. Good enough for a single-process service;
    use a shared store (e.g. Redis) or the gateway when running replicas."""

    def __init__(self, limit_per_minute: int, window_seconds: float = 60.0):
        self.limit = limit_per_minute
        self.window = window_seconds
        self._hits: dict[str, tuple[float, int]] = defaultdict(lambda: (0.0, 0))
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, float]:
        now = time.monotonic()
        with self._lock:
            start, count = self._hits[key]
            if now - start >= self.window:
                start, count = now, 0
            if count >= self.limit:
                return False, self.window - (now - start)
            self._hits[key] = (start, count + 1)
            if len(self._hits) > 10_000:  # bound memory under IP-spraying
                cutoff = now - self.window
                for k in [k for k, (s, _) in self._hits.items() if s < cutoff]:
                    del self._hits[k]
            return True, 0.0


class SecurityMiddleware(BaseHTTPMiddleware):
    """Body-size limit, rate limit and security headers in one pass."""

    EXEMPT_PATHS = {"/health"}

    def __init__(self, app, settings: Settings):
        super().__init__(app)
        self.settings = settings
        self.limiter = (
            RateLimiter(settings.rate_limit_per_minute) if settings.rate_limit_per_minute > 0 else None
        )

    async def dispatch(self, request: Request, call_next):
        length = request.headers.get("content-length")
        if length is not None:
            try:
                too_big = int(length) > self.settings.max_body_bytes
            except ValueError:
                return JSONResponse({"detail": "Invalid Content-Length."}, status_code=400)
            if too_big:
                return JSONResponse({"detail": "Request body too large."}, status_code=413)

        if self.limiter and request.url.path not in self.EXEMPT_PATHS:
            ok, retry_after = self.limiter.allow(client_ip(request, self.settings.trusted_proxy))
            if not ok:
                return JSONResponse(
                    {"detail": "Rate limit exceeded."},
                    status_code=429,
                    headers={"Retry-After": str(max(1, int(retry_after)))},
                )

        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Cache-Control", "no-store")
        if not request.url.path.startswith(("/docs", "/redoc")):
            response.headers.setdefault(
                "Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'"
            )
        return response
