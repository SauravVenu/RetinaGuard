"""Phase 10 Step 10.1: Production security headers, in-memory rate limiting, and JSON logging.

IMPORTANT RATE-LIMITING LIMITATION:
``InMemoryRateLimiter`` tracks sliding-window counters in process memory. It is
appropriate for single-worker containers (such as Render free tier with
``--workers 1``) and is NOT a distributed rate-limiting solution across multiple
replicas or worker processes.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import math
import os
import threading
import time
from typing import Callable, Optional
import uuid

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response
from starlette.types import ASGIApp

from backend.auth import parse_bool_env

LOGGER_NAME = "retinaguard.api"

DEFAULT_RATE_LIMITS: dict[tuple[str, str], tuple[str, int, int]] = {
    ("POST", "/auth/login"): ("RETINAGUARD_RATE_LIMIT_LOGIN", 10, 60),
    ("POST", "/auth/register"): ("RETINAGUARD_RATE_LIMIT_REGISTER", 5, 60),
    ("POST", "/predict"): ("RETINAGUARD_RATE_LIMIT_PREDICT", 20, 60),
}


@dataclass(frozen=True)
class RateLimitRule:
    max_requests: int
    window_seconds: int


def parse_rate_limit_spec(
    env_var: str,
    *,
    default_max_requests: int,
    default_window_seconds: int,
) -> RateLimitRule:
    """Parse ``'<max_requests>/<window_seconds>'`` (e.g. ``'10/60'``) safely."""
    raw = (os.environ.get(env_var) or "").strip()
    if not raw:
        return RateLimitRule(
            max_requests=default_max_requests,
            window_seconds=default_window_seconds,
        )
    parts = raw.split("/", 1)
    if len(parts) != 2:
        raise RuntimeError(
            f"Invalid rate limit format for {env_var}='{raw}'. Expected '<max_requests>/<window_seconds>'."
        )
    try:
        max_req = int(parts[0].strip())
        win_sec = int(parts[1].strip())
    except ValueError as exc:
        raise RuntimeError(
            f"Invalid integer in {env_var}='{raw}'. Expected '<max_requests>/<window_seconds>'."
        ) from exc
    if max_req < 1 or win_sec < 1:
        raise RuntimeError(
            f"Rate limit values in {env_var}='{raw}' must both be >= 1."
        )
    return RateLimitRule(max_requests=max_req, window_seconds=win_sec)


def resolve_rate_limit_rules(
    overrides: Optional[dict[tuple[str, str], RateLimitRule]] = None,
) -> dict[tuple[str, str], RateLimitRule]:
    """Build effective rate-limit rules from environment variables and optional overrides."""
    rules: dict[tuple[str, str], RateLimitRule] = {}
    for route_key, (env_var, default_max, default_win) in DEFAULT_RATE_LIMITS.items():
        rules[route_key] = parse_rate_limit_spec(
            env_var,
            default_max_requests=default_max,
            default_window_seconds=default_win,
        )
    if overrides:
        rules.update(overrides)
    return rules


def resolve_rate_limit_enabled(env: str, explicit: Optional[bool] = None) -> bool:
    """Enable rate limiting in production/development by default; disable in test unless explicitly enabled."""
    if explicit is not None:
        return explicit
    return parse_bool_env("RETINAGUARD_RATE_LIMIT_ENABLED", default=(env != "test"))


def resolve_trust_proxy_headers(explicit: Optional[bool] = None) -> bool:
    """Only trust X-Forwarded-For / X-Forwarded-Proto when explicitly configured."""
    if explicit is not None:
        return explicit
    return parse_bool_env("RETINAGUARD_TRUST_PROXY_HEADERS", default=False)


class InMemoryRateLimiter:
    """Thread-safe, per-process sliding-window IP rate limiter (non-distributed)."""

    def __init__(
        self,
        rules: dict[tuple[str, str], RateLimitRule],
        *,
        clock: Callable[[], float] = time.monotonic,
        max_tracked_keys: int = 10000,
    ) -> None:
        self._rules = dict(rules)
        self._clock = clock
        self._max_tracked_keys = max_tracked_keys
        self._lock = threading.Lock()
        self._hits: dict[tuple[str, str, str], deque[float]] = {}

    def check(self, *, client_ip: str, method: str, path: str) -> tuple[bool, int]:
        """Return ``(allowed, retry_after_seconds)`` for the given client IP and route."""
        route_key = (method.upper(), path)
        rule = self._rules.get(route_key)
        if rule is None:
            return True, 0

        now = self._clock()
        cutoff = now - rule.window_seconds
        bucket_key = (client_ip, route_key[0], route_key[1])

        with self._lock:
            if len(self._hits) >= self._max_tracked_keys and bucket_key not in self._hits:
                self._prune_expired_locked(now)

            timestamps = self._hits.get(bucket_key)
            if timestamps is None:
                timestamps = deque()
                self._hits[bucket_key] = timestamps

            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()

            if len(timestamps) >= rule.max_requests:
                oldest = timestamps[0]
                retry_after = max(1, int(math.ceil((oldest + rule.window_seconds) - now)))
                return False, retry_after

            timestamps.append(now)
            return True, 0

    def _prune_expired_locked(self, now: float) -> None:
        max_window = max((r.window_seconds for r in self._rules.values()), default=60)
        stale_keys = [
            k for k, dq in self._hits.items() if not dq or dq[-1] <= (now - max_window)
        ]
        for k in stale_keys:
            self._hits.pop(k, None)


def extract_client_ip(request: Request, *, trust_proxy_headers: bool) -> str:
    """Extract client IP without trusting forged forwarded headers unless explicitly enabled."""
    if trust_proxy_headers:
        xff = (request.headers.get("x-forwarded-for") or "").strip()
        if xff:
            first_hop = xff.split(",")[0].strip()
            if first_hop:
                return first_hop
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def is_https_request(request: Request, *, trust_proxy_headers: bool) -> bool:
    """Return True if the request arrived over HTTPS directly or via a trusted HTTPS proxy."""
    if request.url.scheme.lower() == "https":
        return True
    if trust_proxy_headers:
        forwarded_proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
        if forwarded_proto == "https":
            return True
    return False


def apply_security_headers(
    response: Response,
    *,
    env: str,
    is_https: bool,
) -> None:
    """Attach baseline HTTP security headers without breaking existing API/frontend flows."""
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    if env == "production" and is_https:
        response.headers.setdefault(
            "Strict-Transport-Security",
            "max-age=31536000; includeSubDomains",
        )


def get_structured_logger() -> logging.Logger:
    """Return the RetinaGuard structured JSON logger."""
    logger = logging.getLogger(LOGGER_NAME)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.propagate = False
    if logger.level == logging.NOTSET:
        logger.setLevel(logging.INFO)
    return logger


def emit_json_log(level: int, event: str, **fields: object) -> None:
    """Emit a single-line JSON log entry containing only non-sensitive operational metadata."""
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": logging.getLevelName(level),
        "logger": LOGGER_NAME,
        "event": event,
        **fields,
    }
    get_structured_logger().log(level, json.dumps(payload, default=str))


class ProductionHardeningMiddleware(BaseHTTPMiddleware):
    """Applies structured JSON request logging, rate limiting, security headers, and sanitized 500s."""

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)

    async def dispatch(self, request: Request, call_next) -> Response:
        request_id = uuid.uuid4().hex[:12]
        start = time.monotonic()

        app_state = request.app.state
        env = getattr(app_state, "env", "production")
        trust_proxy = bool(getattr(app_state, "trust_proxy_headers", False))
        rate_limit_enabled = bool(getattr(app_state, "rate_limit_enabled", False))
        rate_limiter: Optional[InMemoryRateLimiter] = getattr(app_state, "rate_limiter", None)
        https = is_https_request(request, trust_proxy_headers=trust_proxy)

        if rate_limit_enabled and rate_limiter is not None:
            client_ip = extract_client_ip(request, trust_proxy_headers=trust_proxy)
            allowed, retry_after = rate_limiter.check(
                client_ip=client_ip,
                method=request.method,
                path=request.url.path,
            )
            if not allowed:
                response = JSONResponse(
                    status_code=429,
                    content={"detail": "Too many requests. Please try again later."},
                    headers={"Retry-After": str(retry_after)},
                )
                apply_security_headers(response, env=env, is_https=https)
                duration_ms = round((time.monotonic() - start) * 1000.0, 2)
                emit_json_log(
                    logging.WARNING,
                    "rate_limit_exceeded",
                    request_id=request_id,
                    method=request.method,
                    path=request.url.path,
                    status_code=429,
                    retry_after=retry_after,
                    duration_ms=duration_ms,
                )
                return response

        try:
            response = await call_next(request)
        except Exception as exc:
            duration_ms = round((time.monotonic() - start) * 1000.0, 2)
            emit_json_log(
                logging.ERROR,
                "unhandled_exception",
                request_id=request_id,
                method=request.method,
                path=request.url.path,
                status_code=500,
                error_type=type(exc).__name__,
                duration_ms=duration_ms,
            )
            response = JSONResponse(
                status_code=500,
                content={"detail": "An internal server error occurred."},
            )
            apply_security_headers(response, env=env, is_https=https)
            return response

        apply_security_headers(response, env=env, is_https=https)
        duration_ms = round((time.monotonic() - start) * 1000.0, 2)
        emit_json_log(
            logging.INFO,
            "http_request",
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=duration_ms,
        )
        return response
