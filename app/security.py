"""CSRF tokens, rate limiting, proxy handling and security headers."""
from __future__ import annotations

import hmac
import secrets
import threading
import time
from collections import defaultdict, deque

from flask import Flask, abort, request, session
from flask.sessions import SecureCookieSessionInterface
from werkzeug.middleware.proxy_fix import ProxyFix

CSRF_SESSION_KEY = "_csrf"
CSRF_FORM_FIELD = "csrf_token"
CSRF_HEADER = "X-CSRF-Token"

CONTENT_SECURITY_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
)


def csrf_token() -> str:
    token = session.get(CSRF_SESSION_KEY)
    if not token:
        token = secrets.token_urlsafe(32)
        session[CSRF_SESSION_KEY] = token
    return token


def check_csrf() -> None:
    """Reject any state-changing request without the session's CSRF token (form field or header)."""
    if request.method in ("GET", "HEAD", "OPTIONS"):
        return
    expected = session.get(CSRF_SESSION_KEY)
    sent = request.headers.get(CSRF_HEADER) or request.form.get(CSRF_FORM_FIELD)
    if not expected or not sent or not hmac.compare_digest(str(expected), str(sent)):
        abort(400, description="Your session expired or the form is stale. Reload the page and try again.")


class RateLimiter:
    """In-memory sliding-window counter. Fine because the server runs exactly one worker."""

    def __init__(self, limit: int, window_seconds: float):
        self.limit = limit
        self.window = window_seconds
        self._hits: dict[object, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()
        self._last_sweep = time.monotonic()

    def _prune(self, key: object, now: float) -> deque[float]:
        q = self._hits[key]
        while q and now - q[0] >= self.window:
            q.popleft()
        return q

    def _sweep(self, now: float) -> None:
        if now - self._last_sweep < self.window:
            return
        self._last_sweep = now
        for key in list(self._hits):
            if not self._prune(key, now):
                del self._hits[key]

    def blocked(self, key: object) -> bool:
        with self._lock:
            now = time.monotonic()
            self._sweep(now)
            return len(self._prune(key, now)) >= self.limit

    def retry_after(self, key: object) -> int:
        with self._lock:
            q = self._prune(key, time.monotonic())
            if len(q) < self.limit:
                return 0
            return max(1, int(self.window - (time.monotonic() - q[0])) + 1)

    def hit(self, key: object) -> None:
        with self._lock:
            now = time.monotonic()
            self._prune(key, now).append(now)

    def clear(self, key: object) -> None:
        with self._lock:
            self._hits.pop(key, None)

    def reset_all(self) -> None:
        with self._lock:
            self._hits.clear()


class LocalProxyFix:
    """Apply ProxyFix only to requests from this machine (Tailscale Funnel connects via localhost).

    A client on the LAN talking to the server directly can't spoof X-Forwarded-For to dodge rate limits.
    """

    TRUSTED = {"127.0.0.1", "::1"}

    def __init__(self, wsgi_app):
        self.plain = wsgi_app
        self.fixed = ProxyFix(wsgi_app, x_for=1, x_proto=1, x_host=1)

    def __call__(self, environ, start_response):
        if environ.get("REMOTE_ADDR") in self.TRUSTED:
            return self.fixed(environ, start_response)
        return self.plain(environ, start_response)


class SessionInterface(SecureCookieSessionInterface):
    """Session cookie gets the Secure flag whenever the request came over HTTPS (e.g. through Funnel)."""

    def get_cookie_secure(self, app: Flask) -> bool:
        return bool(app.config.get("SESSION_COOKIE_SECURE")) or request.is_secure


def set_security_headers(response):
    h = response.headers
    h.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
    h.setdefault("X-Content-Type-Options", "nosniff")
    h.setdefault("X-Frame-Options", "DENY")
    h.setdefault("Referrer-Policy", "same-origin")
    h.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    if request.is_secure:
        h.setdefault("Strict-Transport-Security", "max-age=31536000")
    if request.path.startswith("/api/") or request.endpoint in ("auth.login", "auth.signup"):
        h.setdefault("Cache-Control", "no-store")
    return response
