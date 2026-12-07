"""SEC EDGAR HTTP client that follows the fair-access policy.

- Declared User-Agent (name + email) on every request.
- One shared rate limiter across all threads (default 8 requests/second; SEC's cap is 10).
- 403/429 are treated as throttling: every thread pauses together, then backs off.
- 5xx and connection errors retry with exponential backoff.
- 404 raises NotFound so callers can record it and move on.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import BinaryIO, Callable

import requests

log = logging.getLogger(__name__)

THROTTLE_BACKOFF_S = [60, 120, 300, 600, 600, 600]
ERROR_BACKOFF_S = [2, 4, 8, 16, 32, 64]


class NotFound(Exception):
    pass


class SecRequestFailed(Exception):
    pass


class RateLimiter:
    """Spaces calls at least 1/rate seconds apart across all threads."""

    def __init__(self, rate: float, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.interval = 1.0 / rate
        self._lock = threading.Lock()
        self._next = 0.0
        self._clock = clock
        self._sleep = sleep

    def wait(self) -> None:
        with self._lock:
            now = self._clock()
            slot = max(now, self._next)
            self._next = slot + self.interval
        delay = slot - self._clock()
        if delay > 0:
            self._sleep(delay)


class SecClient:
    def __init__(self, user_agent: str, max_rps: float = 8.0, timeout: float = 60.0,
                 session: requests.Session | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        if "@" not in user_agent:
            raise ValueError("user_agent must include a contact email")
        self.session = session or requests.Session()
        self.session.headers.update({
            "User-Agent": user_agent,
            "Accept-Encoding": "gzip, deflate",
        })
        self.timeout = timeout
        self.limiter = RateLimiter(max_rps, sleep=sleep)
        self._sleep = sleep
        self._pause_lock = threading.Lock()
        self._paused_until = 0.0
        self.request_count = 0

    def _respect_pause(self) -> None:
        with self._pause_lock:
            remaining = self._paused_until - time.monotonic()
        if remaining > 0:
            self._sleep(remaining)

    def _pause_all(self, seconds: float) -> None:
        with self._pause_lock:
            self._paused_until = max(self._paused_until, time.monotonic() + seconds)

    def _request(self, url: str, stream: bool = False) -> requests.Response:
        throttles = errors = 0
        while True:
            self._respect_pause()
            self.limiter.wait()
            self.request_count += 1
            try:
                resp = self.session.get(url, timeout=self.timeout, stream=stream)
            except requests.RequestException as exc:
                if errors >= len(ERROR_BACKOFF_S):
                    raise SecRequestFailed(f"{url}: {exc}") from exc
                wait = ERROR_BACKOFF_S[errors]
                errors += 1
                log.warning("connection error on %s (%s); retry in %ss", url, exc, wait)
                self._sleep(wait)
                continue

            status = resp.status_code
            if status == 200:
                return resp
            if status == 404:
                raise NotFound(url)
            if status in (403, 429):
                if throttles >= len(THROTTLE_BACKOFF_S):
                    raise SecRequestFailed(f"{url}: still throttled after {throttles} pauses")
                wait = THROTTLE_BACKOFF_S[throttles]
                throttles += 1
                log.warning("SEC returned %s for %s; pausing ALL requests for %ss. "
                            "Check SEC_USER_AGENT and that no other machine is crawling.",
                            status, url, wait)
                self._pause_all(wait)
                continue
            if status >= 500:
                if errors >= len(ERROR_BACKOFF_S):
                    raise SecRequestFailed(f"{url}: HTTP {status}")
                wait = ERROR_BACKOFF_S[errors]
                errors += 1
                log.warning("HTTP %s on %s; retry in %ss", status, url, wait)
                self._sleep(wait)
                continue
            raise SecRequestFailed(f"{url}: unexpected HTTP {status}")

    def get(self, url: str) -> bytes:
        return self._request(url).content

    def download(self, url: str, out: BinaryIO, chunk_size: int = 1 << 20) -> int:
        """Stream a large file (bulk ZIPs) into an open binary file. Returns bytes written."""
        resp = self._request(url, stream=True)
        written = 0
        for chunk in resp.iter_content(chunk_size=chunk_size):
            if chunk:
                out.write(chunk)
                written += len(chunk)
        return written
