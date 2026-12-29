"""Shared HTTP client: polite per-host rate limits, retries and an on-disk cache."""

import hashlib
import threading
import time
from urllib.parse import urlsplit

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from .config import get_settings

_MIN_INTERVAL = {"data.sec.gov": 0.13, "www.sec.gov": 0.13}  # the SEC allows at most 10 requests/second
_last_call: dict[str, float] = {}
_lock = threading.Lock()


class SecAccessDenied(RuntimeError):
    pass


def _wait_turn(host: str) -> None:
    # Both SEC hosts share one budget.
    key = "sec" if host.endswith("sec.gov") else host
    with _lock:
        now = time.monotonic()
        slot = max(now, _last_call.get(key, 0.0) + _MIN_INTERVAL.get(host, 0.0))
        _last_call[key] = slot
    time.sleep(max(0.0, slot - now))


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return isinstance(exc, httpx.TransportError)


@retry(
    retry=retry_if_exception(_retryable),
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=0.5, max=8),
    reraise=True,
)
def _fetch(url: str, params: dict | None) -> bytes:
    host = urlsplit(url).hostname or ""
    _wait_turn(host)
    # Only the SEC gets the contact string from the settings; it may hold a name and email address.
    agent = get_settings().sec_user_agent if host.endswith("sec.gov") else "FinancialResearchAgent/1.0"
    # HTTP/1.1 only: FRED's CSV endpoint resets HTTP/2 streams.
    with httpx.Client(follow_redirects=True, timeout=60, headers={"User-Agent": agent}) as client:
        response = client.get(url, params=params)
        if response.status_code == 403 and host.endswith("sec.gov"):
            raise SecAccessDenied(
                "The SEC refused the request. Set SEC_USER_AGENT in .env to 'Your Name you@example.com': "
                "EDGAR only serves automated clients that identify themselves."
            )
        response.raise_for_status()
        return response.content


def get(url: str, params: dict | None = None, ttl: float = 86_400) -> bytes:
    """GET with a disk cache. `ttl` is in seconds; pass float('inf') for content that never changes."""
    key = hashlib.sha256(f"{url}|{sorted((params or {}).items())}".encode()).hexdigest()
    path = get_settings().cache_dir / "http" / key
    if path.exists() and time.time() - path.stat().st_mtime < ttl:
        return path.read_bytes()
    body = _fetch(url, params)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
    tmp.write_bytes(body)
    tmp.replace(path)
    return body
