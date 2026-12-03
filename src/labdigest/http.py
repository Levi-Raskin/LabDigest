"""The one shared HTTP client for every outbound web request the fetchers make.

It enforces a host allowlist, a per-host rate limit, retry with backoff, and an on-disk
cache of raw responses that tests (and `--replay`) can read back without any network.
SMTP and IMAP are not HTTP; they only ever connect to the hosts named in the config.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from labdigest import __version__
from labdigest.util import redact_url

log = logging.getLogger("labdigest.http")

# Minimum seconds between requests to one host (published limits, with margin).
DEFAULT_MIN_INTERVALS: dict[str, float] = {
    "export.arxiv.org": 3.0,  # arXiv: one request every 3 seconds, one connection at a time
    "api.biorxiv.org": 1.0,
    "eutils.ncbi.nlm.nih.gov": 0.4,  # 2.5 requests/second without a key
    "api.openalex.org": 0.1,
}
NCBI_KEY_INTERVAL = 0.125  # 8 requests/second with a key (NCBI allows 10)
_SECRET_PARAMS = {"api_key", "api-key", "apikey", "key", "token"}
_LOOPBACK = {"127.0.0.1", "localhost", "::1"}
RETRY_STATUS = {429, 500, 502, 503, 504}


class HostNotAllowed(RuntimeError):
    """Raised before any connection is made to a host that is not on the allowlist."""


class ReplayMiss(RuntimeError):
    """Replay mode found no cached response for this request."""


class HttpError(RuntimeError):
    def __init__(self, msg: str, status: int | None = None) -> None:
        super().__init__(msg)
        self.status = status


@dataclass
class Response:
    status: int
    content: bytes
    headers: dict[str, str] = field(default_factory=dict)
    from_cache: bool = False

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.content.decode("utf-8", errors="replace"))


def _canonical(url: str, params: Mapping[str, Any] | None) -> str:
    parts = urlsplit(url)
    q = parse_qsl(parts.query, keep_blank_values=True)
    if params:
        for k, v in params.items():
            if v is None:
                continue
            q.append((k, str(v)))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(q), ""))


def _cache_key(full_url: str) -> str:
    parts = urlsplit(full_url)
    q = sorted((k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k.lower() not in _SECRET_PARAMS)
    canon = f"{parts.netloc}{parts.path}?{urlencode(q)}"
    return hashlib.sha256(canon.encode()).hexdigest()


class HttpClient:
    def __init__(
        self,
        allowed_hosts: Iterable[str],
        *,
        user_agent: str = f"labdigest/{__version__}",
        cache_dir: Path | None = None,
        cache_mode: str = "write",  # off | write | readwrite | replay
        min_intervals: Mapping[str, float] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        transport: httpx.BaseTransport | None = None,
        max_retries: int = 4,
        backoff_base: float = 2.0,
        max_backoff: float = 120.0,
        timeout: float = 60.0,
        max_bytes: int = 60_000_000,
    ) -> None:
        self.allowed = {h.lower() for h in allowed_hosts}
        self.user_agent = user_agent
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.cache_mode = cache_mode if self.cache_dir else "off"
        self.min_intervals = dict(DEFAULT_MIN_INTERVALS)
        if min_intervals:
            self.min_intervals.update(min_intervals)
        self._clock = clock
        self._sleep = sleep
        self._last: dict[str, float] = {}
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.max_backoff = max_backoff
        self.max_bytes = max_bytes
        self.request_log: list[tuple[str, float]] = []  # (host, start time): used by tests
        self._client = httpx.Client(
            timeout=timeout, transport=transport, follow_redirects=False,
            headers={"User-Agent": user_agent, "Accept": "*/*"},
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "HttpClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ allowlist
    def check_allowed(self, full_url: str) -> str:
        u = httpx.URL(full_url)
        host = (u.host or "").lower()
        if host not in self.allowed:
            raise HostNotAllowed(f"outbound host not on the allowlist: {host!r}")
        if u.scheme != "https" and host not in _LOOPBACK:
            raise HostNotAllowed(f"only https is allowed (got {u.scheme!r} for {host})")
        return host

    # ------------------------------------------------------------------ cache
    def _cache_paths(self, host: str, key: str) -> tuple[Path, Path]:
        assert self.cache_dir is not None
        d = self.cache_dir / host
        return d / f"{key}.body", d / f"{key}.meta.json"

    def _cache_read(self, host: str, key: str) -> Response | None:
        if not self.cache_dir:
            return None
        body, meta = self._cache_paths(host, key)
        if body.exists() and meta.exists():
            m = json.loads(meta.read_text(encoding="utf-8"))
            return Response(m.get("status", 200), body.read_bytes(), m.get("headers", {}), from_cache=True)
        return None

    def _cache_write(self, host: str, key: str, url: str, r: Response) -> None:
        if not self.cache_dir:
            return
        body, meta = self._cache_paths(host, key)
        body.parent.mkdir(parents=True, exist_ok=True)
        body.write_bytes(r.content)
        keep = {k: v for k, v in r.headers.items() if k.lower() in ("content-type", "retry-after")}
        meta.write_text(json.dumps({"url": redact_url(url), "status": r.status, "headers": keep}), encoding="utf-8")

    # ------------------------------------------------------------------ requests
    def _throttle(self, host: str) -> None:
        interval = self.min_intervals.get(host, 0.0)
        last = self._last.get(host)
        if interval and last is not None:
            wait = interval - (self._clock() - last)
            if wait > 0:
                self._sleep(wait)
        self._last[host] = self._clock()
        self.request_log.append((host, self._last[host]))

    @staticmethod
    def _retry_after(r: httpx.Response) -> float | None:
        v = r.headers.get("retry-after")
        if v and v.strip().isdigit():
            return float(v.strip())
        return None

    def get(self, url: str, params: Mapping[str, Any] | None = None) -> Response:
        full = _canonical(url, params)
        host = self.check_allowed(full)
        key = _cache_key(full)
        if self.cache_mode in ("replay", "readwrite"):
            cached = self._cache_read(host, key)
            if cached is not None:
                return cached
            if self.cache_mode == "replay":
                raise ReplayMiss(f"no cached response for {redact_url(full)}")
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._throttle(host)
            try:
                r = self._client.get(full)
            except httpx.TransportError as e:
                last_err = e
                wait = min(self.max_backoff, self.backoff_base * (2**attempt))
                log.warning("%s: transport error (%s); retry in %.0fs", host, type(e).__name__, wait)
                self._sleep(wait)
                continue
            if r.status_code in RETRY_STATUS:
                wait = self._retry_after(r)
                if wait is None:
                    wait = min(self.max_backoff, self.backoff_base * (2**attempt))
                wait = min(wait, self.max_backoff)
                last_err = HttpError(f"HTTP {r.status_code} from {host}", r.status_code)
                log.warning("%s: HTTP %s; retry in %.0fs", host, r.status_code, wait)
                self._sleep(wait)
                continue
            if 300 <= r.status_code < 400:
                raise HttpError(f"redirect from {host} not followed (HTTP {r.status_code})", r.status_code)
            if r.status_code >= 400:
                raise HttpError(f"HTTP {r.status_code} from {host}", r.status_code)
            if len(r.content) > self.max_bytes:
                raise HttpError(f"response from {host} is too large ({len(r.content)} bytes)")
            resp = Response(r.status_code, r.content, dict(r.headers))
            if self.cache_mode in ("write", "readwrite"):
                self._cache_write(host, key, full, resp)
            return resp
        raise HttpError(f"giving up on {host} after {self.max_retries + 1} attempts: {last_err}",
                        getattr(last_err, "status", None))


def make_http(cfg, *, replay: bool = False, transport: httpx.BaseTransport | None = None,
              clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep) -> HttpClient:
    """Build the shared client from the config. API keys come from the environment only."""
    contact = cfg.owner_email or cfg.admin_email
    ua = f"labdigest/{__version__}" + (f" (mailto:{contact})" if contact else "")
    intervals: dict[str, float] = {}
    if cfg.env.get("NCBI_API_KEY"):
        intervals["eutils.ncbi.nlm.nih.gov"] = NCBI_KEY_INTERVAL
    return HttpClient(
        cfg.allowed_http_hosts(),
        user_agent=ua,
        cache_dir=cfg.cache_dir,
        cache_mode="replay" if replay else "write",
        min_intervals=intervals,
        transport=transport,
        clock=clock,
        sleep=sleep,
    )
