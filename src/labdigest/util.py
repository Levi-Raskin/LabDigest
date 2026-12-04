"""Small shared helpers: .env handling, logging with secret redaction, text hygiene."""
from __future__ import annotations

import collections
import datetime as dt
import logging
import os
import re
import ssl
import sys
import tempfile
import unicodedata
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Iterable

GIB = 1024**3

# Keys whose values must never appear in logs, emails, the database or the screen.
SECRET_KEYS = (
    "SMTP_PASSWORD",
    "IMAP_PASSWORD",
    "OPENALEX_API_KEY",
    "NCBI_API_KEY",
    "FEEDBACK_SECRET",
)
# Every key the program reads from .env / the process environment.
KNOWN_ENV_KEYS = SECRET_KEYS + (
    "OWNER_EMAIL",
    "ADMIN_EMAIL",
    "LABDIGEST_EXTRA_RECIPIENTS",
    "SMTP_USER",
    "IMAP_USER",
    "LABDIGEST_CONFIG",
    "LABDIGEST_LLM_ENDPOINT",
    "LABDIGEST_LLM_MODEL",
)


# --------------------------------------------------------------------------- paths
def tls_context() -> ssl.SSLContext:
    """A verifying TLS context for mail servers: the system's trusted roots plus certifi's bundle.

    Python from python.org on a Mac ships without root certificates until its 'Install Certificates.command' is run,
    so the system store alone can fail with 'unable to get local issuer certificate'. The web client already uses
    certifi; this gives SMTP and IMAP the same roots. Verification is never turned off.
    """
    ctx = ssl.create_default_context()
    try:
        import certifi

        ctx.load_verify_locations(cafile=certifi.where())
    except Exception:  # certifi missing or unreadable: keep whatever the system provides
        pass
    return ctx


def find_repo_root(start: Path | None = None) -> Path:
    """The repository root (the folder holding pyproject.toml and src/labdigest)."""
    override = os.environ.get("LABDIGEST_HOME")
    if override:
        return Path(override).resolve()
    for base in (Path(start).resolve() if start else Path.cwd().resolve(), Path(__file__).resolve()):
        for p in (base, *base.parents):
            if (p / "pyproject.toml").exists() and (p / "src" / "labdigest").is_dir():
                return p
    return Path.cwd().resolve()


# --------------------------------------------------------------------------- .env
_ENV_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")


def parse_env_text(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = _ENV_RE.match(line)
        if not m:
            continue
        key, val = m.group(1), m.group(2).strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        out[key] = val
    return out


def load_env(root: Path, environ: dict[str, str] | None = None) -> dict[str, str]:
    """Values from <root>/.env, overridden by non-empty process environment variables."""
    env: dict[str, str] = {}
    p = Path(root) / ".env"
    if p.exists():
        env.update(parse_env_text(p.read_text(encoding="utf-8")))
    environ = os.environ if environ is None else environ
    for k, v in environ.items():
        if v and (k in KNOWN_ENV_KEYS or k.startswith("LABDIGEST_")):
            env[k] = v
    return env


def env_get(env: dict[str, str], name: str, default: str | None = None) -> str | None:
    v = env.get(name)
    return v if v else default


def update_env_file(path: Path, updates: dict[str, str]) -> None:
    """Set keys in a .env file, keep every other line, and leave the file at mode 600."""
    for k, v in updates.items():
        if "\n" in v or "\r" in v:
            raise ValueError(f"value for {k} contains a newline")
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    remaining = dict(updates)
    out: list[str] = []
    for line in lines:
        m = _ENV_RE.match(line)
        if m and m.group(1) in remaining:
            out.append(f"{m.group(1)}={_quote_env(remaining.pop(m.group(1)))}")
        else:
            out.append(line)
    for k, v in remaining.items():
        out.append(f"{k}={_quote_env(v)}")
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".env.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write("\n".join(out) + "\n")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    os.chmod(path, 0o600)


def _quote_env(v: str) -> str:
    if v == "" or re.fullmatch(r"[A-Za-z0-9_@%+=:,./-]+", v):
        return v
    return '"' + v.replace('"', "'") + '"'


def env_file_mode_ok(path: Path) -> bool:
    try:
        return (Path(path).stat().st_mode & 0o077) == 0
    except FileNotFoundError:
        return True


# --------------------------------------------------------------------------- logging
class SecretFilter(logging.Filter):
    """Replaces any registered secret value found in a log message with ***."""

    def __init__(self) -> None:
        super().__init__()
        self.secrets: set[str] = set()

    def add(self, *values: str | None) -> None:
        for v in values:
            if v and len(v) >= 6:
                self.secrets.add(v)
                self.secrets.add(v.replace(" ", ""))

    def scrub(self, text: str) -> str:
        for s in self.secrets:
            if s and s in text:
                text = text.replace(s, "***")
        return text

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:  # pragma: no cover - malformed log call
            return True
        record.msg = self.scrub(msg)
        record.args = ()
        return True


SECRET_FILTER = SecretFilter()


def register_secrets(env: dict[str, str]) -> None:
    SECRET_FILTER.add(*(env.get(k) for k in SECRET_KEYS))
    SECRET_FILTER.add(env.get("IMAP_PASSWORD"), env.get("SMTP_PASSWORD"))


def scrub(text: str) -> str:
    return SECRET_FILTER.scrub(text)


_SECRET_PARAM = re.compile(r"((?:api_key|api-key|key|apikey|token)=)[^&\s]+", re.I)


def redact_url(url: str) -> str:
    return _SECRET_PARAM.sub(r"\1***", url)


class RingHandler(logging.Handler):
    """Keeps the last N formatted log lines in memory (for failure emails)."""

    def __init__(self, capacity: int = 200) -> None:
        super().__init__()
        self.buffer: collections.deque[str] = collections.deque(maxlen=capacity)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.buffer.append(self.format(record))
        except Exception:  # pragma: no cover
            pass

    def tail(self, n: int = 40) -> list[str]:
        return list(self.buffer)[-n:]


RING = RingHandler()
_CONFIGURED = False


def setup_logging(log_dir: Path | None, verbose: bool = False, console: bool = True) -> logging.Logger:
    global _CONFIGURED
    logger = logging.getLogger("labdigest")
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    if _CONFIGURED:
        for h in logger.handlers:
            if isinstance(h, logging.StreamHandler) and not isinstance(h, RotatingFileHandler):
                h.setLevel(logging.DEBUG if verbose else logging.INFO)
        return logger
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    handlers: list[logging.Handler] = [RING]
    if console:
        sh = logging.StreamHandler(sys.stderr)
        sh.setLevel(logging.DEBUG if verbose else logging.INFO)
        handlers.append(sh)
    if log_dir is not None:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        fh = RotatingFileHandler(Path(log_dir) / "labdigest.log", maxBytes=1_000_000, backupCount=5, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        handlers.append(fh)
    for h in handlers:
        h.setFormatter(fmt)
        h.addFilter(SECRET_FILTER)
        logger.addHandler(h)
    logger.propagate = False
    _CONFIGURED = True
    return logger


# --------------------------------------------------------------------------- text hygiene
# Control characters, zero-width characters and bidi overrides have no place in
# titles or abstracts and can be used to hide text from a human reader.
_BAD_CHARS = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​-‏‪-‮⁠-⁩﻿]")
_WS = re.compile(r"\s+")


def clean_text(s: str | None, max_chars: int | None = None) -> str:
    """Strip control/invisible characters and collapse whitespace. For untrusted text."""
    if not s:
        return ""
    s = _BAD_CHARS.sub("", str(s))
    s = _WS.sub(" ", s).strip()
    if max_chars and len(s) > max_chars:
        s = s[: max_chars - 1].rstrip() + "…"
    return s


_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "−": "-"})


def norm_text(s: str | None) -> str:
    """Case-fold, unify quotes/dashes, collapse whitespace. Used to verify quoted evidence."""
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", _BAD_CHARS.sub("", s)).translate(_QUOTES).casefold()
    return _WS.sub(" ", s).strip()


def surname(author: str) -> str:
    a = clean_text(author)
    if not a:
        return ""
    if "," in a:
        return a.split(",", 1)[0].strip()
    return a.split(" ")[-1]


def title_fingerprint(title: str, first_author: str = "") -> str:
    t = re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", title or "").casefold())
    a = re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", surname(first_author)).casefold())
    return f"{t}|{a}" if t else ""


def safe_http_url(url: str | None) -> str:
    """Return the URL only if it is a plain http(s) URL; otherwise an empty string."""
    from urllib.parse import urlparse

    if not url:
        return ""
    u = url.strip()
    try:
        p = urlparse(u)
    except ValueError:
        return ""
    if p.scheme not in ("http", "https") or not p.netloc or any(c in u for c in " \t\r\n<>\"'`"):
        return ""
    return u


# --------------------------------------------------------------------------- time
def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def utcnow_iso() -> str:
    return utcnow().replace(microsecond=0).isoformat()


def today_utc() -> dt.date:
    return utcnow().date()


def parse_hhmm(s: str) -> dt.time:
    h, m = s.split(":")
    return dt.time(int(h), int(m))


def chunks(seq: list, n: int) -> Iterable[list]:
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


def gib(n_bytes: float) -> float:
    return n_bytes / GIB
