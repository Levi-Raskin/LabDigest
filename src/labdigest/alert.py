"""Failure notices, using the standard library ONLY.

This module (and deploy/alert.py, which just runs it) imports nothing third-party and nothing from
the rest of labdigest, so it still works when the Python environment is broken.

Safe by default: unless `send=True` is passed, the notice is written to a local file and nothing is
emailed. A real notice goes only to the admin address from .env, which must be the owner or an
address listed in LABDIGEST_EXTRA_RECIPIENTS.
"""
from __future__ import annotations

import argparse
import os
import re
import smtplib
import ssl
import subprocess
import sys
import time
from email.message import EmailMessage
from email.utils import formatdate
from pathlib import Path

SECRET_KEYS = ("SMTP_PASSWORD", "IMAP_PASSWORD", "OPENALEX_API_KEY", "NCBI_API_KEY", "FEEDBACK_SECRET")
_ENV_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")


def read_env(env_path: Path) -> dict:
    env: dict = {}
    try:
        for line in Path(env_path).read_text(encoding="utf-8").splitlines():
            m = _ENV_RE.match(line)
            if m and not line.lstrip().startswith("#"):
                v = m.group(2).strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                    v = v[1:-1]
                env[m.group(1)] = v
    except OSError:
        pass
    for k in list(env) + ["OWNER_EMAIL", "ADMIN_EMAIL", "SMTP_USER", "SMTP_PASSWORD", "LABDIGEST_EXTRA_RECIPIENTS",
                          "LABDIGEST_SMTP_HOST", "LABDIGEST_SMTP_PORT"]:
        if os.environ.get(k):
            env[k] = os.environ[k]
    return env


def scrub_secrets(text: str, env: dict) -> str:
    for k in SECRET_KEYS:
        v = env.get(k)
        if v and len(v) >= 6:
            text = text.replace(v, "***").replace(v.replace(" ", ""), "***")
    return text


def deliver_alert(subject: str, body: str, *, env: dict, data_dir: Path, send: bool = False,
                  host: str = "smtp.gmail.com", port: int = 587, security: str = "starttls") -> str:
    """Returns where the notice went: 'sent', or the path of the file it was written to."""
    data_dir = Path(data_dir)
    subject, body = scrub_secrets(subject, env), scrub_secrets(body, env)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if not send:
        out = data_dir / "outbox" / f"ALERT-{stamp}.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(f"DRY RUN (nothing was emailed). Pass --send to email this.\nSubject: {subject}\n\n{body}\n", encoding="utf-8")
        return str(out)
    owner = (env.get("OWNER_EMAIL") or "").strip()
    admin = (env.get("ADMIN_EMAIL") or owner).strip()
    allowed = {a.strip().lower() for a in (owner + "," + (env.get("LABDIGEST_EXTRA_RECIPIENTS") or "")).split(",") if a.strip()}
    user = (env.get("SMTP_USER") or "").strip()
    pw = (env.get("SMTP_PASSWORD") or "").replace(" ", "")
    fallback = data_dir / f"ALERT-{stamp}.txt"
    try:
        if not admin or admin.lower() not in allowed:
            raise RuntimeError("admin address is not set or not an allowed recipient")
        if not user or not pw:
            raise RuntimeError("SMTP login is not set up")
        msg = EmailMessage()
        msg["Subject"], msg["From"], msg["To"], msg["Date"] = subject, user, admin, formatdate(localtime=True)
        msg.set_content(body)
        ctx = ssl.create_default_context()
        try:  # same extra roots as labdigest.util.tls_context (this module stays standalone)
            import certifi

            ctx.load_verify_locations(cafile=certifi.where())
        except Exception:
            pass
        if security == "ssl":
            with smtplib.SMTP_SSL(host, port, context=ctx, timeout=60) as s:
                s.login(user, pw)
                s.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=60) as s:
                s.starttls(context=ctx)
                s.login(user, pw)
                s.send_message(msg)
        return "sent"
    except Exception as e:  # SMTP is broken too: leave a file the next person will see
        data_dir.mkdir(parents=True, exist_ok=True)
        fallback.write_text(
            f"Could not email this notice ({type(e).__name__}: {scrub_secrets(str(e), env)[:200]}).\n"
            f"Subject: {subject}\n\n{body}\n", encoding="utf-8")
        return str(fallback)


def journal_tail(unit: str, lines: int = 40) -> str:
    try:
        p = subprocess.run(["journalctl", "--user", "-u", unit, "-n", str(lines), "--no-pager"],
                           capture_output=True, text=True, timeout=20)
        return p.stdout.strip() or "(no journal lines)"
    except (OSError, subprocess.TimeoutExpired):
        return "(journalctl not available)"


def file_tail(path: Path, lines: int = 40) -> str:
    """The last lines of a log file (macOS has no journalctl; launchd writes data/logs/launchd.log)."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 20000))
            text = fh.read().decode("utf-8", "replace")
        out = "\n".join(text.splitlines()[-lines:]).strip()
        return out or "(the log file is empty)"
    except OSError:
        return "(the log file could not be read)"


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description="Send (or, by default, only write) a labdigest failure notice.")
    ap.add_argument("--reason", default="systemd unit failed")
    ap.add_argument("--unit", default="labdigest.service", help="systemd user unit whose journal tail is included")
    ap.add_argument("--log-file", default="", help="include the end of this log file (relative to the project) instead of the systemd journal")
    ap.add_argument("--send", action="store_true", help="really email the admin (default: write a file only)")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    a = ap.parse_args(argv)
    root = Path(a.root)
    env = read_env(root / ".env")
    host = env.get("LABDIGEST_SMTP_HOST", "smtp.gmail.com")
    port = int(env.get("LABDIGEST_SMTP_PORT", "587") or 587)
    if a.log_file:
        lp = Path(a.log_file)
        tail = f"Last lines of {a.log_file}:\n{file_tail(lp if lp.is_absolute() else root / lp)}"
    else:
        tail = f"Last journal lines for {a.unit}:\n{journal_tail(a.unit)}"
    body = f"{a.reason}\n\n{tail}\n\nHost: {os.uname().nodename if hasattr(os, 'uname') else 'unknown'}\n"
    where = deliver_alert(f"Paper digest FAILED {time.strftime('%Y-%m-%d')}: {a.reason}"[:200], body, env=env,
                          data_dir=root / "data", send=a.send, host=host, port=port)
    print("alert:", where)
    return 0 if where == "sent" or not a.send else 1


if __name__ == "__main__":
    sys.exit(main())
