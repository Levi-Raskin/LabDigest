"""Digest delivery. The default is a dry run: files in data/outbox/ and nothing else.

A real email needs the explicit --send flag, goes through SMTP only, and only to an address in the
allowlist (the owner from .env, plus any addresses deliberately listed in LABDIGEST_EXTRA_RECIPIENTS).
"""
from __future__ import annotations

import email
import email.policy
import logging
import smtplib
import ssl
from dataclasses import dataclass
from email.message import EmailMessage
from pathlib import Path

from labdigest.config import Config
from labdigest.digest import RenderedDigest
from labdigest.util import env_get, scrub

log = logging.getLogger("labdigest.mailer")


class SendRefused(RuntimeError):
    """The message was not sent because a safety rule said no (the reason is in the text)."""


class MailError(RuntimeError):
    pass


@dataclass
class Delivery:
    status: str  # "dry-run" | "sent"
    html_path: str
    eml_path: str
    text_path: str


def write_outbox(cfg: Config, rd: RenderedDigest, profile: str) -> tuple[Path, Path, Path]:
    """Save every rendered digest (sent or not): <date>-<profile>.html / .txt / .eml."""
    cfg.outbox_dir.mkdir(parents=True, exist_ok=True)
    base = f"{rd.date}-{profile}"
    n = 1
    while (cfg.outbox_dir / f"{base}.html").exists():
        n += 1
        base = f"{rd.date}-{profile}-{n}"
    paths = (cfg.outbox_dir / f"{base}.html", cfg.outbox_dir / f"{base}.txt", cfg.outbox_dir / f"{base}.eml")
    paths[0].write_text(rd.html, encoding="utf-8")
    paths[1].write_text(rd.text, encoding="utf-8")
    paths[2].write_bytes(rd.eml)
    return paths


def smtp_connect(cfg: Config) -> smtplib.SMTP:
    user = env_get(cfg.env, "SMTP_USER")
    pw = (env_get(cfg.env, "SMTP_PASSWORD") or "").replace(" ", "")
    if not user or not pw:
        raise MailError("SMTP login is not set up. Fix: labdigest setup --only mail-account")
    s = cfg.email.smtp
    ctx = ssl.create_default_context()
    try:
        if s.security == "ssl":
            conn: smtplib.SMTP = smtplib.SMTP_SSL(s.host, s.port, context=ctx, timeout=60)
        else:
            conn = smtplib.SMTP(s.host, s.port, timeout=60)
            conn.starttls(context=ctx)
        conn.login(user, pw)
        return conn
    except (smtplib.SMTPException, OSError) as e:
        raise MailError(scrub(f"SMTP failed: {type(e).__name__}: {e}")[:300]) from e


def check_recipient(cfg: Config, to_addr: str) -> None:
    allowed = cfg.allowed_recipients()
    if not allowed:
        raise SendRefused("OWNER_EMAIL is not set in .env, so there is no address real email may go to")
    if (to_addr or "").strip().lower() not in allowed:
        raise SendRefused(
            "refusing to send: the recipient is not the owner address and is not listed in "
            "LABDIGEST_EXTRA_RECIPIENTS (the digest was still written to data/outbox/)"
        )


def deliver(cfg: Config, rd: RenderedDigest, profile: str, to_addr: str, *, send: bool = False) -> Delivery:
    html_p, txt_p, eml_p = write_outbox(cfg, rd, profile)
    if not send:
        return Delivery("dry-run", str(html_p), str(eml_p), str(txt_p))
    check_recipient(cfg, to_addr)
    msg = email.message_from_bytes(rd.eml, policy=email.policy.SMTP)
    assert isinstance(msg, EmailMessage)
    conn = smtp_connect(cfg)
    try:
        conn.send_message(msg, to_addrs=[to_addr])
    except (smtplib.SMTPException, OSError) as e:
        raise MailError(scrub(f"SMTP send failed: {type(e).__name__}: {e}")[:300]) from e
    finally:
        try:
            conn.quit()
        except Exception:
            pass
    return Delivery("sent", str(html_p), str(eml_p), str(txt_p))
