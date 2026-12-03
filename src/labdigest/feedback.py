"""Email-only feedback: signed tokens, a reply parser, and three message sources (file, IMAP, Maildir).

Feedback is optional. It needs no site and no endpoint: replies arrive as ordinary mail in the
lab mailbox, and the nightly run ingests them. Re-polling is always safe (unique Message-ID).
"""
from __future__ import annotations

import email
import email.policy
import hashlib
import hmac
import html
import imaplib
import logging
import mailbox
import re
import shutil
import ssl
from dataclasses import dataclass, field
from email.message import EmailMessage, Message
from email.utils import formatdate, make_msgid, parseaddr
from pathlib import Path
from typing import Iterable

from labdigest.config import Config
from labdigest.models import Paper
from labdigest.profiles import LoadedProfile
from labdigest.store import Store
from labdigest.util import clean_text, env_get, scrub

log = logging.getLogger("labdigest.feedback")

_B36 = "0123456789abcdefghijklmnopqrstuvwxyz"
TOKEN_RE = re.compile(r"\b([0-9a-z]{1,8})-(\d{1,3})-([0-9a-f]{6})\b")
SUBJECT_RE = re.compile(r"\bLD\s+([0-9a-z]{1,8}-\d{1,3}-[0-9a-f]{6})\s*([+-])")
LINE_RE = re.compile(r"^\s*(\d{1,3})\s*([+\-])(?:\s+(.*\S))?\s*$")
COMMAND_RE = re.compile(r"^\s*(PAUSE|RESUME)\s*$", re.I)
MARKER = "Optional comment below this line"


# --------------------------------------------------------------------------- tokens
def to_base36(n: int) -> str:
    if n < 0:
        raise ValueError("negative")
    out = ""
    while True:
        n, r = divmod(n, 36)
        out = _B36[r] + out
        if n == 0:
            return out


def from_base36(s: str) -> int:
    return int(s, 36)


def _mac(secret: str, digest_id: int, item: int, profile: str) -> str:
    return hmac.new(secret.encode(), f"{digest_id}:{item}:{profile}".encode(), hashlib.sha256).hexdigest()[:6]


def make_token(secret: str, digest_id: int, item: int, profile: str) -> str:
    """<digest id in base36>-<item number>-<6 hex characters of HMAC-SHA256>."""
    return f"{to_base36(digest_id)}-{item}-{_mac(secret, digest_id, item, profile)}"


def verify_token(secret: str, token: str, profile: str) -> tuple[int, int] | None:
    m = TOKEN_RE.fullmatch(token.strip())
    if not m:
        return None
    try:
        digest_id, item = from_base36(m.group(1)), int(m.group(2))
    except ValueError:
        return None
    if hmac.compare_digest(_mac(secret, digest_id, item, profile), m.group(3)):
        return digest_id, item
    return None


# --------------------------------------------------------------------------- parsing one message
@dataclass
class Ingest:
    profile: str = ""
    recorded: int = 0
    duplicates: int = 0
    commands: list[str] = field(default_factory=list)
    ignored: str = ""  # why the message was ignored, if it was

    @property
    def recognized(self) -> bool:
        return bool(self.recorded or self.duplicates or self.commands)


def _body_text(msg: Message) -> str:
    plain = html_part = None
    for part in msg.walk():
        if part.is_multipart() or part.get_content_disposition() == "attachment":
            continue
        ctype = part.get_content_type()
        try:
            payload = part.get_payload(decode=True)
            text = payload.decode(part.get_content_charset() or "utf-8", errors="replace") if payload else ""
        except Exception:
            continue
        if ctype == "text/plain" and plain is None:
            plain = text
        elif ctype == "text/html" and html_part is None:
            html_part = text
    if plain is not None:
        return plain
    if html_part:
        return html.unescape(re.sub(r"<[^>]+>", "\n", html_part))
    return ""


def _fresh_lines(body: str) -> list[str]:
    """The reader's own lines: stop at the first quoted-reply header, skip quoted lines."""
    out: list[str] = []
    for line in body.splitlines():
        if re.match(r"^\s*On .{5,200} wrote:\s*$", line) or re.match(r"^\s*-{2,}\s*Original Message\s*-{2,}", line, re.I):
            break
        if line.lstrip().startswith(">"):
            continue
        out.append(line)
    return out


def _message_id(msg: Message, raw: bytes | None) -> str:
    mid = (msg.get("Message-ID") or "").strip()
    if mid:
        return mid
    return "sha256:" + hashlib.sha256(raw or msg.as_bytes()).hexdigest()


def _profile_for_sender(sender: str, profiles: list[LoadedProfile]) -> LoadedProfile | None:
    addr = parseaddr(sender)[1].lower()
    if not addr:
        return None
    for lp in profiles:
        if addr == (lp.profile.email or "").lower() or addr in {a.lower() for a in lp.profile.aliases}:
            return lp
    return None


def process_message(cfg: Config, store: Store, profiles: list[LoadedProfile], msg: Message, *,
                    source: str, raw: bytes | None = None) -> Ingest:
    res = Ingest()
    secret = env_get(cfg.env, "FEEDBACK_SECRET", "") or ""
    mid = _message_id(msg, raw)
    if store.meta_get(f"seen:{mid}"):
        res.ignored = "already processed"
        return res
    lp = _profile_for_sender(str(msg.get("From") or ""), profiles)
    if lp is None:
        res.ignored = "sender is not a known profile address"
        return res
    res.profile = lp.name
    subject = str(msg.get("Subject") or "")
    body = _body_text(msg)
    lines = _fresh_lines(body)

    # 3. commands (a line of its own): a flag in the database, never an edit of profile.yaml
    for line in lines:
        m = COMMAND_RE.match(line)
        if m:
            cmd = m.group(1).upper()
            store.set_paused(lp.name, cmd == "PAUSE")
            res.commands.append(cmd)

    entries: list[tuple[int, int, str]] = []  # (digest id, item, rating) with note attached later
    notes: dict[int, str] = {}

    # 1. one-click draft: subject "LD <token> +|-" and an optional comment under the marker
    ms = SUBJECT_RE.search(subject)
    if ms:
        v = verify_token(secret, ms.group(1), lp.name) if secret else None
        if v is None:
            log.warning("feedback with a bad token signature ignored (profile %s)", lp.name)
            res.ignored = "bad token signature"
            return res
        digest_id, item = v
        note = ""
        for i, line in enumerate(lines):
            if MARKER.lower() in line.lower():
                note = clean_text(" ".join(l for l in lines[i + 1 :] if l.strip() and not set(l.strip()) <= set("-_= ")), 500)
                break
        entries.append((digest_id, item, ms.group(2)))
        notes[item] = note
    else:
        # 2. reply with item numbers: find the digest from the reply headers or the footer token
        digest_id = _find_digest(store, lp, msg, body, secret)
        if digest_id is not None:
            for line in lines:
                ml = LINE_RE.match(line)
                if ml:
                    item = int(ml.group(1))
                    entries.append((digest_id, item, ml.group(2)))
                    notes[item] = clean_text(ml.group(3) or "", 500)

    for digest_id, item, sign in entries:
        d = store.get_digest(digest_id)
        if d is None or d["profile"] != lp.name:
            continue
        paper_id = next((r["paper_id"] for r in store.digest_items(digest_id) if r["rank"] == item), None)
        if not paper_id:
            continue
        ok = store.add_feedback(lp.name, paper_id, 1 if sign == "+" else -1, notes.get(item, ""), source,
                                f"{mid}#{item}")
        res.recorded += int(ok)
        res.duplicates += int(not ok)
    if not res.recognized and not res.ignored:
        res.ignored = "nothing recognized"
    if res.recognized:
        store.meta_set(f"seen:{mid}", "1")
    return res


def _find_digest(store: Store, lp: LoadedProfile, msg: Message, body: str, secret: str) -> int | None:
    hdr = (msg.get("X-Labdigest-Digest") or "").strip().lower()
    if re.fullmatch(r"[0-9a-z]{1,8}", hdr):
        return from_base36(hdr)
    refs = " ".join(str(msg.get(h) or "") for h in ("In-Reply-To", "References"))
    for ref in re.findall(r"<[^<>]+>", refs):
        r = store.conn.execute("SELECT id FROM digests WHERE message_id=? AND profile=?", (ref, lp.name)).fetchone()
        if r:
            return int(r["id"])
    for m in TOKEN_RE.finditer(body):
        if m.group(2) == "0" and secret:
            v = verify_token(secret, m.group(0), lp.name)
            if v:
                return v[0]
    return None


# --------------------------------------------------------------------------- sources
@dataclass
class PollResult:
    source: str
    messages: int = 0
    recorded: int = 0
    commands: int = 0
    ignored: int = 0
    error: str = ""


def _tally(res: PollResult, ing: Ingest) -> None:
    res.messages += 1
    res.recorded += ing.recorded
    res.commands += len(ing.commands)
    res.ignored += int(not ing.recognized)


def poll_files(cfg: Config, store: Store, profiles: list[LoadedProfile]) -> PollResult:
    res = PollResult("file")
    inbox = cfg.inbox_dir
    inbox.mkdir(parents=True, exist_ok=True)
    done = inbox / "processed"
    for p in sorted(inbox.glob("*.eml")):
        raw = p.read_bytes()
        msg = email.message_from_bytes(raw, policy=email.policy.default)
        ing = process_message(cfg, store, profiles, msg, source="file", raw=raw)
        _tally(res, ing)
        if ing.recognized:
            done.mkdir(exist_ok=True)
            shutil.move(str(p), str(done / p.name))
    return res


def poll_maildir(cfg: Config, store: Store, profiles: list[LoadedProfile]) -> PollResult:
    res = PollResult("maildir")
    if not cfg.feedback.maildir:
        res.error = "feedback.maildir is not set"
        return res
    md = mailbox.Maildir(str(cfg.resolve(cfg.feedback.maildir)), create=False)
    for key in list(md.keys()):
        raw = md.get_bytes(key)
        msg = email.message_from_bytes(raw, policy=email.policy.default)
        _tally(res, process_message(cfg, store, profiles, msg, source="maildir", raw=raw))
    return res


def poll_imap(cfg: Config, store: Store, profiles: list[LoadedProfile]) -> PollResult:
    """Read unread mail over TLS, ingest recognized feedback, move it to the processed folder."""
    res = PollResult("imap")
    user = env_get(cfg.env, "IMAP_USER") or env_get(cfg.env, "SMTP_USER")
    pw = (env_get(cfg.env, "IMAP_PASSWORD") or env_get(cfg.env, "SMTP_PASSWORD") or "").replace(" ", "")
    if not user or not pw:
        res.error = "IMAP login is not set up (run: labdigest setup --only mail-account)"
        return res
    conn: imaplib.IMAP4_SSL | None = None
    try:
        conn = imaplib.IMAP4_SSL(cfg.feedback.imap_host, cfg.feedback.imap_port,
                                 ssl_context=ssl.create_default_context(), timeout=60)
        conn.login(user, pw)
        folder = cfg.feedback.processed_folder
        conn.create(folder)  # fine if it already exists
        typ, _ = conn.select("INBOX")
        if typ != "OK":
            raise imaplib.IMAP4.error("cannot open INBOX")
        typ, data = conn.search(None, "UNSEEN")
        ids = data[0].split() if typ == "OK" and data and data[0] else []
        moved = False
        for num in ids:
            typ, parts = conn.fetch(num, "(BODY.PEEK[])")  # PEEK: leaves unrecognized mail unread
            if typ != "OK" or not parts or not isinstance(parts[0], tuple):
                continue
            raw = parts[0][1]
            msg = email.message_from_bytes(raw, policy=email.policy.default)
            ing = process_message(cfg, store, profiles, msg, source="imap", raw=raw)
            _tally(res, ing)
            if ing.recognized:
                if conn.copy(num, folder)[0] == "OK":
                    conn.store(num, "+FLAGS", "\\Deleted")
                    moved = True
        if moved:
            conn.expunge()
    except (imaplib.IMAP4.error, OSError, ssl.SSLError) as e:
        res.error = scrub(f"{type(e).__name__}: {e}")[:300]
        log.warning("IMAP poll failed: %s", res.error)
    finally:
        if conn is not None:
            try:
                conn.logout()
            except Exception:
                pass
    return res


def poll(cfg: Config, store: Store, profiles: list[LoadedProfile], *, source: str | None = None) -> PollResult:
    """Ingest feedback. Never raises: a feedback problem must never block the digest."""
    src = source or cfg.feedback.source
    try:
        if src == "file":
            return poll_files(cfg, store, profiles)
        if src == "maildir":
            return poll_maildir(cfg, store, profiles)
        return poll_imap(cfg, store, profiles)
    except Exception as e:  # pragma: no cover - defensive
        return PollResult(src, error=f"{type(e).__name__}: {e}"[:300])


# --------------------------------------------------------------------------- helpers for testing and terminals
def simulate(cfg: Config, store: Store, lp: LoadedProfile, digest_id: int, item: int, rating: str,
             note: str = "", style: str = "link") -> Path:
    """Write a realistic reply .eml into data/inbox/ (what a Useful / Not useful click would send)."""
    secret = env_get(cfg.env, "FEEDBACK_SECRET", "") or ""
    if not secret:
        raise ValueError("FEEDBACK_SECRET is not set (scripts/setup.sh generates it)")
    d = store.get_digest(digest_id)
    if d is None:
        raise ValueError(f"no digest with id {digest_id}")
    sign = "+" if rating in ("+", "+1", "1", "useful") else "-"
    msg = EmailMessage()
    msg["From"] = lp.profile.email or "reader@example.invalid"
    msg["To"] = cfg.feedback.address or "labdigest@example.invalid"
    msg["Message-ID"] = make_msgid(domain="simulated.invalid")
    msg["Date"] = formatdate(localtime=False)
    if d["message_id"]:
        msg["In-Reply-To"] = d["message_id"]
    if style == "link":
        msg["Subject"] = f"LD {make_token(secret, digest_id, item, lp.name)} {sign}"
        msg.set_content(f"{MARKER}\n--------\n{note}\n")
    else:
        msg["Subject"] = "Re: Paper digest"
        msg.set_content(f"{item} {sign} {note}".rstrip() + "\n\n> quoted digest text\n")
    cfg.inbox_dir.mkdir(parents=True, exist_ok=True)
    n = len(list(cfg.inbox_dir.glob("simulated-*.eml"))) + 1
    path = cfg.inbox_dir / f"simulated-{digest_id}-{item}-{n}.eml"
    path.write_bytes(msg.as_bytes())
    return path


def add_manual(store: Store, profile: str, paper_id: str, rating: int, note: str) -> bool:
    if store.get_paper(paper_id) is None:
        raise ValueError(f"unknown paper id: {paper_id}")
    return store.add_feedback(profile, paper_id, 1 if rating > 0 else -1, clean_text(note, 500), "terminal", None)


def _latest_literature(store: Store, profile: str, paper_id: str) -> str:
    r = store.conn.execute(
        "SELECT matched_interest FROM scores WHERE profile=? AND paper_id=? ORDER BY id DESC LIMIT 1", (profile, paper_id)
    ).fetchone()
    return (r["matched_interest"] if r and r["matched_interest"] else "none")


def feedback_examples(store: Store, lp: LoadedProfile, max_each: int) -> list[dict]:
    """Up to `max_each` Useful and Not useful papers, newest first, balanced across literatures."""
    out: list[dict] = []
    rows = store.feedback_rows(lp.name)
    for sign in (1, -1):
        by_lit: dict[str, list] = {}
        for r in rows:
            if r["rating"] == sign:
                by_lit.setdefault(_latest_literature(store, lp.name, r["paper_id"]), []).append(r)
        picked: list = []
        while len(picked) < max_each and any(by_lit.values()):
            for lit in list(by_lit):
                if by_lit[lit] and len(picked) < max_each:
                    picked.append(by_lit[lit].pop(0))
        papers = store.get_papers([r["paper_id"] for r in picked])
        for r in picked:
            p = papers.get(r["paper_id"])
            if p:
                out.append({"rating": sign, "title": p.title, "abstract": p.abstract[:300], "note": r["note"]})
    return out


def useful_papers(store: Store, lp: LoadedProfile) -> list[tuple[str, Paper]]:
    rows = [r for r in store.feedback_rows(lp.name) if r["rating"] > 0]
    papers = store.get_papers([r["paper_id"] for r in rows])
    return [(_latest_literature(store, lp.name, r["paper_id"]), papers[r["paper_id"]]) for r in rows if r["paper_id"] in papers]


def feedback_report(store: Store, lp: LoadedProfile, days: int = 60) -> str:
    import datetime as dt

    since = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)).isoformat()
    rows = store.feedback_rows(lp.name, since)
    if not rows:
        return f"No feedback for '{lp.name}' in the last {days} days. (Feedback is optional.)"
    rating = {r["paper_id"]: r["rating"] for r in rows}
    items = store.conn.execute(
        "SELECT i.paper_id, i.kind, i.score FROM digest_items i JOIN digests d ON d.id=i.digest_id "
        "WHERE d.profile=? AND d.created_at>=?", (lp.name, since)).fetchall()
    lines = [f"Feedback report for '{lp.name}', last {days} days: {len(rows)} ratings"]
    per_lit: dict[str, dict] = {}
    for it in items:
        lit = _latest_literature(store, lp.name, it["paper_id"])
        d = per_lit.setdefault(lit, {"shown": 0, "useful": 0, "nm": 0, "nm_useful": 0, "ub": [], "nb": []})
        r = rating.get(it["paper_id"])
        if it["kind"] == "shown":
            d["shown"] += 1
            if r == 1:
                d["useful"] += 1
        else:
            d["nm"] += 1
            if r == 1:
                d["nm_useful"] += 1
        if r == 1 and it["score"] is not None:
            d["ub"].append(it["score"])
        if r == -1 and it["score"] is not None:
            d["nb"].append(it["score"])
    for lit, d in sorted(per_lit.items()):
        share = f"{100 * d['useful'] / d['shown']:.0f}%" if d["shown"] else "n/a"
        lines.append(f"- {lit}: shown {d['shown']}, marked useful {share}; near misses {d['nm']}, "
                     f"of which marked useful {d['nm_useful']}; scores useful={sorted(d['ub'])} not useful={sorted(d['nb'])}")
    for t in sorted({it["score"] for it in items if it["score"] is not None}):
        add_u = sum(1 for it in items if it["score"] == t and it["kind"] == "near_miss" and rating.get(it["paper_id"]) == 1)
        add_n = sum(1 for it in items if it["score"] == t and it["kind"] == "near_miss" and rating.get(it["paper_id"]) == -1)
        if add_u or add_n:
            lines.append(f"- threshold {t} would have added {add_u} papers you marked useful and {add_n} you marked not useful")
    return "\n".join(lines)
