"""Render a digest as HTML + plain text + a .eml file.

Everything that came from the network or from the model (titles, authors, rationales) is
untrusted: the HTML environment auto-escapes every value, links are rebuilt from validated
identifiers, and nothing is ever marked safe.
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from pathlib import Path
from urllib.parse import quote

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from labdigest.config import Config
from labdigest.feedback import MARKER, make_token
from labdigest.profiles import EMAIL_RE, LoadedProfile
from labdigest.selection import Candidate, Selection
from labdigest.util import clean_text, env_get, find_repo_root

ARXIV_ACK = "Thank you to arXiv for use of its open access interoperability."
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass
class DigestItem:
    number: int
    kind: str  # "shown" | "near_miss"
    candidate: Candidate
    literature_title: str
    link: str
    authors: str
    source_line: str
    why: str
    token: str
    mailto_useful: str = ""
    mailto_not_useful: str = ""

    @property
    def title(self) -> str:
        return self.candidate.paper.title

    @property
    def score(self) -> int:
        return self.candidate.score


@dataclass
class RenderedDigest:
    subject: str
    html: str
    text: str
    eml: bytes
    message_id: str
    digest_id: int
    shown: list[DigestItem] = field(default_factory=list)
    near: list[DigestItem] = field(default_factory=list)
    date: str = ""

    @property
    def items(self) -> list[DigestItem]:
        return [*self.shown, *self.near]


def _env(autoescape: bool, root: Path) -> Environment:
    return Environment(loader=FileSystemLoader(str(root / "templates")), autoescape=autoescape,
                       undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)


def plain(s: str) -> str:
    """For the text part: no control characters and no line breaks inside a field."""
    return CONTROL.sub("", s or "").replace("\r", " ").replace("\n", " ")


def mailto(address: str, token: str, sign: str) -> str:
    if not EMAIL_RE.match(address or ""):
        return ""
    subject = f"LD {token} {sign}"
    body = f"{MARKER}\n--------\n"
    return f"mailto:{address}?subject={quote(subject, safe='')}&body={quote(body, safe='')}"


def _group(items: list[DigestItem]) -> list[tuple[str, list[DigestItem]]]:
    groups: dict[str, list[DigestItem]] = {}
    for it in items:
        groups.setdefault(it.literature_title, []).append(it)
    return list(groups.items())


def render_digest(cfg: Config, lp: LoadedProfile, sel: Selection, digest_id: int, n_screened: int,
                  *, when: dt.date | None = None, root: Path | None = None, subject_prefix: str = "") -> RenderedDigest:
    root = root or cfg.root or find_repo_root()
    when = when or cfg.now_local().date()
    secret = env_get(cfg.env, "FEEDBACK_SECRET", "") or ""
    address = cfg.feedback.address if EMAIL_RE.match(cfg.feedback.address or "") else ""
    links_on = bool(secret and address)
    titles = {l.id: l.title for l in lp.profile.literatures}

    def make_item(n: int, kind: str, c: Candidate) -> DigestItem:
        token = make_token(secret, digest_id, n, lp.name) if secret else ""
        p = c.paper
        src = " · ".join(x for x in (p.journal or p.source, p.published_at) if x)
        it = DigestItem(
            number=n, kind=kind, candidate=c,
            literature_title=titles.get(c.literature_id, "Other"),
            link=p.link, authors=p.authors_short(3), source_line=src,
            why=clean_text(c.rationale, 400), token=token,
        )
        if links_on:
            it.mailto_useful, it.mailto_not_useful = mailto(address, token, "+"), mailto(address, token, "-")
        return it

    # Items are numbered in display order: grouped by literature, highest score first within a group.
    order: list[Candidate] = []
    for lit_title in dict.fromkeys(titles.get(c.literature_id, "Other") for c in sel.shown):
        order.extend(c for c in sel.shown if titles.get(c.literature_id, "Other") == lit_title)
    shown = [make_item(i, "shown", c) for i, c in enumerate(order, 1)]
    near = [make_item(len(shown) + i, "near_miss", c) for i, c in enumerate(sel.near_misses, 1)]

    subject = f"{subject_prefix}Paper digest {when.isoformat()}: {len(shown)} paper{'s' if len(shown) != 1 else ''}"
    message_id = make_msgid(domain=(cfg.email.from_addr.split("@", 1)[1] if "@" in cfg.email.from_addr else "labdigest.local"))
    ctx = dict(
        subject=subject, date=when.isoformat(), groups=_group(shown), near=near, n_screened=n_screened,
        n_shown=len(shown), n_near=len(near), arxiv_ack=ARXIV_ACK, links_on=links_on,
        digest_token=make_token(secret, digest_id, 0, lp.name) if secret else "",
        feedback_address=address, plain=plain,
    )
    html_body = _env(True, root).get_template("digest.html.j2").render(**ctx)
    text_body = _env(False, root).get_template("digest.txt.j2").render(**ctx)

    msg = EmailMessage()
    msg["Subject"] = plain(subject)
    msg["From"] = cfg.email.from_addr or "labdigest@localhost"
    msg["To"] = lp.profile.email or cfg.owner_email or "reader@localhost"
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = message_id
    msg["X-Labdigest-Digest"] = _b36(digest_id)
    msg["Auto-Submitted"] = "auto-generated"
    msg.set_content(text_body)
    msg.add_alternative(html_body, subtype="html")
    return RenderedDigest(subject, html_body, text_body, msg.as_bytes(), message_id, digest_id, shown, near, when.isoformat())


def _b36(n: int) -> str:
    from labdigest.feedback import to_base36

    return to_base36(n)
