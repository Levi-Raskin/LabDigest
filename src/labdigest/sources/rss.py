"""Optional RSS/Atom feeds, parsed with the standard library (no extra dependency).

Use only when PubMed and OpenAlex both miss a journal. Feed hosts are added to the HTTP
allowlist from config, and nothing else.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import html
import logging
import re
from email.utils import parsedate_to_datetime

from labdigest.http import HttpClient
from labdigest.models import Paper, normalize_doi
from labdigest.sources import parse_xml

log = logging.getLogger("labdigest.rss")
_TAG = re.compile(r"<[^>]+>")
_DOI_IN_TEXT = re.compile(r"10\.\d{4,9}/[^\s\"'<>]+")


def _strip_html(s: str) -> str:
    return html.unescape(_TAG.sub(" ", s or ""))


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _first(e, *names: str) -> str:
    for child in e.iter():
        if _local(child.tag) in names and (child.text or "").strip():
            return child.text.strip()
    return ""


def _date(s: str) -> str:
    if not s:
        return ""
    try:
        return parsedate_to_datetime(s).date().isoformat()
    except (TypeError, ValueError):
        m = re.match(r"(\d{4}-\d{2}-\d{2})", s)
        return m.group(1) if m else ""


def parse_feed(content: bytes, journal: str) -> list[Paper]:
    root = parse_xml(content)
    out: list[Paper] = []
    for item in root.iter():
        if _local(item.tag) not in ("item", "entry"):
            continue
        title = _strip_html(_first(item, "title"))
        link = _first(item, "link")
        if not link:
            for c in item:
                if _local(c.tag) == "link" and c.get("href"):
                    link = c.get("href", "")
                    break
        desc = _strip_html(_first(item, "description", "summary", "content", "encoded"))
        guid = _first(item, "guid", "id", "identifier")
        m = _DOI_IN_TEXT.search(" ".join([link, guid, desc]))
        doi = normalize_doi(m.group(0).rstrip(".,;)")) if m else None
        authors = [_strip_html(c.text or "") for c in item.iter() if _local(c.tag) in ("creator", "author") and (c.text or "").strip()]
        if not title:
            continue
        p = Paper(
            source="rss", title=title, abstract=desc, authors=authors, url=link, doi=doi, journal=journal,
            published_at=_date(_first(item, "pubDate", "date", "published", "updated")),
        )
        if not p.id:
            p.id = "rss:" + hashlib.sha1((link or title).encode()).hexdigest()[:16]
        out.append(p)
    return out


def fetch_rss(http: HttpClient, feeds: dict[str, str], start: dt.date, *, limit: int | None = None) -> list[Paper]:
    out: list[Paper] = []
    for journal, url in feeds.items():
        try:
            papers = parse_feed(http.get(url).content, journal)
        except Exception as e:  # one broken feed must not stop the others
            log.warning("RSS %s failed: %s", journal, type(e).__name__)
            continue
        for p in papers:
            if not p.published_at or p.published_at >= start.isoformat():
                out.append(p)
        if limit and len(out) >= limit:
            break
    return out[:limit] if limit else out
