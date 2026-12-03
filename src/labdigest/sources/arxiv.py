"""arXiv Atom API (export.arxiv.org). All arXiv calls live here so adding an API key later is one line."""
from __future__ import annotations

import datetime as dt
import logging

from labdigest.http import HttpClient
from labdigest.models import Paper, normalize_arxiv_id
from labdigest.sources import parse_date, parse_xml

log = logging.getLogger("labdigest.arxiv")
API = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
ARX = "{http://arxiv.org/schemas/atom}"
OPENSEARCH = "{http://a9.com/-/spec/opensearch/1.1/}"


def parse_atom(content: bytes) -> list[Paper]:
    root = parse_xml(content)
    out: list[Paper] = []
    for e in root.findall(f"{ATOM}entry"):
        raw_id = (e.findtext(f"{ATOM}id") or "").strip()
        aid = normalize_arxiv_id(raw_id)
        if not aid:  # arXiv reports query errors as a pseudo-entry
            continue
        cats = [c.get("term", "") for c in e.findall(f"{ATOM}category")]
        out.append(
            Paper(
                source="arxiv",
                title=e.findtext(f"{ATOM}title") or "",
                abstract=e.findtext(f"{ATOM}summary") or "",
                authors=[(a.findtext(f"{ATOM}name") or "") for a in e.findall(f"{ATOM}author")],
                url=f"https://arxiv.org/abs/{aid}",
                doi=e.findtext(f"{ARX}doi"),
                arxiv_id=aid,
                journal=e.findtext(f"{ARX}journal_ref") or "arXiv",
                categories=cats,
                published_at=(e.findtext(f"{ATOM}published") or "")[:10],
            )
        )
    return out


def fetch_arxiv(
    http: HttpClient,
    categories: list[str],
    start: dt.date,
    end: dt.date,
    *,
    page_size: int = 500,
    max_total: int = 30000,
    limit: int | None = None,
) -> list[Paper]:
    """Newest-first paging over `cat:A OR cat:B` until entries are older than `start`."""
    if not categories:
        return []
    query = " OR ".join(f"cat:{c}" for c in sorted(set(categories)))
    page_size = max(1, min(page_size, 2000))
    out: list[Paper] = []
    seen: set[str] = set()
    offset = 0
    while offset < max_total:
        resp = http.get(
            API,
            {"search_query": query, "start": offset, "max_results": page_size,
             "sortBy": "submittedDate", "sortOrder": "descending"},
        )
        page = parse_atom(resp.content)
        if not page:
            break
        oldest = None
        for p in page:
            d = parse_date(p.published_at)
            oldest = d if oldest is None or (d and d < oldest) else oldest
            if d and d < start:
                continue
            if p.arxiv_id in seen:
                continue
            seen.add(p.arxiv_id or "")
            out.append(p)
            if limit and len(out) >= limit:
                return out
        if len(page) < page_size or (oldest and oldest < start):
            break
        offset += page_size
    log.info("arXiv: %d papers since %s", len(out), start)
    return out
