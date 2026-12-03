"""bioRxiv / medRxiv details API (api.biorxiv.org)."""
from __future__ import annotations

import datetime as dt
import logging

from labdigest.http import HttpClient
from labdigest.models import Paper

log = logging.getLogger("labdigest.biorxiv")
API = "https://api.biorxiv.org/details"


def norm_category(c: str) -> str:
    return "_".join((c or "").lower().replace("&", "and").split())


def parse_record(rec: dict, server: str) -> Paper:
    authors = [a.strip() for a in (rec.get("authors") or "").split(";") if a.strip()]
    pub = (rec.get("published") or "").strip()
    return Paper(
        source=server,
        title=rec.get("title") or "",
        abstract=rec.get("abstract") or "",
        authors=authors,
        url=f"https://doi.org/{rec.get('doi', '')}",
        doi=rec.get("doi"),
        journal="medRxiv" if server == "medrxiv" else "bioRxiv",
        categories=[norm_category(rec.get("category") or "")] if rec.get("category") else [],
        published_at=rec.get("date") or "",
        published_doi=pub if pub and pub.upper() != "NA" else None,
    )


def fetch_biorxiv(
    http: HttpClient,
    server: str,
    start: dt.date,
    end: dt.date,
    *,
    categories: list[str] | None = None,
    limit: int | None = None,
) -> list[Paper]:
    """Loop the cursor until the reported total is reached; keep the latest version per DOI."""
    want = {norm_category(c) for c in (categories or [])}
    latest: dict[str, tuple[int, dict]] = {}
    cursor = 0
    while True:
        data = http.get(f"{API}/{server}/{start.isoformat()}/{end.isoformat()}/{cursor}").json()
        msgs = (data.get("messages") or [{}])[0]
        coll = data.get("collection") or []
        total = int(msgs.get("total") or 0)
        count = int(msgs.get("count") or len(coll))
        for rec in coll:
            doi = (rec.get("doi") or "").lower()
            try:
                ver = int(rec.get("version") or 1)
            except ValueError:
                ver = 1
            if doi and (doi not in latest or ver >= latest[doi][0]):
                latest[doi] = (ver, rec)
        cursor += count
        if count == 0 or cursor >= total:
            break
        if limit and len(latest) >= limit * 4:  # cheap guard for tiny test fetches
            break
    out: list[Paper] = []
    for _, rec in latest.values():
        p = parse_record(rec, server)
        if want and not (set(p.categories) & want):
            continue
        out.append(p)
        if limit and len(out) >= limit:
            break
    log.info("%s: %d papers %s..%s", server, len(out), start, end)
    return out
