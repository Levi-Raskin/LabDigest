"""OpenAlex works and authors. Needs a free API key (OPENALEX_API_KEY, sent as `api_key`)."""
from __future__ import annotations

import datetime as dt
import logging
from typing import Any

from labdigest.http import HttpClient
from labdigest.models import Paper
from labdigest.util import chunks

log = logging.getLogger("labdigest.openalex")
BASE = "https://api.openalex.org"
WORK_FIELDS = (
    "id,doi,title,display_name,publication_date,publication_year,authorships,abstract_inverted_index,"
    "primary_location,ids,type,referenced_works,topics,cited_by_count"
)


def reconstruct_abstract(inv: dict[str, list[int]] | None) -> str:
    """OpenAlex stores abstracts as {word: [positions]}. Put every word back at its positions."""
    if not inv:
        return ""
    slots: dict[int, str] = {}
    for word, positions in inv.items():
        for pos in positions:
            if isinstance(pos, int) and 0 <= pos < 100000:
                slots[pos] = word
    return " ".join(slots[i] for i in sorted(slots))


def parse_work(w: dict[str, Any]) -> Paper | None:
    title = w.get("title") or w.get("display_name") or ""
    if not title:
        return None
    loc = w.get("primary_location") or {}
    src = loc.get("source") or {}
    ids = w.get("ids") or {}
    pmid = (ids.get("pmid") or "").rsplit("/", 1)[-1]
    oa_id = (w.get("id") or "").rsplit("/", 1)[-1]
    p = Paper(
        source="openalex",
        title=title,
        abstract=reconstruct_abstract(w.get("abstract_inverted_index")),
        authors=[((a.get("author") or {}).get("display_name") or "") for a in (w.get("authorships") or [])],
        url=(w.get("doi") or "") or (loc.get("landing_page_url") or ""),
        doi=w.get("doi"),
        pmid=pmid or None,
        journal=src.get("display_name") or "",
        categories=[(t.get("display_name") or "") for t in (w.get("topics") or [])[:3]],
        published_at=w.get("publication_date") or (str(w["publication_year"]) + "-01-01" if w.get("publication_year") else ""),
    )
    if not p.id and oa_id:
        p.id = f"openalex:{oa_id}"
    return p if p.id else None


def _params(api_key: str | None, email: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    if api_key:
        out["api_key"] = api_key
    if email:
        out["mailto"] = email
    return out


def fetch_openalex(
    http: HttpClient,
    source_ids: list[str],
    start: dt.date,
    *,
    api_key: str | None,
    email: str = "",
    limit: int | None = None,
    max_pages: int = 200,
) -> list[Paper]:
    """New works from journals PubMed does not cover. Plain list calls only (no search endpoints)."""
    if not source_ids:
        return []
    ids = "|".join(sorted({s.rsplit("/", 1)[-1] for s in source_ids}))
    cursor = "*"
    out: list[Paper] = []
    for _ in range(max_pages):
        data = http.get(
            f"{BASE}/works",
            {"filter": f"primary_location.source.id:{ids},from_publication_date:{start.isoformat()}",
             "per-page": 100, "cursor": cursor, "select": WORK_FIELDS, **_params(api_key, email)},
        ).json()
        for w in data.get("results") or []:
            p = parse_work(w)
            if p:
                out.append(p)
                if limit and len(out) >= limit:
                    return out
        cursor = (data.get("meta") or {}).get("next_cursor")
        if not cursor or not data.get("results"):
            break
    log.info("OpenAlex: %d works", len(out))
    return out


# --------------------------------------------------------------------------- authors, DOIs, journals
def author_by_orcid(http: HttpClient, orcid: str, *, api_key: str | None, email: str = "") -> dict[str, Any]:
    o = orcid.strip().replace("https://orcid.org/", "")
    return http.get(f"{BASE}/authors/orcid:{o}", _params(api_key, email)).json()


def author_by_id(http: HttpClient, author_id: str, *, api_key: str | None, email: str = "") -> dict[str, Any]:
    aid = author_id.rsplit("/", 1)[-1]
    return http.get(f"{BASE}/authors/{aid}", _params(api_key, email)).json()


def search_authors(http: HttpClient, name: str, *, api_key: str | None, email: str = "", n: int = 8) -> list[dict[str, Any]]:
    d = http.get(f"{BASE}/authors", {"search": name, "per-page": n, **_params(api_key, email)}).json()
    return d.get("results") or []


def author_works(
    http: HttpClient, author_id: str, *, since_year: int, api_key: str | None, email: str = "", max_works: int = 80
) -> list[dict[str, Any]]:
    aid = author_id.rsplit("/", 1)[-1]
    out: list[dict[str, Any]] = []
    cursor = "*"
    while len(out) < max_works and cursor:
        d = http.get(
            f"{BASE}/works",
            {"filter": f"author.id:{aid},from_publication_date:{since_year}-01-01", "per-page": 100,
             "cursor": cursor, "sort": "publication_date:desc", "select": WORK_FIELDS, **_params(api_key, email)},
        ).json()
        out.extend(d.get("results") or [])
        cursor = (d.get("meta") or {}).get("next_cursor")
        if not d.get("results"):
            break
    return out[:max_works]


def works_by_dois(http: HttpClient, dois: list[str], *, api_key: str | None, email: str = "") -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for batch in chunks(sorted(set(dois)), 100):
        f = "doi:" + "|".join("https://doi.org/" + d for d in batch)
        d = http.get(f"{BASE}/works", {"filter": f, "per-page": 100, "select": WORK_FIELDS, **_params(api_key, email)}).json()
        out.extend(d.get("results") or [])
    return out


def works_by_ids(http: HttpClient, work_ids: list[str], *, api_key: str | None, email: str = "") -> list[dict[str, Any]]:
    """Look up works by OpenAlex id (used for the works an author's papers cite)."""
    out: list[dict[str, Any]] = []
    for batch in chunks(sorted({w.rsplit("/", 1)[-1] for w in work_ids}), 100):
        d = http.get(
            f"{BASE}/works",
            {"filter": "openalex:" + "|".join(batch), "per-page": 100, "select": WORK_FIELDS, **_params(api_key, email)},
        ).json()
        out.extend(d.get("results") or [])
    return out


def search_journal_sources(http: HttpClient, name: str, *, api_key: str | None, email: str = "") -> list[dict[str, Any]]:
    d = http.get(
        f"{BASE}/sources",
        {"search": name, "filter": "type:journal", "per-page": 5,
         "select": "id,display_name,issn_l,works_count,type,summary_stats", **_params(api_key, email)},
    ).json()
    return d.get("results") or []


def rate_limit_status(http: HttpClient, api_key: str) -> dict[str, Any]:
    return http.get(f"{BASE}/rate-limit", {"api_key": api_key}).json()
