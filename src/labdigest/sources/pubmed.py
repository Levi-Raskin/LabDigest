"""PubMed through NCBI E-utilities (esearch + efetch XML)."""
from __future__ import annotations

import datetime as dt
import logging
import xml.etree.ElementTree as ET

from labdigest.http import HttpClient
from labdigest.models import Paper
from labdigest.sources import parse_xml
from labdigest.util import chunks

log = logging.getLogger("labdigest.pubmed")
BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
_MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def _text(e: ET.Element | None) -> str:
    return "".join(e.itertext()).strip() if e is not None else ""


def _pubdate(art: ET.Element, fallback: str) -> str:
    ad = art.find("./MedlineCitation/Article/ArticleDate")
    pd = art.find("./MedlineCitation/Article/Journal/JournalIssue/PubDate")
    for node in (ad, pd):
        if node is None:
            continue
        y = _text(node.find("Year"))
        if not y.isdigit():
            continue
        m_raw = _text(node.find("Month")).lower()[:3]
        m = int(m_raw) if m_raw.isdigit() else _MONTHS.get(m_raw, 1)
        d_raw = _text(node.find("Day"))
        d = int(d_raw) if d_raw.isdigit() else 1
        try:
            return dt.date(int(y), max(1, min(12, m)), max(1, min(28 if m == 2 else 31, d))).isoformat()
        except ValueError:
            continue
    return fallback


def parse_efetch(content: bytes, fallback_date: str = "") -> list[Paper]:
    root = parse_xml(content)
    out: list[Paper] = []
    for art in root.findall("./PubmedArticle"):
        pmid = _text(art.find("./MedlineCitation/PMID"))
        parts = []
        for at in art.findall("./MedlineCitation/Article/Abstract/AbstractText"):
            label = at.get("Label")
            body = _text(at)
            if body:
                parts.append(f"{label}: {body}" if label else body)
        authors = []
        for a in art.findall("./MedlineCitation/Article/AuthorList/Author"):
            coll = _text(a.find("CollectiveName"))
            if coll:
                authors.append(coll)
                continue
            last, fore = _text(a.find("LastName")), _text(a.find("ForeName")) or _text(a.find("Initials"))
            if last:
                authors.append(f"{fore} {last}".strip())
        doi = None
        for aid in art.findall("./PubmedData/ArticleIdList/ArticleId"):
            if aid.get("IdType") == "doi":
                doi = _text(aid)
        out.append(
            Paper(
                source="pubmed",
                title=_text(art.find("./MedlineCitation/Article/ArticleTitle")),
                abstract=" ".join(parts),
                authors=authors,
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else "",
                doi=doi,
                pmid=pmid,
                journal=_text(art.find("./MedlineCitation/Article/Journal/Title")),
                published_at=_pubdate(art, fallback_date),
            )
        )
    return out


def fetch_pubmed(
    http: HttpClient,
    journals: list[str],
    start: dt.date,
    end: dt.date,
    *,
    api_key: str | None = None,
    email: str = "",
    limit: int | None = None,
) -> list[Paper]:
    """New records for the given PubMed journal names, by Entrez date (edat)."""
    if not journals:
        return []
    term = " OR ".join(f'"{j}"[Journal]' for j in sorted(set(journals)))
    common = {"tool": "labdigest"}
    if email:
        common["email"] = email
    if api_key:
        common["api_key"] = api_key
    data = http.get(
        f"{BASE}/esearch.fcgi",
        {**common, "db": "pubmed", "term": term, "datetype": "edat", "mindate": start.strftime("%Y/%m/%d"),
         "maxdate": end.strftime("%Y/%m/%d"), "retmax": 9999, "retmode": "json"},
    ).json()
    ids = (data.get("esearchresult") or {}).get("idlist") or []
    if limit:
        ids = ids[:limit]
    out: list[Paper] = []
    for batch in chunks(ids, 100):
        xml = http.get(f"{BASE}/efetch.fcgi", {**common, "db": "pubmed", "id": ",".join(batch), "retmode": "xml"})
        out.extend(parse_efetch(xml.content, end.isoformat()))
    log.info("PubMed: %d records (%d journals)", len(out), len(journals))
    return out


def count_journal(http: HttpClient, journal: str, *, api_key: str | None = None, email: str = "") -> int:
    """How many PubMed records a journal name matches (guards against invented journal names)."""
    params = {"tool": "labdigest", "db": "pubmed", "term": f'"{journal}"[Journal]', "retmax": 0, "retmode": "json"}
    if email:
        params["email"] = email
    if api_key:
        params["api_key"] = api_key
    d = http.get(f"{BASE}/esearch.fcgi", params).json()
    return int((d.get("esearchresult") or {}).get("count") or 0)
