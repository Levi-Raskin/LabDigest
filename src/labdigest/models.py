"""Core data models. Everything fetched from the network is untrusted text."""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from labdigest.util import clean_text, safe_http_url, title_fingerprint

DOI_RE = re.compile(r"^10\.\d{4,9}/[^\s]+$")
ARXIV_RE = re.compile(r"^(?:\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})$")


def normalize_doi(s: str | None) -> str | None:
    if not s:
        return None
    s = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", s.strip(), flags=re.I).strip().lower()
    return s if DOI_RE.match(s) else None


def normalize_arxiv_id(s: str | None) -> str | None:
    if not s:
        return None
    s = re.sub(r"^(?:https?://arxiv\.org/(?:abs|pdf)/|arxiv:)", "", s.strip(), flags=re.I)
    s = re.sub(r"v\d+$", "", s).removesuffix(".pdf")
    return s if ARXIV_RE.match(s) else None


class Paper(BaseModel):
    """One paper: title, abstract and metadata only (no full text)."""

    model_config = ConfigDict(extra="ignore")

    source: str
    title: str
    abstract: str = ""
    authors: list[str] = Field(default_factory=list)
    url: str = ""
    doi: str | None = None
    pmid: str | None = None
    arxiv_id: str | None = None
    journal: str = ""
    categories: list[str] = Field(default_factory=list)
    published_at: str = ""  # YYYY-MM-DD
    published_doi: str | None = None  # journal version of a preprint
    abstract_missing: bool = False
    id: str = ""
    first_seen_at: str = ""

    @field_validator("title", mode="before")
    @classmethod
    def _title(cls, v: object) -> str:
        return clean_text(str(v or ""), 600)

    @field_validator("abstract", mode="before")
    @classmethod
    def _abstract(cls, v: object) -> str:
        return clean_text(str(v or ""), 12000)

    @field_validator("authors", "categories", mode="before")
    @classmethod
    def _lists(cls, v: object) -> list[str]:
        return [clean_text(str(x), 120) for x in (v or []) if clean_text(str(x), 120)][:200]

    @field_validator("journal", mode="before")
    @classmethod
    def _journal(cls, v: object) -> str:
        return clean_text(str(v or ""), 200)

    @model_validator(mode="after")
    def _finish(self) -> "Paper":
        self.doi = normalize_doi(self.doi)
        self.published_doi = normalize_doi(self.published_doi)
        self.arxiv_id = normalize_arxiv_id(self.arxiv_id)
        self.pmid = re.sub(r"\D", "", self.pmid) if self.pmid else None
        self.url = safe_http_url(self.url)
        self.published_at = (self.published_at or "")[:10]
        if len(self.abstract) < 40:  # an empty or placeholder abstract
            self.abstract_missing = True
        if not self.id:
            if self.doi:
                self.id = f"doi:{self.doi}"
            elif self.arxiv_id:
                self.id = f"arxiv:{self.arxiv_id}"
            elif self.pmid:
                self.id = f"pmid:{self.pmid}"
        return self

    @property
    def fingerprint(self) -> str:
        return title_fingerprint(self.title, self.authors[0] if self.authors else "")

    @property
    def link(self) -> str:
        """The best safe link: DOI (journal version first), arXiv, then the stored URL."""
        d = self.published_doi or self.doi
        if d:
            from urllib.parse import quote

            return "https://doi.org/" + quote(d, safe="/:;()")
        if self.arxiv_id:
            return f"https://arxiv.org/abs/{self.arxiv_id}"
        if self.pmid:
            return f"https://pubmed.ncbi.nlm.nih.gov/{self.pmid}/"
        return self.url

    def authors_short(self, n: int = 3) -> str:
        if not self.authors:
            return ""
        s = ", ".join(self.authors[:n])
        return s + (" et al." if len(self.authors) > n else "")


Confidence = Literal["low", "medium", "high"]
