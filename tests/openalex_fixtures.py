"""Recorded-style OpenAlex responses for a fake author (no network)."""
from __future__ import annotations

import json
import re
from urllib.parse import parse_qs, urlparse

import httpx


def inv(text: str) -> dict:
    d: dict[str, list[int]] = {}
    for i, w in enumerate(text.split()):
        d.setdefault(w, []).append(i)
    return d


POP = "We develop coalescent models and Bayesian methods for detecting polymorphism in population genetic samples of sequences"
PHY = "Phylogenetic inference under birth death priors and tree sampling for large collections of taxa and molecular sequences"


def work(i: int, title: str, abstract: str, venue: str, year: int, refs: list[str] | None = None) -> dict:
    return {"id": f"https://openalex.org/W{i}", "doi": f"https://doi.org/10.1234/fake.{i}", "title": title,
            "display_name": title, "publication_date": f"{year}-03-01", "publication_year": year,
            "authorships": [{"author": {"display_name": "Fiona Fake"}}],
            "abstract_inverted_index": inv(abstract) if abstract else None,
            "primary_location": {"source": {"display_name": venue}}, "ids": {}, "type": "article",
            "referenced_works": [f"https://openalex.org/W{r}" for r in (refs or [])],
            "topics": [{"display_name": "Population genetics"}], "cited_by_count": 3}


AUTHOR = {"id": "https://openalex.org/A1", "display_name": "Fiona Fake", "orcid": "https://orcid.org/0000-0001-2345-6789",
          "works_count": 14, "last_known_institutions": [{"display_name": "University of Nowhere"}],
          "topics": [{"display_name": "Population genetics"}, {"display_name": "Phylogenetics"}]}
OTHER = {"id": "https://openalex.org/A2", "display_name": "Fiona Faker", "works_count": 3,
         "last_known_institutions": [{"display_name": "Elsewhere College"}], "topics": [{"display_name": "Botany"}]}

WORKS = (
    [work(100 + i, f"Coalescent polymorphism detection {i}", POP + f" variant {i} with extra words", "Genetics", 2020 + i % 5,
          refs=[900 + i, 901 + i]) for i in range(6)]
    + [work(200 + i, f"Phylogenetic tree sampling {i}", PHY + f" variant {i} with extra words", "Systematic Biology", 2019 + i % 6,
            refs=[950 + i]) for i in range(6)]
    + [work(300, "A paper without an abstract", "", "Genetics", 2022)]
)
CITED = [work(900 + i, f"Cited population work {i}", POP + f" cited {i} appears here", "Molecular Biology and Evolution", 2015)
         for i in range(8)] + [work(950 + i, f"Cited phylogeny work {i}", PHY + f" cited {i} appears here", "Evolution", 2014)
                               for i in range(8)]


def handler(request: httpx.Request) -> httpx.Response:
    u = urlparse(str(request.url))
    q = {k: v[0] for k, v in parse_qs(u.query).items()}
    path = u.path
    if path.startswith("/authors/orcid:"):
        return httpx.Response(200, json=AUTHOR)
    if re.fullmatch(r"/authors/A\d+", path):
        return httpx.Response(200, json=AUTHOR if path.endswith("A1") else OTHER)
    if path == "/authors":
        return httpx.Response(200, json={"results": [OTHER, AUTHOR]})  # ambiguous on purpose, and in a misleading order
    if path == "/sources":
        name = q.get("search", "")
        sid = {"Genetics": "S111", "Systematic Biology": "S222"}.get(name)
        return httpx.Response(200, json={"results": [{"id": f"https://openalex.org/{sid}", "display_name": name}] if sid else []})
    if path == "/works":
        f = q.get("filter", "")
        if "author.id:A1" in f:
            return httpx.Response(200, json={"results": WORKS, "meta": {"next_cursor": None}})
        if f.startswith("openalex:"):
            ids = set(f.removeprefix("openalex:").split("|"))
            return httpx.Response(200, json={"results": [w for w in CITED if w["id"].rsplit("/", 1)[-1] in ids]})
        if f.startswith("doi:"):
            dois = set(f.removeprefix("doi:").split("|"))
            return httpx.Response(200, json={"results": [w for w in WORKS if w["doi"] in dois]})
    return httpx.Response(404, json={"error": "not found in fixture", "path": path})


TRANSPORT = httpx.MockTransport(handler)
