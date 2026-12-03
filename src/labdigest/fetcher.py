"""Windowed fetching: fetch once, overlap each window, dedupe on insert."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
from dataclasses import dataclass, field

from labdigest.config import Config
from labdigest.http import HttpClient
from labdigest.models import Paper
from labdigest.profiles import LoadedProfile
from labdigest.sources.arxiv import fetch_arxiv
from labdigest.sources.biorxiv import fetch_biorxiv
from labdigest.sources.openalex import fetch_openalex
from labdigest.sources.pubmed import fetch_pubmed
from labdigest.sources.rss import fetch_rss
from labdigest.store import Store
from labdigest.util import env_get, today_utc

log = logging.getLogger("labdigest.fetch")


@dataclass
class SourceResult:
    key: str
    ok: bool
    fetched: int = 0
    new: int = 0
    window: tuple[str, str] = ("", "")
    error: str = ""


@dataclass
class FetchSummary:
    results: list[SourceResult] = field(default_factory=list)

    @property
    def attempted(self) -> int:
        return len(self.results)

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if not r.ok)

    @property
    def all_failed(self) -> bool:
        return bool(self.results) and self.failed == len(self.results)

    @property
    def total_new(self) -> int:
        return sum(r.new for r in self.results)


def _key(name: str, parts: list[str]) -> str:
    h = hashlib.sha1("|".join(sorted(parts)).encode()).hexdigest()[:8]
    return f"{name}:{h}"


def plan_sources(cfg: Config, profiles: list[LoadedProfile]) -> dict[str, dict]:
    """What to fetch: the union of every enabled profile's categories and journals."""
    arxiv = sorted({c for p in profiles for c in p.arxiv_categories()})
    bio = sorted({c for p in profiles for c in p.biorxiv_categories()})
    pubmed, oa, rss = set(), set(), {}
    for p in profiles:
        for name in p.journal_names(cfg):
            j = cfg.journals.get(name)
            if not j:
                continue
            if j.pubmed:
                pubmed.add(j.pubmed)
            elif j.openalex:
                oa.add(j.openalex)
            elif j.rss:
                rss[name] = j.rss
    plan: dict[str, dict] = {}
    if arxiv:
        plan["arxiv"] = {"categories": arxiv}
    if bio:
        for server in cfg.fetch.biorxiv_servers:
            plan[f"biorxiv-{server}"] = {"server": server, "categories": bio}
    if pubmed:
        plan["pubmed"] = {"journals": sorted(pubmed)}
    if oa:
        plan["openalex"] = {"sources": sorted(oa)}
    if rss:
        plan["rss"] = {"feeds": rss}
    return plan


def _start_for(cfg: Config, store: Store, key: str, overlap_name: str, end: dt.date, since: dt.date | None) -> dt.date:
    if since:
        return since
    last = store.last_ok_window_end(key)
    if last:
        overlap = cfg.fetch.overlap_days.get(overlap_name, 2)
        return min(end, dt.date.fromisoformat(last) - dt.timedelta(days=overlap))
    return end - dt.timedelta(days=cfg.fetch.initial_days)


def run_fetch(
    cfg: Config,
    store: Store,
    profiles: list[LoadedProfile],
    http: HttpClient,
    *,
    since: dt.date | None = None,
    only: str | None = None,
    today: dt.date | None = None,
    limit: int | None = None,
) -> FetchSummary:
    end = today or today_utc()
    plan = plan_sources(cfg, profiles)
    summary = FetchSummary()
    email = cfg.owner_email or cfg.admin_email
    for name, spec in plan.items():
        base = name.split("-")[0]
        if only and only not in (name, base):
            continue
        # The key includes a hash of the query, so adding a journal or category backfills `initial_days`.
        key = _key(name, [json.dumps(spec, sort_keys=True)])
        start =_start_for(cfg, store, key, base, end, since)
        res = SourceResult(key=key, ok=False, window=(start.isoformat(), end.isoformat()))
        try:
            papers = _fetch_one(cfg, http, name, spec, start, end, email, limit)
            res.fetched = len(papers)
            for p in papers:
                try:
                    _, is_new = store.upsert_paper(p)
                except ValueError:
                    continue  # no usable identifier
                res.new += int(is_new)
            res.ok = True
            store.log_fetch(key, res.window[0], res.window[1], True, res.fetched)
        except Exception as e:  # a failing source is logged and skipped; overlap recovers it tomorrow
            res.error = f"{type(e).__name__}: {e}"[:300]
            store.log_fetch(key, res.window[0], res.window[1], False, 0, res.error)
            log.warning("source %s failed: %s", name, res.error)
        summary.results.append(res)
        log.info("fetch %s: ok=%s fetched=%d new=%d window=%s..%s", name, res.ok, res.fetched, res.new, *res.window)
    return summary


def _fetch_one(cfg, http, name, spec, start, end, email, limit) -> list[Paper]:
    if name == "arxiv":
        return fetch_arxiv(http, spec["categories"], start, end, page_size=cfg.fetch.arxiv_page_size,
                           max_total=cfg.fetch.max_total_per_source, limit=limit)
    if name.startswith("biorxiv"):
        return fetch_biorxiv(http, spec["server"], start, end, categories=spec["categories"], limit=limit)
    if name == "pubmed":
        return fetch_pubmed(http, spec["journals"], start, end, api_key=env_get(cfg.env, "NCBI_API_KEY"),
                            email=email, limit=limit)
    if name == "openalex":
        key = env_get(cfg.env, "OPENALEX_API_KEY")
        if not key:
            raise RuntimeError("OPENALEX_API_KEY is not set (run: labdigest setup --only openalex-key)")
        return fetch_openalex(http, spec["sources"], start, api_key=key, email=email, limit=limit)
    if name == "rss":
        return fetch_rss(http, spec["feeds"], start, limit=limit)
    raise ValueError(name)
