"""Cheap prefilter: embeddings against each profile, so the slow judge sees fewer papers.

A paper is a candidate when its best cosine similarity reaches `min_sim`, or it is in the top
`top_n` for the profile, or it contains a `watch_keywords` term. A keyword hit only guarantees
that the judge looks at the paper; it never puts the paper in a digest. Plain numpy, no vector DB.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from labdigest.config import Config
from labdigest.llm import LlmServer
from labdigest.models import Paper
from labdigest.profiles import LoadedProfile, parse_interests
from labdigest.store import Store

log = logging.getLogger("labdigest.prefilter")


def paper_text(p: Paper) -> str:
    # clipped so a 512-token embedding model (the default bge-small) never gets an input longer than its window
    return f"{p.title[:300]}\n{p.abstract[:1200]}".strip()


def _bullets(text: str) -> list[str]:
    out = [re.sub(r"^[\-\*\d.\s]+", "", l).strip() for l in text.splitlines() if l.strip()]
    return [o for o in out if len(o) > 3 and "(guess" not in o.lower()[:8]]


def build_query_texts(lp: LoadedProfile, useful: Sequence[tuple[str, Paper]] = ()) -> dict[str, list[str]]:
    """Query texts per literature: 'What I work on', 'Flag these', each wanted paper, and papers marked useful."""
    parsed = parse_interests(lp.interests)
    out: dict[str, list[str]] = {}
    for lit in lp.profile.literatures:
        secs = parsed["literatures"].get(lit.id, {}).get("sections", {})
        q: list[str] = []
        for name in ("What I work on", "Flag these"):
            t = secs.get(name, "").strip()
            if t:
                q.append(f"{lit.title}. {t}"[:2000])
        if secs.get("Flag these"):
            q.extend(_bullets(secs["Flag these"])[:12])
        q.extend(_bullets(secs.get("Papers I would have wanted to see", ""))[:20])
        for lit_id, paper in useful:
            if lit_id == lit.id:
                q.append(paper_text(paper))
        if not q:
            q.append(lit.title)
        out[lit.id] = q
    return out


@dataclass
class PrefilterResult:
    candidates: list[str] = field(default_factory=list)
    reason: dict[str, str] = field(default_factory=dict)
    best_sim: dict[str, float] = field(default_factory=dict)
    enabled: bool = True


def keyword_hit(p: Paper, keywords: Sequence[str]) -> str | None:
    hay = f"{p.title} {p.abstract}".casefold()
    for k in keywords:
        kk = k.strip().casefold()
        if kk and re.search(rf"(?<!\w){re.escape(kk)}(?!\w)", hay):
            return k
    return None


def ensure_embeddings(store: Store, llm: LlmServer, papers: Sequence[Paper], model: str) -> dict[str, np.ndarray]:
    """Embed each paper once; reuse stored vectors; re-embed when the embedding model changes."""
    ids = [p.id for p in papers]
    need = set(store.papers_needing_embedding(model, ids))
    todo = [p for p in papers if p.id in need]
    if todo:
        log.info("embedding %d papers with %s", len(todo), model)
        vecs = llm.embed([paper_text(p) for p in todo])
        store.set_embeddings(((p.id, vecs[i].astype(np.float32).tobytes()) for i, p in enumerate(todo)), model)
    stored = store.get_embeddings(ids, model)
    return {i: np.frombuffer(b, dtype=np.float32) for i, b in stored.items()}


def run_prefilter(lp: LoadedProfile, papers: Sequence[Paper], paper_vecs: dict[str, np.ndarray],
                  query_vecs: dict[str, np.ndarray], *, top_n: int, min_sim: float) -> PrefilterResult:
    """Pure function: no I/O, so it is easy to test with fixtures."""
    res = PrefilterResult()
    kw = {l.id: l.watch_keywords for l in lp.profile.literatures}
    all_kw = [k for ks in kw.values() for k in ks]
    mat = np.vstack([q for q in query_vecs.values() if len(q)]) if query_vecs else np.zeros((0, 1), np.float32)
    for p in papers:
        v = paper_vecs.get(p.id)
        if v is not None and mat.shape[0] and mat.shape[1] == v.shape[0]:
            res.best_sim[p.id] = float(np.max(mat @ v))
    ranked = sorted(res.best_sim, key=lambda i: -res.best_sim[i])
    top = set(ranked[:top_n])
    for p in papers:
        s = res.best_sim.get(p.id)
        hit = keyword_hit(p, all_kw)
        if s is not None and s >= min_sim:
            res.reason[p.id] = f"similarity {s:.2f}"
        elif p.id in top:
            res.reason[p.id] = f"top {top_n}"
        elif hit:
            res.reason[p.id] = f"keyword '{hit}'"
        elif s is None:
            res.reason[p.id] = "no embedding (kept)"  # never hide a paper we could not embed
        else:
            continue
        res.candidates.append(p.id)
    return res


def prefilter_papers(cfg: Config, store: Store, lp: LoadedProfile, papers: Sequence[Paper], embed_llm: LlmServer | None,
                     useful: Sequence[tuple[str, Paper]] = ()) -> PrefilterResult:
    if not cfg.prefilter.enabled or embed_llm is None:
        r = PrefilterResult(candidates=[p.id for p in papers], enabled=False)
        r.reason = {p.id: "prefilter off" for p in papers}
        return r
    model = embed_llm.model_name
    paper_vecs = ensure_embeddings(store, embed_llm, papers, model)
    qt = build_query_texts(lp, useful)
    qv = {lit: embed_llm.embed(texts) for lit, texts in qt.items()}
    # `calibrate` may have loosened these for this profile (spec section 8, step 1)
    over = lp.calibration.get("prefilter") or {}
    top_n = int(over.get("top_n", cfg.prefilter.top_n))
    min_sim = float(over.get("min_sim", cfg.prefilter.min_sim))
    return run_prefilter(lp, papers, paper_vecs, qv, top_n=top_n, min_sim=min_sim)
