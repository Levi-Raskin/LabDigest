"""Selection: threshold, caps and near misses. Zero shown papers is a valid result."""
from __future__ import annotations

from dataclasses import dataclass, field

from labdigest.models import Paper
from labdigest.profiles import LoadedProfile

MAX_ITEMS_PER_EMAIL = 40


@dataclass
class Candidate:
    paper: Paper
    score: int
    literature_id: str  # a literature id, or "none"
    rationale: str = ""
    evidence: str = ""
    confidence: str = ""
    relevant: bool = False
    evidence_ok: bool = False
    flags: list[str] = field(default_factory=list)

    @property
    def suspect(self) -> bool:
        return any(f.startswith("injection:") for f in self.flags)


@dataclass
class Selection:
    shown: list[Candidate] = field(default_factory=list)
    near_misses: list[Candidate] = field(default_factory=list)
    excluded_suspect: int = 0
    excluded_unverified: int = 0

    @property
    def empty(self) -> bool:
        return not self.shown


def sort_candidates(cands: list[Candidate]) -> None:
    """Highest score first; newest first within a score; id as the last tie-break (stable passes)."""
    cands.sort(key=lambda c: c.paper.id)
    cands.sort(key=lambda c: c.paper.published_at, reverse=True)
    cands.sort(key=lambda c: c.score, reverse=True)


def select(lp: LoadedProfile, candidates: list[Candidate]) -> Selection:
    """Show papers scoring at least the threshold, highest first, within the caps."""
    sel = Selection()
    prof = lp.profile
    eligible: list[Candidate] = []
    for c in candidates:
        if not c.evidence_ok:
            sel.excluded_unverified += 1  # a paper whose evidence cannot be verified is never shown
            continue
        if c.suspect:
            sel.excluded_suspect += 1  # instruction-like text in the abstract: audit row only
            continue
        eligible.append(c)
    sort_candidates(eligible)

    per_lit_count: dict[str, int] = {}
    overall_cap = min(prof.max_per_digest, MAX_ITEMS_PER_EMAIL)
    leftovers: list[Candidate] = []
    for c in eligible:
        thr = lp.threshold_for(c.literature_id if c.literature_id != "none" else None)
        qualifies = c.relevant and c.score >= thr and c.literature_id != "none"
        if not qualifies:
            leftovers.append(c)
            continue
        lit = lp.literature(c.literature_id)
        lit_cap = lit.max_per_digest if lit and lit.max_per_digest else overall_cap
        if len(sel.shown) >= overall_cap or per_lit_count.get(c.literature_id, 0) >= lit_cap:
            leftovers.append(c)  # over the cap: first in line for the near-miss list
            continue
        per_lit_count[c.literature_id] = per_lit_count.get(c.literature_id, 0) + 1
        sel.shown.append(c)

    nm = prof.near_miss
    if nm.enabled and sel.shown:
        pool: list[Candidate] = []
        for c in leftovers:
            thr = lp.threshold_for(c.literature_id if c.literature_id != "none" else None)
            over_cap = c.relevant and c.score >= thr and c.literature_id != "none"
            if over_cap or nm.min_score <= c.score < thr or (c.literature_id == "none" and c.score >= nm.min_score):
                pool.append(c)
        sort_candidates(pool)
        room = max(0, MAX_ITEMS_PER_EMAIL - len(sel.shown))
        sel.near_misses = pool[: min(nm.count, room)]
    return sel
