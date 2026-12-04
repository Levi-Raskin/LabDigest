"""Automatic calibration (spec section 8): choose the threshold and check the prefilter with no hand labels.

Proxy labels come from material the person already has: their own works that bootstrap held back,
and the works their papers cite (`.bootstrap/calibration.json`). Distant negatives and the real
stream come from papers already in the database. These labels measure whether the judge recognises
work the person has already done and ignores unrelated papers. They do not prove tomorrow's papers
will be useful, and the report says so.
"""
from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from labdigest.config import Config
from labdigest.judge import judge_many
from labdigest.models import Paper
from labdigest.prefilter import build_query_texts, ensure_embeddings, paper_text, run_prefilter
from labdigest.profiles import DEFAULT_THRESHOLD, LoadedProfile
from labdigest.store import Store
from labdigest.util import utcnow_iso

log = logging.getLogger("labdigest.calibrate")

LO, HI = 5, 9  # thresholds considered
PREFILTER_TARGET = 0.98
HONESTY_NOTE = (
    "These are proxy labels. They measure whether the judge recognises work you have already done and ignores "
    "obviously unrelated papers. They do not prove that tomorrow's papers will be useful. Read the examples below "
    "yourself, and re-run `labdigest calibrate` after editing interests.md or changing the model."
)


# --------------------------------------------------------------------------- the threshold rule (pure)
@dataclass
class ThresholdChoice:
    threshold: int
    target_value: int
    recall_own: dict[int, float] = field(default_factory=dict)
    recall_cited: dict[int, float] = field(default_factory=dict)
    weekly: dict[int, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _recall(scores: Sequence[int], t: int) -> float:
    return sum(1 for s in scores if s >= t) / len(scores) if scores else 0.0


def choose_threshold(own: Sequence[int], stream: Sequence[int], *, stream_days: int, cited: Sequence[int] = (),
                     target_recall: float = 0.90, min_recall: float = 0.75, max_items_per_week: int | None = 25,
                     lo: int = LO, hi: int = HI, stream_scale: float = 1.0) -> ThresholdChoice:
    """The rules of spec section 8, step 2, on plain lists of scores (so they are testable on synthetic data).

    `stream_scale` is how many stored papers each judged stream paper stands for (stored papers divided by judged
    ones), so that judging a sample of a big stream still projects the volume of the whole stream.

    1. Start from the highest value in lo..hi where at least `target_recall` of own-work positives score at or above it.
    2. If a weekly cap is set (`max_items_per_week` not None) and the projected weekly volume there exceeds it, raise
       the value one step at a time until it fits, but never to a value where recall on own works falls below
       `min_recall`. With no cap (None) this step is skipped: the volume is only reported.
    3. If no value satisfies both, keep the target-recall value and warn that the profile is broad.
    """
    days = max(stream_days, 1)
    rng = range(lo, hi + 1)
    out = ThresholdChoice(DEFAULT_THRESHOLD, DEFAULT_THRESHOLD)
    out.recall_own = {t: _recall(own, t) for t in rng}
    out.recall_cited = {t: _recall(cited, t) for t in rng}
    out.weekly = {t: sum(1 for s in stream if s >= t) * stream_scale * 7.0 / days for t in rng}
    if not own:
        out.warnings.append(
            f"No own-work positives could be scored, so the threshold stays at the default ({DEFAULT_THRESHOLD}).")
        return out
    ok = [t for t in rng if out.recall_own[t] >= target_recall]
    if ok:
        target = max(ok)
    else:
        target = lo
        out.warnings.append(
            f"Even at {lo} only {out.recall_own[lo]:.0%} of your own works score that high (target {target_recall:.0%}). "
            "interests.md may be missing something you work on: read the lowest-scoring works below.")
    out.target_value = target
    chosen = target
    if max_items_per_week is None:
        out.threshold = chosen
        return out
    while out.weekly[chosen] > max_items_per_week and chosen + 1 <= hi and out.recall_own[chosen + 1] >= min_recall:
        chosen += 1
    if out.weekly[chosen] > max_items_per_week:
        chosen = target
        out.warnings.append(
            f"This profile is broad: at threshold {target} about {out.weekly[target]:.0f} papers a week would be shown "
            f"(cap {max_items_per_week}), and raising it further would drop recall on your own works below {min_recall:.0%}. "
            "Consider narrowing interests.md or raising max_per_digest limits on purpose.")
    out.threshold = chosen
    return out


# --------------------------------------------------------------------------- inputs
def load_positives(lp: LoadedProfile) -> tuple[list[Paper], list[Paper]]:
    """(own non-exemplar works, cited works), abstracts only; works without an abstract cannot be judged fairly."""
    f = lp.path / ".bootstrap" / "calibration.json"
    if not f.exists():
        return [], []
    data = json.loads(f.read_text(encoding="utf-8"))

    def load(key: str) -> list[Paper]:
        out: list[Paper] = []
        for d in data.get(key, []):
            try:
                p = Paper.model_validate(d)
            except Exception:
                continue
            if len(p.abstract) >= 40 and p.id:
                out.append(p)
        return out

    return load("own"), load("cited")


def pick_negatives(store: Store, lp: LoadedProfile, n: int, seed: int = 7) -> list[Paper]:
    """Cached arXiv / bioRxiv papers from categories unrelated to every literature in the profile."""
    mine = {c.casefold() for c in lp.arxiv_categories() | lp.biorxiv_categories()}
    pool: list[Paper] = []
    for r in store.conn.execute("SELECT id FROM papers WHERE source IN ('arxiv','biorxiv') ORDER BY id"):
        pool.append(r["id"])
    papers = list(store.get_papers(pool).values())
    far = [p for p in papers if p.categories and not ({c.casefold() for c in p.categories} & mine) and len(p.abstract) >= 40]
    far.sort(key=lambda p: p.id)
    random.Random(seed).shuffle(far)
    return far[:n]


def pick_stream(store: Store, days: int, limit: int, seed: int = 11) -> list[Paper]:
    import datetime as dt

    since = (dt.date.today() - dt.timedelta(days=days)).isoformat()
    papers = [p for p in store.papers_published_since(since) if len(p.abstract) >= 40]
    papers.sort(key=lambda p: p.id)
    if len(papers) > limit:
        random.Random(seed).shuffle(papers)
        papers = papers[:limit]
    return papers


def stream_coverage(store: Store, days: int) -> tuple[int, int]:
    """(stored papers in the window that can be judged, days of that window the stored papers actually span).

    A cache that only goes back three days must not be read as fourteen days of papers.
    """
    import datetime as dt

    today = dt.date.today()
    since = (today - dt.timedelta(days=days)).isoformat()
    n, firsts = 0, []
    for p in store.papers_published_since(since):
        if len(p.abstract) < 40:
            continue
        n += 1
        try:
            firsts.append(dt.date.fromisoformat(p.published_at[:10]))
        except ValueError:
            continue
    if not firsts:
        return n, max(days, 1)
    return n, min(max(days, 1), max(1, (today - min(firsts)).days + 1))


# --------------------------------------------------------------------------- the run
@dataclass
class Scored:
    paper: Paper
    score: int
    rationale: str = ""
    ok: bool = True


@dataclass
class CalibrationResult:
    profile: str
    profile_hash: str
    model: str
    choice: ThresholdChoice
    n_own: int = 0
    n_cited: int = 0
    n_neg: int = 0
    n_stream: int = 0
    stream_pool: int = 0
    n_failed: int = 0
    stream_days: int = 0
    prefilter_recall: float | None = None
    prefilter: dict = field(default_factory=dict)
    negatives_pass_rate: float | None = None
    top_stream: list[Scored] = field(default_factory=list)
    low_own: list[Scored] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def threshold(self) -> int:
        return self.choice.threshold


def _judge_all(judge, papers: Sequence[Paper], progress: Callable[[str], None] | None, label: str) -> list[Scored]:
    results: dict[int, Scored] = {}
    done = 0

    def collect(i: int, p: Paper, o) -> None:
        nonlocal done
        if o.ok and o.result is not None:
            results[i] = Scored(p, int(o.result.score), o.result.rationale, True)
        else:
            results[i] = Scored(p, 0, o.failure or "invalid output", False)  # a failure is never shown, so it counts as a miss
        done += 1
        if progress and (done % 10 == 0 or done == len(papers)):
            progress(f"{label}: judged {done}/{len(papers)}")

    judge_many(judge, papers, on_outcome=collect)
    return [results[i] for i in range(len(papers))]  # the order of `papers`, whatever order the answers arrived in


def check_prefilter(cfg: Config, store: Store, lp: LoadedProfile, embed_llm, positives: Sequence[Paper],
                    stream: Sequence[Paper], useful: Sequence[tuple[str, Paper]] = ()) -> tuple[float | None, dict, list[str]]:
    """Share of positives the prefilter passes to the judge; loosen min_sim / raise top_n (for this profile) until >= 0.98."""
    if not cfg.prefilter.enabled or embed_llm is None or not positives:
        return None, {}, []
    pool = list(positives) + [p for p in stream if p.id not in {q.id for q in positives}]
    model = embed_llm.model_name
    vecs = ensure_embeddings(store, embed_llm, stream, model)
    import numpy as np

    pv = embed_llm.embed([paper_text(p) for p in positives])
    for p, v in zip(positives, pv):
        vecs[p.id] = np.asarray(v, dtype=np.float32)
    qv = {lit: embed_llm.embed(t) for lit, t in build_query_texts(lp, useful).items()}
    min_sim, top_n = cfg.prefilter.min_sim, cfg.prefilter.top_n
    over = lp.calibration.get("prefilter") or {}
    min_sim, top_n = float(over.get("min_sim", min_sim)), int(over.get("top_n", top_n))
    recall = 0.0
    for _ in range(8):
        r = run_prefilter(lp, pool, vecs, qv, top_n=top_n, min_sim=min_sim)
        cand = set(r.candidates)
        recall = sum(1 for p in positives if p.id in cand) / len(positives)
        if recall >= PREFILTER_TARGET:
            break
        min_sim, top_n = max(0.0, round(min_sim - 0.05, 2)), int(top_n * 1.5) + 1
    warns = []
    if recall < PREFILTER_TARGET:
        warns.append(f"Prefilter recall is {recall:.0%} (target {PREFILTER_TARGET:.0%}) even after loosening; "
                     "consider setting prefilter.enabled: false for this install.")
    return recall, {"min_sim": min_sim, "top_n": top_n}, warns


def calibrate(cfg: Config, store: Store, lp: LoadedProfile, judge, *, embed_llm=None, stream_limit: int = 300,
              judge_negatives: int | None = None, progress: Callable[[str], None] | None = None,
              write: bool = True) -> CalibrationResult:
    cal = cfg.calibration
    own, cited = load_positives(lp)
    model = cfg.llm.judge.model or "model"
    phash = lp.profile_hash(model)
    n_neg_target = cal.negatives_per_positive * max(len(own) + len(cited), 1)
    if judge_negatives is not None:
        n_neg_target = min(n_neg_target, judge_negatives)
    negs = pick_negatives(store, lp, n_neg_target)
    stream = pick_stream(store, cal.stream_days, stream_limit)
    stream_pool, covered_days = stream_coverage(store, cal.stream_days)
    stream_scale = max(stream_pool / len(stream), 1.0) if stream else 1.0
    warns: list[str] = []
    if not own:
        warns.append("No own-work positives are available (run `labdigest bootstrap` first); the threshold stays at the default.")
    if len(own) < 5 and own:
        warns.append(f"Only {len(own)} own works to calibrate with: the threshold is a rough estimate.")
    if not negs:
        warns.append("No cached papers from unrelated categories were found; run `labdigest fetch` first for a negatives check.")
    if not stream:
        warns.append("No recent papers are cached, so weekly volume could not be projected (run `labdigest fetch`).")

    s_own = _judge_all(judge, own, progress, "own works")
    s_cited = _judge_all(judge, cited, progress, "cited works")
    s_neg = _judge_all(judge, negs, progress, "distant negatives")
    s_stream = _judge_all(judge, stream, progress, "recent stream")

    choice = choose_threshold(
        [s.score for s in s_own], [s.score for s in s_stream], stream_days=covered_days, stream_scale=stream_scale,
        cited=[s.score for s in s_cited], target_recall=cal.target_recall, min_recall=cal.min_recall,
        max_items_per_week=cal.max_items_per_week)
    # The prefilter must keep what the judge would flag. A person cites things outside their interests (and those
    # score low), so only the works the judge recognises at the chosen threshold count against the prefilter.
    recognised = [s.paper for s in s_own + s_cited if s.ok and s.score >= choice.threshold]
    rec, pf, pf_warn = check_prefilter(cfg, store, lp, embed_llm, recognised or own + cited, stream)
    warns += pf_warn
    warns += choice.warnings
    res = CalibrationResult(
        profile=lp.name, profile_hash=phash, model=model, choice=choice, n_own=len(s_own), n_cited=len(s_cited),
        n_neg=len(s_neg), n_stream=len(s_stream), stream_pool=stream_pool, stream_days=covered_days, prefilter_recall=rec, prefilter=pf,
        n_failed=sum(1 for s in s_own + s_cited + s_neg + s_stream if not s.ok), warnings=warns,
        top_stream=sorted(s_stream, key=lambda s: -s.score)[:5], low_own=sorted(s_own, key=lambda s: s.score)[:5])
    if s_neg:
        res.negatives_pass_rate = sum(1 for s in s_neg if s.score >= choice.threshold) / len(s_neg)
        if res.negatives_pass_rate > 0.05:
            res.warnings.append(
                f"{res.negatives_pass_rate:.0%} of obviously unrelated papers scored at or above the threshold: "
                "check the 'Do not flag' lists in interests.md.")
    if write:
        save(cfg, store, lp, res)
    return res


def save(cfg: Config, store: Store, lp: LoadedProfile, res: CalibrationResult) -> Path:
    c = res.choice
    doc = {
        "profile": res.profile, "profile_hash": res.profile_hash, "model": res.model, "ran_at": utcnow_iso(),
        "chosen_threshold": res.threshold, "target_value": c.target_value,
        "recall_own": {str(k): round(v, 4) for k, v in c.recall_own.items()},
        "recall_cited": {str(k): round(v, 4) for k, v in c.recall_cited.items()},
        "weekly_volume": {str(k): round(v, 2) for k, v in c.weekly.items()},
        "prefilter_recall": res.prefilter_recall, "prefilter": res.prefilter,
        "counts": {"own": res.n_own, "cited": res.n_cited, "negatives": res.n_neg, "stream": res.n_stream, "stream_pool": res.stream_pool,
                   "judge_failures": res.n_failed, "stream_days": res.stream_days},
        "negatives_pass_rate": res.negatives_pass_rate, "warnings": res.warnings,
    }
    path = lp.path / "calibration.json"
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    lp.calibration = doc
    store.add_calibration_run(
        profile=res.profile, profile_hash=res.profile_hash, model=res.model, n_positives=res.n_own + res.n_cited,
        n_negatives=res.n_neg, prefilter_recall=res.prefilter_recall, recall_by_threshold=doc["recall_own"],
        weekly_volume_by_threshold=doc["weekly_volume"], chosen_threshold=res.threshold, warnings=res.warnings)
    return path


def format_report(res: CalibrationResult) -> str:
    c = res.choice
    L: list[str] = [f"Calibration for '{res.profile}' (model {res.model})", ""]
    L.append(f"Chosen threshold: {res.threshold}"
             + ("" if res.threshold == c.target_value else f"  (raised from {c.target_value} to fit the weekly volume cap)"))
    L.append(f"Positives: {res.n_own} own works, {res.n_cited} cited works. Distant negatives: {res.n_neg}. "
             f"Recent stream: {res.n_stream} papers" + (f" sampled from {res.stream_pool} stored" if res.stream_pool > res.n_stream else "")
             + f" over {res.stream_days} days. Judge failures counted as misses: {res.n_failed}.")
    if res.prefilter_recall is not None:
        L.append(f"Prefilter passed {res.prefilter_recall:.0%} of the works the judge recognised (target 98%)"
                 + (f"; this profile now uses min_sim {res.prefilter['min_sim']}, top_n {res.prefilter['top_n']}" if res.prefilter else "") + ".")
    else:
        L.append("Prefilter is off, so every paper goes to the judge.")
    L += ["", "Threshold | recall on own works | recall on cited works | papers per week (informational)",
          "----------+---------------------+-----------------------+----------------"]
    for t in sorted(c.weekly):
        mark = " <- chosen" if t == res.threshold else ""
        L.append(f"   {t}      |        {c.recall_own[t]:>4.0%}         |         {c.recall_cited[t]:>4.0%}          |     {c.weekly[t]:>5.1f}{mark}")
    L += ["", "Cited works are weaker positives: a paper can cite things outside the person's current interests."]
    if res.negatives_pass_rate is not None:
        L.append(f"Unrelated papers at or above the threshold: {res.negatives_pass_rate:.0%} (these are easy negatives; "
                 "they show the judge rejects the obviously irrelevant, not that precision is good).")
    L += ["", "Highest-scoring recent papers (for you to read, not to rate):"]
    L += [f"  [{s.score}] {s.paper.title[:90]}\n       {s.rationale[:160]}" for s in res.top_stream] or ["  (none)"]
    L += ["", "Lowest-scoring of your own works:"]
    L += [f"  [{s.score}] {s.paper.title[:90]}\n       {s.rationale[:160]}" for s in res.low_own] or ["  (none)"]
    if res.warnings:
        L += ["", "Warnings:"] + [f"  - {w}" for w in res.warnings]
    L += ["", HONESTY_NOTE]
    return "\n".join(L)
