"""`labdigest benchmark`: time the judge (each JSON strategy) and the embedder; project the nightly judge time."""
from __future__ import annotations

import datetime as dt
import time
from dataclasses import dataclass, field

from labdigest.config import Config
from labdigest.judge import Judge
from labdigest.llm import LlmServer
from labdigest.models import Paper
from labdigest.prefilter import paper_text
from labdigest.profiles import LoadedProfile
from labdigest.sample import demo_profile, sample_papers
from labdigest.store import Store

STRATEGIES = ("schema", "prompt", "extract")


@dataclass
class StrategyStats:
    strategy: str
    n: int = 0
    valid: int = 0
    evidence_failures: int = 0
    tokens: int = 0
    seconds: float = 0.0

    @property
    def tok_per_s(self) -> float:
        return self.tokens / self.seconds if self.seconds else 0.0

    @property
    def s_per_paper(self) -> float:
        return self.seconds / self.n if self.n else 0.0

    @property
    def valid_rate(self) -> float:
        return self.valid / self.n if self.n else 0.0


@dataclass
class EmbedStats:
    n: int
    seconds: float
    dim: int

    @property
    def per_s(self) -> float:
        return self.n / self.seconds if self.seconds else 0.0


@dataclass
class BenchmarkReport:
    model: str
    n_papers: int
    source_note: str
    strategies: list[StrategyStats] = field(default_factory=list)
    embed: EmbedStats | None = None
    papers_per_day: float = 0.0
    n_profiles: int = 1
    prefilter_on: bool = False
    top_n: int = 0

    def best(self) -> StrategyStats | None:
        ok = [s for s in self.strategies if s.valid_rate >= 0.95 and s.n]
        pool = ok or [s for s in self.strategies if s.n]
        return min(pool, key=lambda s: s.s_per_paper) if ok else (max(pool, key=lambda s: s.valid_rate) if pool else None)

    def projected_minutes(self) -> tuple[float, float] | None:
        b = self.best()
        if not b or not b.s_per_paper:
            return None
        full = self.papers_per_day * self.n_profiles * b.s_per_paper / 60
        capped = min(self.papers_per_day, self.top_n) * self.n_profiles * b.s_per_paper / 60 if self.prefilter_on else full
        return full, capped


def papers_per_day(store: Store, days: int = 14) -> float:
    since = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)).replace(microsecond=0).isoformat()
    n = store.conn.execute("SELECT COUNT(*) FROM papers WHERE first_seen_at>=?", (since,)).fetchone()[0]
    return n / days


def choose_papers(store: Store | None, n: int) -> tuple[list[Paper], str]:
    got: list[Paper] = []
    if store is not None:
        rows = store.conn.execute("SELECT id FROM papers WHERE length(abstract)>=40 ORDER BY first_seen_at DESC LIMIT ?", (n,)).fetchall()
        got = list(store.get_papers([r["id"] for r in rows]).values())
    if len(got) >= n:
        return got[:n], f"{n} most recently fetched papers"
    pad = sample_papers()
    out = list(got)
    i = 0
    while len(out) < n:
        out.append(pad[i % len(pad)])
        i += 1
    note = (f"{len(got)} fetched paper(s) plus bundled FICTIONAL samples to reach {n} (run `labdigest fetch` for a truer picture)"
            if got else f"bundled FICTIONAL sample papers (nothing fetched yet), repeated to reach {n}")
    return out, note


def run_benchmark(cfg: Config, store: Store | None, lp: LoadedProfile | None = None, *, n_papers: int = 20,
                  strategies: tuple[str, ...] = STRATEGIES, embed: bool = True, n_profiles: int = 1) -> BenchmarkReport:
    lp = lp or demo_profile()
    papers, note = choose_papers(store, n_papers)
    rep = BenchmarkReport(cfg.llm.judge.model or "model", len(papers), note, n_profiles=max(n_profiles, 1),
                          prefilter_on=cfg.prefilter.enabled, top_n=cfg.prefilter.top_n,
                          papers_per_day=papers_per_day(store) if store is not None else 0.0)
    srv = LlmServer(cfg, "judge")
    try:
        srv.start()
        for strat in strategies:
            judge = Judge(srv, lp, force_strategy=strat)
            st = StrategyStats(strat)
            for p in papers:
                o = judge.judge_paper(p)
                st.n += 1
                st.valid += int(o.ok)
                st.evidence_failures += int(not o.ok and "evidence" in (o.failure or ""))
                st.tokens += o.completion_tokens
                st.seconds += o.elapsed
            rep.strategies.append(st)
    finally:
        srv.stop()
    if embed and (cfg.llm.embed.gguf or cfg.llm.backend == "external") and (cfg.prefilter.enabled or cfg.llm.embed.gguf):
        es = LlmServer(cfg, "embed")
        try:
            es.start()
            t0 = time.monotonic()
            v = es.embed([paper_text(p) for p in papers])
            rep.embed = EmbedStats(len(papers), time.monotonic() - t0, int(v.shape[1]))
        except Exception:
            rep.embed = None
        finally:
            es.stop()
    return rep


def format_benchmark(rep: BenchmarkReport) -> str:
    L = [f"Benchmark: model {rep.model}, {rep.n_papers} papers ({rep.source_note})", "",
         "Strategy | valid answers | evidence check failed | tokens/s | seconds/paper",
         "---------+---------------+-----------------------+----------+--------------"]
    for s in rep.strategies:
        L.append(f"{s.strategy:<8} | {s.valid_rate:>12.0%}  | {s.evidence_failures:>21} | {s.tok_per_s:>8.1f} | {s.s_per_paper:>12.1f}")
    b = rep.best()
    if b:
        L += ["", f"Fastest strategy that stays above 95% valid: {b.strategy}" if b.valid_rate >= 0.95 else
              f"No strategy reached 95% valid; the best was {b.strategy} ({b.valid_rate:.0%}). Raise llm.judge.max_output_tokens or check the model."]
    if rep.embed:
        L.append(f"Embedder: {rep.embed.per_s:.1f} papers/s (vectors of length {rep.embed.dim}).")
    pm = rep.projected_minutes()
    if pm:
        L += ["", f"Recent stream: about {rep.papers_per_day:.0f} new papers a day across {rep.n_profiles} profile(s)."
              + (" (nothing fetched yet, so this is 0: run `labdigest fetch` first)" if not rep.papers_per_day else ""),
              f"Projected judge time per night: {pm[0]:.0f} min if every paper is judged"
              + (f", about {pm[1]:.0f} min with the prefilter (top {rep.top_n})." if rep.prefilter_on else " (the prefilter is off).")]
    return "\n".join(L)
