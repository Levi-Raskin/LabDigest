"""`labdigest smoke-test`: a tiny end-to-end run with a PASS/FAIL checklist (milestone M8).

It uses its own data folder, data/smoke/, so the sample papers never enter the real database. Steps:
preflight (report only), a small live fetch (bioRxiv for the last 2 days and one arXiv category, capped at
20 papers; skipped with --offline), judge 5 papers, render a digest into data/smoke/outbox/, and a simulated
feedback round trip. The digest is a DRY RUN: nothing is ever emailed.
"""
from __future__ import annotations

import datetime as dt
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from labdigest.config import Config
from labdigest.digest import render_digest
from labdigest.feedback import poll, simulate
from labdigest.fetcher import run_fetch
from labdigest.http import make_http
from labdigest.judge import Judge
from labdigest.llm import LlmError, LlmServer, kill_stale
from labdigest.mailer import deliver
from labdigest.models import Paper
from labdigest.preflight import run_preflight
from labdigest.runner import candidates_from_scores, judge_papers
from labdigest.sample import demo_profile, sample_papers
from labdigest.selection import select
from labdigest.store import Store
from labdigest.util import env_get


@dataclass
class Step:
    name: str
    status: str  # PASS | FAIL | SKIP
    detail: str = ""


@dataclass
class SmokeReport:
    steps: list[Step] = field(default_factory=list)
    outbox: str = ""

    def add(self, name: str, status: str, detail: str = "") -> None:
        self.steps.append(Step(name, status, detail))

    @property
    def ok(self) -> bool:
        return all(s.status != "FAIL" for s in self.steps)


def smoke_config(cfg: Config) -> Config:
    c = cfg.model_copy(deep=True)
    c.paths.data_dir = str(Path(cfg.paths.data_dir) / "smoke")
    c.feedback.source = "file"
    c.prefilter.enabled = False
    return c


def run_smoke(cfg: Config, *, offline: bool = False, skip_gates: bool = False, http_transport=None, n_judge: int = 5,
              progress=print) -> SmokeReport:
    rep = SmokeReport()
    sc = smoke_config(cfg)
    if sc.data_dir.exists():
        shutil.rmtree(sc.data_dir)  # always a clean slate: the smoke folder holds only test data
    sc.data_dir.mkdir(parents=True)
    store = Store(sc.db_path)
    lp = demo_profile(email=cfg.owner_email or "reader@example.invalid")
    live: list[Paper] = []
    try:
        # 1. preflight, report only
        pre = run_preflight(cfg, store, skip_gates=skip_gates)
        m = ", ".join(f"{k}={v}" for k, v in pre.measured.items()) or "no gates in this mode"
        bad = [c for c in pre.checks if not c.ok]
        guard = "guard ON" if pre.guard_active else f"guard off ({cfg.mode} mode)"
        if bad:
            rep.add("preflight", "FAIL", f"{guard}; {'; '.join(c.detail for c in bad)} " +
                    "Fix: " + "; ".join(sorted({c.fix for c in bad if c.fix})))
        else:
            rep.add("preflight", "PASS", f"{guard}; measured: {m}")
        progress("preflight done")

        # 2. a tiny live fetch
        if offline:
            rep.add("fetch", "SKIP", "--offline: using only the bundled sample papers")
        else:
            try:
                with make_http(sc, transport=http_transport) as http:
                    since = dt.datetime.now(dt.timezone.utc).date() - dt.timedelta(days=2)
                    summary = run_fetch(sc, store, [lp], http, since=since, limit=20)
                n_ok = sum(1 for r in summary.results if r.ok)
                total = store.count_papers()
                if summary.all_failed or not summary.results:
                    rep.add("fetch", "FAIL", "; ".join(f"{r.key.split(':')[0]}: {r.error}" for r in summary.results) or "nothing to fetch")
                else:
                    rep.add("fetch", "PASS", f"{n_ok}/{summary.attempted} sources answered, {total} paper(s) stored (cap 20 per source)")
                    live = store.papers_seen_since("1970-01-01T00:00:00")
            except Exception as e:
                rep.add("fetch", "FAIL", f"{type(e).__name__}: {e}"[:300] + " (is this machine online? arXiv and bioRxiv must be reachable)")
        progress("fetch done")

        # 3. judge 5 papers: the sample relevant and irrelevant papers plus newest live ones
        samples = sample_papers()
        sample_ids = [store.upsert_paper(p)[0] for p in samples]
        live = [p for p in live if p.id not in set(sample_ids) and len(p.abstract) >= 40]
        live.sort(key=lambda p: p.published_at, reverse=True)
        chosen = [samples[0], samples[4]] + live[: max(n_judge - 2, 0)]
        for p in samples[1:4]:
            if len(chosen) >= n_judge:
                break
            if p not in chosen:
                chosen.append(p)
        chosen = chosen[:n_judge]
        chosen = [store.get_paper(store.upsert_paper(p)[0]) for p in chosen]
        model = sc.llm.judge.model or "model"
        phash = lp.profile_hash(model)
        kill_stale(sc.data_dir / "llama.pid")
        srv = LlmServer(sc, "judge")
        try:
            srv.start()
            judge = Judge(srv, lp)
            st = judge_papers(store, lp, judge, chosen, phash=phash, model=model, deadline=None, now=sc.now_local)
        finally:
            srv.stop()
        rep.add("judge", "PASS" if st.ok == st.attempted and st.attempted else "FAIL",
                f"{st.ok}/{st.attempted} papers got a valid, evidence-checked answer in {st.wall or st.seconds:.0f} s "
                f"({st.tokens_per_second:.1f} tokens/s)" if st.tokens_per_second else f"{st.ok}/{st.attempted} valid")
        cands, _ = candidates_from_scores(store, lp, phash, chosen)
        by_id = {c.paper.id: c for c in cands}
        rel, irr = by_id.get(chosen[0].id), by_id.get(chosen[1].id)
        if rel and irr:
            good = rel.score >= 7 and irr.score <= 4
            rep.add("judge quality", "PASS" if good else "FAIL",
                    f"relevant sample scored {rel.score} (expect 7 or more), unrelated sample scored {irr.score} (expect 4 or less)"
                    + ("" if good else ". The model or the prompt needs a look: run `labdigest benchmark`"))
        else:
            rep.add("judge quality", "FAIL", "the two sample papers could not be scored")
        progress("judge done")

        # 4. render a digest (dry run)
        sel = select(lp, cands)
        if sel.empty:
            rep.add("digest", "FAIL", "nothing reached the threshold, so no digest was produced")
        else:
            did = store.create_digest(lp.name, len(cands), status="dry-run")
            rd = render_digest(sc, lp, sel, did, len(cands))
            store.add_digest_items(did, [(i.number, i.candidate.paper.id, i.kind, i.token, i.score) for i in rd.items])
            d = deliver(sc, rd, "smoke", lp.profile.email, send=False)
            store.finish_digest(did, status="dry-run", n_shown=len(rd.shown), n_near=len(rd.near), path=d.html_path, message_id=rd.message_id)
            rep.outbox = d.html_path
            secrets = [v for k, v in sc.env.items() if k.endswith(("PASSWORD", "SECRET", "API_KEY")) and v]
            blob = Path(d.html_path).read_text() + Path(d.text_path).read_text()
            leaked = any(s in blob for s in secrets)
            rep.add("digest", "FAIL" if leaked else "PASS",
                    ("a secret value appeared in the digest!" if leaked else
                     f"{len(rd.shown)} shown, {len(rd.near)} near miss(es); dry run, nothing was sent. Open: {d.html_path}"))
            progress("digest done")

            # 5. simulated feedback round trip
            if not env_get(sc.env, "FEEDBACK_SECRET"):
                rep.add("feedback", "FAIL", "FEEDBACK_SECRET is not set in .env (scripts/setup.sh generates one)")
            else:
                simulate(sc, store, lp, did, 1, "+", "smoke test")
                if len(rd.items) >= 2:
                    simulate(sc, store, lp, did, 2, "-", style="reply")
                res = poll(sc, store, [lp], source="file")
                want = min(2, len(rd.items))
                rep.add("feedback", "PASS" if res.recorded == want else "FAIL",
                        f"{res.recorded} of {want} simulated ratings were recorded from the reply files")
        # 6. nothing left running
        left = srv.alive()
        rep.add("clean stop", "FAIL" if left else "PASS", "the model server process is still running!" if left else "the model server was stopped; no process left behind")
    except LlmError as e:
        rep.add("judge", "FAIL", str(e)[:400] + " Fix: labdigest doctor, then the `setup` step it names")
    except Exception as e:
        rep.add("smoke test", "FAIL", f"{type(e).__name__}: {e}"[:400])
    finally:
        store.close()
    return rep


def format_smoke(rep: SmokeReport) -> str:
    L = [f"[{s.status}] {s.name:<14} {s.detail}" for s in rep.steps]
    L.append("")
    L.append("SMOKE TEST PASSED." if rep.ok else "SMOKE TEST FAILED: see the FAIL lines above.")
    if rep.outbox:
        L.append(f"Sample digest: {rep.outbox}")
    return "\n".join(L)
