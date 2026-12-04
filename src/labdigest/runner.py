"""The nightly pipeline: preflight, feedback, fetch, store, prefilter, judge, select, render, send.

Safe by default: `run` is a DRY RUN. It fetches, judges and writes the digest to data/outbox/, and
connects to no mail server. Real email needs the explicit `send=True` (the --send flag).
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from labdigest import PROMPT_VERSION
from labdigest.alert import deliver_alert
from labdigest.config import Config
from labdigest.digest import RenderedDigest, render_digest
from labdigest.feedback import feedback_examples, poll as poll_feedback, useful_papers
from labdigest.fetcher import FetchSummary, run_fetch
from labdigest.http import make_http
from labdigest.judge import Judge, judge_many
from labdigest.llm import LlmError, LlmFatal, LlmServer, LlmStartError, install_signal_cleanup, kill_stale
from labdigest.mailer import MailError, SendRefused, deliver
from labdigest.models import Paper
from labdigest.preflight import (Attempt, build_failure_report, preflight_with_retry)
from labdigest.prefilter import PrefilterResult, prefilter_papers
from labdigest.profiles import LoadedProfile, is_due, load_profiles
from labdigest.selection import Candidate, Selection, select
from labdigest.store import Store
from labdigest.util import RING, utcnow

log = logging.getLogger("labdigest.run")
POOL_DAYS = 7  # papers older than this are dropped from judging and selection


# --------------------------------------------------------------------------- lock
class LockHeld(RuntimeError):
    pass


class RunLock:
    """Exclusive lock on data/run.lock so two runs never overlap."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._fh = None

    def __enter__(self) -> "RunLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a+")
        try:
            import fcntl

            fcntl.flock(self._fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:  # pragma: no cover - non-POSIX fallback
            pass
        except OSError as e:
            self._fh.close()
            self._fh = None
            raise LockHeld(str(self.path)) from e
        self._fh.seek(0)
        self._fh.truncate()
        self._fh.write(str(os.getpid()))
        self._fh.flush()
        return self

    def __exit__(self, *exc: object) -> None:
        if self._fh is not None:
            try:
                import fcntl

                fcntl.flock(self._fh, fcntl.LOCK_UN)
            except Exception:
                pass
            self._fh.close()
            self._fh = None


# --------------------------------------------------------------------------- options and reports
@dataclass
class RunOptions:
    profile: str | None = None
    send: bool = False  # DRY RUN unless True
    since: dt.date | None = None
    replay: bool = False
    no_retry: bool = False
    skip_gates: bool = False  # override for the resource guard (testing / manual debugging only)
    no_fetch: bool = False
    max_papers: int | None = None


@dataclass
class DigestReport:
    profile: str
    status: str  # sent | dry-run | empty | skipped | refused | failed
    n_screened: int = 0
    n_shown: int = 0
    n_near: int = 0
    path: str = ""
    note: str = ""


@dataclass
class JudgeStats:
    attempted: int = 0
    ok: int = 0
    failed: int = 0
    pending: int = 0
    flagged: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0  # summed over papers: with parallel judging this is longer than the clock time
    wall: float = 0.0  # clock time spent judging

    @property
    def tokens_per_second(self) -> float:
        """Answer tokens per second across all papers at once (what the machine delivers)."""
        t = self.wall or self.seconds
        return self.completion_tokens / t if t else 0.0


@dataclass
class RunReport:
    status: str = "ok"  # ok | failed | locked
    reason: str = ""
    dry_run: bool = True
    fetch: FetchSummary | None = None
    digests: list[DigestReport] = field(default_factory=list)
    judged: JudgeStats = field(default_factory=JudgeStats)
    notes: list[str] = field(default_factory=list)
    alert: str = ""

    @property
    def exit_code(self) -> int:
        return 1 if self.status == "failed" else 0


# --------------------------------------------------------------------------- helpers
def next_occurrence(now: dt.datetime, hhmm: str) -> dt.datetime:
    h, m = map(int, hhmm.split(":"))
    d = now.replace(hour=h, minute=m, second=0, microsecond=0)
    return d if d > now else d + dt.timedelta(days=1)


def pool_papers(cfg: Config, store: Store, lp: LoadedProfile, now: dt.datetime | None = None) -> list[Paper]:
    """Recent papers this profile has not been sent and has not marked Not useful. Oldest first."""
    now = now or utcnow()
    since = (now - dt.timedelta(days=POOL_DAYS)).replace(microsecond=0).isoformat()
    listed = store.listed_paper_ids(lp.name, real_only=True)
    disliked = store.disliked_paper_ids(lp.name)
    return [p for p in store.papers_seen_since(since) if p.id not in listed and p.id not in disliked]


def record_outcome(store: Store, lp: LoadedProfile, phash: str, model: str, paper: Paper, out) -> None:
    base = dict(paper_id=paper.id, profile=lp.name, profile_hash=phash, model=model, prompt_version=PROMPT_VERSION,
                strategy=out.strategy, flags=",".join(out.flags))
    if out.result is not None:
        r = out.result
        store.add_score(**base, score=r.score, matched_interest=r.matched_interest, rationale=r.rationale,
                        evidence=r.evidence, evidence_ok=int(out.evidence_ok), relevant=int(r.relevant and out.ok),
                        confidence=r.confidence, failure=out.failure)
    else:
        store.add_score(**base, score=None, failure=out.failure or "invalid output", evidence_ok=0, relevant=0)


def judge_papers(store: Store, lp: LoadedProfile, judge: Judge, papers: list[Paper], *, phash: str, model: str,
                 deadline: dt.datetime | None, now: Callable[[], dt.datetime]) -> JudgeStats:
    st = JudgeStats()
    workers = judge.workers
    total = len(papers)
    if workers > 1 and total:
        log.info("judging %d papers for %s, %d at a time", total, lp.name, min(workers, total))
    t0 = time.monotonic()

    def record(_i: int, p: Paper, out) -> None:
        record_outcome(store, lp, phash, model, p, out)  # runs in this thread only, so the database needs no lock
        st.attempted += 1
        st.ok += int(out.ok)
        st.failed += int(not out.ok)
        st.flagged += int(any(f.startswith("injection:") for f in out.flags))
        st.completion_tokens += out.completion_tokens
        st.seconds += out.elapsed
        if st.attempted == 1 and workers > 1:
            gb = getattr(judge.llm, "memory_gb", lambda: None)()
            if gb:
                log.info("the judge server is using %.1f GB of RAM with %d parallel slots", gb, workers)
        if st.attempted % 10 == 0:
            log.info("judged %d/%d for %s", st.attempted, total, lp.name)

    st.pending = judge_many(judge, papers, workers=workers, deadline=deadline, now=now, on_outcome=record)
    st.wall = time.monotonic() - t0
    if st.pending:
        log.warning("time budget reached: %d papers left pending", st.pending)  # judged first next run, oldest first
    return st


def _candidates_from_rows(rows: dict, papers: list[Paper]) -> list[Candidate]:
    by_id = {p.id: p for p in papers}
    cands: list[Candidate] = []
    for pid, r in rows.items():
        if r["score"] is None:
            continue
        cands.append(Candidate(
            paper=by_id[pid], score=int(r["score"]), literature_id=r["matched_interest"] or "none",
            rationale=r["rationale"], evidence=r["evidence"], confidence=r["confidence"],
            relevant=bool(r["relevant"]), evidence_ok=bool(r["evidence_ok"]),
            flags=[f for f in (r["flags"] or "").split(",") if f],
        ))
    return cands


def candidates_from_scores(store: Store, lp: LoadedProfile, phash: str, papers: list[Paper]) -> tuple[list[Candidate], int]:
    """Scored papers become candidates; returns (candidates, number screened including failures)."""
    rows = store.scores_for(lp.name, phash, [p.id for p in papers])
    return _candidates_from_rows(rows, papers), len(rows)


def candidates_from_latest_scores(store: Store, lp: LoadedProfile, papers: list[Paper]) -> tuple[list[Candidate], int]:
    """Like candidates_from_scores, but takes each paper's newest saved score whatever profile version made it.

    For testing the output file only: it never starts the model, and the scores may predate the current interests.md.
    """
    rows = store.latest_scores_for(lp.name, [p.id for p in papers])
    return _candidates_from_rows(rows, papers), len(rows)


def make_digest(cfg: Config, store: Store, lp: LoadedProfile, phash: str, *, send: bool) -> DigestReport:
    """Selection, rendering and delivery (dry run by default) for one profile, from stored scores."""
    pool = pool_papers(cfg, store, lp)
    cands, n_screened = candidates_from_scores(store, lp, phash, pool)
    sel = select(lp, cands)
    if sel.excluded_suspect:
        log.warning("%s: %d paper(s) held back (instruction-like text in the abstract)", lp.name, sel.excluded_suspect)
    if sel.empty:
        return DigestReport(lp.name, "empty", n_screened, 0, 0, note="nothing met the threshold; no email")
    digest_id = store.create_digest(lp.name, n_screened)
    rd: RenderedDigest = render_digest(cfg, lp, sel, digest_id, n_screened)
    store.add_digest_items(digest_id, [(it.number, it.candidate.paper.id, it.kind, it.token, it.score) for it in rd.items])
    rep = DigestReport(lp.name, "dry-run", n_screened, len(rd.shown), len(rd.near))
    try:
        d = deliver(cfg, rd, lp.name, lp.profile.email, send=send)
        rep.status, rep.path = d.status, d.html_path
        store.finish_digest(digest_id, status=d.status, n_shown=rep.n_shown, n_near=rep.n_near, path=d.html_path,
                            message_id=rd.message_id, sent=(d.status == "sent"))
    except SendRefused as e:
        rep.status, rep.note = "refused", str(e)
        store.finish_digest(digest_id, status="refused", n_shown=rep.n_shown, n_near=rep.n_near, message_id=rd.message_id)
        log.warning("%s: %s", lp.name, e)
    except MailError as e:
        rep.status, rep.note = "failed", str(e)
        store.finish_digest(digest_id, status="failed", n_shown=rep.n_shown, n_near=rep.n_near, message_id=rd.message_id)
        log.error("%s: %s", lp.name, e)
    return rep


# --------------------------------------------------------------------------- the run
def _fail(cfg: Config, store: Store, run_id: int, rep: RunReport, reason: str, detail: str,
          attempts: list[Attempt], send: bool) -> RunReport:
    rep.status, rep.reason = "failed", reason
    subject, body = build_failure_report(cfg, reason, detail, attempts, RING.tail(40), scheduled=cfg.mode == "server")
    rep.alert = deliver_alert(
        subject, body, env=cfg.env, data_dir=cfg.data_dir, send=send, host=cfg.email.smtp.host,
        port=cfg.email.smtp.port, security=cfg.email.smtp.security)
    store.finish_run(run_id, "failed", reason, [a.__dict__ for a in attempts])
    log.error("run failed: %s", reason)
    return rep


def _start_with_retry(cfg: Config, server: LlmServer, attempts: list[Attempt], opts: RunOptions,
                      sleep: Callable[[float], None], clock: Callable[[], dt.datetime]) -> None:
    """Start the LLM server; a failed start is retried like any other preflight failure (server mode)."""
    deadline = next_occurrence(clock(), cfg.retry.give_up_at) if cfg.retry_active else clock()
    first = True
    while True:
        try:
            server.start()
            return
        except LlmStartError as e:
            attempts.append(Attempt(clock().isoformat(timespec="seconds"), False, "LLM server failed to start", str(e)[:400], {}))
            server.stop()
            if not cfg.retry_active or opts.no_retry or (not first and clock() >= deadline):
                raise
            first = False
            sleep(cfg.retry.interval_minutes * 60)


def run(cfg: Config, opts: RunOptions, *, sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], dt.datetime] | None = None, http_transport=None) -> RunReport:
    clock = clock or cfg.now_local
    rep = RunReport(dry_run=not opts.send)
    try:
        with RunLock(cfg.data_dir / "run.lock"):
            return _run_locked(cfg, opts, rep, sleep, clock, http_transport)
    except LockHeld:
        rep.status, rep.reason = "locked", "another run holds data/run.lock"
        log.info("another labdigest run is in progress; exiting")
        return rep


def _run_locked(cfg: Config, opts: RunOptions, rep: RunReport, sleep, clock, http_transport) -> RunReport:
    store = Store(cfg.db_path)
    run_id = store.start_run(dry_run=not opts.send)
    servers: list[LlmServer] = []
    attempts: list[Attempt] = []
    try:
        # 1. preflight: resource gates (server only) and dependency checks, with retries on the server
        pre, attempts = preflight_with_retry(cfg, store, skip_gates=opts.skip_gates, no_retry=opts.no_retry,
                                             clock=clock, sleep=sleep)
        if not pre.ok:
            return _fail(cfg, store, run_id, rep, pre.reason, pre.detail, attempts, opts.send)
        if cfg.mode == "local":
            rep.notes.append("resource guard: off in local mode")
        elif opts.skip_gates:
            rep.notes.append("resource guard: SKIPPED by --skip-gates")
        kill_stale(cfg.data_dir / "llama.pid")

        profiles = load_profiles(cfg, enabled_only=True, name=opts.profile)
        if opts.profile and not profiles:
            return _fail(cfg, store, run_id, rep, "profile not found or not enabled", f"No enabled profile named '{opts.profile}'.", attempts, opts.send)
        if not profiles:
            rep.notes.append("no enabled profiles: nothing to do (add one with `labdigest add-user`)")
            store.finish_run(run_id, "ok", "no enabled profiles", [a.__dict__ for a in attempts])
            return rep

        # 2. feedback (a dry run connects to no mail server, so IMAP is skipped)
        if cfg.feedback.source == "imap" and not opts.send:
            rep.notes.append("feedback: IMAP not polled in a dry run")
        else:
            fb = poll_feedback(cfg, store, load_profiles(cfg))
            if fb.error:
                rep.notes.append(f"feedback poll failed: {fb.error}")
                log.warning("feedback poll failed: %s", fb.error)
                _note_imap_error(store, fb.error)
            elif fb.messages:
                rep.notes.append(f"feedback: {fb.recorded} rating(s), {fb.commands} command(s)")

        # 3. fetch + store
        if not opts.no_fetch:
            with make_http(cfg, replay=opts.replay, transport=http_transport) as http:
                rep.fetch = run_fetch(cfg, store, profiles, http, since=opts.since)
            if rep.fetch.all_failed:
                return _fail(cfg, store, run_id, rep, "all sources failed",
                             "Every source fetch failed: " + "; ".join(f"{r.key}: {r.error}" for r in rep.fetch.results),
                             attempts, opts.send)

        # 4. which profiles are due and which papers each needs judged
        now_local = clock()
        due = []
        for lp in profiles:
            if store.is_paused(lp.name):
                rep.digests.append(DigestReport(lp.name, "skipped", note="paused (reply RESUME to restart)"))
            elif not is_due(lp, now_local.date(), store.last_sent_digest_at(lp.name)):
                rep.digests.append(DigestReport(lp.name, "skipped", note=f"not due ({lp.profile.cadence})"))
            else:
                due.append(lp)
        model = cfg.llm.judge.model or "model"
        phash = {lp.name: lp.profile_hash(model) for lp in due}
        pools = {lp.name: pool_papers(cfg, store, lp) for lp in due}

        # 5. prefilter (embedding server runs and stops before the judge server starts)
        cand_ids: dict[str, set[str]] = {}
        if cfg.prefilter.enabled and any(pools.values()):
            try:
                emb = LlmServer(cfg, "embed")
                servers.append(emb)
                install_signal_cleanup(servers)
                _start_with_retry(cfg, emb, attempts, opts, sleep, clock)
                for lp in due:
                    r: PrefilterResult = prefilter_papers(cfg, store, lp, pools[lp.name], emb, useful_papers(store, lp))
                    cand_ids[lp.name] = set(r.candidates)
                    log.info("prefilter %s: %d of %d papers go to the judge", lp.name, len(r.candidates), len(pools[lp.name]))
            except LlmError as e:
                log.warning("prefilter unavailable (%s); sending everything to the judge", type(e).__name__)
                rep.notes.append(f"prefilter skipped: {e}")
            finally:
                emb.stop()
                servers.remove(emb)
        for lp in due:
            cand_ids.setdefault(lp.name, {p.id for p in pools[lp.name]})

        # 6. judge
        todo: dict[str, list[Paper]] = {}
        for lp in due:
            done = store.scored_ids(lp.name, phash[lp.name])
            todo[lp.name] = [p for p in pools[lp.name] if p.id in cand_ids[lp.name] and p.id not in done]
            if opts.max_papers:
                todo[lp.name] = todo[lp.name][: opts.max_papers]
            todo[lp.name] = todo[lp.name][: cfg.run.max_papers]
        if any(todo.values()):
            deadline = next_occurrence(now_local, cfg.run.time_budget_until)
            srv = LlmServer(cfg, "judge")
            servers.append(srv)
            install_signal_cleanup(servers)
            try:
                _start_with_retry(cfg, srv, attempts, opts, sleep, clock)
                for lp in due:
                    if not todo[lp.name]:
                        continue
                    judge = Judge(srv, lp, examples=feedback_examples(store, lp, cfg.feedback.max_examples))
                    st = judge_papers(store, lp, judge, todo[lp.name], phash=phash[lp.name], model=model,
                                      deadline=deadline, now=clock)
                    for k in ("attempted", "ok", "failed", "pending", "flagged", "completion_tokens", "seconds", "wall"):
                        setattr(rep.judged, k, getattr(rep.judged, k) + getattr(st, k))
            except LlmStartError as e:
                return _fail(cfg, store, run_id, rep, "LLM server failed to start", str(e), attempts, opts.send)
            except LlmFatal as e:
                return _fail(cfg, store, run_id, rep, "LLM server died", str(e), attempts, opts.send)
            finally:
                srv.stop()
                servers.remove(srv)

        # 7. select, render, send (dry run unless --send)
        failed_delivery = ""
        for lp in due:
            d = make_digest(cfg, store, lp, phash[lp.name], send=opts.send)
            rep.digests.append(d)
            if d.status == "failed":
                failed_delivery = d.note
        if failed_delivery:
            return _fail(cfg, store, run_id, rep, "email delivery failed", failed_delivery, attempts, opts.send)

        _maybe_heartbeat(cfg, store, opts.send, rep)
        store.finish_run(run_id, "ok", "", [a.__dict__ for a in attempts])
        return rep
    except Exception as e:
        log.exception("unhandled error")
        return _fail(cfg, store, run_id, rep, "unhandled error", f"{type(e).__name__}: {e}", attempts, opts.send)
    finally:
        for s in list(servers):
            s.stop()  # always stop the server, including on any exception
        store.close()


def _note_imap_error(store: Store, err: str) -> None:
    try:
        items = json.loads(store.meta_get("imap_errors", "[]"))
    except ValueError:
        items = []
    items.append({"at": utcnow().isoformat(timespec="seconds"), "error": err[:120]})
    store.meta_set("imap_errors", json.dumps(items[-20:]))


def heartbeat_text(cfg: Config, store: Store, days: int = 7) -> tuple[str, str]:
    since = (utcnow() - dt.timedelta(days=days)).replace(microsecond=0).isoformat()
    c = store.conn
    runs = c.execute("SELECT status, COUNT(*) n FROM runs WHERE started_at>=? GROUP BY status", (since,)).fetchall()
    n_runs = sum(r["n"] for r in runs)
    n_fail = sum(r["n"] for r in runs if r["status"] == "failed")
    screened = c.execute("SELECT COUNT(*) FROM scores WHERE created_at>=?", (since,)).fetchone()[0]
    sent = c.execute("SELECT COUNT(*) FROM digests WHERE status='sent' AND created_at>=?", (since,)).fetchone()[0]
    fb = c.execute("SELECT COUNT(*) FROM feedback WHERE received_at>=?", (since,)).fetchone()[0]
    bad = c.execute("SELECT source, COUNT(*) n FROM fetch_log WHERE ok=0 AND ts>=? GROUP BY source", (since,)).fetchall()
    try:
        imap = [e for e in json.loads(store.meta_get("imap_errors", "[]")) if e["at"] >= since]
    except ValueError:
        imap = []
    lines = [f"labdigest weekly summary (last {days} days)", "",
             f"Runs: {n_runs} ({n_fail} failed)", f"Papers screened: {screened}", f"Digests sent: {sent}",
             f"Feedback received: {fb}", f"Failed source fetches: {sum(r['n'] for r in bad)}"
             + (" (" + ", ".join(f"{r['source']}: {r['n']}" for r in bad) + ")" if bad else ""),
             f"Failed IMAP polls: {len(imap)}"]
    return f"Paper digest weekly summary {cfg.now_local().date().isoformat()}", "\n".join(lines)


def _maybe_heartbeat(cfg: Config, store: Store, send: bool, rep: RunReport) -> None:
    if cfg.mode != "server" or cfg.email.heartbeat != "weekly":
        return
    last = store.meta_get("last_heartbeat")
    if last and (utcnow() - dt.datetime.fromisoformat(last)).days < 7:
        return
    subject, body = heartbeat_text(cfg, store)
    where = deliver_alert(subject, body, env=cfg.env, data_dir=cfg.data_dir, send=send, host=cfg.email.smtp.host,
                          port=cfg.email.smtp.port, security=cfg.email.smtp.security)
    store.meta_set("last_heartbeat", utcnow().isoformat(timespec="seconds"))
    rep.notes.append(f"weekly heartbeat: {where}")
