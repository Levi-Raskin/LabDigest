"""Judging several papers at once: the thread helper, the server flags, and the whole thing against the fake server."""
from __future__ import annotations

import datetime as dt
import threading
import time

import httpx
import pytest

from labdigest.config import MAX_PARALLEL
from labdigest.judge import Judge, JudgeOutcome, judge_many
from labdigest.llm import LlmError, LlmFatal, LlmServer
from labdigest.models import Paper
from labdigest.runner import judge_papers


def make_many(n: int) -> list[Paper]:
    return [Paper(source="arxiv", title=f"Coalescent paper {i}",
                  abstract=f"A coalescent method number {i} for detecting polymorphism in small samples of sequences.",
                  authors=["Ada Lovelace"], arxiv_id=f"2612.{i:05d}", journal="arXiv", published_at="2026-12-01",
                  categories=["q-bio.PE"]) for i in range(n)]


class StubJudge:
    """Stands in for Judge: counts how many papers are in flight and can be told to be slow or to fail."""

    def __init__(self, workers=4, sleep=0.0, fail_at=None, delay_of=None):
        self.workers, self.sleep, self.fail_at, self.delay_of = workers, sleep, fail_at, delay_of
        self.lock = threading.Lock()
        self.inflight = self.max_inflight = 0
        self.started: list[int] = []

    def judge_paper(self, paper):
        i = int(paper.title.rsplit(" ", 1)[1])
        with self.lock:
            self.started.append(i)
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
        try:
            time.sleep(self.delay_of(i) if self.delay_of else self.sleep)
            if self.fail_at == i:
                raise LlmError("boom")
            return JudgeOutcome(ok=True, strategy="schema")
        finally:
            with self.lock:
                self.inflight -= 1


# --------------------------------------------------------------------------- the helper
def test_one_worker_runs_in_order_in_the_calling_thread():
    j, seen = StubJudge(workers=1), []
    pending = judge_many(j, make_many(5), on_outcome=lambda i, p, o: seen.append((i, threading.current_thread())))
    assert pending == 0 and [i for i, _ in seen] == [0, 1, 2, 3, 4]
    assert j.max_inflight == 1 and all(t is threading.current_thread() for _, t in seen)


def test_parallel_runs_several_at_once_but_never_more_than_asked():
    j, seen = StubJudge(workers=4, sleep=0.05), []
    pending = judge_many(j, make_many(12), on_outcome=lambda i, p, o: seen.append((i, threading.current_thread())))
    assert pending == 0 and sorted(i for i, _ in seen) == list(range(12))
    assert 2 <= j.max_inflight <= 4
    # results are handed over in the calling thread, so the caller can use the database without a lock
    assert all(t is threading.current_thread() for _, t in seen)


def test_papers_are_taken_from_the_list_front_first():
    # the first three are slow, so the first three to start must be papers 0, 1 and 2 (oldest first)
    j = StubJudge(workers=3, delay_of=lambda i: 0.2 if i < 3 else 0.0)
    judge_many(j, make_many(9), on_outcome=lambda *a: None)
    assert sorted(j.started[:3]) == [0, 1, 2] and sorted(j.started) == list(range(9))


def test_deadline_stops_new_papers_but_lets_running_ones_finish():
    j = StubJudge(workers=2, sleep=0.05)
    deadline = dt.datetime(2026, 12, 5, 2, 59)
    calls = []

    def now():  # the clock is asked before each paper is started; it passes the deadline on the fourth ask
        calls.append(1)
        return deadline if len(calls) >= 4 else deadline - dt.timedelta(hours=1)

    seen = []
    pending = judge_many(j, make_many(5), deadline=deadline, now=now, on_outcome=lambda i, p, o: seen.append(i))
    assert pending == 2 and sorted(seen) == [0, 1, 2]  # all three that started were collected


def test_deadline_already_passed_starts_nothing():
    j = StubJudge(workers=4)
    deadline = dt.datetime(2026, 12, 5, 2, 59)
    assert judge_many(j, make_many(6), deadline=deadline, now=lambda: deadline, on_outcome=lambda *a: None) == 6
    assert j.started == []


def test_an_llm_error_in_a_worker_stops_the_run_and_reaches_the_caller():
    j, seen = StubJudge(workers=3, sleep=0.02, fail_at=4), []
    with pytest.raises(LlmError, match="boom"):
        judge_many(j, make_many(30), on_outcome=lambda i, p, o: seen.append(i))
    assert len(j.started) < 30  # it did not carry on through the whole list


# --------------------------------------------------------------------------- configuration
def test_parallel_setting_is_validated(cfg):
    for ok in (1, 8, MAX_PARALLEL):
        cfg.llm.judge.parallel = ok
        assert not [p for p in cfg.problems() if "parallel" in p]
    for bad in (0, -1, MAX_PARALLEL + 1):
        cfg.llm.judge.parallel = bad
        assert any("llm.judge.parallel" in p for p in cfg.problems())


def test_server_gets_one_slot_per_worker_and_the_context_for_all_of_them(cfg, tmp_path, monkeypatch):
    argv_file = tmp_path / "argv.txt"
    monkeypatch.setenv("FAKE_LLAMA_ARGV_FILE", str(argv_file))
    cfg.llm.judge.parallel, cfg.llm.judge.ctx_size = 8, 12288
    srv = LlmServer(cfg, "judge")
    argv = srv.build_argv(1234)
    assert argv[argv.index("--parallel") + 1] == "8"
    assert argv[argv.index("--ctx-size") + 1] == str(8 * 12288)  # llama.cpp splits it into 8 windows of 12288
    cfg.llm.judge.parallel = 1
    argv = LlmServer(cfg, "judge").build_argv(1234)
    assert argv[argv.index("--ctx-size") + 1] == "12288" and argv[argv.index("--parallel") + 1] == "1"
    emb = LlmServer(cfg, "embed")  # the embedder never gets slots
    assert emb.workers == 1 and "--parallel" not in emb.build_argv(1234)


def test_request_timeout_grows_with_the_number_of_parallel_requests(cfg):
    cfg.llm.judge.parallel, cfg.llm.request_timeout_seconds = 4, 100
    with LlmServer(cfg, "judge") as srv:
        assert srv._http.timeout.read == 400


# --------------------------------------------------------------------------- against the fake server
def server_stats(srv: LlmServer) -> dict:
    return httpx.get(srv.base_url[:-3] + "/test-stats", timeout=10).json()


def test_judge_papers_runs_in_parallel_and_stores_every_score(cfg, profile, store, monkeypatch):
    monkeypatch.setenv("FAKE_LLAMA_SLEEP", "0.25")
    cfg.llm.judge.parallel = 4
    papers = make_many(12)
    for p in papers:
        store.upsert_paper(p)
    with LlmServer(cfg, "judge", sleep=lambda s: None) as srv:
        t0 = time.monotonic()
        st = judge_papers(store, profile, Judge(srv, profile), papers, phash="h1", model="fake",
                          deadline=None, now=cfg.now_local)
        took = time.monotonic() - t0
        stats = server_stats(srv)
    assert st.attempted == 12 and st.ok == 12 and st.failed == 0 and st.pending == 0
    assert 2 <= stats["max_inflight"] <= 4  # really overlapped, and never more than `parallel`
    assert took < 12 * 0.25 * 0.75  # clearly faster than one at a time (3.0 s)
    assert st.wall > 0 and st.tokens_per_second > 0
    rows = store.scores_for("me", "h1", [p.id for p in papers])
    assert len(rows) == 12 and all(r["score"] == 8 for r in rows.values())
    assert srv.stats.calls == 12  # the shared counters did not lose updates


def test_one_parallel_slot_is_the_old_sequential_behaviour(cfg, profile, store, monkeypatch):
    monkeypatch.setenv("FAKE_LLAMA_SLEEP", "0.02")
    papers = make_many(5)
    for p in papers:
        store.upsert_paper(p)
    with LlmServer(cfg, "judge", sleep=lambda s: None) as srv:
        st = judge_papers(store, profile, Judge(srv, profile), papers, phash="h1", model="fake",
                          deadline=None, now=cfg.now_local)
        assert server_stats(srv)["max_inflight"] == 1
    assert st.attempted == 5 and st.ok == 5


def test_parallel_judging_honours_the_deadline(cfg, profile, store):
    cfg.llm.judge.parallel = 3
    papers = make_many(9)
    for p in papers:
        store.upsert_paper(p)
    past = cfg.now_local() - dt.timedelta(minutes=1)
    with LlmServer(cfg, "judge", sleep=lambda s: None) as srv:
        st = judge_papers(store, profile, Judge(srv, profile), papers, phash="h1", model="fake",
                          deadline=past, now=cfg.now_local)
    assert st.attempted == 0 and st.pending == 9


def test_a_server_that_dies_is_restarted_once_by_one_worker_not_by_all(cfg, profile, store, monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_LLAMA_MODE", "die_once")
    monkeypatch.setenv("FAKE_LLAMA_DIE_FILE", str(tmp_path / "died"))
    monkeypatch.setenv("FAKE_LLAMA_SLEEP", "0.1")
    cfg.llm.judge.parallel = 4
    papers = make_many(8)
    for p in papers:
        store.upsert_paper(p)
    with LlmServer(cfg, "judge", sleep=lambda s: None) as srv:
        st = judge_papers(store, profile, Judge(srv, profile), papers, phash="h1", model="fake",
                          deadline=None, now=cfg.now_local)
        assert srv.stats.restarts == 1  # four requests saw it die; only one restart happened
    assert st.attempted == 8 and st.ok == 8


def test_a_server_that_keeps_dying_ends_the_run_instead_of_hanging(cfg, profile, store, monkeypatch):
    monkeypatch.setenv("FAKE_LLAMA_MODE", "die_after_1")
    cfg.llm.judge.parallel = 4
    papers = make_many(8)
    for p in papers:
        store.upsert_paper(p)
    srv = LlmServer(cfg, "judge", sleep=lambda s: None)
    srv.start()
    try:
        with pytest.raises(LlmFatal):
            judge_papers(store, profile, Judge(srv, profile), papers, phash="h1", model="fake",
                         deadline=None, now=cfg.now_local)
    finally:
        srv.stop()
