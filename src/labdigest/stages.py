"""Shared stage helpers: start the managed model servers one at a time, and judge already-stored papers."""
from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np

from labdigest.config import Config
from labdigest.feedback import feedback_examples, useful_papers
from labdigest.judge import Judge
from labdigest.llm import LlmError, LlmServer
from labdigest.prefilter import prefilter_papers
from labdigest.profiles import LoadedProfile
from labdigest.runner import JudgeStats, judge_papers
from labdigest.store import Store
from labdigest.tools import recent_papers

log = logging.getLogger("labdigest.stages")


class Models:
    """Starts the local model servers one at a time and always stops them (the same managed servers the nightly run uses)."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    def embed_available(self) -> bool:
        c = self.cfg
        return bool(c.llm.embed.gguf and (c.llm.backend == "external" or c.resolve(c.llm.embed.gguf).exists()))

    @contextmanager
    def embedder(self) -> Iterator[Callable[[list[str]], np.ndarray] | None]:
        if not self.embed_available():
            yield None
            return
        srv = LlmServer(self.cfg, "embed")
        try:
            srv.start()
            yield srv.embed
        finally:
            srv.stop()

    @contextmanager
    def embed_server(self) -> Iterator[LlmServer | None]:
        """The embedding server itself (for calibrate's prefilter check); None when the prefilter is off or no model is installed."""
        if not (self.cfg.prefilter.enabled and self.embed_available()):
            yield None
            return
        srv = LlmServer(self.cfg, "embed")
        try:
            srv.start()
            yield srv
        finally:
            srv.stop()

    @contextmanager
    def judge(self) -> Iterator[LlmServer]:
        srv = LlmServer(self.cfg, "judge")
        try:
            srv.start()
            yield srv
        finally:
            srv.stop()


def chat_fn(srv: LlmServer, max_tokens: int = 3000) -> Callable[[list[dict]], str]:
    def chat(messages: list[dict]) -> str:
        return srv.chat(messages, max_tokens=max_tokens).content

    return chat



def calibrate_profile(cfg: Config, store: Store, lp: LoadedProfile, *, models: Models | None = None,
                      progress: Callable[[str], None] | None = None, stream_limit: int = 300,
                      judge_negatives: int | None = None, write: bool = True):
    """Run `calibrate` with the managed servers started and always stopped afterwards."""
    from labdigest.calibrate import calibrate

    models = models or Models(cfg)
    with models.embed_server() as emb, models.judge() as srv:
        judge = Judge(srv, lp)
        return calibrate(cfg, store, lp, judge, embed_llm=emb, stream_limit=stream_limit, judge_negatives=judge_negatives,
                         progress=progress, write=write)


@dataclass
class JudgeStoredResult:
    stats: JudgeStats
    n_pool: int
    n_candidates: int
    n_todo: int
    note: str = ""


def judge_stored(cfg: Config, store: Store, lp: LoadedProfile, *, days: int, models: Models | None = None,
                 max_papers: int | None = None) -> JudgeStoredResult:
    """Prefilter (if on) and judge stored papers of the last `days` days that this profile has not scored yet."""
    models = models or Models(cfg)
    phash = lp.profile_hash(cfg.llm.judge.model or "model")
    pool = recent_papers(store, days)
    cand_ids = {p.id for p in pool}
    note = ""
    if cfg.prefilter.enabled and pool:
        try:
            srv = LlmServer(cfg, "embed")
            try:
                srv.start()
                r = prefilter_papers(cfg, store, lp, pool, srv, useful_papers(store, lp))
                cand_ids = set(r.candidates)
            finally:
                srv.stop()
        except LlmError as e:
            note = f"prefilter skipped ({e})"
    done = store.scored_ids(lp.name, phash)
    todo = [p for p in pool if p.id in cand_ids and p.id not in done]
    if max_papers:
        todo = todo[:max_papers]
    stats = JudgeStats()
    if todo:
        with models.judge() as srv:
            judge = Judge(srv, lp, examples=feedback_examples(store, lp, cfg.feedback.max_examples))
            stats = judge_papers(store, lp, judge, todo, phash=phash, model=cfg.llm.judge.model or "model", deadline=None, now=cfg.now_local)
    return JudgeStoredResult(stats, len(pool), len(cand_ids), len(todo), note)
