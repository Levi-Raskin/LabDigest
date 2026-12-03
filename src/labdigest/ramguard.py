"""RAM watchdog: ends the run if memory use goes over a limit. A SERVER feature.

The resource guard (`resources.*` in the config) exists only for `mode: server`. In `mode: local`
nothing here is ever armed, so there is no memory guard on the laptop. On the server a small
background thread measures memory every few seconds. If it is above `resources.max_used_ram_gb`
(default 100; 1 GB = 1024**3 bytes, like every other gate) it

  1. writes one critical line to the log and to data/ram-guard-kill.txt,
  2. kills every llama.cpp server the run started (they live in their own process group, so they
     would otherwise outlive the run and keep holding their memory), and
  3. kills the labdigest process itself (exit status 137, "killed by SIGKILL").

What is measured is set by `resources.ram_scope`:
  process   the resident memory (RSS) of labdigest plus every process it started. Memory-mapped
            model pages count. This is the default: other people's jobs on a shared server cannot
            make labdigest kill itself.
  system    the whole machine's used memory (psutil "used": total minus free, buffers and cache).

`--skip-gates` (on every command that can load the model) or `max_used_ram_gb: 0` turns it off.
"""
from __future__ import annotations

import logging
import os
import signal
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import psutil

from labdigest.config import Config
from labdigest.llm import kill_stale
from labdigest.util import GIB, gib, utcnow_iso

log = logging.getLogger("labdigest.ramguard")

KILL_EXIT_CODE = 137  # what a shell reports for a process ended by SIGKILL
RECORD_NAME = "ram-guard-kill.txt"


# --------------------------------------------------------------------------- measuring
def measure_process_tree(psutil_mod=psutil) -> int:
    """Resident memory in bytes of this process plus every process it started (the llama.cpp servers)."""
    me = psutil_mod.Process()
    procs = [me]
    try:
        procs += list(me.children(recursive=True))
    except psutil_mod.Error:
        pass
    total = 0
    for p in procs:
        try:
            total += int(p.memory_info().rss)
        except psutil_mod.Error:  # it exited between listing and reading
            continue
    return total


def measure_system_used(psutil_mod=psutil) -> int:
    """Used memory in bytes for the whole machine (not counting reclaimable cache)."""
    return int(psutil_mod.virtual_memory().used)


@dataclass
class Breach:
    used_bytes: int
    limit_bytes: int
    scope: str

    @property
    def message(self) -> str:
        what = "labdigest and the model servers it started" if self.scope == "process" else "the whole machine"
        return (f"RAM guard: {what} use {gib(self.used_bytes):.1f} GB, over the {gib(self.limit_bytes):g} GB limit "
                f"(resources.max_used_ram_gb). Killing the llama.cpp servers and this run. If this much memory is expected, "
                f"raise resources.max_used_ram_gb in the config (0 turns the guard off) or pass --skip-gates.")


# --------------------------------------------------------------------------- the kill
def _flush_logs() -> None:
    for lg in (logging.getLogger(), logging.getLogger("labdigest")):
        for h in lg.handlers:
            try:
                h.flush()
            except Exception:  # pragma: no cover - never let logging stop the kill
                pass


def _write_record(record: Path | None, text: str) -> None:
    if record is None:
        return
    try:
        record.parent.mkdir(parents=True, exist_ok=True)
        with record.open("a", encoding="utf-8") as f:
            f.write(f"{utcnow_iso()}  {text}\n")
    except OSError:  # pragma: no cover - the kill matters more than the note
        pass


def _end_this_process() -> None:  # pragma: no cover - covered by the subprocess test
    if hasattr(signal, "SIGKILL"):
        os.kill(os.getpid(), signal.SIGKILL)
    os._exit(KILL_EXIT_CODE)


def kill_run(breach: Breach, *, pid_file: Path | None = None, record: Path | None = None,
             end_process: Callable[[], None] = _end_this_process) -> None:
    """Log, record, kill every child process (llama.cpp), then end this process."""
    log.critical(breach.message)
    _write_record(record, breach.message)
    try:
        kids = psutil.Process().children(recursive=True)
    except psutil.Error:
        kids = []
    for k in kids:
        try:
            k.kill()
        except psutil.Error:
            pass
    if pid_file is not None:
        kill_stale(pid_file)  # a server that detached from us is still named in data/llama.pid
    psutil.wait_procs(kids, timeout=3)
    _flush_logs()
    end_process()


# --------------------------------------------------------------------------- the watchdog
class RamWatchdog:
    def __init__(self, limit_bytes: int, *, scope: str = "process", interval: float = 5.0,
                 measure: Callable[[], int] | None = None, on_breach: Callable[[Breach], None] | None = None,
                 pid_file: Path | None = None, record: Path | None = None) -> None:
        self.limit_bytes, self.scope, self.interval = int(limit_bytes), scope, float(interval)
        self.measure = measure or (measure_process_tree if scope == "process" else measure_system_used)
        self.on_breach = on_breach or (lambda b: kill_run(b, pid_file=pid_file, record=record))
        self.peak_bytes = 0
        self.breach: Breach | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def check_once(self) -> Breach | None:
        """One measurement. Calls `on_breach` (which normally never returns) when over the limit."""
        used = int(self.measure())
        self.peak_bytes = max(self.peak_bytes, used)
        if used <= self.limit_bytes:
            return None
        self.breach = Breach(used, self.limit_bytes, self.scope)
        self.on_breach(self.breach)
        return self.breach

    def _loop(self) -> None:
        while True:
            try:
                if self.check_once() is not None:
                    return
            except psutil.Error as e:  # a failed measurement must never take the run down
                log.warning("RAM guard could not measure memory this time (%s)", type(e).__name__)
            except Exception:  # noqa: BLE001
                log.exception("RAM guard measurement failed")
            if self._stop.wait(self.interval):
                return

    def start(self) -> "RamWatchdog":
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="labdigest-ram-watchdog", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        t, self._thread = self._thread, None
        if t is not None and t is not threading.current_thread():
            t.join(timeout=max(2.0, self.interval + 1.0))

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()


# --------------------------------------------------------------------------- arming (one per process)
_current: RamWatchdog | None = None


def current() -> RamWatchdog | None:
    return _current


def disarm() -> None:
    global _current
    wd, _current = _current, None
    if wd is not None:
        wd.stop()


def armed_for(cfg: Config, *, skip_gates: bool = False) -> bool:
    """Server mode with the guard enforced, a limit above zero, and no override."""
    return bool(cfg.guards_enforced and not skip_gates and cfg.resources.max_used_ram_gb > 0)


def arm(cfg: Config, *, skip_gates: bool = False) -> RamWatchdog | None:
    """Start the watchdog if it applies; otherwise do nothing. Safe to call more than once."""
    disarm()
    if not armed_for(cfg, skip_gates=skip_gates):
        return None
    global _current
    r = cfg.resources
    _current = RamWatchdog(int(r.max_used_ram_gb * GIB), scope=r.ram_scope, interval=r.ram_check_seconds,
                           pid_file=cfg.data_dir / "llama.pid", record=cfg.data_dir / RECORD_NAME).start()
    log.info("RAM guard armed: ends the run above %g GB (%s), checked every %g s", r.max_used_ram_gb, r.ram_scope, r.ram_check_seconds)
    return _current


# --------------------------------------------------------------------------- for doctor, preflight, status
def describe(cfg: Config, *, skip_gates: bool = False) -> str:
    r = cfg.resources
    if cfg.mode == "local":
        return "RAM watchdog: off in local mode."
    if skip_gates:
        return "RAM watchdog: not armed (--skip-gates)."
    if not cfg.guards_enforced:
        return "RAM watchdog: off (resources.enforce is false)."
    if r.max_used_ram_gb <= 0:
        return "RAM watchdog: off (resources.max_used_ram_gb is 0)."
    try:
        now = gib(measure_process_tree() if r.ram_scope == "process" else measure_system_used())
        used = f"; {now:.1f} GB in use right now"
    except psutil.Error:  # pragma: no cover
        used = ""
    scope = "labdigest and its model servers" if r.ram_scope == "process" else "the whole machine"
    return f"RAM watchdog: ends the run above {r.max_used_ram_gb:g} GB used by {scope}{used}."


def last_kill(cfg: Config) -> str:
    """The most recent line of data/ram-guard-kill.txt, or an empty string."""
    try:
        lines = [ln for ln in (cfg.data_dir / RECORD_NAME).read_text(encoding="utf-8").splitlines() if ln.strip()]
    except OSError:
        return ""
    return lines[-1] if lines else ""
