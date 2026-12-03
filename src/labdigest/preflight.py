"""Resource gates, dependency checks, the retry loop and the failure report.

The RAM/CPU gate is a SERVER feature. In `mode: local` it is never evaluated (there is no memory
guard on the laptop). On the server it blocks the run, and `--skip-gates` overrides it so the
guard itself can be tested from any computer. 1 GB means 1024**3 bytes everywhere.
"""
from __future__ import annotations

import datetime as dt
import math
import os
import shutil
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import psutil

from labdigest.config import Config
from labdigest.llm import LlmStartError, resolve_server_cmd
from labdigest.store import Store
from labdigest.util import GIB, gib, utcnow_iso


# --------------------------------------------------------------------------- measuring
def _read_int(path: Path) -> int | None:
    try:
        t = path.read_text().strip()
        return None if t in ("max", "") else int(t)
    except (OSError, ValueError):
        return None


def cgroup_ram_available(root: Path = Path("/sys/fs/cgroup")) -> int | None:
    """Memory left under a container/cgroup limit, if one is set (cgroup v2, then v1)."""
    for lim, use in (
        (root / "memory.max", root / "memory.current"),
        (root / "memory" / "memory.limit_in_bytes", root / "memory" / "memory.usage_in_bytes"),
    ):
        limit, used = _read_int(lim), _read_int(use)
        if limit is not None and used is not None and limit < 2**60:
            return max(0, limit - used)
    return None


def cgroup_cpu_quota(root: Path = Path("/sys/fs/cgroup")) -> float | None:
    try:
        q, p = (root / "cpu.max").read_text().split()
        return None if q == "max" else int(q) / int(p)
    except (OSError, ValueError):
        pass
    quota, period = _read_int(root / "cpu" / "cpu.cfs_quota_us"), _read_int(root / "cpu" / "cpu.cfs_period_us")
    if quota and period and quota > 0:
        return quota / period
    return None


def usable_cores(psutil_mod=psutil, cgroup_root: Path = Path("/sys/fs/cgroup")) -> float:
    """Cores this process may use: installed, capped by CPU affinity and any cgroup quota."""
    n = float(psutil_mod.cpu_count(logical=True) or 1)
    if hasattr(os, "sched_getaffinity"):
        n = min(n, float(len(os.sched_getaffinity(0))))
    q = cgroup_cpu_quota(cgroup_root)
    return min(n, q) if q else n


def measure_ram_available(psutil_mod=psutil, cgroup_root: Path = Path("/sys/fs/cgroup")) -> int:
    """psutil's available memory (MemAvailable on Linux); the smaller of that and any cgroup headroom."""
    vm = int(psutil_mod.virtual_memory().available)
    cg = cgroup_ram_available(cgroup_root)
    return min(vm, cg) if cg is not None else vm


def measure_idle_cores(sample_seconds: float, cpu_mode: str = "idle", psutil_mod=psutil,
                       cgroup_root: Path = Path("/sys/fs/cgroup")) -> tuple[float, float]:
    """(available cores, one-minute load average). Idle capacity right now, not installed cores."""
    cap = usable_cores(psutil_mod, cgroup_root)
    load1 = os.getloadavg()[0] if hasattr(os, "getloadavg") else -1.0
    if cpu_mode == "total":
        return cap, load1
    percpu = psutil_mod.cpu_percent(interval=sample_seconds, percpu=True)
    idle = sum(max(0.0, 1.0 - float(p) / 100.0) for p in percpu)
    return min(idle, cap), load1


# --------------------------------------------------------------------------- checks
@dataclass
class Check:
    name: str
    ok: bool
    reason: str = ""  # short reason used in subjects: "insufficient RAM"
    detail: str = ""  # plain words with numbers
    fix: str = ""


@dataclass
class PreflightResult:
    ok: bool
    checks: list[Check] = field(default_factory=list)
    measured: dict = field(default_factory=dict)
    guard_active: bool = False

    @property
    def reason(self) -> str:
        bad = [c for c in self.checks if not c.ok]
        return "; ".join(dict.fromkeys(c.reason for c in bad)) if bad else ""

    @property
    def detail(self) -> str:
        return " ".join(c.detail for c in self.checks if not c.ok)


def check_gates(cfg: Config, *, psutil_mod=psutil, cgroup_root: Path = Path("/sys/fs/cgroup")) -> tuple[list[Check], dict]:
    r = cfg.resources
    ram = measure_ram_available(psutil_mod, cgroup_root)
    idle, load1 = measure_idle_cores(r.cpu_sample_seconds, r.cpu_mode, psutil_mod, cgroup_root)
    measured = {"ram_gb": round(gib(ram), 2), "idle_cores": round(idle, 2), "load1": round(load1, 2)}
    ram_ok = ram >= r.min_ram_gb * GIB
    cpu_ok = math.floor(idle + 1e-9) >= r.min_cpu_cores
    return [
        Check("ram", ram_ok, "" if ram_ok else "insufficient RAM",
              "" if ram_ok else f"Available RAM was {gib(ram):.1f} GB; {r.min_ram_gb:g} GB required."),
        Check("cpu", cpu_ok, "" if cpu_ok else "insufficient CPU",
              "" if cpu_ok else f"Available CPU was {idle:.1f} idle cores; {r.min_cpu_cores:g} required."),
    ], measured


def check_dependencies(cfg: Config, store: Store | None = None, *, need_embed: bool | None = None) -> list[Check]:
    out: list[Check] = []
    managed = cfg.llm.backend == "managed"
    if managed:
        try:
            resolve_server_cmd(cfg)
            out.append(Check("llama", True))
        except LlmStartError as e:
            out.append(Check("llama", False, "llama.cpp missing", str(e), "labdigest setup --only llama-cpp"))
        models = [("judge-model", cfg.llm.judge.gguf)]
        if (cfg.prefilter.enabled if need_embed is None else need_embed) and cfg.llm.embed.gguf:
            models.append(("embed-model", cfg.llm.embed.gguf))
        for step, rel in models:
            p = cfg.resolve(rel) if rel else None
            if not p or not p.exists():
                out.append(Check(step, False, "model file missing", f"Model file not found: {rel or '(not configured)'}.",
                                 f"labdigest setup --only {step}"))
                continue
            recorded = store.meta_get(f"model_size:{rel}") if store else ""
            if recorded and recorded.isdigit() and int(recorded) != p.stat().st_size:
                out.append(Check(step, False, "model file missing",
                                 f"Model file {p.name} has a different size than recorded at setup.",
                                 f"labdigest setup --only {step}"))
            else:
                out.append(Check(step, True))
    data = cfg.data_dir
    try:
        data.mkdir(parents=True, exist_ok=True)
        probe = data / ".write-test"
        probe.write_text("x")
        probe.unlink()
        free = gib(shutil.disk_usage(data).free)
        if free < cfg.resources.min_free_disk_gb:
            out.append(Check("disk", False, "disk space low", f"Only {free:.1f} GB free in the data folder; "
                                                              f"{cfg.resources.min_free_disk_gb:g} GB required."))
        else:
            out.append(Check("disk", True))
    except OSError as e:
        out.append(Check("disk", False, "data folder not writable", f"Cannot write to the data folder: {e}"))
    return out


def run_preflight(cfg: Config, store: Store | None = None, *, skip_gates: bool = False,
                  psutil_mod=psutil, cgroup_root: Path = Path("/sys/fs/cgroup")) -> PreflightResult:
    checks: list[Check] = []
    measured: dict = {}
    guard = cfg.guards_enforced and not skip_gates
    if guard:
        gate_checks, measured = check_gates(cfg, psutil_mod=psutil_mod, cgroup_root=cgroup_root)
        checks += gate_checks
    checks += check_dependencies(cfg, store)
    return PreflightResult(all(c.ok for c in checks), checks, measured, guard)


# --------------------------------------------------------------------------- retry loop
@dataclass
class Attempt:
    at: str
    ok: bool
    reason: str
    detail: str
    measured: dict


def _deadline(now: dt.datetime, hhmm: str) -> dt.datetime:
    h, m = map(int, hhmm.split(":"))
    d = now.replace(hour=h, minute=m, second=0, microsecond=0)
    return d if d > now else now  # already past: only the one mandatory retry


def preflight_with_retry(
    cfg: Config, store: Store | None, *, skip_gates: bool = False, no_retry: bool = False,
    clock: Callable[[], dt.datetime] | None = None, sleep: Callable[[float], None] = time.sleep,
    check: Callable[[], PreflightResult] | None = None,
) -> tuple[PreflightResult, list[Attempt]]:
    """Check; on failure wait `retry.interval_minutes` and check again until `retry.give_up_at`.

    Always makes at least one retry when retrying is on (server mode). Local mode never retries.
    """
    clock = clock or cfg.now_local
    check = check or (lambda: run_preflight(cfg, store, skip_gates=skip_gates))
    attempts: list[Attempt] = []
    start = clock()
    deadline = _deadline(start, cfg.retry.give_up_at)
    retry_on = cfg.retry_active and not no_retry
    retried = False
    while True:
        res = check()
        attempts.append(Attempt(clock().isoformat(timespec="seconds"), res.ok, res.reason, res.detail, dict(res.measured)))
        if res.ok or not retry_on:
            return res, attempts
        if retried and clock() >= deadline:
            return res, attempts
        sleep(cfg.retry.interval_minutes * 60)
        retried = True


def next_scheduled_run(cfg: Config, now: dt.datetime | None = None) -> str:
    now = now or cfg.now_local()
    h, m = map(int, cfg.schedule.time.split(":"))
    nxt = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if nxt <= now:
        nxt += dt.timedelta(days=1)
    return nxt.strftime("%Y-%m-%d %H:%M %Z").strip()


def build_failure_report(cfg: Config, reason: str, detail: str, attempts: list[Attempt],
                         log_tail: list[str], *, scheduled: bool) -> tuple[str, str]:
    """(subject, body) of the failure notice. Contains no secrets and no digest content."""
    today = cfg.now_local().date().isoformat()
    subject = f"Paper digest FAILED {today}: {reason}"[:200]
    lines = [reason[:200], "", detail or reason, "", "Attempts:"]
    for a in attempts:
        m = a.measured
        meas = (f"RAM {m.get('ram_gb', '?')} GB, idle cores {m.get('idle_cores', '?')}, load {m.get('load1', '?')}"
                if m else "no resource measurements (guard not active)")
        lines.append(f"- {a.at}: {'ok' if a.ok else 'FAILED: ' + a.reason}; {meas}")
    lines += ["", f"Host: {socket.gethostname()}", f"Config file: {cfg.config_path.name if cfg.config_path else '?'}", "",
              "Last log lines:", *(log_tail[-40:] or ["(none)"]), ""]
    if scheduled:
        lines.append(f"What happens next: the next scheduled run is {next_scheduled_run(cfg)}. The overlapping "
                     "fetch window will catch up the papers missed in the meantime.")
    else:
        lines.append("What happens next: nothing is scheduled on this machine. Run `labdigest run` again when ready; "
                     "the overlapping fetch window will catch up the papers missed in the meantime.")
    return subject, "\n".join(lines)


def record_model_sizes(cfg: Config, store: Store) -> None:
    for rel in (cfg.llm.judge.gguf, cfg.llm.embed.gguf):
        if rel:
            p = cfg.resolve(rel)
            if p.exists():
                store.meta_set(f"model_size:{rel}", str(p.stat().st_size))
