"""Resource guard acceptance tests: mocked psutil and a fake clock. No real memory is measured."""
import datetime as dt
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from labdigest.alert import deliver_alert
from labdigest.preflight import (Attempt, PreflightResult, Check, build_failure_report, check_gates,
                                 preflight_with_retry, run_preflight)

GB = 1024**3


class FakePsutil:
    def __init__(self, ram_gb=64.0, idle=8.0, cores=8):
        self.ram_gb, self.idle, self.cores = ram_gb, idle, cores

    def virtual_memory(self):
        return SimpleNamespace(available=int(self.ram_gb * GB))

    def cpu_count(self, logical=True):
        return self.cores

    def cpu_percent(self, interval=None, percpu=False):
        busy_total = self.cores - self.idle  # spread the busy capacity evenly
        return [100.0 * busy_total / self.cores] * self.cores


@pytest.fixture(autouse=True)
def many_cores(monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(64)), raising=False)


@pytest.fixture
def server_cfg(cfg):
    cfg.mode = "server"
    cfg.resources.enforce = True
    cfg.resources.min_ram_gb = 50
    cfg.resources.min_cpu_cores = 5
    cfg.retry.enabled = True
    return cfg


def gates(cfg, **kw):
    checks, measured = check_gates(cfg, psutil_mod=FakePsutil(**kw), cgroup_root=Path("/nonexistent"))
    return {c.name: c for c in checks}, measured


def test_ram_49_9_fails_and_50_passes(server_cfg):
    assert not gates(server_cfg, ram_gb=49.9)[0]["ram"].ok
    assert gates(server_cfg, ram_gb=50.0)[0]["ram"].ok


def test_ram_message_names_numbers(server_cfg):
    c = gates(server_cfg, ram_gb=31.2)[0]["ram"]
    assert c.reason == "insufficient RAM"
    assert "31.2 GB" in c.detail and "50 GB required" in c.detail


def test_cpu_4_9_idle_cores_fails_and_5_passes(server_cfg):
    assert not gates(server_cfg, idle=4.9)[0]["cpu"].ok
    assert gates(server_cfg, idle=5.0)[0]["cpu"].ok


def test_local_mode_has_no_memory_guard(cfg):
    cfg.resources.enforce = True  # even if someone sets it, local mode never runs the guard
    res = run_preflight(cfg, None)
    assert not res.guard_active
    assert res.measured == {}
    assert all(c.name not in ("ram", "cpu") for c in res.checks)


def test_skip_gates_flag_overrides_the_server_guard(server_cfg, monkeypatch):
    monkeypatch.setattr("labdigest.preflight.check_gates", lambda *a, **k: pytest.fail("guard ran"))
    res = run_preflight(server_cfg, None, skip_gates=True)
    assert not res.guard_active


def test_missing_model_file_fails_preflight_with_reason(cfg):
    (cfg.root / cfg.llm.judge.gguf).unlink()
    res = run_preflight(cfg, None)
    assert not res.ok and "model file missing" in res.reason


class FakeClock:
    def __init__(self, start):
        self.t = start
        self.sleeps = []

    def now(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += dt.timedelta(seconds=s)


def start_at(h, m=0):
    return dt.datetime(2026, 12, 3, h, m, tzinfo=dt.timezone.utc)


def fail(reason="insufficient RAM", detail="Available RAM was 31.2 GB; 50 GB required."):
    return PreflightResult(False, [Check("ram", False, reason, detail)], {"ram_gb": 31.2, "idle_cores": 6.0, "load1": 0.5})


def ok():
    return PreflightResult(True, [Check("ram", True)], {"ram_gb": 64.0, "idle_cores": 8.0, "load1": 0.1})


def test_first_failure_then_pass_lets_the_run_proceed(server_cfg):
    clock = FakeClock(start_at(3))
    results = iter([fail(), ok()])
    res, attempts = preflight_with_retry(server_cfg, None, clock=clock.now, sleep=clock.sleep, check=lambda: next(results))
    assert res.ok and len(attempts) == 2 and not attempts[0].ok and attempts[1].ok
    assert clock.sleeps == [server_cfg.retry.interval_minutes * 60]


def test_retries_until_give_up_time_then_stops(server_cfg):
    clock = FakeClock(start_at(3))
    n = {"n": 0}

    def always_fail():
        n["n"] += 1
        return fail()

    res, attempts = preflight_with_retry(server_cfg, None, clock=clock.now, sleep=clock.sleep, check=always_fail)
    assert not res.ok
    assert clock.t >= start_at(6) and clock.t < start_at(7)
    assert len(attempts) == n["n"] >= 7  # 03:00, 03:30, ... 06:00


def test_at_least_one_retry_even_when_started_after_give_up(server_cfg):
    clock = FakeClock(start_at(7))
    res, attempts = preflight_with_retry(server_cfg, None, clock=clock.now, sleep=clock.sleep, check=lambda: fail())
    assert len(attempts) == 2 and len(clock.sleeps) == 1


def test_no_retry_in_local_mode_or_with_flag(cfg):
    clock = FakeClock(start_at(3))
    res, attempts = preflight_with_retry(cfg, None, clock=clock.now, sleep=clock.sleep, check=lambda: fail())
    assert len(attempts) == 1 and clock.sleeps == []  # local mode: retry is off
    cfg.mode, cfg.resources.enforce, cfg.retry.enabled = "server", True, True
    res, attempts = preflight_with_retry(cfg, None, no_retry=True, clock=clock.now, sleep=clock.sleep, check=lambda: fail())
    assert len(attempts) == 1  # server mode, but --no-retry


def test_failure_report_lists_every_attempt_and_names_the_reason(server_cfg):
    attempts = [Attempt(f"2026-12-03T0{h}:00:00", False, "insufficient RAM", "", {"ram_gb": 31.2, "idle_cores": 6.0, "load1": 0.5})
                for h in (3, 4, 5)]
    subject, body = build_failure_report(server_cfg, "insufficient RAM", "Available RAM was 31.2 GB; 50 GB required.",
                                         attempts, ["log line 1", "log line 2"], scheduled=True)
    assert subject.startswith("Paper digest FAILED ") and subject.endswith("insufficient RAM")
    assert "Available RAM was 31.2 GB; 50 GB required." in body
    assert body.count("RAM 31.2 GB, idle cores 6.0, load 0.5") == 3
    assert "log line 2" in body and "next scheduled run" in body and "catch up" in body


def test_alert_is_a_file_unless_send_is_passed(tmp_path, env):
    where = deliver_alert("subject", "body", env=env, data_dir=tmp_path, send=False)
    assert Path(where).exists() and "outbox" in where
    assert "DRY RUN" in Path(where).read_text()


def test_alert_smtp_failure_writes_alert_file_without_secrets(tmp_path, env):
    env = {**env, "SMTP_PASSWORD": "pw-secret-VALUE-1234"}
    where = deliver_alert("s", "body mentions pw-secret-VALUE-1234", env=env, data_dir=tmp_path, send=True,
                          host="127.0.0.1", port=1)  # nothing listens there
    p = Path(where)
    assert p.name.startswith("ALERT-") and p.parent == tmp_path
    assert "pw-secret-VALUE-1234" not in p.read_text()


def test_alert_refuses_recipient_outside_allowlist(tmp_path, env):
    env = {**env, "ADMIN_EMAIL": "stranger@example.net"}
    where = deliver_alert("s", "b", env=env, data_dir=tmp_path, send=True, host="127.0.0.1", port=1)
    assert "not an allowed recipient" in Path(where).read_text()
