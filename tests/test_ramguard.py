"""The server-only RAM watchdog: never armed locally, kills the run (and llama.cpp) above the limit on the server.

Nothing here allocates real memory. Unit tests inject the measurement; two tests start a throwaway subprocess
with a tiny limit to prove the kill really happens, and that it takes the model server down with it.
"""
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from labdigest import ramguard
from labdigest.cli import app
from labdigest.config import ResourcesCfg, load_config
from labdigest.ramguard import Breach, RamWatchdog
from labdigest.util import GIB
from tests.test_cli import repo, seed_papers  # noqa: F401  (the `repo` fixture builds a throwaway project)

ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()
posix_only = pytest.mark.skipif(os.name != "posix", reason="process groups and SIGKILL are POSIX")


# --------------------------------------------------------------------------- config
def test_defaults_are_100_gb_process_scope_every_5_seconds():
    r = ResourcesCfg()
    assert (r.max_used_ram_gb, r.ram_scope, r.ram_check_seconds) == (100, "process", 5)


@pytest.mark.parametrize("bad", [{"max_used_ram_gb": -1}, {"ram_scope": "bogus"}, {"ram_check_seconds": 0}])
def test_bad_values_are_rejected(bad):
    with pytest.raises(ValidationError):
        ResourcesCfg(**bad)


@pytest.mark.parametrize("name,limit", [("config.local.yaml", None), ("config.server.yaml", 100)])
def test_shipped_configs(name, limit):
    cfg = load_config(name, root=ROOT, env={"OWNER_EMAIL": "o@example.org", "SMTP_USER": "l@example.org"})
    assert ramguard.armed_for(cfg) is (limit is not None)
    if limit:
        assert cfg.resources.max_used_ram_gb == limit and cfg.resources.ram_scope == "process"


# --------------------------------------------------------------------------- measuring
class FakeProc:
    def __init__(self, rss=None, children=(), err=None):
        self._rss, self._children, self._err = rss, list(children), err

    def memory_info(self):
        if self._err:
            raise self._err
        return SimpleNamespace(rss=self._rss)

    def children(self, recursive=False):
        return self._children


def fake_psutil(me):
    return SimpleNamespace(Process=lambda: me, Error=psutil.Error,
                           virtual_memory=lambda: SimpleNamespace(used=7 * GIB, available=1))


def test_process_tree_adds_up_labdigest_and_every_child_and_skips_ones_that_vanish():
    me = FakeProc(1 * GIB, [FakeProc(2 * GIB), FakeProc(err=psutil.NoSuchProcess(1)), FakeProc(3 * GIB)])
    assert ramguard.measure_process_tree(fake_psutil(me)) == 6 * GIB


def test_system_scope_reads_used_memory():
    assert ramguard.measure_system_used(fake_psutil(FakeProc(0))) == 7 * GIB


def test_real_measurement_is_at_least_this_process():
    assert ramguard.measure_process_tree() >= psutil.Process().memory_info().rss * 0.5


# --------------------------------------------------------------------------- the check itself
def watchdog(used, limit_gb=100, **kw):
    seen = []
    wd = RamWatchdog(int(limit_gb * GIB), measure=lambda: used() if callable(used) else used, on_breach=seen.append, **kw)
    return wd, seen


def test_at_or_under_the_limit_is_fine_and_the_peak_is_remembered():
    wd, seen = watchdog(100 * GIB)  # exactly the limit is not "exceeds"
    assert wd.check_once() is None and seen == [] and wd.peak_bytes == 100 * GIB


def test_one_byte_over_triggers_once_with_the_numbers():
    wd, seen = watchdog(100 * GIB + 1)
    b = wd.check_once()
    assert b is not None and seen == [b] and (b.used_bytes, b.limit_bytes, b.scope) == (100 * GIB + 1, 100 * GIB, "process")
    assert "100.0 GB" in b.message and "100 GB limit" in b.message and "--skip-gates" in b.message and "max_used_ram_gb" in b.message


def test_message_says_which_scope_was_measured():
    assert "model servers it started" in Breach(2, 1, "process").message
    assert "whole machine" in Breach(2, 1, "system").message


def wait_for(cond, seconds=3.0):
    end = time.time() + seconds
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_the_thread_catches_a_rise_and_then_stops_by_itself():
    readings = iter([1 * GIB, 2 * GIB, 101 * GIB])
    wd, seen = watchdog(lambda: next(readings), interval=0.01)
    wd.start()
    assert wait_for(lambda: seen) and seen[0].used_bytes == 101 * GIB
    assert wait_for(lambda: not wd.running)


def test_a_failed_measurement_does_not_end_the_watchdog_or_the_run():
    steps = iter(["boom", 1 * GIB, 101 * GIB])

    def measure():
        v = next(steps)
        if v == "boom":
            raise psutil.NoSuchProcess(1)
        return v
    wd, seen = watchdog(measure, interval=0.01)
    wd.start()
    assert wait_for(lambda: seen)


def test_stop_ends_the_thread_quickly():
    wd, _ = watchdog(1, interval=30)
    wd.start()
    assert wd.running
    t0 = time.time()
    wd.stop()
    assert not wd.running and time.time() - t0 < 5


# --------------------------------------------------------------------------- arming: server mode only
@pytest.fixture
def server_cfg(cfg):
    cfg.mode = "server"
    cfg.resources.enforce = True
    return cfg


def test_local_mode_never_arms_even_if_the_limit_is_set(cfg):
    cfg.resources.enforce = True  # the flag alone changes nothing in local mode
    assert cfg.mode == "local" and ramguard.arm(cfg) is None and ramguard.current() is None
    assert not any(t.name == "labdigest-ram-watchdog" for t in threading.enumerate())


def test_server_mode_arms_one_watchdog_and_disarm_stops_it(server_cfg):
    wd = ramguard.arm(server_cfg)
    assert wd is not None and wd.running and ramguard.current() is wd
    assert wd.limit_bytes == 100 * GIB and wd.scope == "process" and wd.interval == 5
    wd2 = ramguard.arm(server_cfg)  # re-arming replaces it: never two threads
    assert not wd.running and wd2.running and sum(t.name == "labdigest-ram-watchdog" for t in threading.enumerate()) == 1
    ramguard.disarm()
    assert not wd2.running and ramguard.current() is None


def test_skip_gates_zero_limit_and_enforce_false_all_leave_it_off(server_cfg):
    assert ramguard.arm(server_cfg, skip_gates=True) is None
    server_cfg.resources.max_used_ram_gb = 0
    assert ramguard.arm(server_cfg) is None
    server_cfg.resources.max_used_ram_gb = 100
    server_cfg.resources.enforce = False
    assert ramguard.arm(server_cfg) is None and ramguard.current() is None


def test_the_limit_is_in_gib_like_every_other_gate(server_cfg):
    server_cfg.resources.max_used_ram_gb = 1.5
    assert ramguard.arm(server_cfg).limit_bytes == int(1.5 * 1024**3)


# --------------------------------------------------------------------------- describe / last_kill
def test_describe_for_every_state(cfg):
    assert ramguard.describe(cfg) == "RAM watchdog: off in local mode."
    cfg.mode = "server"
    assert "resources.enforce is false" in ramguard.describe(cfg)
    cfg.resources.enforce = True
    d = ramguard.describe(cfg)
    assert "ends the run above 100 GB" in d and "labdigest and its model servers" in d and "GB in use right now" in d
    assert "--skip-gates" in ramguard.describe(cfg, skip_gates=True)
    cfg.resources.max_used_ram_gb = 0
    assert "max_used_ram_gb is 0" in ramguard.describe(cfg)
    cfg.resources.max_used_ram_gb, cfg.resources.ram_scope = 100, "system"
    assert "the whole machine" in ramguard.describe(cfg)


def test_last_kill_reads_the_newest_line(cfg):
    assert ramguard.last_kill(cfg) == ""
    cfg.data_dir.mkdir(parents=True)
    (cfg.data_dir / ramguard.RECORD_NAME).write_text("2026-12-01T03:10:00+00:00  first\n\n2026-12-02T03:10:00+00:00  second\n")
    assert ramguard.last_kill(cfg).endswith("second")


# --------------------------------------------------------------------------- the kill itself, for real, in a throwaway process
def run_script(code: str, *args: str, timeout=60):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    return subprocess.run([sys.executable, "-I", "-c", textwrap.dedent(code), *args], capture_output=True, text=True,
                          timeout=timeout, env={k: v for k, v in env.items() if k != "PYTHONHOME"})


def gone(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


@posix_only
def test_over_the_limit_kills_the_children_then_the_process_itself(tmp_path):
    rec = tmp_path / "rec.txt"
    r = run_script("""
        import subprocess, sys, time
        sys.path.insert(0, sys.argv[1])
        from pathlib import Path
        from labdigest import ramguard
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)  # like llama.cpp
        print(child.pid, flush=True)
        ramguard.RamWatchdog(1, scope="process", interval=0.1, record=Path(sys.argv[2])).start()
        time.sleep(60)
        print("SURVIVED", flush=True)
    """, str(ROOT / "src"), str(rec))
    assert r.returncode == -9, (r.returncode, r.stdout, r.stderr)  # ended by SIGKILL
    assert "SURVIVED" not in r.stdout
    child_pid = int(r.stdout.split()[0])
    assert wait_for(lambda: gone(child_pid), 5), "the model server child must not outlive the run"
    text = rec.read_text()
    assert "RAM guard" in text and "over the" in text and "--skip-gates" in text


@posix_only
def test_under_the_limit_nothing_is_killed(tmp_path):
    r = run_script("""
        import sys, time
        sys.path.insert(0, sys.argv[1])
        from labdigest import ramguard
        wd = ramguard.RamWatchdog(10**13, interval=0.05).start()
        time.sleep(0.5)
        wd.stop()
        print("FINE", flush=True)
    """, str(ROOT / "src"))
    assert r.returncode == 0 and "FINE" in r.stdout


# --------------------------------------------------------------------------- inside the real command line
def write_server_config(repo, **resources):
    c = yaml.safe_load((ROOT / "config.server.yaml").read_text())
    loc = yaml.safe_load((repo / "config.local.yaml").read_text())
    c["llm"]["server_cmd"], c["llm"]["judge"]["gguf"] = loc["llm"]["server_cmd"], loc["llm"]["judge"]["gguf"]
    c["llm"]["start_timeout_seconds"] = 30
    c["timezone"] = "America/Los_Angeles"
    c["resources"].update({"min_ram_gb": 0, "min_cpu_cores": 0, "cpu_sample_seconds": 0.1, "min_free_disk_gb": 0}, **resources)
    c["retry"] = {"enabled": False}
    (repo / "config.server.yaml").write_text(yaml.safe_dump(c))
    return "config.server.yaml"


def test_commands_in_server_mode_arm_it_and_local_commands_do_not(repo):
    cfgname = write_server_config(repo)
    assert runner.invoke(app, ["status", "--config", cfgname]).exit_code == 0
    assert ramguard.current() is not None and ramguard.current().running
    ramguard.disarm()
    assert runner.invoke(app, ["status", "--config", "config.local.yaml"]).exit_code == 0
    assert ramguard.current() is None


def test_skip_gates_leaves_it_unarmed_and_preflight_says_so(repo):
    cfgname = write_server_config(repo)
    r = runner.invoke(app, ["preflight", "--config", cfgname, "--skip-gates"])
    assert r.exit_code == 0 and "RAM watchdog: not armed (--skip-gates)" in r.output and ramguard.current() is None


def test_preflight_and_doctor_describe_the_watchdog(repo):
    cfgname = write_server_config(repo)
    assert "ends the run above 100 GB" in runner.invoke(app, ["doctor", "--only", "gates", "--config", cfgname]).output
    assert "RAM watchdog: off in local mode." in runner.invoke(app, ["doctor", "--only", "gates", "--config", "config.local.yaml"]).output
    assert "RAM watchdog: off in local mode." in runner.invoke(app, ["preflight", "--config", "config.local.yaml"]).output


@pytest.mark.parametrize("cmd", ["doctor", "benchmark", "judge", "add-user", "bootstrap", "calibrate", "preview", "rescore",
                                 "run", "smoke-test", "preflight"])
def test_every_command_that_can_load_the_model_has_the_override_flag(cmd):
    assert "--skip-gates" in runner.invoke(app, [cmd, "--help"]).output


def test_status_reports_the_last_time_the_guard_ended_a_run(repo):
    (repo / "data").mkdir(exist_ok=True)
    (repo / "data" / ramguard.RECORD_NAME).write_text("2026-12-02T03:10:00+00:00  RAM guard: 123.4 GB over the 100 GB limit\n")
    out = runner.invoke(app, ["status", "--config", "config.local.yaml"]).output
    assert "Last time the RAM guard ended a run" in out and "123.4 GB" in out


@posix_only
def test_a_real_command_over_the_limit_dies_and_takes_the_model_server_with_it(repo):
    """Server config with a 100 KB limit and the fake llama server: `smoke-test --offline` must be killed, not finish."""
    cfgname = write_server_config(repo, max_used_ram_gb=0.0001, ram_check_seconds=0.2)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    r = subprocess.run([sys.executable, "-m", "labdigest", "--config", cfgname, "smoke-test", "--offline"], cwd=repo,
                       capture_output=True, text=True, timeout=180, env=env)
    assert r.returncode == -9, (r.returncode, r.stdout[-400:], r.stderr[-400:])
    assert "SMOKE TEST PASSED" not in r.stdout
    rec = (repo / "data" / ramguard.RECORD_NAME).read_text()
    assert "RAM guard" in rec and "GB limit" in rec

    def leftovers():
        return [p.pid for p in psutil.process_iter(["cmdline"]) if str(repo) in " ".join(p.info["cmdline"] or []) and not gone(p.pid)]
    assert wait_for(lambda: not leftovers(), 5), f"model server processes left behind: {leftovers()}"
    # and the next command still works, and reports it
    out = runner.invoke(app, ["status", "--config", "config.local.yaml"]).output
    assert "Last time the RAM guard ended a run" in out
