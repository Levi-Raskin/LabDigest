"""A desktop Mac that runs the nightly job itself: config.desktop.yaml, the launchd agent, the wrapper, the alert log tail."""
from __future__ import annotations

import os
import plistlib
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from labdigest import alert, doctor, ramguard
from labdigest import timer as tm
from labdigest.cli import app
from labdigest.config import load_config

ROOT = Path(__file__).resolve().parents[1]
ENV = {"OWNER_EMAIL": "o@example.org", "SMTP_USER": "l@example.org"}
runner = CliRunner()


# --------------------------------------------------------------------------- the desktop config
def test_desktop_config_has_no_guard_and_no_watchdog():
    cfg = load_config("config.desktop.yaml", root=ROOT, env=ENV)
    assert cfg.mode == "server" and cfg.guards_enforced is False and cfg.retry_active is False
    assert cfg.resources.enforce is False and cfg.resources.max_used_ram_gb == 0
    assert ramguard.armed_for(cfg) is False
    assert ramguard.describe(cfg) == "RAM watchdog: off (resources.enforce is false)."


def test_desktop_config_reads_feedback_over_imap_judges_eight_at_once_and_has_a_3am_schedule():
    cfg = load_config("config.desktop.yaml", root=ROOT, env=ENV)
    assert cfg.feedback.source == "imap" and cfg.email.heartbeat == "weekly"
    assert cfg.schedule.time == "03:00" and cfg.run.time_budget_until == "02:59"
    j = cfg.llm.judge
    assert j.parallel == 8 and j.ctx_size >= 8192  # eight slots, each with room for the prompt and the answer
    assert j.ctx_size * j.parallel > 16384 and j.gguf == "models/Inkling-2-Mini-IQ4_NL.gguf"
    assert cfg.llm.host == "127.0.0.1" and cfg.timezone == "America/Los_Angeles"


def test_a_run_started_at_3am_may_judge_until_2_59_the_next_morning():
    import datetime as dt

    from labdigest.runner import next_occurrence

    cfg = load_config("config.desktop.yaml", root=ROOT, env=ENV)
    for start in (dt.datetime(2026, 12, 4, 3, 0), dt.datetime(2026, 12, 4, 3, 40), dt.datetime(2026, 12, 4, 23, 59)):
        deadline = next_occurrence(start, cfg.run.time_budget_until)
        assert deadline == dt.datetime(2026, 12, 5, 2, 59)
        assert deadline - start <= dt.timedelta(hours=23, minutes=59)
    assert dt.datetime(2026, 12, 5, 2, 59) - dt.datetime(2026, 12, 4, 3, 0) == dt.timedelta(seconds=86340)


def test_doctor_does_not_say_server_mode_when_the_guard_is_simply_off(monkeypatch):
    monkeypatch.setattr(doctor, "measure_idle_cores", lambda *a, **k: (4.0, None))
    cfg = load_config("config.desktop.yaml", root=ROOT, env=ENV)
    detail = doctor.check_gates_item(cfg).detail
    assert "guard is OFF (resources.enforce is false)" in detail and "OFF in server mode" not in detail


# --------------------------------------------------------------------------- the launchd agent
@pytest.fixture
def mac_cfg(cfg):
    shutil.copytree(ROOT / "deploy", cfg.root / "deploy")
    cfg.schedule.time = "03:07"
    return cfg


def test_launchd_plan_is_a_valid_plist_with_the_schedule_and_the_config(mac_cfg, tmp_path):
    plan = tm.build_launchd_plan(mac_cfg, home=tmp_path)
    assert plan.kind == "launchd" and list(plan.units) == ["local.labdigest.nightly.plist"]
    text = plan.units["local.labdigest.nightly.plist"]
    assert "@" not in text.replace("@example", "")
    d = plistlib.loads(text.encode())
    root = str(mac_cfg.root)
    assert d["Label"] == "local.labdigest.nightly"
    assert d["ProgramArguments"] == ["/bin/bash", f"{root}/scripts/run_scheduled.sh"]
    assert d["WorkingDirectory"] == root
    assert d["StartCalendarInterval"] == {"Hour": 3, "Minute": 7}
    assert d["RunAtLoad"] is False
    assert d["EnvironmentVariables"]["LABDIGEST_CONFIG"] == "config.server.yaml"  # the fixture has no config file path: the default shows
    assert d["StandardOutPath"] == d["StandardErrorPath"] == f"{root}/data/logs/launchd.log"
    assert plan.target_dir == tmp_path / "Library" / "LaunchAgents"


def test_launchd_values_are_xml_escaped(mac_cfg, tmp_path):
    odd = tmp_path / "lab & <co>"
    shutil.copytree(mac_cfg.root / "deploy", odd / "deploy")
    mac_cfg.root = odd
    plan = tm.build_launchd_plan(mac_cfg, home=tmp_path)
    d = plistlib.loads(plan.units["local.labdigest.nightly.plist"].encode())
    assert d["WorkingDirectory"] == str(odd) and d["ProgramArguments"][1] == f"{odd}/scripts/run_scheduled.sh"


def test_launchd_commands_are_printed_quoted_and_never_run(mac_cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("no command may be run"))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("no command may be run"))
    plan = tm.build_launchd_plan(mac_cfg, home=tmp_path)
    text = tm.format_plan(plan)
    plist = tmp_path / "Library" / "LaunchAgents" / "local.labdigest.nightly.plist"
    assert f"launchctl bootstrap gui/$(id -u) {plist}" in text
    assert "mkdir -p" in text and "launchctl print gui/$(id -u)/local.labdigest.nightly" in text
    assert "launchctl kickstart -k" in text and "really sends mail" in text
    assert "pmset repeat wakeorpoweron" in text and "labdigest does not run sudo" in text
    assert "systemctl" not in text and "crontab" not in text
    assert not plan.target_dir.exists() and not (mac_cfg.root / "data" / "logs").exists()


def test_apply_writes_one_plist_and_creates_the_log_folder_only(mac_cfg, tmp_path):
    plan = tm.build_launchd_plan(mac_cfg, home=tmp_path)
    written = tm.apply_plan(plan)
    assert [p.name for p in written] == ["local.labdigest.nightly.plist"]
    assert sorted(p.name for p in plan.target_dir.iterdir()) == ["local.labdigest.nightly.plist"]
    assert (mac_cfg.root / "data" / "logs").is_dir()
    files, cmds = tm.removal_plan_launchd(home=tmp_path)
    assert files == written and cmds == ["launchctl bootout gui/$(id -u)/local.labdigest.nightly"]
    assert tm.removal_plan_launchd(home=tmp_path / "elsewhere")[0] == []


def test_target_choice():
    assert tm.resolve_target("auto", "darwin") == "launchd" and tm.resolve_target("auto", "linux") == "systemd"
    assert tm.resolve_target("systemd", "darwin") == "systemd" and tm.resolve_target("launchd", "linux") == "launchd"
    with pytest.raises(ValueError, match="--target must be one of"):
        tm.resolve_target("cron")


def test_the_systemd_plan_is_unchanged(mac_cfg, tmp_path):
    plan = tm.build_plan(mac_cfg, home=tmp_path)
    assert plan.kind == "systemd" and plan.make_dirs == [] and len(plan.units) == 3


# --------------------------------------------------------------------------- the command line
@pytest.fixture
def desk_repo(tmp_path, monkeypatch):
    shutil.copytree(ROOT / "deploy", tmp_path / "deploy")
    shutil.copy(ROOT / "config.desktop.yaml", tmp_path / "config.desktop.yaml")
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / "src" / "labdigest").mkdir(parents=True)  # find_repo_root() looks for both
    (tmp_path / ".env").write_text("OWNER_EMAIL=owner@example.org\nSMTP_USER=lab@example.org\nLABDIGEST_CONFIG=config.desktop.yaml\n")
    (tmp_path / ".env").chmod(0o600)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    return tmp_path


def invoke(*args, input=None):
    return runner.invoke(app, list(args), input=input, catch_exceptions=False)


def test_install_timer_launchd_prints_and_writes_nothing(desk_repo):
    r = invoke("install-timer", "--target", "launchd", "--print-only")
    assert r.exit_code == 0, r.output
    assert "<key>StartCalendarInterval</key>" in r.output and "launchctl bootstrap gui/$(id -u)" in r.output
    assert "config.desktop.yaml" in r.output and "Nothing was installed" in r.output
    assert not (desk_repo / "home").exists()  # nothing outside the repository (data/logs is the program's own log folder)


def test_install_timer_apply_for_launchd_is_refused_off_a_mac(desk_repo, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    r = invoke("install-timer", "--target", "launchd", "--apply")
    assert r.exit_code == 1 and "only makes sense on a Mac" in r.output and not (desk_repo / "home").exists()


def test_install_timer_apply_on_a_mac_asks_first_then_writes_one_file(desk_repo, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    no = invoke("install-timer", "--apply", input="n\n")  # auto picks launchd on darwin
    assert no.exit_code == 0 and "Nothing was written" in no.output and not (desk_repo / "home").exists()
    yes = invoke("install-timer", "--apply", input="y\n")
    plist = desk_repo / "home" / "Library" / "LaunchAgents" / "local.labdigest.nightly.plist"
    assert yes.exit_code == 0 and plist.exists() and (desk_repo / "data" / "logs").is_dir()
    assert "Wrote: local.labdigest.nightly.plist" in yes.output
    assert plistlib.loads(plist.read_bytes())["EnvironmentVariables"]["LABDIGEST_CONFIG"] == "config.desktop.yaml"
    gone = invoke("uninstall-timer", "--apply", input="y\n")
    assert "launchctl bootout" in gone.output and not plist.exists()


def test_install_timer_rejects_an_unknown_target(desk_repo):
    r = invoke("install-timer", "--target", "cron")
    assert r.exit_code == 1 and "--target must be one of auto, systemd, launchd" in r.output


def test_install_timer_systemd_target_still_works_anywhere(desk_repo):
    r = invoke("install-timer", "--target", "systemd", "--print-only")
    assert r.exit_code == 0 and "OnCalendar=*-*-* 03:00:00" in r.output and "crontab -e" in r.output


# --------------------------------------------------------------------------- the wrapper script
@pytest.fixture
def wrapper_repo(tmp_path):
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / "run_scheduled.sh", tmp_path / "scripts" / "run_scheduled.sh")
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    ld = tmp_path / ".venv" / "bin" / "labdigest"
    ld.write_text('#!/bin/bash\necho "$@" > "$(dirname "$0")/../../args.txt"\nexit "${FAKE_RC:-0}"\n')
    ld.chmod(0o755)
    (tmp_path / ".venv" / "bin" / "python").symlink_to(sys.executable)
    (tmp_path / "deploy").mkdir()
    (tmp_path / "deploy" / "alert.py").write_text(
        "import sys, pathlib\npathlib.Path(__file__).resolve().parents[1].joinpath('alert.txt').write_text(' '.join(sys.argv[1:]))\n")
    return tmp_path


def run_wrapper(repo, rc=0, **env):
    e = {**os.environ, "FAKE_RC": str(rc), "CAFFEINATE": str(repo / "nope")}
    e.pop("LABDIGEST_CONFIG", None)
    e.update(env)
    return subprocess.run(["bash", str(repo / "scripts" / "run_scheduled.sh")], capture_output=True, text=True, env=e, cwd="/")


def test_wrapper_runs_the_send_command_with_the_desktop_config_by_default(wrapper_repo):
    r = run_wrapper(wrapper_repo)
    assert r.returncode == 0, r.stderr
    assert (wrapper_repo / "args.txt").read_text().strip() == "--config config.desktop.yaml run --send"
    assert not (wrapper_repo / "alert.txt").exists()
    assert "nightly run starts" in r.stdout and "exit status 0" in r.stdout and (wrapper_repo / "data" / "logs").is_dir()


def test_wrapper_uses_the_config_launchd_hands_it(wrapper_repo):
    run_wrapper(wrapper_repo, LABDIGEST_CONFIG="config.other.yaml")
    assert (wrapper_repo / "args.txt").read_text().strip() == "--config config.other.yaml run --send"


def test_wrapper_sends_a_last_resort_alert_and_keeps_the_exit_status(wrapper_repo):
    r = run_wrapper(wrapper_repo, rc=3)
    assert r.returncode == 3
    sent = (wrapper_repo / "alert.txt").read_text()
    assert "--send" in sent and "--log-file data/logs/launchd.log" in sent and "exit status 3" in sent


def test_wrapper_runs_under_caffeinate_when_it_exists(wrapper_repo):
    fake = wrapper_repo / "caffeinate"
    fake.write_text('#!/bin/bash\necho "caffeinate $@" > "$(dirname "$0")/caff.txt"\nexec "${@:3}"\n')
    fake.chmod(0o755)
    r = run_wrapper(wrapper_repo, CAFFEINATE=str(fake))
    assert r.returncode == 0, r.stderr
    assert (wrapper_repo / "caff.txt").read_text().startswith("caffeinate -i -s .venv/bin/labdigest --config")
    assert (wrapper_repo / "args.txt").exists()


def test_wrapper_without_a_venv_says_how_to_fix_it(wrapper_repo):
    shutil.rmtree(wrapper_repo / ".venv")
    r = run_wrapper(wrapper_repo)
    assert r.returncode == 1 and "bash scripts/setup.sh" in r.stderr


def test_wrapper_is_posix_syntax_and_executable():
    path = ROOT / "scripts" / "run_scheduled.sh"
    assert path.stat().st_mode & stat.S_IXUSR
    assert subprocess.run(["bash", "--posix", "-n", str(path)]).returncode == 0
    body = "\n".join(ln for ln in path.read_text().splitlines() if not ln.lstrip().startswith("#"))
    assert "[[" not in body and "declare -A" not in body and ",," not in body  # bash 3.2 on macOS
    assert "--send" in body and "REALLY EMAILS" in path.read_text()


# --------------------------------------------------------------------------- the standalone alert, now with a log tail
def test_alert_can_include_the_end_of_a_log_file_instead_of_the_journal(tmp_path, capsys):
    (tmp_path / "data" / "logs").mkdir(parents=True)
    (tmp_path / "data" / "logs" / "launchd.log").write_text("\n".join(f"line {i}" for i in range(100)))
    rc = alert.main(["--root", str(tmp_path), "--log-file", "data/logs/launchd.log", "--reason", "boom"])
    assert rc == 0
    out = next((tmp_path / "data" / "outbox").glob("ALERT-*.txt")).read_text()
    assert "line 99" in out and "line 60" in out and "line 10\n" not in out and "journal" not in out.lower()
    assert "Last lines of data/logs/launchd.log" in out


def test_alert_log_tail_survives_a_missing_file(tmp_path):
    assert alert.file_tail(tmp_path / "nope.log") == "(the log file could not be read)"
    (tmp_path / "empty.log").write_text("")
    assert alert.file_tail(tmp_path / "empty.log") == "(the log file is empty)"


# --------------------------------------------------------------------------- the two hand-run wrapper scripts honour .env's LABDIGEST_CONFIG
@pytest.mark.parametrize("script,command", [("run_nightly.sh", "run"), ("smoke_test.sh", "smoke-test")])
def test_hand_run_scripts_leave_the_config_to_labdigest_unless_the_shell_sets_it(tmp_path, script, command):
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / script, tmp_path / "scripts" / script)
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    ld = tmp_path / ".venv" / "bin" / "labdigest"
    ld.write_text('#!/bin/bash\necho "$@" > "$(dirname "$0")/../../args.txt"\n')
    ld.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k != "LABDIGEST_CONFIG"}
    subprocess.run(["bash", str(tmp_path / "scripts" / script), "--skip-gates"], env=env, check=True)
    # nothing forced: labdigest reads LABDIGEST_CONFIG from .env, else config.local.yaml
    assert (tmp_path / "args.txt").read_text().strip() == f"{command} --skip-gates"
    subprocess.run(["bash", str(tmp_path / "scripts" / script)], env={**env, "LABDIGEST_CONFIG": "config.x.yaml"}, check=True)
    assert (tmp_path / "args.txt").read_text().strip() == f"--config config.x.yaml {command}"
