"""The command line: friendly errors, dry-run default, --config/--verbose placement, print-only scheduler."""
import os
import re
import shutil
import sys
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from labdigest import cli
from labdigest.cli import app, friendly_error

ROOT = Path(__file__).resolve().parents[1]
FAKE = ROOT / "tests" / "fake_llama_server.py"
runner = CliRunner()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A tiny copy of the project: real config + templates + steps + deploy, the fake llama server and a profile."""
    for d in ("templates", "setup_steps", "deploy"):
        shutil.copytree(ROOT / d, tmp_path / d)
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / "src" / "labdigest").mkdir(parents=True)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "fake.gguf").write_bytes(b"GGUF-fake")
    c = yaml.safe_load((ROOT / "config.local.yaml").read_text())
    c["llm"]["server_cmd"] = [sys.executable, str(FAKE)]
    c["llm"]["judge"]["gguf"] = "models/fake.gguf"
    c["llm"]["start_timeout_seconds"] = 30
    c["timezone"] = "America/Los_Angeles"
    (tmp_path / "config.local.yaml").write_text(yaml.safe_dump(c))
    (tmp_path / ".env").write_text("OWNER_EMAIL=owner@example.org\nSMTP_USER=lab@example.org\nSMTP_PASSWORD=pw-secret-VALUE-1234\n"
                                   "FEEDBACK_SECRET=fb-secret-HMAC-9999\nOPENALEX_API_KEY=oa-secret-KEY-5678\n")
    (tmp_path / ".env").chmod(0o600)
    pdir = tmp_path / "profiles" / "demo"
    pdir.mkdir(parents=True)
    shutil.copy(ROOT / "profiles" / "example" / "profile.yaml", pdir / "profile.yaml")
    shutil.copy(ROOT / "profiles" / "example" / "interests.md", pdir / "interests.md")
    prof = yaml.safe_load((pdir / "profile.yaml").read_text())
    prof.update(name="demo", enabled=True, threshold=7)
    (pdir / "profile.yaml").write_text(yaml.safe_dump(prof))
    monkeypatch.setenv("LABDIGEST_HOME", str(tmp_path))
    monkeypatch.setenv("FAKE_LLAMA_KEYWORDS", "coalescent,polymorphism")
    for k in ("OWNER_EMAIL", "SMTP_USER", "SMTP_PASSWORD", "LABDIGEST_CONFIG"):
        monkeypatch.delenv(k, raising=False)
    cli._VERBOSE["on"] = False
    return tmp_path


def invoke(*args, input=None):
    return runner.invoke(app, list(args), input=input, catch_exceptions=False)


def seed_papers(repo):
    import datetime as dt

    from labdigest.config import load_config
    from labdigest.sample import sample_papers
    from labdigest.store import Store

    cfg = load_config(root=repo)
    with Store(cfg.db_path) as s:
        for p in sample_papers():
            s.upsert_paper(p.model_copy(update={"published_at": dt.date.today().isoformat()}))


def test_help_lists_every_command_in_the_spec():
    out = invoke("--help").output
    for cmd in ("setup", "doctor", "preflight", "smoke-test", "benchmark", "run", "fetch", "judge", "digest", "add-user", "bootstrap",
                "calibrate", "preview", "profile", "resolve-journals", "suggest-journals", "rescore", "feedback", "suggest-edits",
                "status", "install-timer", "uninstall-timer", "alert"):
        assert cmd in out, cmd


def test_version_flag():
    assert invoke("--version").output.strip() == "labdigest 0.1.0"


def test_config_and_verbose_work_before_and_after_the_command(repo):
    a = invoke("--config", "config.local.yaml", "status")
    b = invoke("status", "--config", "config.local.yaml")
    assert a.exit_code == b.exit_code == 0 and "labdigest status" in a.output and "labdigest status" in b.output


def test_missing_config_is_a_one_line_error_not_a_traceback(repo):
    r = runner.invoke(app, ["status", "--config", "nope.yaml"])
    assert r.exit_code == 1 and "config file not found" in r.output and "Traceback" not in r.output


def test_verbose_shows_the_traceback(repo):
    with pytest.raises(FileNotFoundError):
        runner.invoke(app, ["status", "--config", "nope.yaml", "--verbose"], catch_exceptions=False)


def test_send_and_dry_run_together_are_refused(repo):
    r = runner.invoke(app, ["run", "--send", "--dry-run"])
    assert r.exit_code == 1 and "contradict" in r.output


def test_run_is_a_dry_run_by_default_and_sends_nothing(repo, monkeypatch):
    seed_papers(repo)
    import labdigest.mailer as mailer

    monkeypatch.setattr(mailer, "smtp_connect", lambda c: pytest.fail("a dry run must never open an SMTP connection"))
    r = invoke("run", "--no-fetch")
    assert r.exit_code == 0 and "DRY RUN: nothing was emailed" in r.output
    assert "demo: dry-run" in r.output
    outbox = list((repo / "data" / "outbox").glob("*-demo.html"))
    assert len(outbox) == 1
    for secret in ("pw-secret-VALUE-1234", "fb-secret-HMAC-9999", "oa-secret-KEY-5678"):
        assert secret not in r.output


def test_run_max_papers_limits_how_many_papers_are_judged(repo):
    seed_papers(repo)
    first = invoke("run", "--no-fetch", "--max-papers", "1")
    assert first.exit_code == 0 and "Judged: 1 paper(s)" in first.output
    rest = invoke("run", "--no-fetch")  # the one judged already is kept; only the others are judged now
    assert "Judged: 1 paper(s)" not in rest.output and "Judged:" in rest.output
    assert "--max-papers" in invoke("run", "--help").output


def test_run_send_uses_smtp_only_to_the_owner(repo, monkeypatch):
    seed_papers(repo)
    sent = []

    class Conn:
        def send_message(self, msg, to_addrs):
            sent.append(list(to_addrs))

        def quit(self):
            pass
    import labdigest.mailer as mailer

    monkeypatch.setattr(mailer, "smtp_connect", lambda c: Conn())
    r = invoke("run", "--no-fetch", "--send")
    assert r.exit_code == 0 and "SEND mode" in r.output and "demo: sent" in r.output
    assert sent == [["owner@example.org"]]
    assert "owner@example.org" not in r.output


def test_unknown_profile_names_the_known_ones(repo):
    r = runner.invoke(app, ["digest", "--profile", "ghost"])
    assert r.exit_code == 1 and "no enabled profile called 'ghost'" in r.output and "demo" in r.output


def test_digest_is_a_dry_run_unless_send(repo):
    seed_papers(repo)
    invoke("run", "--no-fetch")
    r = invoke("digest")
    assert "Dry run: nothing was emailed" in r.output


def test_profile_commands(repo):
    assert "demo" in invoke("profile", "list").output
    assert "OK" in invoke("profile", "validate").output
    assert "disabled" in invoke("profile", "disable", "demo").output
    assert "enabled" in invoke("profile", "enable", "demo").output
    assert yaml.safe_load((repo / "profiles" / "demo" / "profile.yaml").read_text())["email"] == "${OWNER_EMAIL}"


def test_enable_refuses_an_invalid_profile(repo):
    f = repo / "profiles" / "demo" / "profile.yaml"
    prof = yaml.safe_load(f.read_text())
    prof["literatures"][0]["arxiv_categories"] = ["not.a.category"]
    f.write_text(yaml.safe_dump(prof))
    r = runner.invoke(app, ["profile", "enable", "demo"])
    assert r.exit_code == 1 and "unknown arXiv category" in r.output


def test_setup_list_show_and_markdown(repo):
    assert "[ ] to do" in invoke("setup", "--list").output
    assert "Install llama.cpp" in invoke("setup", "--show", "llama-cpp").output
    assert "#### `mail-account`" in invoke("setup", "--markdown").output
    r = runner.invoke(app, ["setup", "--show", "nope"])
    assert r.exit_code == 1 and "no setup step called 'nope'" in r.output


def test_doctor_quick_exit_code_follows_the_results(repo):
    ok = invoke("doctor", "--only", "disk")
    assert ok.exit_code == 0 and "All checks passed" in ok.output
    (repo / "models" / "fake.gguf").unlink()
    r = runner.invoke(app, ["doctor", "--only", "judge-model", "--quick"])
    assert r.exit_code == 1 and "labdigest setup --only judge-model" in r.output


def test_smoke_test_offline_via_cli(repo):
    r = invoke("smoke-test", "--offline")
    assert r.exit_code == 0 and "SMOKE TEST PASSED" in r.output


def test_feedback_simulate_then_poll(repo):
    seed_papers(repo)
    invoke("run", "--no-fetch")
    assert "Wrote data/inbox/" in invoke("feedback", "simulate", "--digest", "1", "--item", "1", "--rating", "+").output
    assert "1 rating(s) recorded" in invoke("feedback", "poll").output


def test_install_timer_prints_by_default_and_writes_nothing(repo, tmp_path, monkeypatch):
    home = tmp_path / "fakehome"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    r = invoke("install-timer")
    assert "Nothing was installed" in r.output and "systemctl --user enable --now labdigest.timer" in r.output
    assert list(home.iterdir()) == []
    r2 = invoke("install-timer", "--print-only")
    assert "Nothing was installed" in r2.output


def test_install_timer_apply_asks_first(repo, tmp_path, monkeypatch):
    if not sys.platform.startswith("linux"):
        pytest.skip("--apply is Linux only")
    home = tmp_path / "fakehome"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    r = invoke("install-timer", "--apply", input="n\n")
    assert "Nothing was written" in r.output and not (home / ".config").exists()
    r = invoke("install-timer", "--apply", input="y\n")
    assert (home / ".config" / "systemd" / "user" / "labdigest.timer").exists()


def test_alert_writes_a_file_unless_send(repo):
    r = invoke("alert", "--reason", "test")
    assert "written to" in r.output and "nothing emailed" in r.output
    assert list((repo / "data" / "outbox").glob("ALERT-*.txt"))


def test_status_works_with_no_profiles_and_no_runs(repo):
    shutil.rmtree(repo / "profiles")
    out = invoke("status").output
    assert "add-user" in out and "none yet" in out


def test_bootstrap_needs_an_openalex_key(repo):
    (repo / ".env").write_text("OWNER_EMAIL=owner@example.org\n")
    r = runner.invoke(app, ["bootstrap", "--profile", "fiona", "--orcid", "0000-0001-2345-6789"])
    assert r.exit_code == 1 and "labdigest setup --only openalex-key" in r.output


def test_bad_orcid_and_email_are_rejected_with_a_sentence(repo):
    r = runner.invoke(app, ["bootstrap", "--profile", "fiona", "--orcid", "12345"])
    assert r.exit_code == 1 and "four groups of four digits" in r.output
    r = runner.invoke(app, ["add-user", "--name", "Fiona", "--email", "nope"])
    assert r.exit_code == 1 and "email address" in r.output


def test_bootstrap_name_search_requires_pick(repo, monkeypatch):
    from tests.openalex_fixtures import TRANSPORT
    import labdigest.http as http_mod

    real = http_mod.make_http
    monkeypatch.setattr("labdigest.http.make_http", lambda cfg, **kw: real(cfg, transport=TRANSPORT, **{k: v for k, v in kw.items() if k != "transport"}))
    r = runner.invoke(app, ["bootstrap", "--profile", "fiona", "--name", "Fiona"])
    assert r.exit_code == 2 and "--pick N" in r.output and "Several authors match" in r.output
    assert not (repo / "profiles" / "fiona" / "interests.draft.md").exists()


# --------------------------------------------------------------------------- friendly errors
def test_friendly_errors_name_the_fix_and_hide_secrets():
    from labdigest.llm import LlmStartError
    from labdigest.mailer import MailError

    assert "labdigest setup --only llama-cpp" in friendly_error(LlmStartError("server did not become ready"))
    assert "labdigest setup --only judge-model" in friendly_error(LlmStartError("model file missing: x.gguf"))
    assert "labdigest setup --only mail-account" in friendly_error(MailError("login failed"))
    assert "labdigest doctor" in friendly_error(RuntimeError("odd"))
    from labdigest.config import Config
    from pydantic import ValidationError

    with pytest.raises(ValidationError) as e:
        Config.model_validate({"mode": "nope"})
    msg = friendly_error(e.value)
    assert "mode" in msg and "nope" not in msg  # the offending value is never echoed


def test_preview_stored_writes_an_output_test_file_without_the_model(repo):
    seed_papers(repo)
    first = invoke("preview", "--profile", "demo", "--days", "3", "--threshold", "1")  # judges and saves scores
    assert "Preview:" in first.output and "Nothing was emailed." in first.output
    # the model is not needed from here on: make a server start impossible
    cfgp = repo / "config.local.yaml"
    c = yaml.safe_load(cfgp.read_text())
    c["llm"]["server_cmd"] = [sys.executable, "-c", "raise SystemExit('the model must not start')"]
    cfgp.write_text(yaml.safe_dump(c))
    r = invoke("preview", "--profile", "demo", "--days", "3", "--stored")
    assert "Output test:" in r.output and "the model was not used" in r.output and "Nothing was emailed." in r.output
    assert "-output-test.html" in r.output and "not a real digest" in r.output
    help_text = invoke("preview", "--help").output
    assert "--stored" in help_text and "--threshold" in help_text
