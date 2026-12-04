"""The mail-test step (one sample digest to the owner only) and the print-only scheduler helpers."""
import shutil
from pathlib import Path

import pytest

from labdigest import mailtest as mt
from labdigest import timer as tm
from labdigest.feedback import PollResult, poll, simulate
from labdigest.mailer import MailError, SendRefused
from labdigest.store import Store

ROOT = Path(__file__).resolve().parents[1]


class IO:
    def __init__(self, answers):
        self.answers, self.said = list(answers), []

    def say(self, text=""):
        self.said.append(text)

    def ask(self, prompt):
        self.said.append(prompt)
        return self.answers.pop(0)

    @property
    def text(self):
        return "\n".join(self.said)


@pytest.fixture
def mail_cfg(cfg):
    cfg.feedback.imap_host = "imap.invalid"
    return cfg


def capture_delivery(monkeypatch):
    calls = []

    def fake_deliver(c, rd, profile, to, *, send=False):
        calls.append({"profile": profile, "to": to, "send": send, "subject": rd.subject})
        return type("D", (), {"status": "sent", "html_path": str(c.outbox_dir / "x.html"), "text_path": "", "eml_path": ""})()
    monkeypatch.setattr(mt, "deliver", fake_deliver)
    return calls


# --------------------------------------------------------------------------- mail test
def test_nothing_is_sent_without_a_yes(mail_cfg, monkeypatch):
    calls = capture_delivery(monkeypatch)
    res = mt.run_mail_test(mail_cfg, IO(["n"]))
    assert calls == [] and res[0].status == "FAIL" and "did not confirm" in res[0].detail


def test_after_a_yes_exactly_one_message_goes_to_the_owner_only(mail_cfg, monkeypatch):
    calls = capture_delivery(monkeypatch)
    monkeypatch.setattr(mt, "poll", lambda *a, **k: PollResult("imap", messages=1, recorded=1))
    io = IO(["y", ""])
    res = mt.run_mail_test(mail_cfg, io, sleep=lambda s: None)
    assert res[0].status == "PASS" and "1 rating" in res[0].detail
    assert len(calls) == 1 and calls[0]["send"] is True and calls[0]["to"] == mail_cfg.owner_email
    assert calls[0]["subject"].startswith("[TEST] ")
    assert mail_cfg.owner_email not in io.text and mail_cfg.env["SMTP_PASSWORD"] not in io.text


def test_sample_papers_stay_out_of_the_real_database(mail_cfg, monkeypatch):
    capture_delivery(monkeypatch)
    monkeypatch.setattr(mt, "poll", lambda *a, **k: PollResult("imap", recorded=1))
    mt.run_mail_test(mail_cfg, IO(["y", ""]), sleep=lambda s: None)
    assert not mail_cfg.db_path.exists()
    assert (mail_cfg.data_dir / "mailtest" / "labdigest.db").exists()


def test_missing_pieces_are_reported_with_the_fix(mail_cfg):
    mail_cfg.env.pop("SMTP_PASSWORD")
    mail_cfg.env.pop("FEEDBACK_SECRET")
    res = mt.run_mail_test(mail_cfg, IO([]))
    assert res[0].status == "FAIL" and res[0].step == "mail-account"
    assert "SMTP_PASSWORD" in res[0].detail and "FEEDBACK_SECRET" in res[0].detail


@pytest.mark.parametrize("exc", [MailError("SMTP login failed"), SendRefused("not allowed")])
def test_send_failures_are_plain_fails(mail_cfg, monkeypatch, exc):
    def boom(*a, **k):
        raise exc
    monkeypatch.setattr(mt, "deliver", boom)
    res = mt.run_mail_test(mail_cfg, IO(["y"]))
    assert res[0].status == "FAIL" and res[0].causes


def test_imap_failure_is_reported(mail_cfg, monkeypatch):
    capture_delivery(monkeypatch)
    monkeypatch.setattr(mt, "poll", lambda *a, **k: PollResult("imap", error="LOGIN failed"))
    res = mt.run_mail_test(mail_cfg, IO(["y", ""]), sleep=lambda s: None)
    assert res[0].status == "FAIL" and "LOGIN failed" in res[0].detail and res[0].step == "mail-account"


def test_no_reply_gives_up_after_the_polls_with_likely_causes(mail_cfg, monkeypatch):
    capture_delivery(monkeypatch)
    polls, naps = [], []
    monkeypatch.setattr(mt, "poll", lambda *a, **k: polls.append(1) or PollResult("imap", messages=2))
    res = mt.run_mail_test(mail_cfg, IO(["y", ""]), sleep=naps.append, wait_polls=3, poll_interval=5)
    assert len(polls) == 3 and naps == [5, 5]
    assert res[0].status == "FAIL" and "none was a feedback reply" in res[0].detail and res[0].step == "mail-test"


def test_skip_at_the_reply_prompt_does_not_poll(mail_cfg, monkeypatch):
    capture_delivery(monkeypatch)
    monkeypatch.setattr(mt, "poll", lambda *a, **k: pytest.fail("must not poll"))
    assert mt.run_mail_test(mail_cfg, IO(["y", "skip"]), sleep=lambda s: None)[0].status == "FAIL"


def test_the_test_digest_round_trips_through_the_file_inbox(mail_cfg):
    mc = mt.mail_test_config(mail_cfg)
    mc.data_dir.mkdir(parents=True)
    store = Store(mc.db_path)
    lp, rd, did = mt.build_test_digest(mc, store)
    assert rd.subject.startswith("[TEST] ") and len(rd.shown) == 2 and len(rd.near) == 1
    assert "SAMPLE (fictional paper)" in rd.html
    simulate(mc, store, lp, did, 1, "+")
    res = poll(mc, store, [lp], source="file")
    assert res.recorded == 1
    store.close()


# --------------------------------------------------------------------------- timer (print-only unless --apply)
@pytest.fixture
def timer_cfg(cfg):
    shutil.copytree(ROOT / "deploy", cfg.root / "deploy")
    cfg.schedule.time = "03:07"
    return cfg


def test_plan_fills_every_placeholder_and_uses_the_schedule_time(timer_cfg, tmp_path):
    plan = tm.build_plan(timer_cfg, home=tmp_path)
    assert set(plan.units) == {"labdigest.service", "labdigest.timer", "labdigest-alert.service"}
    for name, text in plan.units.items():
        assert "@" not in text.replace("@example", ""), name
    assert "OnCalendar=*-*-* 03:07:00" in plan.units["labdigest.timer"] and "Persistent=true" in plan.units["labdigest.timer"]
    svc = plan.units["labdigest.service"]
    assert f"WorkingDirectory={timer_cfg.root}" in svc and f"EnvironmentFile={timer_cfg.root}/.env" in svc
    assert "Nice=19" in svc and "IOSchedulingClass=idle" in svc and "TimeoutStartSec=5h" in svc and "OnFailure=labdigest-alert.service" in svc
    assert " run --send" in svc  # the explicit send flag is visible in the file
    assert plan.cron_line.startswith("7 3 * * * cd ") and "flock -n data/cron.lock" in plan.cron_line
    assert plan.target_dir == tmp_path / ".config" / "systemd" / "user"


def test_printing_the_plan_writes_nothing_and_never_runs_systemctl(timer_cfg, tmp_path, monkeypatch):
    import subprocess

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("no command may be run"))
    plan = tm.build_plan(timer_cfg, home=tmp_path)
    text = tm.format_plan(plan)
    assert "systemctl --user enable --now labdigest.timer" in text and "loginctl enable-linger" in text and "crontab -e" in text
    assert not plan.target_dir.exists()


def test_apply_writes_only_the_three_unit_files(timer_cfg, tmp_path):
    plan = tm.build_plan(timer_cfg, home=tmp_path)
    written = tm.apply_plan(plan)
    assert sorted(p.name for p in written) == ["labdigest-alert.service", "labdigest.service", "labdigest.timer"]
    assert sorted(p.name for p in plan.target_dir.iterdir()) == sorted(p.name for p in written)
    files, cmds = tm.removal_plan(home=tmp_path)
    assert len(files) == 3 and cmds[0].startswith("systemctl --user disable --now")


def test_templates_are_inert_text(timer_cfg):
    for f in (ROOT / "deploy").glob("*.example"):
        lines = f.read_text().splitlines()
        # a plist must begin with its XML line, so its notice is the comment that follows it
        first = lines[1] if lines[0].startswith("<?xml") else lines[0]
        assert first.startswith(("#", "<!--")), f.name
        assert "never installs or starts" in first, f.name
