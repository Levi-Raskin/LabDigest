import smtplib

import pytest

from labdigest.digest import render_digest
from labdigest.mailer import SendRefused, check_recipient, deliver
from labdigest.selection import Candidate, select


@pytest.fixture
def rd(cfg, profile, papers):
    c = Candidate(papers[0], 9, "popgen", rationale="why", evidence="two words", relevant=True, evidence_ok=True)
    return render_digest(cfg, profile, select(profile, [c]), 1, n_screened=3)


@pytest.fixture
def smtp_spy(monkeypatch):
    calls = []

    class Spy:
        def __init__(self, *a, **k):
            calls.append(("connect", a))

        def starttls(self, **k): calls.append(("starttls",))
        def login(self, u, p): calls.append(("login", u))
        def send_message(self, msg, to_addrs=None): calls.append(("send", tuple(to_addrs or ())))
        def quit(self): calls.append(("quit",))

    monkeypatch.setattr(smtplib, "SMTP", Spy)
    monkeypatch.setattr(smtplib, "SMTP_SSL", Spy)
    return calls


def test_default_is_a_dry_run_that_never_touches_the_network(cfg, rd, smtp_spy):
    d = deliver(cfg, rd, "me", "owner@example.org")
    assert d.status == "dry-run" and smtp_spy == []
    for p in (d.html_path, d.text_path, d.eml_path):
        assert (cfg.outbox_dir / p.rsplit("/", 1)[-1]).exists()


def test_outbox_files_are_not_overwritten(cfg, rd):
    a = deliver(cfg, rd, "me", "owner@example.org")
    b = deliver(cfg, rd, "me", "owner@example.org")
    assert a.html_path != b.html_path


def test_send_flag_sends_to_the_owner(cfg, rd, smtp_spy):
    d = deliver(cfg, rd, "me", "Owner@Example.org", send=True)
    assert d.status == "sent"
    assert ("send", ("Owner@Example.org",)) in smtp_spy and ("login", "labmail@example.org") in smtp_spy


def test_send_to_anyone_else_is_refused_before_any_connection(cfg, rd, smtp_spy):
    with pytest.raises(SendRefused):
        deliver(cfg, rd, "me", "someone@else.example", send=True)
    assert smtp_spy == []
    assert list(cfg.outbox_dir.glob("*.html"))  # the digest is still saved locally


def test_extra_recipients_must_be_listed_deliberately(cfg, rd, smtp_spy):
    cfg.env["LABDIGEST_EXTRA_RECIPIENTS"] = "colleague@example.org, other@example.org"
    check_recipient(cfg, "colleague@example.org")
    with pytest.raises(SendRefused):
        check_recipient(cfg, "stranger@example.org")


def test_no_owner_means_no_real_email(cfg):
    del cfg.env["OWNER_EMAIL"]
    with pytest.raises(SendRefused):
        check_recipient(cfg, "owner@example.org")


def test_smtp_errors_do_not_leak_the_password(cfg, rd, monkeypatch):
    class Boom:
        def __init__(self, *a, **k): raise smtplib.SMTPAuthenticationError(535, b"bad creds pw-secret-VALUE-1234")

    monkeypatch.setattr(smtplib, "SMTP", Boom)
    monkeypatch.setattr(smtplib, "SMTP_SSL", Boom)
    from labdigest.mailer import MailError
    from labdigest.util import register_secrets

    register_secrets(cfg.env)
    with pytest.raises(MailError) as e:
        deliver(cfg, rd, "me", "owner@example.org", send=True)
    assert "pw-secret-VALUE-1234" not in str(e.value)
