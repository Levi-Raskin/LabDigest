"""doctor, smoke-test and benchmark, run against the fake llama server."""
import pytest

from labdigest import doctor as dr
from labdigest.benchmark import format_benchmark, run_benchmark
from labdigest.smoke import format_smoke, run_smoke, smoke_config


@pytest.fixture(autouse=True)
def fake_keywords(monkeypatch):
    monkeypatch.setenv("FAKE_LLAMA_KEYWORDS", "coalescent,polymorphism")


# --------------------------------------------------------------------------- doctor
def test_doctor_local_checks_pass_with_a_working_setup(cfg):
    cfg.timezone = "America/Los_Angeles"
    res = {r.item: r for r in dr.run_doctor(cfg, quick=True) if r.item in ("python", "llama", "judge-model", "gates", "disk", "timezone")}
    assert all(r.status == "PASS" for r in res.values()), {k: v.detail for k, v in res.items() if v.status != "PASS"}
    assert "OFF in local mode" in res["gates"].detail


def test_doctor_full_judge_check_loads_and_stops_the_server(cfg):
    r = dr.run_doctor(cfg, only="judge-model")[0]
    assert r.status == "PASS" and "judged a sample paper" in r.detail


def test_doctor_missing_model_names_the_setup_step(cfg):
    (cfg.root / cfg.llm.judge.gguf).unlink()
    r = dr.run_doctor(cfg, only="judge-model", quick=True)[0]
    assert r.status == "FAIL" and r.step == "judge-model" and len(r.causes) >= 2
    assert "labdigest setup --only judge-model" in dr.format_results([r])


def test_doctor_missing_mail_login_points_to_mail_account(cfg):
    cfg.env.pop("SMTP_USER"), cfg.env.pop("SMTP_PASSWORD")
    for item in ("smtp", "imap"):
        r = dr.run_doctor(cfg, only=item)[0]
        assert r.status == "FAIL" and r.step == "mail-account"


def test_doctor_smtp_login_only_sends_with_send_test_and_only_to_the_owner(cfg, monkeypatch):
    sent = []

    class FakeConn:
        def send_message(self, msg, to_addrs):
            sent.append((msg, to_addrs))

        def quit(self):
            pass
    monkeypatch.setattr("labdigest.mailer.smtp_connect", lambda c: FakeConn())
    r = dr.run_doctor(cfg, only="smtp")[0]
    assert r.status == "PASS" and sent == []
    assert cfg.owner_email not in r.detail  # addresses are never printed
    r = dr.run_doctor(cfg, only="smtp", send_test=True)[0]
    assert r.status == "PASS" and [a for _, a in sent] == [[cfg.owner_email]]
    assert cfg.owner_email not in r.detail


def test_doctor_output_never_contains_secrets(cfg):
    text = dr.format_results(dr.run_doctor(cfg, quick=True))
    for v in cfg.env.values():
        if "secret" in v.lower() or "KEY" in v:
            assert v not in text
    assert cfg.owner_email not in text


def test_a_crashing_check_is_a_fail_not_a_traceback(cfg, monkeypatch):
    monkeypatch.setattr(dr, "check_disk", lambda c: 1 / 0)
    r = dr.run_doctor(cfg, only="disk")[0]
    assert r.status == "FAIL" and "ZeroDivisionError" in r.detail


def test_unknown_doctor_item_is_rejected(cfg):
    with pytest.raises(ValueError, match="unknown item"):
        dr.run_doctor(cfg, only="nope")


def test_server_mode_gate_fails_when_the_machine_is_too_small(cfg):
    cfg.mode = "server"
    cfg.resources.enforce = True
    cfg.resources.min_ram_gb = 10 ** 6
    r = dr.run_doctor(cfg, only="gates")[0]
    assert r.status == "FAIL" and "need 1e+06" in r.detail and r.causes


# --------------------------------------------------------------------------- smoke test
def test_offline_smoke_test_passes_and_uses_its_own_folder(cfg):
    steps = []
    rep = run_smoke(cfg, offline=True, progress=steps.append)
    names = {s.name: s.status for s in rep.steps}
    assert rep.ok, format_smoke(rep)
    assert names == {"preflight": "PASS", "fetch": "SKIP", "judge": "PASS", "judge quality": "PASS", "digest": "PASS", "feedback": "PASS",
                     "clean stop": "PASS"}
    assert rep.outbox.endswith(".html") and "/smoke/outbox/" in rep.outbox
    assert not cfg.db_path.exists(), "fictional sample papers must never enter the real database"
    assert (cfg.data_dir / "smoke" / "labdigest.db").exists()
    assert "SMOKE TEST PASSED" in format_smoke(rep)


def test_smoke_digest_is_a_dry_run_with_no_secrets_in_it(cfg):
    rep = run_smoke(cfg, offline=True)
    from pathlib import Path

    html = Path(rep.outbox).read_text()
    assert "<script" not in html.lower()
    for key in ("SMTP_PASSWORD", "OPENALEX_API_KEY", "FEEDBACK_SECRET", "NCBI_API_KEY"):
        assert cfg.env[key] not in html


def test_smoke_test_fails_clearly_when_the_model_is_wrong(cfg, monkeypatch):
    monkeypatch.setenv("FAKE_LLAMA_MODE", "garbage")
    rep = run_smoke(cfg, offline=True)
    assert not rep.ok
    assert any(s.name == "judge" and s.status == "FAIL" for s in rep.steps)
    assert next(s for s in rep.steps if s.name == "clean stop").status == "PASS"  # still stopped the server


def test_smoke_config_does_not_change_the_original(cfg):
    sc = smoke_config(cfg)
    assert str(sc.data_dir).endswith("data/smoke") and cfg.paths.data_dir == "data"
    assert sc.prefilter.enabled is False and sc.feedback.source == "file"


def test_smoke_reports_missing_feedback_secret(cfg):
    cfg.env.pop("FEEDBACK_SECRET")
    rep = run_smoke(cfg, offline=True)
    fb = next(s for s in rep.steps if s.name == "feedback")
    assert fb.status == "FAIL" and "setup.sh" in fb.detail


# --------------------------------------------------------------------------- benchmark
def test_benchmark_times_each_strategy_and_projects_runtime(cfg, store, papers):
    for p in papers:
        store.upsert_paper(p)
    rep = run_benchmark(cfg, store, None, n_papers=4, embed=False)
    assert [s.strategy for s in rep.strategies] == ["schema", "prompt", "extract"]
    assert all(s.n == 4 and s.valid > 0 for s in rep.strategies)
    text = format_benchmark(rep)
    assert "Strategy" in text and "tokens/s" in text and "Fastest strategy" in text


def test_benchmark_without_fetched_papers_says_it_used_fictional_samples(cfg, store):
    rep = run_benchmark(cfg, store, None, n_papers=3, strategies=("prompt",), embed=False)
    assert "FICTIONAL" in format_benchmark(rep)


def test_tls_context_verifies_and_adds_certifi_roots_when_the_system_store_is_empty(monkeypatch):
    import ssl

    from labdigest import util

    def empty_store():  # what python.org Python on a Mac gives before 'Install Certificates.command' is run
        c = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        c.check_hostname, c.verify_mode = True, ssl.CERT_REQUIRED
        return c

    monkeypatch.setattr(util.ssl, "create_default_context", empty_store)
    ctx = util.tls_context()
    assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname  # verification is never turned off
    assert ctx.cert_store_stats()["x509_ca"] > 50  # certifi's roots were loaded


def test_doctor_names_the_certificate_problem_instead_of_blaming_the_password(cfg, monkeypatch):
    from labdigest import mailer

    def fail(_cfg):
        raise mailer.MailError("SMTP failed: SSLCertVerificationError: [SSL: CERTIFICATE_VERIFY_FAILED] unable to get local issuer certificate")

    monkeypatch.setattr(mailer, "smtp_connect", fail)
    r = dr.check_smtp(cfg)
    assert not r.ok and "Install Certificates.command" in r.causes[0] and "certifi" in r.causes[0]
    assert not any("typed with a mistake" in c for c in r.causes)  # a certificate failure says nothing about the password
