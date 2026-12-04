"""`labdigest doctor`: one PASS / FAIL / SKIP line per item, with the likely fixes and the `setup` step that repairs it.

Nothing here sends email unless `send_test=True` (the --send-test flag) and then only to OWNER_EMAIL.
Secrets are never printed: every detail passes through `scrub`.
"""
from __future__ import annotations

import imaplib
import shutil
import smtplib
import ssl
import sys
import time
from dataclasses import dataclass, field
from email.message import EmailMessage
from pathlib import Path

from labdigest import ramguard
from labdigest.config import Config
from labdigest.http import make_http
from labdigest.preflight import check_gates, measure_idle_cores, measure_ram_available
from labdigest.util import env_file_mode_ok, env_get, gib, scrub, tls_context

ITEMS = ["python", "llama", "judge-model", "embed-model", "smtp", "imap", "feedback", "openalex", "pubmed", "gates", "disk", "timezone"]


@dataclass
class DoctorResult:
    item: str
    status: str  # PASS | FAIL | SKIP
    detail: str = ""
    causes: list[str] = field(default_factory=list)  # likely causes, most likely first
    step: str = ""  # the `labdigest setup --only <step>` that repairs it

    @property
    def ok(self) -> bool:
        return self.status != "FAIL"


def P(item: str, detail: str = "") -> DoctorResult:
    return DoctorResult(item, "PASS", scrub(detail))


def F(item: str, detail: str, causes: list[str], step: str = "") -> DoctorResult:
    return DoctorResult(item, "FAIL", scrub(detail), causes, step)


def S(item: str, detail: str) -> DoctorResult:
    return DoctorResult(item, "SKIP", detail)


# --------------------------------------------------------------------------- items
def check_python(cfg: Config) -> DoctorResult:
    v = sys.version_info
    if v < (3, 11):
        return F("python", f"Python {v.major}.{v.minor}.{v.micro} is too old (3.11 or newer needed).",
                 ["The virtual environment was built with an old Python: rerun scripts/setup.sh after installing Python 3.11+"])
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    missing = []
    for mod in ("httpx", "pydantic", "yaml", "typer", "psutil", "numpy", "jinja2"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        return F("python", f"Missing packages: {', '.join(missing)}.", ["Run scripts/setup.sh (it installs requirements.txt into .venv)"])
    where = "inside the project's .venv" if in_venv else "NOT inside a virtual environment (use .venv/bin/labdigest)"
    return P("python", f"Python {v.major}.{v.minor}.{v.micro}, {where}.")


def check_llama(cfg: Config) -> DoctorResult:
    from labdigest.llm import LlmStartError, resolve_server_cmd

    if cfg.llm.backend == "external":
        return P("llama", f"external backend at {cfg.llm.endpoint} (labdigest does not start it).")
    try:
        cmd = resolve_server_cmd(cfg)
    except LlmStartError as e:
        return F("llama", str(e), ["llama.cpp is not installed or not on PATH", "the program is installed but is too old to have a server",
                                   "llm.server_cmd points at the wrong place"], "llama-cpp")
    return P("llama", "server program: " + " ".join(cmd))


def _model_file(cfg: Config, item: str, rel: str, step: str) -> tuple[Path | None, DoctorResult | None]:
    if not rel:
        return None, F(item, "No model file is configured.", [f"llm.{'judge' if item == 'judge-model' else 'embed'}.gguf is empty in the config"], step)
    p = cfg.resolve(rel)
    if not p.exists():
        return None, F(item, f"Model file not found: {rel}", ["the download did not finish", "the path in the config is wrong",
                                                              "the file is on the other machine (copy it with rsync)"], step)
    return p, None


def check_judge_model(cfg: Config, quick: bool = False) -> DoctorResult:
    p: Path | None = None
    if cfg.llm.backend == "managed":
        p, bad = _model_file(cfg, "judge-model", cfg.llm.judge.gguf, "judge-model")
        if bad:
            return bad
    size = f"{gib(p.stat().st_size):.1f} GB" if p else "external server"
    if quick:
        return P("judge-model", f"file present ({size}); test load skipped (--quick).")
    from labdigest.judge import Judge
    from labdigest.llm import LlmError, LlmServer
    from labdigest.sample import demo_profile, sample_papers

    srv = LlmServer(cfg, "judge")
    t0 = time.monotonic()
    try:
        srv.start()
        loaded = time.monotonic() - t0
        out = Judge(srv, demo_profile()).judge_paper(sample_papers()[0])
        if not out.ok:
            return F("judge-model", f"The server started in {loaded:.0f} s but its answer to a sample paper was unusable: {out.failure}",
                     ["max_output_tokens is too small (reasoning tokens count against it): raise llm.judge.max_output_tokens",
                      "the model file is damaged: download it again", "the llama.cpp build is too old for this model"], "judge-model")
        return P("judge-model", f"{p.name if p else 'external'} ({size}) loaded in {loaded:.0f} s and judged a sample paper "
                                f"(score {out.result.score}, strategy {out.strategy}); server stopped.")
    except LlmError as e:
        return F("judge-model", str(e)[:400], ["unknown-architecture error: llama.cpp is too old (use the prebuilt download or a source build)",
                                               "not enough free memory to load the model", "start_timeout_seconds is too short for a slow disk"], "llama-cpp")
    finally:
        srv.stop()


def check_embed_model(cfg: Config, quick: bool = False) -> DoctorResult:
    if not cfg.prefilter.enabled and not cfg.llm.embed.gguf:
        return S("embed-model", "not needed: prefilter is off and no embedding model is configured (bootstrap falls back to TF-IDF).")
    if cfg.llm.backend == "external" and not cfg.llm.embed.gguf:
        return S("embed-model", "external backend: no embedding model configured.")
    p, bad = _model_file(cfg, "embed-model", cfg.llm.embed.gguf, "embed-model")
    if bad:
        return bad
    if quick:
        return P("embed-model", f"file present ({gib(p.stat().st_size):.2f} GB); test embedding skipped (--quick).")
    from labdigest.llm import LlmError, LlmServer

    srv = LlmServer(cfg, "embed")
    try:
        srv.start()
        v = srv.embed(["a test sentence about population genetics"])
        return P("embed-model", f"{p.name} produced a vector of length {v.shape[1]}; server stopped.")
    except LlmError as e:
        return F("embed-model", str(e)[:400], ["the file is not an embedding model", "llama.cpp is too old for it"], "embed-model")
    finally:
        srv.stop()


def _login_values(cfg: Config, prefix: str) -> tuple[str, str]:
    user = env_get(cfg.env, f"{prefix}_USER") or env_get(cfg.env, "SMTP_USER") or ""
    pw = (env_get(cfg.env, f"{prefix}_PASSWORD") or env_get(cfg.env, "SMTP_PASSWORD") or "").replace(" ", "")
    return user, pw


LOGIN_CAUSES = ["the address was typed with a mistake", "the app password was pasted with a character missing (spaces are ignored)",
                "2-Step Verification was turned off, or the app password was revoked (changing the Google password revokes them)"]


CERT_CAUSES = ["this computer cannot verify Google's certificate (the password was not the problem): with Python from python.org on a Mac, "
               "run `Install Certificates.command` from /Applications/Python 3.x/ once, or run `.venv/bin/pip install --upgrade certifi`",
               "a network, VPN or antivirus program that inspects secure traffic: try another network"]


def _is_cert_error(text: str) -> bool:
    return "CERTIFICATE_VERIFY_FAILED" in text or "SSLCertVerificationError" in text


def check_smtp(cfg: Config, send_test: bool = False) -> DoctorResult:
    from labdigest.mailer import MailError, smtp_connect

    user, pw = _login_values(cfg, "SMTP")
    if not user or not pw:
        return F("smtp", "SMTP_USER / SMTP_PASSWORD are not set in .env.", ["the mail account step has not been done yet"], "mail-account")
    try:
        conn = smtp_connect(cfg)
    except MailError as e:
        if _is_cert_error(str(e)):
            return F("smtp", str(e), CERT_CAUSES)
        return F("smtp", str(e), LOGIN_CAUSES + ["the network blocks outgoing port 587"], "mail-account")
    try:
        if not send_test:
            return P("smtp", f"logged in to {cfg.email.smtp.host}:{cfg.email.smtp.port}. No message was sent (add --send-test to send one to the address in OWNER_EMAIL).")
        owner = cfg.owner_email
        if not owner:
            return F("smtp", "Logged in, but OWNER_EMAIL is not set in .env so there is nowhere to send a test.", ["OWNER_EMAIL is empty"], "mail-account")
        m = EmailMessage()
        m["From"], m["To"], m["Subject"] = cfg.email.from_addr or user, owner, "labdigest test message"
        m.set_content("This is a test message from `labdigest doctor --send-test`. Nothing else was sent.")
        conn.send_message(m, to_addrs=[owner])
        return P("smtp", "logged in and sent a short test message to the address in OWNER_EMAIL.")
    except (smtplib.SMTPException, OSError) as e:
        return F("smtp", f"login worked but sending failed: {type(e).__name__}", ["the address in OWNER_EMAIL is not valid"], "mail-account")
    finally:
        try:
            conn.quit()
        except Exception:
            pass


def _imap_login(cfg: Config) -> imaplib.IMAP4_SSL:
    user, pw = _login_values(cfg, "IMAP")
    conn = imaplib.IMAP4_SSL(cfg.feedback.imap_host, cfg.feedback.imap_port, ssl_context=tls_context(), timeout=60)
    conn.login(user, pw)
    return conn


def check_imap(cfg: Config) -> DoctorResult:
    user, pw = _login_values(cfg, "IMAP")
    if not user or not pw:
        return F("imap", "IMAP_USER / IMAP_PASSWORD (or SMTP_USER / SMTP_PASSWORD) are not set in .env.", ["the mail account step has not been done yet"], "mail-account")
    conn = None
    try:
        conn = _imap_login(cfg)
        typ, data = conn.select("INBOX", readonly=True)
        n = int(data[0]) if typ == "OK" and data and data[0] else 0
        return P("imap", f"logged in to {cfg.feedback.imap_host}:{cfg.feedback.imap_port}; the inbox holds {n} message(s).")
    except (imaplib.IMAP4.error, OSError, ssl.SSLError) as e:
        if _is_cert_error(f"{type(e).__name__}: {e}"):
            return F("imap", f"IMAP login failed: {type(e).__name__}: {e}"[:300], CERT_CAUSES)
        return F("imap", f"IMAP login failed: {type(e).__name__}: {e}"[:300], LOGIN_CAUSES + ["a Google Workspace administrator has not enabled IMAP (personal Gmail needs nothing)"], "mail-account")
    finally:
        if conn is not None:
            try:
                conn.logout()
            except Exception:
                pass


def check_feedback(cfg: Config) -> DoctorResult:
    from labdigest.feedback import poll
    from labdigest.profiles import load_profiles
    from labdigest.store import Store

    src = cfg.feedback.source
    if src == "file":
        n = len(list(cfg.inbox_dir.glob("*.eml"))) if cfg.inbox_dir.exists() else 0
        return P("feedback", f"source is 'file' ({n} reply file(s) waiting in data/inbox/). Test it with `labdigest feedback simulate`.")
    with Store(cfg.db_path) as store:
        res = poll(cfg, store, load_profiles(cfg), source=src)
    if res.error:
        return F("feedback", f"Could not read the mailbox: {res.error}", ["run `labdigest doctor --only imap` and use its list"], "mail-account")
    if res.recorded or res.commands:
        return P("feedback", f"found your reply: {res.recorded} rating(s), {res.commands} command(s) ingested.")
    return F("feedback", f"The mailbox was read ({res.messages} new message(s)) but none was a recognised feedback reply.",
             ["the reply is still in the spam folder (open it, click Not spam, and add the lab address to contacts)",
              "the message was sent from an address that is not your profile's email",
              "you have not clicked Useful and pressed Send yet (or reply with a line that reads `1 +`)"], "mail-test")


def check_openalex(cfg: Config) -> DoctorResult:
    from labdigest.sources import openalex as oa

    key = env_get(cfg.env, "OPENALEX_API_KEY")
    if not key:
        return F("openalex", "OPENALEX_API_KEY is not set in .env.", ["the OpenAlex step has not been done yet"], "openalex-key")
    try:
        with make_http(cfg) as http:
            rl = oa.rate_limit_status(http, key)
            http.get(f"{oa.BASE}/works", {"per-page": 1, "select": "id", "api_key": key})
    except Exception as e:
        return F("openalex", f"OpenAlex request failed: {type(e).__name__}: {e}"[:300],
                 ["a stray space or missing characters in the pasted key", "the account email was never confirmed", "a blocked network connection"], "openalex-key")
    budget = rl.get("rate_limit", rl) if isinstance(rl, dict) else {}
    left = budget.get("daily_remaining_usd", budget.get("credits_remaining", ""))
    return P("openalex", "key accepted, one small request worked" + (f"; remaining daily budget: {left}" if left != "" else "") + ".")


def check_pubmed(cfg: Config) -> DoctorResult:
    from labdigest.sources.pubmed import count_journal

    key = env_get(cfg.env, "NCBI_API_KEY")
    try:
        with make_http(cfg) as http:
            n = count_journal(http, "Nature", api_key=key, email=cfg.owner_email or cfg.admin_email)
    except Exception as e:
        return F("pubmed", f"PubMed request failed: {type(e).__name__}: {e}"[:300],
                 ["the key was pasted with a mistake (it can be removed: PubMed works without one)", "a blocked network connection"], "ncbi-key")
    return P("pubmed", f"PubMed answered ({n} records for a test journal); " + ("with your key (up to 8 requests per second)." if key else "without a key (2.5 requests per second; a free key makes it faster, optional)."))


def check_gates_item(cfg: Config) -> DoctorResult:
    res = _gates_item(cfg)
    res.detail = f"{res.detail} {ramguard.describe(cfg)}".strip()
    return res


def _gates_item(cfg: Config) -> DoctorResult:
    r = cfg.resources
    if cfg.guards_enforced:
        checks, m = check_gates(cfg)
        bad = [c for c in checks if not c.ok]
        txt = f"{m['ram_gb']} GB RAM available (need {r.min_ram_gb:g}), {m['idle_cores']} idle cores (need {r.min_cpu_cores:g})."
        if bad:
            return F("gates", txt, ["another job is using the machine right now: the nightly run waits and retries",
                                    "the requirement is higher than this machine can ever offer: lower resources.min_* in config.server.yaml"])
        return P("gates", txt)
    ram = measure_ram_available()
    idle, _ = measure_idle_cores(min(r.cpu_sample_seconds, 3.0), r.cpu_mode)
    why = "in local mode" if cfg.mode == "local" else "(resources.enforce is false)"
    return P("gates", f"measured only, the guard is OFF {why}: {gib(ram):.1f} GB RAM available, {idle:.1f} idle cores.")


def check_disk(cfg: Config) -> DoctorResult:
    try:
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        probe = cfg.data_dir / ".write-test"
        probe.write_text("x")
        probe.unlink()
    except OSError as e:
        return F("disk", f"The data folder is not writable: {e}", ["the folder belongs to another user", "the disk is read-only or full"])
    free = gib(shutil.disk_usage(cfg.data_dir).free)
    envp = cfg.root / ".env"
    notes = []
    if envp.exists() and not env_file_mode_ok(envp):
        return F("disk", ".env is readable by other users (it must be mode 600).", [f"fix: chmod 600 {envp.name}"])
    if not envp.exists():
        notes.append(".env does not exist yet (scripts/setup.sh creates it)")
    low = cfg.guards_enforced and free < cfg.resources.min_free_disk_gb
    msg = f"{free:.1f} GB free, data folder writable" + ("; " + "; ".join(notes) if notes else "") + "."
    return F("disk", msg + f" Needs {cfg.resources.min_free_disk_gb:g} GB.", ["free some disk space"]) if low else P("disk", msg)


def check_timezone(cfg: Config) -> DoctorResult:
    if not cfg.timezone:
        return F("timezone", "No timezone is set in the config, so the machine's own is used.", ["set `timezone: America/Los_Angeles` (or yours) in the config"])
    try:
        from zoneinfo import ZoneInfo

        ZoneInfo(cfg.timezone)
    except Exception:
        return F("timezone", f"'{cfg.timezone}' is not a valid timezone name.", ["use an IANA name such as America/Los_Angeles", "on Windows: pip install tzdata"])
    return P("timezone", f"{cfg.timezone}, local time now {cfg.now_local():%Y-%m-%d %H:%M %Z}.")


# --------------------------------------------------------------------------- driver
def run_doctor(cfg: Config, only: str | None = None, *, quick: bool = False, send_test: bool = False) -> list[DoctorResult]:
    table = {
        "python": lambda: check_python(cfg), "llama": lambda: check_llama(cfg),
        "judge-model": lambda: check_judge_model(cfg, quick), "embed-model": lambda: check_embed_model(cfg, quick),
        "smtp": lambda: check_smtp(cfg, send_test), "imap": lambda: check_imap(cfg), "feedback": lambda: check_feedback(cfg),
        "openalex": lambda: check_openalex(cfg), "pubmed": lambda: check_pubmed(cfg), "gates": lambda: check_gates_item(cfg),
        "disk": lambda: check_disk(cfg), "timezone": lambda: check_timezone(cfg),
    }
    if only and only not in table:
        raise ValueError(f"unknown item '{only}'. Items: {', '.join(ITEMS)}")
    out: list[DoctorResult] = []
    for item in ([only] if only else ITEMS):
        try:
            out.append(table[item]())
        except Exception as e:  # a crashing check is a FAIL with the error name, never a traceback
            out.append(F(item, f"the check itself failed: {type(e).__name__}: {e}"[:300], ["run again with --verbose"]))
    return out


def format_results(results: list[DoctorResult]) -> str:
    L = []
    for r in results:
        L.append(f"[{r.status}] {r.item:<12} {r.detail}")
        if r.status == "FAIL":
            for i, c in enumerate(r.causes, 1):
                L.append(f"         likely cause {i}: {c}")
            if r.step:
                L.append(f"         fix: labdigest setup --only {r.step}")
    n_fail = sum(1 for r in results if r.status == "FAIL")
    L.append("")
    L.append("All checks passed." if not n_fail else f"{n_fail} check(s) failed.")
    return "\n".join(L)
