"""The `mail-test` setup step: one sample digest to YOUR address, then read your reply (milestone S2).

Safety rules, all enforced here:
* nothing is sent until the person types yes at a prompt, and then only ONE message, only to OWNER_EMAIL;
* the papers in it are fictional and the subject starts with [TEST];
* it uses its own folder, data/mailtest/, so the sample papers never enter the real database;
* no address or password is printed.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

from labdigest.config import Config
from labdigest.digest import render_digest
from labdigest.doctor import DoctorResult, F, P
from labdigest.feedback import poll
from labdigest.mailer import MailError, SendRefused, deliver
from labdigest.sample import demo_profile, sample_papers
from labdigest.selection import Candidate, select
from labdigest.store import Store
from labdigest.util import env_get

SAMPLE_SCORES = {0: 9, 2: 8, 1: 6}  # sample index -> score: two shown and one near miss
RATIONALE = "SAMPLE (fictional paper): this is only here so you can try the Useful / Not useful links."


def mail_test_config(cfg: Config) -> Config:
    c = cfg.model_copy(deep=True)
    c.paths.data_dir = str(Path(cfg.paths.data_dir) / "mailtest")
    c.feedback.source = "imap"
    return c


def missing_pieces(cfg: Config) -> list[str]:
    out = []
    if not (env_get(cfg.env, "SMTP_USER") and env_get(cfg.env, "SMTP_PASSWORD")):
        out.append("the mail login (SMTP_USER / SMTP_PASSWORD) is not in .env")
    if not cfg.owner_email:
        out.append("OWNER_EMAIL is not set in .env")
    if not env_get(cfg.env, "FEEDBACK_SECRET"):
        out.append("FEEDBACK_SECRET is not set in .env (scripts/setup.sh generates one)")
    if not cfg.feedback.address:
        out.append("feedback.address in the config file is empty")
    return out


def build_test_digest(cfg: Config, store: Store):
    """Returns (loaded profile, rendered digest). The digest id and its items are recorded in the mail-test database."""
    lp = demo_profile(email=cfg.owner_email)
    papers = sample_papers()
    cands = []
    for i, score in SAMPLE_SCORES.items():
        p = store.get_paper(store.upsert_paper(papers[i])[0])
        cands.append(Candidate(paper=p, score=score, literature_id="popgen", rationale=RATIONALE, evidence=p.title,
                               confidence="high", relevant=True, evidence_ok=True))
    sel = select(lp, cands)
    did = store.create_digest(lp.name, len(cands), status="test")
    rd = render_digest(cfg, lp, sel, did, len(cands), subject_prefix="[TEST] ")
    store.add_digest_items(did, [(i.number, i.candidate.paper.id, i.kind, i.token, i.score) for i in rd.items])
    return lp, rd, did


def run_mail_test(cfg: Config, io, *, sleep: Callable[[float], None] = time.sleep, wait_polls: int = 12, poll_interval: float = 15.0,
                  ) -> list[DoctorResult]:
    missing = missing_pieces(cfg)
    if missing:
        return [F("mail-test", "Not ready: " + "; ".join(missing) + ".", ["the mail account step is not finished"], "mail-account")]
    mc = mail_test_config(cfg)
    mc.data_dir.mkdir(parents=True, exist_ok=True)
    answer = io.ask("Send ONE test email now? It goes only to the address in OWNER_EMAIL and contains fictional sample papers. [y/N]")
    if answer.strip().lower() not in ("y", "yes"):
        return [F("mail-test", "Nothing was sent (you did not confirm).", ["type yes at the prompt when you are ready"], "mail-test")]
    store = Store(mc.db_path)
    try:
        lp, rd, _ = build_test_digest(mc, store)
        try:
            d = deliver(mc, rd, "mailtest", cfg.owner_email, send=True)
        except (MailError, SendRefused) as e:
            return [F("mail-test", f"The test email could not be sent: {e}",
                      ["the app password was typed wrongly (re-enter it)", "2-Step Verification is not on for the Google account",
                       "the network blocks outgoing port 587"], "mail-account")]
        io.say(f"Sent. (A copy of what was sent is in {Path(d.html_path).parent.name}/ under data/mailtest.)")
        io.say("Open the email (check Spam if it is not in the inbox). Then click Useful, and press Send in the draft that opens,")
        io.say("or just reply to the email with a line that reads:  1 +")
        reply = io.ask("Press Enter once you have sent your reply (or type skip):").strip().lower()
        if reply in ("skip", "s", "quit", "q"):
            return [F("mail-test", "The reply was not checked.", ["run this step again after replying"], "mail-test")]
        res = None
        for attempt in range(1, wait_polls + 1):
            res = poll(mc, store, [lp], source="imap")
            if res.error:
                return [F("mail-test", f"Reading the mailbox failed: {res.error}",
                          ["IMAP is switched off in Gmail settings (Settings > See all settings > Forwarding and POP/IMAP)",
                           "the app password was typed wrongly", "the network blocks port 993"], "mail-account")]
            if res.recorded:
                return [P("mail-test", f"Your reply arrived and was read: {res.recorded} rating(s) recorded. The whole mail loop works.")]
            if attempt < wait_polls:
                io.say(f"  no reply yet (check {attempt} of {wait_polls}); waiting {int(poll_interval)} s ...")
                sleep(poll_interval)
        seen = f" {res.messages} unread message(s) were looked at but none was a feedback reply." if res and res.messages else ""
        return [F("mail-test", "No reply was recognized yet." + seen,
                  ["the reply was sent from an address other than the one in OWNER_EMAIL",
                   "the reply has not been delivered yet: wait a minute and retry",
                   "the first line of the reply was not exactly `1 +` (or the Useful link's subject was changed)"], "mail-test")]
    finally:
        store.close()
