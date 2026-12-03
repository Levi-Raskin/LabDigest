import email
import email.policy
from email.message import EmailMessage

import pytest

from labdigest.feedback import (feedback_examples, from_base36, make_token, poll, poll_files, process_message,
                                simulate, to_base36, verify_token)

SECRET = "fb-secret-HMAC-9999"


@pytest.fixture
def digest(store, profile, papers):
    """A digest with three listed papers, ranks 1..3."""
    ids = [store.upsert_paper(p)[0] for p in papers[:3]]
    did = store.create_digest("me", 40, status="sent")
    store.add_digest_items(did, [(i + 1, pid, "shown", make_token(SECRET, did, i + 1, "me"), 8) for i, pid in enumerate(ids)])
    store.finish_digest(did, status="sent", n_shown=3, n_near=0, message_id="<digest-1@labdigest.example>", sent=True)
    return did, ids


def msg(frm="reader@example.org", subject="Re: digest", body="", mid="<m1@x>", **headers):
    m = EmailMessage()
    m["From"], m["Subject"], m["Message-ID"] = frm, subject, mid
    for k, v in headers.items():
        m[k.replace("_", "-")] = v
    m.set_content(body)
    return email.message_from_bytes(m.as_bytes(), policy=email.policy.default)


def go(cfg, store, profile, m):
    return process_message(cfg, store, [profile], m, source="file")


def test_base36_roundtrip():
    for n in (0, 1, 35, 36, 12345, 10**9):
        assert from_base36(to_base36(n)) == n


def test_token_roundtrip_and_forgery(cfg):
    t = make_token(SECRET, 12, 3, "me")
    assert verify_token(SECRET, t, "me") == (12, 3)
    assert verify_token(SECRET, t, "someone-else") is None  # bound to the profile
    assert verify_token("another-secret", t, "me") is None
    forged = t[:-1] + ("0" if t[-1] != "0" else "1")
    assert verify_token(SECRET, forged, "me") is None
    assert verify_token(SECRET, "c-3-zzzzzz", "me") is None


def test_one_click_useful_draft_records_a_rating_with_comment(cfg, store, profile, digest):
    did, ids = digest
    body = "Optional comment below this line\n--------\nexactly my topic\n"
    r = go(cfg, store, profile, msg(subject=f"LD {make_token(SECRET, did, 2, 'me')} +", body=body))
    assert r.recorded == 1 and r.profile == "me"
    row = store.feedback_rows("me")[0]
    assert row["paper_id"] == ids[1] and row["rating"] == 1 and row["note"] == "exactly my topic"


def test_forged_token_is_ignored(cfg, store, profile, digest):
    did, _ = digest
    bad = make_token("not-the-secret", did, 1, "me")
    r = go(cfg, store, profile, msg(subject=f"LD {bad} +"))
    assert r.recorded == 0 and "signature" in r.ignored and store.feedback_rows("me") == []


def test_mail_from_an_unknown_address_is_ignored(cfg, store, profile, digest):
    did, _ = digest
    r = go(cfg, store, profile, msg(frm="attacker@evil.example", subject=f"LD {make_token(SECRET, did, 1, 'me')} +"))
    assert r.recorded == 0 and "not a known profile" in r.ignored and store.feedback_rows("me") == []


def test_same_message_id_twice_counts_once(cfg, store, profile, digest):
    did, _ = digest
    m = msg(subject=f"LD {make_token(SECRET, did, 1, 'me')} +", mid="<dup@x>")
    assert go(cfg, store, profile, m).recorded == 1
    again = go(cfg, store, profile, m)
    assert again.recorded == 0 and again.ignored == "already processed"
    assert len(store.feedback_rows("me")) == 1


def test_reply_lines_make_one_row_per_item(cfg, store, profile, digest):
    did, ids = digest
    body = "3 +\n5 -\n2 - too methods heavy\n\nOn Thu, Dec 3, 2026 at 8:00 AM Digest <labmail@example.org> wrote:\n> 1 +\n"
    r = go(cfg, store, profile, msg(body=body, In_Reply_To="<digest-1@labdigest.example>"))
    rows = {x["paper_id"]: x for x in store.feedback_rows("me")}
    assert r.recorded == 2  # item 5 does not exist in this digest; the quoted "1 +" is not the reader's own line
    assert rows[ids[2]]["rating"] == 1 and rows[ids[1]]["rating"] == -1 and rows[ids[1]]["note"] == "too methods heavy"
    assert ids[0] not in rows


def test_reply_to_another_profiles_digest_is_ignored(cfg, store, profile, digest):
    store.conn.execute("UPDATE digests SET profile='someone-else' WHERE id=?", (digest[0],))
    r = go(cfg, store, profile, msg(body="1 +\n", In_Reply_To="<digest-1@labdigest.example>"))
    assert r.recorded == 0 and store.feedback_rows("me") == []


def test_pause_and_resume_set_a_flag_not_a_file_edit(cfg, store, profile):
    before = (profile.dir / "profile.yaml").read_text() if hasattr(profile, "dir") else None
    r = go(cfg, store, profile, msg(subject="PAUSE", body="PAUSE\n", mid="<p1@x>"))
    assert r.commands == ["PAUSE"] and store.is_paused("me")
    go(cfg, store, profile, msg(subject="resume", body="resume\n", mid="<p2@x>"))
    assert not store.is_paused("me")
    if before is not None:
        assert (profile.dir / "profile.yaml").read_text() == before


def test_html_only_reply_still_parses(cfg, store, profile, digest):
    m = EmailMessage()
    m["From"], m["Subject"], m["Message-ID"], m["In-Reply-To"] = "reader@example.org", "Re: x", "<h1@x>", "<digest-1@labdigest.example>"
    m.set_content("x")
    m.clear_content()
    m.set_content("<div>1 +</div><div>3 - nope</div>", subtype="html")
    parsed = email.message_from_bytes(m.as_bytes(), policy=email.policy.default)
    assert go(cfg, store, profile, parsed).recorded == 2


def test_simulate_then_poll_files_round_trip(cfg, store, profile, digest):
    did, ids = digest
    simulate(cfg, store, profile, did, 1, "+", "nice one")
    simulate(cfg, store, profile, did, 2, "-", style="reply")
    res = poll(cfg, store, [profile], source="file")
    assert res.messages == 2 and res.recorded == 2
    assert {r["paper_id"]: r["rating"] for r in store.feedback_rows("me")} == {ids[0]: 1, ids[1]: -1}
    # files are moved aside so a re-poll finds nothing new
    assert poll_files(cfg, store, [profile]).messages == 0


def test_feedback_examples_feed_the_judge_prompt(cfg, store, profile, digest):
    did, ids = digest
    store.add_feedback("me", ids[0], 1, "keep these", "file", "<a#1>")
    store.add_feedback("me", ids[1], -1, "no", "file", "<a#2>")
    ex = feedback_examples(store, profile, 5)
    assert {e["rating"] for e in ex} == {1, -1}
    assert any(e["note"] == "keep these" for e in ex)
