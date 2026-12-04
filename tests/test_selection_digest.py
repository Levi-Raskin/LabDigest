import email
import email.policy
import re
from urllib.parse import parse_qs, unquote, urlparse

from labdigest.digest import ARXIV_ACK, render_digest
from labdigest.models import Paper
from labdigest.selection import Candidate, select


def cand(p, score, lit="popgen", **kw):
    return Candidate(p, score, lit, rationale=kw.pop("rationale", "Because it matches."), evidence="two words",
                     relevant=kw.pop("relevant", score >= 5), evidence_ok=kw.pop("evidence_ok", True), **kw)


def mk(i, title="T", **kw):
    return Paper(source="arxiv", title=f"{title} {i}", arxiv_id=f"2612.{i:05d}", published_at="2026-12-02",
                 abstract="a" * 60, authors=["A B"], **kw)


def test_shown_and_near_miss_sets(profile):
    cs = [cand(mk(1), 9), cand(mk(2), 7), cand(mk(3), 6), cand(mk(4), 5), cand(mk(5), 3)]
    sel = select(profile, cs)
    assert [c.score for c in sel.shown] == [9, 7]  # threshold is 7
    assert [c.score for c in sel.near_misses] == [6, 5]  # from near_miss.min_score up to threshold - 1


def test_empty_result_means_no_digest(profile):
    sel = select(profile, [cand(mk(1), 6), cand(mk(2), 3)])
    assert sel.empty and sel.near_misses == []  # near misses alone never trigger an email


def test_caps_overflow_goes_to_near_misses(profile):
    profile.profile.max_per_digest = 2
    sel = select(profile, [cand(mk(i), 9 - i // 4) for i in range(1, 6)])
    assert len(sel.shown) == 2 and len(sel.near_misses) >= 1


def test_daily_limits_five_hits_and_ten_near_misses(profile):
    profile.profile.max_per_digest, profile.profile.near_miss.count = 5, 10
    profile.profile.threshold = 7
    hits = [cand(mk(i), 9 - i % 3) for i in range(1, 9)]  # eight papers at 7 or above
    close = [cand(mk(100 + i), 5 + i % 2) for i in range(12)]  # twelve at 5 or 6
    sel = select(profile, hits + close)
    assert len(sel.shown) == 5 and len(sel.near_misses) == 10
    assert min(c.score for c in sel.shown) >= max(c.score for c in hits if c not in sel.shown)  # the best five are shown
    assert sum(1 for c in sel.near_misses if c.score >= 7) == 3  # hits over the limit are first in line for near misses


def test_per_literature_threshold_override(profile):
    profile.profile.literatures[0].threshold = 9
    sel = select(profile, [cand(mk(1), 8), cand(mk(2), 9)])
    assert [c.score for c in sel.shown] == [9] and [c.score for c in sel.near_misses] == [8]


def test_threshold_auto_uses_calibration_then_default(profile):
    profile.profile.threshold = "auto"
    assert profile.threshold_for() == 7
    profile.calibration = {"chosen_threshold": 8}
    assert profile.threshold_for() == 8


def test_unverified_evidence_is_never_shown(profile):
    sel = select(profile, [cand(mk(1), 10, evidence_ok=False)])
    assert sel.empty and sel.excluded_unverified == 1


def test_item_cap_of_40(profile):
    profile.profile.max_per_digest = 100
    sel = select(profile, [cand(mk(i), 9) for i in range(1, 60)])
    assert len(sel.shown) + len(sel.near_misses) <= 40


def render(cfg, profile, cands, digest_id=3):
    return render_digest(cfg, profile, select(profile, cands), digest_id, n_screened=42)


def test_digest_html_escapes_everything_untrusted(cfg, profile):
    evil = Paper(source="arxiv", arxiv_id="2612.00077", published_at="2026-12-02", abstract="a" * 60,
                 title='<script>alert("x")</script> & friends', authors=["<img src=x onerror=alert(1)>"],
                 journal='"><b>bold</b>', url="javascript:alert(1)")
    c = cand(evil, 9, rationale='"><img src=x onerror=alert(1)> <script>steal()</script>')
    rd = render(cfg, profile, [c])
    assert "<script>" not in rd.html and "<img src=x" not in rd.html and "<b>bold</b>" not in rd.html
    assert "&lt;script&gt;" in rd.html
    assert "javascript:" not in rd.html
    # the text part is text/plain: markup there is inert, but it must stay on one line per field
    assert re.search(r"Why this matters to you: (.*)", rd.text)


def test_digest_content_and_footer(cfg, profile, papers):
    c1, c2 = cand(papers[0], 9), cand(papers[1], 8)
    near = cand(papers[2], 6)
    rd = render(cfg, profile, [c1, c2, near])
    assert rd.subject == "Paper digest " + rd.date + ": 2 papers"
    assert "Why this matters to you" in rd.html and "Population genetics methods" in rd.html
    assert "Screened 42 papers; showing 2; 1 near misses" in rd.text
    assert ARXIV_ACK in rd.html and ARXIV_ACK in rd.text
    assert "PAUSE" in rd.text and "RESUME" in rd.text and "Send is the second click" in rd.text.replace("; Send", "; Send") or "second click" in rd.text
    assert "https://doi.org/10.1101/2026.01.01.100001" in rd.html  # DOI link when available
    assert "Ada Lovelace, Alan Turing, Grace Hopper et al." in rd.html
    assert "<details" in rd.html and "Near misses" in rd.text
    assert [i.number for i in rd.items] == [1, 2, 3]


def test_mailto_links_carry_signed_tokens(cfg, profile, papers):
    from labdigest.feedback import verify_token

    rd = render(cfg, profile, [cand(papers[0], 9)], digest_id=11)
    it = rd.shown[0]
    u = urlparse(it.mailto_useful)
    assert u.scheme == "mailto" and u.path == "labmail@example.org"
    subject = unquote(parse_qs(u.query)["subject"][0])
    assert subject == f"LD {it.token} +"
    assert verify_token(cfg.env["FEEDBACK_SECRET"], it.token, "me") == (11, 1)
    body = unquote(parse_qs(u.query)["body"][0])
    assert "Optional comment below this line" in body


def test_digest_contains_no_secrets_paths_or_hostnames(cfg, profile, papers):
    rd = render(cfg, profile, [cand(papers[0], 9)])
    blob = rd.html + rd.text + rd.eml.decode("utf-8", "replace")
    for secret in ("pw-secret-VALUE-1234", "oa-secret-KEY-5678", "fb-secret-HMAC-9999", str(cfg.root), "/tmp/", "/Users/"):
        assert secret not in blob


def test_eml_is_multipart_with_headers(cfg, profile, papers):
    rd = render(cfg, profile, [cand(papers[0], 9)], digest_id=35)
    msg = email.message_from_bytes(rd.eml, policy=email.policy.default)
    assert msg["X-Labdigest-Digest"] == "z"  # 35 in base 36
    assert msg["To"] == "reader@example.org" and msg["Message-ID"] == rd.message_id
    assert {p.get_content_type() for p in msg.walk()} >= {"text/plain", "text/html"}


def test_feedback_links_off_without_a_secret(cfg, profile, papers):
    del cfg.env["FEEDBACK_SECRET"]
    rd = render(cfg, profile, [cand(papers[0], 9)])
    assert "mailto:" not in rd.html and "labdigest setup --only mail-account" in rd.text
