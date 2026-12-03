"""`labdigest add-user`: the guided flow that turns an ORCID into a profile, one confirmation at a time."""
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from labdigest import onboard
from labdigest.bootstrap import Inputs
from labdigest.http import make_http
from labdigest.profiles import load_profile
from labdigest.store import Store
from tests.openalex_fixtures import TRANSPORT
from tests.test_bootstrap import GOOD

ORCID = "0000-0001-2345-6789"


class RuleIO:
    """Answers each prompt by the first rule whose key appears in it; records everything said."""

    def __init__(self, **rules):
        self.rules, self.said, self.asked = rules, [], []

    def say(self, text=""):
        self.said.append(text)

    def ask(self, prompt):
        self.asked.append(prompt)
        for key, answer in self.rules.items():
            if key.replace("_", " ").lower() in prompt.lower():
                return answer(self.said) if callable(answer) else answer
        raise AssertionError(f"unexpected question: {prompt!r}")

    @property
    def text(self):
        return "\n".join(self.said)


class FakeModels:
    @contextmanager
    def embedder(self):
        yield lambda texts: np.array([[1.0, 0.0] if "polymorphism" in t else [0.0, 1.0] for t in texts], dtype=np.float32)

    @contextmanager
    def embed_server(self):
        yield None

    @contextmanager
    def judge(self):
        yield object()


@pytest.fixture
def env(cfg, monkeypatch):
    cfg.env["OPENALEX_API_KEY"] = "oa-secret-KEY-5678"
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    http = make_http(cfg, transport=TRANSPORT)
    store = Store(cfg.db_path)
    calls = {"fetch": 0, "calibrate": 0}

    def fake_fetch(*a, **k):
        calls["fetch"] += 1
        return SimpleNamespace(total_new=4, failed=0)

    def fake_calibrate(*a, **k):
        calls["calibrate"] += 1
        return SimpleNamespace()

    monkeypatch.setattr(onboard, "chat_fn", lambda srv: (lambda msgs: GOOD))
    monkeypatch.setattr(onboard, "Judge", lambda srv, lp: object())
    monkeypatch.setattr(onboard, "run_fetch", fake_fetch)
    monkeypatch.setattr(onboard, "calibrate", fake_calibrate)
    monkeypatch.setattr(onboard, "format_report", lambda cal: "Threshold set to 7 (stubbed report).")
    monkeypatch.setattr(onboard, "preview", lambda *a, **k: SimpleNamespace(path="", n_shown=2, n_near=1, n_papers=9, note="stubbed preview"))
    yield SimpleNamespace(cfg=cfg, http=http, store=store, calls=calls)
    store.close()
    http.close()


def run(env, io, **inp):
    inp.setdefault("name", "fiona")
    inp.setdefault("orcid", ORCID)
    inp.setdefault("email", "fiona@example.org")
    return onboard.add_user(env.cfg, env.store, io, Inputs(**inp), models=FakeModels(), http=env.http)


HAPPY = {"Is this you": "y", "anything to add": "", "How many years back": "", "accept them now": "y", "Fetch them now": "y",
         "Enable the profile": "y"}


def live(cfg, name="fiona"):
    return cfg.profiles_dir / name


def test_full_flow_ends_enabled_only_after_the_final_yes_and_sends_nothing(env):
    io = RuleIO(**HAPPY)
    res = run(env, io)
    assert res.accepted and res.calibrated and res.enabled
    assert env.calls == {"fetch": 1, "calibrate": 1}
    assert load_profile(live(env.cfg), env.cfg).profile.enabled is True
    assert "Nothing has been emailed" in io.text
    for secret in ("oa-secret-KEY-5678",):
        assert secret not in io.text


def test_the_profile_stays_disabled_when_the_last_question_is_no(env):
    io = RuleIO(**{**HAPPY, "Enable the profile": "n"})
    res = run(env, io)
    assert res.accepted and not res.enabled
    assert yaml.safe_load((live(env.cfg) / "profile.yaml").read_text())["enabled"] is False
    assert "labdigest profile enable fiona" in io.text


def test_a_profile_folder_starts_disabled_and_stays_that_way_unless_accepted(env):
    io = RuleIO(**{**HAPPY, "accept them now": ""})  # Enter = No
    res = run(env, io)
    assert not res.accepted and not res.enabled and env.calls == {"fetch": 0, "calibrate": 0}
    f = live(env.cfg)
    assert (f / "interests.draft.md").exists() and (f / "profile.draft.yaml").exists()
    assert not (f / "interests.md").exists()
    assert yaml.safe_load((f / "profile.yaml").read_text())["enabled"] is False
    assert "bootstrap --profile fiona --accept" in io.text


def test_declining_the_fetch_skips_it_but_still_calibrates_from_what_is_stored(env):
    io = RuleIO(**{**HAPPY, "Fetch them now": "n"})
    res = run(env, io)
    assert res.calibrated and env.calls == {"fetch": 0, "calibrate": 1}


def test_an_existing_profile_with_content_is_never_touched(env):
    f = live(env.cfg)
    f.mkdir(parents=True)
    (f / "interests.md").write_text("# About me\nMine.\n\n# Literature: x\n## What I work on\nThings.\n")
    (f / "profile.yaml").write_text(yaml.safe_dump({"name": "fiona", "email": "a@example.org", "enabled": True, "threshold": 7,
                                                    "literatures": [{"id": "x", "title": "X", "arxiv_categories": ["q-bio.PE"]}]}))
    before = {p.name: p.read_text() for p in f.iterdir()}
    io = RuleIO()  # any question would be a failure
    res = run(env, io)
    assert not res.accepted and "already exists with content" in io.text and "Nothing was changed" in io.text
    assert {p.name: p.read_text() for p in f.iterdir()} == before
    assert io.asked == []


def test_no_openalex_key_points_at_the_setup_step_and_creates_nothing(env):
    env.cfg.env.pop("OPENALEX_API_KEY")
    io = RuleIO()
    res = run(env, io)
    assert "labdigest setup --only openalex-key" in io.text and not res.accepted
    assert not live(env.cfg).exists()


def test_not_me_stops_before_any_model_work(env, monkeypatch):
    monkeypatch.setattr(onboard.bs, "bootstrap", lambda *a, **k: pytest.fail("must not draft for the wrong person"))
    io = RuleIO(**{**HAPPY, "Is this you": "n"})
    res = run(env, io)
    assert not res.accepted and "not you" in io.text.lower()
    assert not (live(env.cfg) / "interests.draft.md").exists()


def test_name_search_makes_the_person_pick_and_the_pick_is_the_right_author(env):
    def pick_nowhere(said):
        lines = [l for l in said if l.strip().startswith(("1.", "2."))]
        return next(l.strip()[0] for l in lines if "University of Nowhere" in l)

    io = RuleIO(**{**HAPPY, "Enter the number of the match": pick_nowhere})
    res = run(env, io, orcid="", full_name="Fiona Fake")
    assert "These authors match" in io.text and "not rating papers" in io.text
    assert res.accepted and res.enabled


def test_none_of_the_matches_stops_with_guidance(env):
    io = RuleIO(**{"Enter the number of the match": "none"})
    res = run(env, io, orcid="", full_name="Fiona Fake")
    assert not res.accepted and "labdigest bootstrap --dois" in io.text
    assert yaml.safe_load((live(env.cfg) / "profile.yaml").read_text())["enabled"] is False


def test_asking_for_an_orcid_explains_where_to_find_one(env):
    io = RuleIO(**{**HAPPY, "Your ORCID iD": ORCID})
    res = run(env, io, orcid="")
    assert "orcid.org" in io.text and "four groups of four digits" in io.text and res.enabled


def test_a_malformed_orcid_falls_back_to_a_name_search_instead_of_failing(env):
    io = RuleIO(**{**HAPPY, "Your ORCID iD": "12345", "Your full name": "Fiona Fake", "Your institution": "",
                   "Enter the number of the match": lambda said: next(l.strip()[0] for l in said if "University of Nowhere" in l and l.strip()[:2] in ("1.", "2."))})
    res = run(env, io, orcid="")
    assert "does not look like an ORCID" in io.text and res.accepted


def test_a_failing_model_is_reported_in_one_sentence_and_leaves_the_folder_disabled(env, monkeypatch):
    from labdigest.llm import LlmFatal

    def boom(*a, **k):
        raise LlmFatal("the model crashed twice")
    monkeypatch.setattr(onboard.bs, "bootstrap", boom)
    io = RuleIO(**HAPPY)
    res = run(env, io)
    assert "Stopped: the model crashed twice" in io.text and not res.accepted and not res.enabled
    assert yaml.safe_load((live(env.cfg) / "profile.yaml").read_text())["enabled"] is False


def test_slug_name():
    assert onboard.slug_name("Fiona O'Fake-Smith") == "fiona-o-fake-smith"
    assert onboard.slug_name("!!!") == "user"
