import json

import pytest

from labdigest.calibrate import calibrate, choose_threshold, format_report, load_positives, pick_negatives
from labdigest.judge import Judge
from labdigest.llm import LlmServer
from labdigest.models import Paper

# 20 own-work scores: 18 at >=8, one at 6, one at 3  -> recall 0.90 at 8, 0.95 at 6..., see below
OWN = [9] * 10 + [8] * 8 + [6, 3]


def test_picks_the_highest_threshold_that_keeps_target_recall():
    c = choose_threshold(OWN, [], stream_days=14)
    # recall: 9 -> 0.50, 8 -> 0.90, 7 -> 0.90, 6 -> 0.95, 5 -> 0.95
    assert c.threshold == 8 and c.target_value == 8 and not c.warnings
    assert c.recall_own[8] == pytest.approx(0.90) and c.recall_own[9] == pytest.approx(0.50)


def test_volume_cap_raises_the_threshold_one_step_while_recall_holds():
    # stream of 14 days: 60 papers at 8+, 10 more at 7 -> at 7: 70/2 = 35 per week; at 8: 30 per week; at 9: 10 per week
    stream = [9] * 20 + [8] * 40 + [7] * 10
    own = [9] * 8 + [8] * 12  # recall 0.4 at 9 -> below min_recall 0.75; 1.0 at 8
    c = choose_threshold(own, stream, stream_days=14, max_items_per_week=25)
    assert c.target_value == 8 and c.weekly[8] == pytest.approx(30)
    assert c.threshold == 8  # 9 would fit the volume but recall on own works would fall to 40%
    assert any("broad" in w for w in c.warnings)  # no value satisfies both: keep target value and warn


def test_no_weekly_cap_keeps_the_recall_target_whatever_the_volume():
    own, stream = [9] * 12 + [8] * 8, [9] * 10 + [8] * 50  # 30 a week at 8: over a cap of 20, so a cap would raise it
    capped = choose_threshold(own, stream, stream_days=14, max_items_per_week=20, min_recall=0.5)
    free = choose_threshold(own, stream, stream_days=14, max_items_per_week=None, min_recall=0.5)
    assert capped.threshold == 9 and free.threshold == free.target_value == 8
    assert free.weekly[8] == pytest.approx(30) and not free.warnings  # volume is still reported, never a reason to raise it


def test_config_accepts_a_null_weekly_cap_and_defaults_to_none():
    from labdigest.config import CalibrationCfg
    assert CalibrationCfg().max_items_per_week is None
    assert CalibrationCfg(max_items_per_week=25).max_items_per_week == 25


def test_volume_cap_raises_threshold_when_recall_allows_it():
    stream = [9] * 10 + [8] * 40  # at 8: 50 / 2 = 25.. make it exceed: 14 days -> 25/week; use 12 days
    own = [9] * 19 + [8]  # recall 0.95 at 9
    c = choose_threshold(own, stream, stream_days=14, max_items_per_week=20)
    assert c.target_value == 9  # highest value with recall >= 0.90 is already 9
    c2 = choose_threshold([9] * 12 + [8] * 8, [9] * 10 + [8] * 50, stream_days=14, max_items_per_week=20, target_recall=0.9)
    assert c2.target_value == 8 and c2.weekly[8] == pytest.approx(30) and c2.weekly[9] == pytest.approx(5)
    # recall at 9 is 0.60 < min_recall 0.75: not allowed; with a lower min_recall the step up is taken
    c3 = choose_threshold([9] * 12 + [8] * 8, [9] * 10 + [8] * 50, stream_days=14, max_items_per_week=20, min_recall=0.5)
    assert c3.threshold == 9 and not any("broad" in w for w in c3.warnings)


def test_no_value_reaches_target_recall_uses_lowest_and_warns():
    c = choose_threshold([4, 4, 3, 5, 2], [], stream_days=14)
    assert c.threshold == 5 and c.warnings


def test_no_positives_keeps_the_default_of_seven():
    c = choose_threshold([], [9, 8], stream_days=14)
    assert c.threshold == 7 and c.warnings


def test_weekly_volume_projection():
    c = choose_threshold([9] * 10, [9] * 4 + [6] * 10, stream_days=7)
    assert c.weekly[9] == pytest.approx(4) and c.weekly[5] == pytest.approx(14)


# --------------------------------------------------------------------------- end to end with the fake llama server
def make_cal_files(lp):
    d = lp.path / ".bootstrap"
    d.mkdir(exist_ok=True)
    own = [Paper(source="openalex", title=f"Coalescent polymorphism study {i}", doi=f"10.1234/own{i}", published_at="2024-01-01",
                 abstract="We study coalescent models and polymorphism detection with a new Bayesian method here.") for i in range(6)]
    own.append(Paper(source="openalex", title="Unrelated cooking paper", doi="10.1234/own99", published_at="2024-01-01",
                     abstract="A study of sourdough fermentation and bread texture over many weeks of baking."))
    cited = [Paper(source="openalex", title="Cited phylogenetic work", doi="10.1234/cit1", published_at="2020-01-01",
                   abstract="Phylogenetic inference with coalescent priors is described in considerable detail here.")]
    (d / "calibration.json").write_text(json.dumps({"own": [p.model_dump() for p in own], "cited": [p.model_dump() for p in cited]}))


def seed_store(store, make_papers):
    import datetime as dt

    today = dt.date.today().isoformat()
    for i in range(12):
        store.upsert_paper(Paper(source="arxiv", title=f"Graph networks {i}", arxiv_id=f"2612.{i + 100:05d}", published_at=today,
                                 categories=["cs.LG"], abstract="Graph neural networks predict traffic with attention over sensor data."))
    for i in range(4):
        store.upsert_paper(Paper(source="arxiv", title=f"Coalescent news {i}", arxiv_id=f"2612.{i + 200:05d}", published_at=today,
                                 categories=["q-bio.PE"], abstract="A new coalescent polymorphism method for population samples."))


@pytest.fixture
def judge(cfg, profile):
    srv = LlmServer(cfg, "judge", sleep=lambda s: None)
    srv.start()
    yield Judge(srv, profile)
    srv.stop()


def test_calibrate_builds_labels_from_fixtures_and_writes_calibration_json(cfg, store, profile, judge):
    make_cal_files(profile)
    seed_store(store, None)
    assert [len(x) for x in load_positives(profile)] == [7, 1]
    negs = pick_negatives(store, profile, 10)
    assert negs and all("cs.LG" in p.categories for p in negs)  # only categories unrelated to every literature
    res = calibrate(cfg, store, profile, judge)
    # the fake model scores keyword papers 8 and the rest 2: 6 of 7 own works score 8 -> recall 0.857 at 8
    assert res.n_own == 7 and res.n_cited == 1 and res.n_neg > 0 and res.n_stream == 16
    assert res.threshold in (5, 6, 7, 8) and res.choice.recall_own[8] == pytest.approx(6 / 7)
    saved = json.loads((profile.path / "calibration.json").read_text())
    assert saved["chosen_threshold"] == res.threshold and saved["counts"]["own"] == 7
    assert store.last_calibration("me")["chosen_threshold"] == res.threshold
    # `threshold: auto` now follows the calibrated value
    profile.profile.threshold = "auto"
    assert profile.threshold_for() == res.threshold
    text = format_report(res)
    assert "proxy labels" in text and "recall on own works" in text
    assert "Unrelated cooking paper" in text  # lowest-scoring own work is shown for the person to read


def test_calibrate_without_positives_keeps_default_and_says_so(cfg, store, profile, judge):
    res = calibrate(cfg, store, profile, judge, write=False)
    assert res.threshold == 7 and any("bootstrap" in w for w in res.warnings)
