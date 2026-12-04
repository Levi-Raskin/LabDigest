"""prepare-calibration: which own and cited works calibrate uses, and the weekly-volume projection from a sampled stream."""
import datetime as dt
import json
import shutil
import zlib
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from labdigest import cli, tuning
from labdigest.calibrate import calibrate, choose_threshold, format_report, stream_coverage
from labdigest.judge import Judge
from labdigest.llm import LlmServer
from labdigest.models import Paper

ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def paper(title, abstract, **kw):
    return Paper(source="openalex", title=title, abstract=abstract, doi=f"10.1234/{zlib.crc32(title.encode())}", published_at="2024-01-01", **kw)


DESCRIPTIVE = paper("A new Australopithecus partial skeleton from the Pliocene of Ethiopia",
                    "We describe cranial and postcranial remains of a hominin and compare their morphology with other australopiths.")
HOMININ_PHYLO = paper("Phylogenetic relationships of Homo naledi and other hominins",
                      "A cladistic analysis of craniodental characters places the species among early Homo and other hominins.")
NOVEL_METHOD = paper("Shape variation in Neanderthal crania",
                     "Here we develop a novel statistical framework for landmark data and apply it to Neanderthal crania.")
UNRELATED = paper("Posterior approximations for tree-structured models",
                  "We propose variational posteriors over tree space and show better mixing in simulation studies.")
ISOTOPES = paper("Enamel isotopes and diet in Pleistocene hominins",
                 "Stable isotope ratios of tooth enamel show diet differences among hominin groups at a cave site.")


def test_cited_paleoanthropology_is_dropped_unless_phylogenetic_or_a_new_method():
    d = {x.paper.title: x for x in tuning.choose_cited([DESCRIPTIVE, HOMININ_PHYLO, NOVEL_METHOD, UNRELATED, ISOTOPES], tuning.TuningRules.default())}
    assert not d[DESCRIPTIVE.title].keep and "without an exception" in d[DESCRIPTIVE.title].reason
    assert not d[ISOTOPES.title].keep
    assert d[HOMININ_PHYLO.title].keep and "kept:" in d[HOMININ_PHYLO.title].reason  # 1. directly relevant
    assert d[NOVEL_METHOD.title].keep and "kept:" in d[NOVEL_METHOD.title].reason  # 3. novel method developed and applied
    assert d[UNRELATED.title].keep and d[UNRELATED.title].reason == "no topic rule applies"  # not paleoanthropology at all


def test_own_works_drop_dataset_records_duplicates_and_listed_titles():
    own = [paper("Estimating divergence times with the unresolved fossilized birth-death process", "A method paper with enough words to count."),
           paper("Data and code from: Estimating divergence times with the unresolved fossilized birth-death process",
                 "The same abstract in a data record, long enough to count as an abstract."),
           paper("Estimating Divergence Times With the Unresolved Fossilized Birth-Death Process", "The preprint of the same method paper, long enough."),
           paper("STEM-LM: spatio-temporal species distribution modeling", "A language-model approach to species distributions, long enough."),
           paper("A paper without an abstract", "short")]
    rules = tuning.TuningRules.default()
    rules.own_exclude.append("STEM-LM")
    got = {d.paper.title: d for d in tuning.choose_own(own, rules)}
    assert [d.keep for d in got.values()] == [True, False, False, False, False]
    reasons = [d.reason for d in got.values()]
    assert "title matches" in reasons[1] and "duplicate" in reasons[2] and "STEM-LM" in reasons[3] and "no abstract" in reasons[4]


def write_bootstrap(lp, own_in_generated=(), cited=(), works=()):
    d = lp.path / ".bootstrap"
    d.mkdir(exist_ok=True)
    (d / "calibration.json").write_text(json.dumps({"own": [p.model_dump() for p in own_in_generated], "cited": [p.model_dump() for p in cited]}))
    (d / "works.json").write_text(json.dumps([p.model_dump() | {"weight": 1.0, "clustered": True} for p in works]))
    return d


def test_prepare_rebuilds_calibration_json_keeps_the_generated_list_and_can_be_rerun(profile):
    cited = [DESCRIPTIVE, HOMININ_PHYLO, NOVEL_METHOD, UNRELATED, ISOTOPES]
    own = [paper("Own method paper", "A Bayesian method for morphological characters on trees, with a long enough abstract.")]
    d = write_bootstrap(profile, cited=cited, works=own)
    r = tuning.prepare(profile)
    assert (r.own_used, r.cited_total, r.cited_dropped, r.cited_kept, r.cited_used) == (1, 5, 2, 3, 3)
    doc = json.loads((d / "calibration.json").read_text())
    assert doc["prepared_by"] == tuning.MARKER and len(doc["own"]) == 1 and len(doc["cited"]) == 3
    assert DESCRIPTIVE.title not in [p["title"] for p in doc["cited"]]
    assert len(json.loads((d / tuning.GENERATED).read_text())["cited"]) == 5  # the original is untouched
    report = (d / "tuning-report.txt").read_text()
    assert DESCRIPTIVE.title[:40] in report and "left out" in report and "kept:" in report
    # a second run starts again from the generated list, so loosening a rule brings works back
    (profile.path / "tuning.yaml").write_text(yaml.safe_dump({"cited": {"topics": []}}))
    r2 = tuning.prepare(profile)
    assert (r2.cited_dropped, r2.cited_used) == (0, 5) and r2.rules_file
    from labdigest.calibrate import load_positives

    assert [len(x) for x in load_positives(profile)] == [1, 5]  # calibrate reads the rebuilt file


def test_rules_file_sets_the_sample_size_exclusions_and_topics(profile):
    cited = [paper(f"Cited method {i}", "Posterior approximations for trees, with a long enough abstract here.") for i in range(10)]
    own = [paper("Keep me", "A long enough abstract about phylogenetic models and shapes."),
           paper("Dental dichotomy in mammals", "A long enough abstract about teeth and performance trade-offs.")]
    write_bootstrap(profile, cited=cited, works=own)
    (profile.path / "tuning.yaml").write_text(yaml.safe_dump({"own": {"exclude": ["dental dichotomy"]}, "cited": {"max": 4}}))
    r = tuning.prepare(profile)
    assert (r.own_used, r.own_dropped, r.cited_kept, r.cited_used) == (1, 1, 10, 4)
    cal = profile.path / ".bootstrap" / "calibration.json"
    first = sorted(p["title"] for p in json.loads(cal.read_text())["cited"])
    assert tuning.prepare(profile).cited_used == 4
    assert sorted(p["title"] for p in json.loads(cal.read_text())["cited"]) == first  # the same sample every time
    assert tuning.prepare(profile, max_cited=2).cited_used == 2  # the command-line number wins over the file
    (profile.path / "tuning.yaml").write_text(yaml.safe_dump({"cited": {"topics": [{"name": "cooking", "when_any": ["Cited method [0-4]\\b"]}]}}))
    assert tuning.prepare(profile).cited_dropped == 5


def test_a_fresh_bootstrap_output_replaces_the_remembered_generated_list(profile):
    write_bootstrap(profile, cited=[UNRELATED], works=[])
    tuning.prepare(profile)
    write_bootstrap(profile, cited=[UNRELATED, HOMININ_PHYLO, NOVEL_METHOD], works=[])  # bootstrap ran again (no marker)
    assert tuning.prepare(profile).cited_total == 3


@pytest.mark.parametrize("text, message", [("own: [", "not valid YAML"), ("- a\n- b\n", "must be a mapping"),
                                           ("cited: {max: -1}", "whole number"),
                                           ("own: {exclude: ['(']}", "not a valid pattern"),
                                           ("cited: {topics: [{name: x}]}", "when_any")])
def test_a_bad_rules_file_is_explained(profile, text, message):
    write_bootstrap(profile, cited=[UNRELATED], works=[])
    (profile.path / "tuning.yaml").write_text(text)
    with pytest.raises(ValueError, match=message):
        tuning.prepare(profile)


def test_prepare_without_bootstrap_files_says_what_to_run(profile):
    with pytest.raises(FileNotFoundError, match="labdigest bootstrap"):
        tuning.prepare(profile)


def test_command_line(tmp_path, monkeypatch):
    for d in ("templates", "setup_steps", "deploy"):
        shutil.copytree(ROOT / d, tmp_path / d)
    (tmp_path / "pyproject.toml").write_text("")
    c = yaml.safe_load((ROOT / "config.local.yaml").read_text())
    (tmp_path / "config.local.yaml").write_text(yaml.safe_dump(c))
    (tmp_path / ".env").write_text("OWNER_EMAIL=owner@example.org\n")
    pdir = tmp_path / "profiles" / "demo"
    pdir.mkdir(parents=True)
    shutil.copy(ROOT / "profiles" / "example" / "profile.yaml", pdir / "profile.yaml")
    shutil.copy(ROOT / "profiles" / "example" / "interests.md", pdir / "interests.md")
    prof = yaml.safe_load((pdir / "profile.yaml").read_text())
    prof.update(name="demo", enabled=True, threshold=7)
    (pdir / "profile.yaml").write_text(yaml.safe_dump(prof))
    monkeypatch.setenv("LABDIGEST_HOME", str(tmp_path))
    for k in ("OWNER_EMAIL", "LABDIGEST_CONFIG"):
        monkeypatch.delenv(k, raising=False)
    cli._VERBOSE["on"] = False
    r = runner.invoke(cli.app, ["prepare-calibration", "--profile", "demo"])
    assert r.exit_code == 1 and "labdigest bootstrap" in r.output  # one sentence, not a traceback
    b = pdir / ".bootstrap"
    b.mkdir()
    (b / "calibration.json").write_text(json.dumps({"own": [], "cited": [DESCRIPTIVE.model_dump(), UNRELATED.model_dump()]}))
    (b / "works.json").write_text(json.dumps([paper("My own paper", "A long enough abstract about phylogenetic methods.").model_dump()]))
    r = runner.invoke(cli.app, ["prepare-calibration", "--profile", "demo"])
    assert r.exit_code == 0 and "own works used: 1" in r.output and "1 left out as topics you would not read" in r.output
    (pdir / "tuning.yaml").write_text("cited: {max: nope}")
    r = runner.invoke(cli.app, ["prepare-calibration", "--profile", "demo"])
    assert r.exit_code == 1 and "whole number" in r.output and "Traceback" not in r.output
    assert "--negatives" in runner.invoke(cli.app, ["calibrate", "--help"]).output


# --------------------------------------------------------------------------- the weekly volume of a sampled stream
def test_a_sampled_stream_projects_the_volume_of_the_whole_stream():
    stream = [9] * 2 + [3] * 8  # 10 judged papers that stand for 100 stored ones over 7 days
    c = choose_threshold([9] * 10, stream, stream_days=7, stream_scale=10.0)
    assert c.weekly[9] == pytest.approx(20) and c.weekly[5] == pytest.approx(20)
    assert choose_threshold([9] * 10, stream, stream_days=7).weekly[9] == pytest.approx(2)  # unscaled: as before


def test_the_stored_papers_cover_only_the_days_they_span(cfg, store):
    today = dt.date.today()
    assert stream_coverage(store, 14) == (0, 14)
    for i, back in enumerate((0, 1, 3)):
        store.upsert_paper(Paper(source="arxiv", title=f"p{i}", arxiv_id=f"2612.{i + 300:05d}", published_at=(today - dt.timedelta(days=back)).isoformat(),
                                 categories=["q-bio.PE"], abstract="An abstract that is long enough to be judged by the model here."))
    store.upsert_paper(Paper(source="arxiv", title="no abstract", arxiv_id="2612.00400", published_at=today.isoformat(), categories=["q-bio.PE"]))
    assert stream_coverage(store, 14) == (3, 4)  # three judgeable papers over four days, not fourteen
    assert stream_coverage(store, 2) == (2, 2)


def test_calibrate_scales_a_sampled_stream_and_says_so(cfg, store, profile):
    today = dt.date.today().isoformat()
    for i in range(20):  # 5 keyword papers (the fake model scores them 8) among 20 stored today
        kw = "A new coalescent polymorphism method for population samples." if i < 5 else "Graph neural networks predict traffic with attention."
        store.upsert_paper(Paper(source="arxiv", title=f"S{i}", arxiv_id=f"2612.{i + 500:05d}", published_at=today, categories=["cs.LG"], abstract=kw + " More words."))
    d = profile.path / ".bootstrap"
    d.mkdir(exist_ok=True)
    own = [paper(f"Coalescent polymorphism study {i}", "We study coalescent models and polymorphism detection with a new Bayesian method here.") for i in range(6)]
    (d / "calibration.json").write_text(json.dumps({"own": [p.model_dump() for p in own], "cited": []}))
    srv = LlmServer(cfg, "judge", sleep=lambda s: None)
    srv.start()
    try:
        res = calibrate(cfg, store, profile, Judge(srv, profile), stream_limit=10, write=False)
    finally:
        srv.stop()
    assert (res.n_stream, res.stream_pool, res.stream_days) == (10, 20, 1)
    judged_hits = round(res.choice.weekly[8] / (2 * 7))  # hits among the 10 judged, times 2 (pool/sample), times 7 days per week
    assert res.choice.weekly[8] == pytest.approx(judged_hits * 2 * 7)
    assert "sampled from 20 stored over 1 days" in format_report(res)


def test_only_works_the_judge_recognises_count_against_the_prefilter(cfg, store, profile, monkeypatch):
    own = [paper(f"Coalescent polymorphism study {i}", "We study coalescent models and polymorphism detection with a new Bayesian method here.") for i in range(6)]
    cited = [paper("Cited coalescent paper", "A coalescent polymorphism method that the model scores as relevant, with enough words."),
             paper("Cited neural network paper", "Dropout prevents overfitting in deep neural networks for images, with enough words.")]
    d = profile.path / ".bootstrap"
    d.mkdir(exist_ok=True)
    (d / "calibration.json").write_text(json.dumps({"own": [p.model_dump() for p in own], "cited": [p.model_dump() for p in cited]}))
    seen = {}

    def spy(cfg_, store_, lp_, embed_llm, positives, stream, useful=()):
        seen["titles"] = sorted(p.title for p in positives)
        return None, {}, []

    monkeypatch.setattr("labdigest.calibrate.check_prefilter", spy)
    srv = LlmServer(cfg, "judge", sleep=lambda s: None)
    srv.start()
    try:
        calibrate(cfg, store, profile, Judge(srv, profile), write=False)
    finally:
        srv.stop()
    assert "Cited coalescent paper" in seen["titles"] and "Cited neural network paper" not in seen["titles"]
    assert len(seen["titles"]) == 7
