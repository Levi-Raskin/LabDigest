"""Choose which of the person's own works and cited works `labdigest calibrate` treats as positives.

`calibrate` assumes that everything a person wrote or cited is something they would want to read. That is
not true for everybody: someone who cites a great deal of one field they do not want to read about would
see the threshold and the prefilter bent towards that field. This module rebuilds
`.bootstrap/calibration.json` from two inputs and one optional rules file, with no model involved:

* the person's own works (`.bootstrap/works.json`), minus dataset records, duplicates and any title they list
  under `own: exclude:` in `tuning.yaml`;
* the works those papers cite (the generated list is kept untouched in `.bootstrap/calibration.as-generated.json`),
  minus works on a topic the person does not want to read, unless the work also matches one of the topic's
  exceptions, then capped at a sample size so that calibration stays affordable.

The built-in topic is paleoanthropology, bioanthropology and skeletal or dental morphology, with two exceptions
that keywords can recognise: phylogenetic or hominin inference, and a novel method (a result that is only
"really cool" cannot be recognised by keywords, so it is left out of the positives). Everything is a plain case-insensitive regular expression in
`profiles/<name>/tuning.yaml`, so the person can change it. Every decision is written to
`.bootstrap/tuning-report.txt` for them to read.
"""
from __future__ import annotations

import json
import random
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from labdigest.models import Paper
from labdigest.profiles import LoadedProfile

MARKER = "labdigest prepare-calibration"
DEFAULT_MAX_CITED = 40
DEFAULT_SEED = 7
RULES_FILE = "tuning.yaml"
GENERATED = "calibration.as-generated.json"

# Dataset or code records (Dryad, Zenodo, OSF) repeat a paper's abstract and are not papers to find.
DEFAULT_OWN_EXCLUDE = [r"^\s*data(?:set)?s?(?: and code)? (?:from|for)\b", r"^\s*code (?:and data )?(?:from|for)\b"]

PALEOANTHROPOLOGY_WHEN = [
    r"\bhominin", r"\bhominid", r"\bhominoid", r"\bAustralopith", r"\bParanthrop", r"\bArdipith", r"\bSahelanthrop",
    r"\bOrrorin\b", r"\bKenyanthrop",
    r"\bHomo (?:sapiens|erectus|naledi|habilis|floresiensis|heidelbergensis|antecessor|luzonensis|rudolfensis|ergaster|"
    r"neanderthalensis|longi)\b", r"\b(?:early|genus) Homo\b", r"\bNeanderthal", r"\bNeandertal", r"\bDenisovan",
    r"\bpale?oanthropolog", r"\bpalaeoanthropolog", r"\bpale?olithic", r"\bpalaeolithic", r"\bfossil (?:primate|ape|hominin|human)",
    r"\bprimate fossil", r"\bbioarchaeolog", r"\bbioanthropolog", r"\b(?:biological|physical|forensic|dental) anthropolog",
    r"\barchaeolog", r"\bNeolithic", r"\bMesolithic", r"\bmortuary", r"\bskeletal remains", r"\bhuman remains",
    r"\bdental (?:wear|morpholog|calculus|microwear|anthropolog)", r"\benamel", r"\bstable isotope", r"\btaphonom",
    r"\bcraniofacial", r"\bpostcranial", r"\bcranial (?:morpholog|capacity|variation)",
]
PALEOANTHROPOLOGY_UNLESS = [
    # 1. directly relevant: phylogenetic comparative methods, inference of hominin phylogeny
    r"\bphylogen", r"\bcladistic", r"\bcomparative method", r"\bBrownian", r"\bOrnstein", r"\bancestral state",
    r"\btip-?dating", r"\bfossilized birth", r"\bMk model", r"\bmorphological clock", r"\bcharacter evolution",
    r"\bhomoplas", r"\bsystematics\b",
    # 3. novel methods developed and applied
    r"\b(?:we|here we|this (?:paper|study)) (?:develop|introduce|propose|present|describe|derive|implement)[a-z]* (?:a |an |the )?"
    r"(?:new |novel |general |flexible |unified |bayesian |statistical |probabilistic |computational |machine|deep |"
    r"framework|model|method|algorithm|approach|pipeline|tool)",
    r"\bnovel (?:statistical|method|approach|framework|model|algorithm|bayesian|computational)", r"\bnew (?:statistical )?(?:method|framework|algorithm|model)\b",
    r"\bBayesian", r"\bstatistical (?:model|method|framework|inference)", r"\bsimulation[- ]based", r"\bmachine learning",
    r"\bdeep learning", r"\bneural network", r"\bmixture model", r"\bdiffeomorphic", r"\bshape space",
]


@dataclass
class Topic:
    name: str
    when_any: list[str]
    unless_any: list[str] = field(default_factory=list)


@dataclass
class TuningRules:
    own_exclude: list[str]
    cited_max: int = DEFAULT_MAX_CITED
    seed: int = DEFAULT_SEED
    topics: list[Topic] = field(default_factory=list)

    @classmethod
    def default(cls) -> "TuningRules":
        return cls(own_exclude=list(DEFAULT_OWN_EXCLUDE), topics=[
            Topic("paleoanthropology, bioanthropology and skeletal or dental morphology", list(PALEOANTHROPOLOGY_WHEN), list(PALEOANTHROPOLOGY_UNLESS))])


def _patterns(items: object, where: str) -> list[str]:
    if items is None:
        return []
    if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
        raise ValueError(f"{where} must be a list of strings")
    for x in items:
        try:
            re.compile(x, re.I)
        except re.error as e:
            raise ValueError(f"{where}: '{x}' is not a valid pattern ({e})") from None
    return list(items)


def load_rules(lp: LoadedProfile) -> TuningRules:
    """Built-in rules, changed by `profiles/<name>/tuning.yaml` when that file exists."""
    rules = TuningRules.default()
    f = lp.path / RULES_FILE
    if not f.exists():
        return rules
    try:
        raw = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ValueError(f"{f.name} is not valid YAML ({e})") from None
    if not isinstance(raw, dict):
        raise ValueError(f"{f.name} must be a mapping with `own:` and `cited:` sections")
    own = raw.get("own") or {}
    cited = raw.get("cited") or {}
    rules.own_exclude += _patterns(own.get("exclude"), f"{f.name}: own: exclude")
    if "max" in cited:
        if not isinstance(cited["max"], int) or isinstance(cited["max"], bool) or cited["max"] < 0:
            raise ValueError(f"{f.name}: cited: max must be a whole number, 0 or more")
        rules.cited_max = cited["max"]
    if "seed" in cited:
        if not isinstance(cited["seed"], int):
            raise ValueError(f"{f.name}: cited: seed must be a whole number")
        rules.seed = cited["seed"]
    if "topics" in cited:  # replaces the built-in topic list
        if not isinstance(cited["topics"], list):
            raise ValueError(f"{f.name}: cited: topics must be a list")
        topics = []
        for i, t in enumerate(cited["topics"], 1):
            if not isinstance(t, dict) or not t.get("when_any"):
                raise ValueError(f"{f.name}: cited: topics item {i} needs a name and a non-empty when_any list")
            topics.append(Topic(str(t.get("name") or f"topic {i}"), _patterns(t["when_any"], f"{f.name}: topic {i} when_any"),
                                _patterns(t.get("unless_any"), f"{f.name}: topic {i} unless_any")))
        rules.topics = topics
    return rules


def _norm(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.casefold()).strip()


def _first_hit(patterns: list[str], text: str) -> str | None:
    for p in patterns:
        m = re.search(p, text, re.I)
        if m:
            return m.group(0)
    return None


def _text(p: Paper) -> str:
    return f"{p.title}. {p.abstract}"


# --------------------------------------------------------------------------- the decisions (pure)
@dataclass
class Decision:
    paper: Paper
    keep: bool
    reason: str


def choose_own(own: list[Paper], rules: TuningRules) -> list[Decision]:
    out: list[Decision] = []
    seen: set[str] = set()
    for p in own:
        hit = _first_hit(rules.own_exclude, p.title)
        if hit:
            out.append(Decision(p, False, f"excluded: title matches '{hit}'"))
        elif len(p.abstract) < 40:
            out.append(Decision(p, False, "no abstract to judge"))
        elif _norm(p.title) in seen:
            out.append(Decision(p, False, "duplicate of another work"))
        else:
            seen.add(_norm(p.title))
            out.append(Decision(p, True, "own work"))
    return out


def choose_cited(cited: list[Paper], rules: TuningRules) -> list[Decision]:
    out: list[Decision] = []
    for p in cited:
        text = _text(p)
        verdict = Decision(p, True, "no topic rule applies")
        for t in rules.topics:
            on = _first_hit(t.when_any, text)
            if not on:
                continue
            keep_hit = _first_hit(t.unless_any, text)
            if keep_hit:
                verdict = Decision(p, True, f"{t.name}, kept: matches '{keep_hit}'")
            else:
                verdict = Decision(p, False, f"{t.name} without an exception (matched '{on}')")
                break
        out.append(verdict)
    return out


def sample(decisions: list[Decision], n: int, seed: int) -> list[Decision]:
    """At most n of the kept decisions, the same ones every time for the same input."""
    kept = sorted((d for d in decisions if d.keep), key=lambda d: d.paper.id or d.paper.title)
    if len(kept) <= n:
        return kept
    return random.Random(seed).sample(kept, n)


# --------------------------------------------------------------------------- the files
@dataclass
class TuningResult:
    profile: str
    own_used: int
    own_dropped: int
    cited_total: int
    cited_dropped: int
    cited_kept: int
    cited_used: int
    report_path: Path
    rules_file: bool


def _papers(items: object) -> list[Paper]:
    out: list[Paper] = []
    for d in items if isinstance(items, list) else []:
        try:
            out.append(Paper.model_validate(d))
        except Exception:
            continue
    return out


def prepare(lp: LoadedProfile, *, max_cited: int | None = None) -> TuningResult:
    boot = lp.path / ".bootstrap"
    works_f, cal_f, gen_f = boot / "works.json", boot / "calibration.json", boot / GENERATED
    if not cal_f.exists() and not gen_f.exists():
        raise FileNotFoundError(f"profiles/{lp.name}/.bootstrap has no calibration.json: run `labdigest bootstrap --profile {lp.name}` first")
    rules = load_rules(lp)
    if max_cited is not None:
        rules.cited_max = max_cited

    # Keep the generated list: ours is rebuilt from it every time, so the rules can be changed and re-run.
    current = json.loads(cal_f.read_text(encoding="utf-8")) if cal_f.exists() else {}
    if current.get("prepared_by") != MARKER:
        if cal_f.exists():
            shutil.copyfile(cal_f, gen_f)  # a freshly generated file (or the first run): remember it
    if not gen_f.exists():
        raise FileNotFoundError(f"profiles/{lp.name}/.bootstrap/{GENERATED} is missing: run `labdigest bootstrap --profile {lp.name}` again")
    generated = json.loads(gen_f.read_text(encoding="utf-8"))

    # Works bootstrap held back (if any) and the person's works it used for drafting: all of them are their own.
    own_all = _papers(generated.get("own")) + (_papers(json.loads(works_f.read_text(encoding="utf-8"))) if works_f.exists() else [])
    cited_all = _papers(generated.get("cited"))
    own_d = choose_own(own_all, rules)
    cited_d = choose_cited(cited_all, rules)
    used = sample(cited_d, rules.cited_max, rules.seed)

    doc = {
        "own": [d.paper.model_dump() for d in own_d if d.keep],
        "cited": [d.paper.model_dump() for d in used],
        "note": "rebuilt by `labdigest prepare-calibration`; the generated list is in calibration.as-generated.json; "
                "never used to draft interests.md; used only by `labdigest calibrate`",
        "prepared_by": MARKER,
    }
    cal_f.write_text(json.dumps(doc, indent=1), encoding="utf-8")

    def line(d: Decision, mark: str = "") -> str:
        return f"  {mark}{d.paper.title[:110]}  [{d.reason}]"

    kept_cited = [d for d in cited_d if d.keep]
    lines = [f"Calibration inputs for '{lp.name}'", "",
             f"Own works used ({sum(d.keep for d in own_d)}):", *[line(d) for d in own_d if d.keep], "",
             f"Own works left out ({sum(not d.keep for d in own_d)}):", *[line(d) for d in own_d if not d.keep], "",
             f"Cited works left out ({sum(not d.keep for d in cited_d)} of {len(cited_d)}):",
             *[line(d) for d in cited_d if not d.keep], "",
             f"Cited works that match a topic rule but were kept because of an exception:",
             *[line(d) for d in kept_cited if "kept:" in d.reason], "",
             f"Cited works used for calibration ({len(used)} of {len(kept_cited)} kept; the rest were not sampled):",
             *[line(d) for d in sorted(used, key=lambda d: d.paper.title)]]
    rep = boot / "tuning-report.txt"
    rep.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return TuningResult(lp.name, sum(d.keep for d in own_d), sum(not d.keep for d in own_d), len(cited_d),
                        sum(not d.keep for d in cited_d), len(kept_cited), len(used), rep, (lp.path / RULES_FILE).exists())


def format_result(r: TuningResult) -> str:
    L = [f"Calibration inputs for '{r.profile}':",
         f"  own works used: {r.own_used} ({r.own_dropped} left out: dataset records, duplicates, or listed in {RULES_FILE})",
         f"  cited works: {r.cited_total} listed, {r.cited_dropped} left out as topics you would not read, "
         f"{r.cited_kept} kept, {r.cited_used} sampled for calibration",
         f"  every decision is in {r.report_path.parent.name}/{r.report_path.name} (inside profiles/{r.profile}/)"]
    if not r.rules_file:
        L.append(f"  (no {RULES_FILE}: the built-in rules were used)")
    return "\n".join(L)
