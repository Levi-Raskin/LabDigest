"""Profiles: one person = an address, an interests document and settings."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from labdigest import PROMPT_VERSION
from labdigest.config import Config, _interpolate

DEFAULT_THRESHOLD = 7  # what `threshold: auto` means before the first calibration
EMAIL_RE = re.compile(r"^[^@\s,;<>\"']+@[^@\s,;<>\"']+\.[^@\s,;<>\"']+$")
SECTION_NAMES = ("What I work on", "Flag these", "Do not flag", "Papers I would have wanted to see", "Watch list")


class Literature(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    title: str
    arxiv_categories: list[str] = Field(default_factory=list)
    biorxiv_categories: list[str] = Field(default_factory=list)
    journals: list[str] = Field(default_factory=list)
    journal_groups: list[str] = Field(default_factory=list)
    watch_keywords: list[str] = Field(default_factory=list)  # prefilter safety net only
    threshold: int | None = None
    max_per_digest: int | None = None

    @field_validator("id")
    @classmethod
    def _id(cls, v: str) -> str:
        if not re.fullmatch(r"[a-z0-9][a-z0-9_\-]{0,40}", v):
            raise ValueError("literature id must be lowercase letters, digits, - or _")
        return v


class NearMissCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    count: int = 8
    min_score: int = 5


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    email: str = ""
    aliases: list[str] = Field(default_factory=list)
    enabled: bool = False
    cadence: Literal["daily", "weekdays", "weekly"] = "daily"
    threshold: int | Literal["auto"] = "auto"
    max_per_digest: int = 12
    near_miss: NearMissCfg = Field(default_factory=NearMissCfg)
    literatures: list[Literature] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_\-]{0,40}", v):
            raise ValueError("profile name must be letters, digits, - or _")
        return v


@dataclass
class LoadedProfile:
    profile: Profile
    path: Path
    interests: str = ""
    current_research: str = ""
    calibration: dict = field(default_factory=dict)
    threshold_override: int | None = None  # set only in memory (e.g. `preview --threshold`); never saved

    @property
    def name(self) -> str:
        return self.profile.name

    @property
    def hash_inputs(self) -> dict:
        p = self.profile
        return {
            "interests": self.interests,
            "current": self.current_research,
            "literatures": [{"id": l.id, "title": l.title} for l in p.literatures],
            "prompt_version": PROMPT_VERSION,
        }

    def profile_hash(self, judge_model: str) -> str:
        blob = json.dumps({**self.hash_inputs, "model": judge_model}, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    def threshold_for(self, lit_id: str | None = None) -> int:
        """In-memory override, else per-literature override, else the profile's number, else the calibrated value, else 7."""
        if self.threshold_override is not None:
            return self.threshold_override
        if lit_id:
            for l in self.profile.literatures:
                if l.id == lit_id and l.threshold is not None:
                    return l.threshold
        if isinstance(self.profile.threshold, int):
            return self.profile.threshold
        chosen = self.calibration.get("chosen_threshold")
        return int(chosen) if isinstance(chosen, int) else DEFAULT_THRESHOLD

    def literature(self, lit_id: str) -> Literature | None:
        return next((l for l in self.profile.literatures if l.id == lit_id), None)

    @property
    def literature_ids(self) -> list[str]:
        return [l.id for l in self.profile.literatures]

    # ---- what to fetch
    def journal_names(self, cfg: Config) -> set[str]:
        names: set[str] = set()
        for l in self.profile.literatures:
            names.update(l.journals)
            for g in l.journal_groups:
                names.update(cfg.journal_groups.get(g, []))
        return names

    def arxiv_categories(self) -> set[str]:
        return {c for l in self.profile.literatures for c in l.arxiv_categories}

    def biorxiv_categories(self) -> set[str]:
        return {c for l in self.profile.literatures for c in l.biorxiv_categories}

    def token_estimate(self) -> int:
        return (len(self.interests) + len(self.current_research)) // 4


# --------------------------------------------------------------------------- loading
def load_profile(directory: Path, cfg: Config | None = None) -> LoadedProfile:
    directory = Path(directory)
    raw = yaml.safe_load((directory / "profile.yaml").read_text(encoding="utf-8")) or {}
    if cfg is not None:
        raw = _interpolate(raw, cfg.env)
    prof = Profile.model_validate(raw)
    def read(name: str) -> str:
        p = directory / name
        return p.read_text(encoding="utf-8") if p.exists() else ""
    cal: dict = {}
    cp = directory / "calibration.json"
    if cp.exists():
        try:
            cal = json.loads(cp.read_text(encoding="utf-8"))
        except ValueError:
            cal = {}
    return LoadedProfile(prof, directory, read("interests.md"), read("current_research.md"), cal)


def list_profile_dirs(cfg: Config) -> list[Path]:
    root = cfg.profiles_dir
    if not root.exists():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".") and (p / "profile.yaml").exists())


def load_profiles(cfg: Config, *, enabled_only: bool = False, name: str | None = None) -> list[LoadedProfile]:
    out: list[LoadedProfile] = []
    for d in list_profile_dirs(cfg):
        if name and d.name != name:
            continue
        lp = load_profile(d, cfg)
        if enabled_only and not lp.profile.enabled:
            continue
        out.append(lp)
    return out


def is_due(lp: LoadedProfile, today: dt.date, last_digest_iso: str | None) -> bool:
    c = lp.profile.cadence
    if c == "weekdays":
        return today.weekday() < 5
    if c == "weekly":
        if not last_digest_iso:
            return True
        try:
            last = dt.datetime.fromisoformat(last_digest_iso).date()
        except ValueError:
            return True
        return (today - last).days >= 7
    return True


# --------------------------------------------------------------------------- interests.md
_H1 = re.compile(r"^#\s+(.*\S)\s*$")
_H2 = re.compile(r"^##\s+(.*\S)\s*$")


def parse_interests(md: str) -> dict:
    """Split interests.md into {'about': str, 'literatures': {id: {'sections': {name: text}, 'text': str}}}."""
    about: list[str] = []
    lits: dict[str, dict] = {}
    cur_lit: str | None = None
    cur_sec: str | None = None
    in_about = False
    for line in md.splitlines():
        m1, m2 = _H1.match(line), _H2.match(line)
        if m1:
            title = m1.group(1)
            cur_sec = None
            if title.lower().startswith("literature:"):
                cur_lit = title.split(":", 1)[1].strip()
                lits.setdefault(cur_lit, {"sections": {}, "text": ""})
                in_about = False
            elif title.lower().startswith("about"):
                cur_lit, in_about = None, True
            else:
                cur_lit, in_about = None, False
            continue
        if m2 and cur_lit:
            cur_sec = next((s for s in SECTION_NAMES if m2.group(1).lower().startswith(s.lower())), m2.group(1))
            lits[cur_lit]["sections"].setdefault(cur_sec, "")
            continue
        if cur_lit and cur_sec:
            lits[cur_lit]["sections"][cur_sec] += line + "\n"
        if cur_lit:
            lits[cur_lit]["text"] += line + "\n"
        elif in_about:
            about.append(line)
    for v in lits.values():
        v["sections"] = {k: t.strip() for k, t in v["sections"].items()}
    return {"about": "\n".join(about).strip(), "literatures": lits}


# --------------------------------------------------------------------------- validation
def shipped_list(name: str) -> set[str]:
    txt = resources.files("labdigest").joinpath("data", name).read_text(encoding="utf-8")
    return {l.strip() for l in txt.splitlines() if l.strip() and not l.startswith("#")}


def valid_arxiv_categories() -> set[str]:
    return shipped_list("arxiv_categories.txt")


def valid_biorxiv_categories() -> set[str]:
    return shipped_list("biorxiv_categories.txt")


@dataclass
class Issue:
    level: str  # "error" | "warning"
    message: str


def validate_profile(lp: LoadedProfile, cfg: Config) -> list[Issue]:
    """The four checks of `labdigest profile validate` (plus a prompt-size warning)."""
    issues: list[Issue] = []
    parsed = parse_interests(lp.interests)
    ids = set(lp.literature_ids)
    heads = set(parsed["literatures"])
    for i in sorted(ids - heads):
        issues.append(Issue("error", f"literature '{i}' has no '# Literature: {i}' heading in interests.md"))
    for h in sorted(heads - ids):
        issues.append(Issue("error", f"interests.md heading 'Literature: {h}' has no matching literature in profile.yaml"))
    va, vb = valid_arxiv_categories(), valid_biorxiv_categories()
    for l in lp.profile.literatures:
        for c in l.arxiv_categories:
            if c not in va:
                issues.append(Issue("error", f"unknown arXiv category '{c}' in literature '{l.id}'"))
        for c in l.biorxiv_categories:
            if c not in vb:
                issues.append(Issue("error", f"unknown bioRxiv category '{c}' in literature '{l.id}'"))
        for g in l.journal_groups:
            if g not in cfg.journal_groups:
                issues.append(Issue("error", f"journal group '{g}' (literature '{l.id}') is not defined in the config"))
    for j in sorted(lp.journal_names(cfg)):
        jc = cfg.journals.get(j)
        if not jc or not (jc.pubmed or jc.openalex or jc.rss):
            issues.append(Issue("error", f"journal '{j}' does not resolve: run `labdigest resolve-journals`"))
    if lp.profile.enabled and not EMAIL_RE.match(lp.profile.email or ""):
        issues.append(Issue("error", "enabled profile has no valid email address (set OWNER_EMAIL in .env or --email)"))
    if lp.token_estimate() > 6000:
        issues.append(Issue("warning", f"interests.md + current_research.md are about {lp.token_estimate()} tokens (over ~6000)"))
    return issues


def write_profile_yaml(directory: Path, profile_dict: dict) -> None:
    Path(directory).mkdir(parents=True, exist_ok=True)
    (Path(directory) / "profile.yaml").write_text(yaml.safe_dump(profile_dict, sort_keys=False, allow_unicode=True), encoding="utf-8")
