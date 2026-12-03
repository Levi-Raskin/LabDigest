"""Bundled FICTIONAL sample papers and a demo profile, for `smoke-test` and `doctor` (no network, no real names)."""
from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

from labdigest.models import Paper
from labdigest.profiles import LoadedProfile, Profile

DEMO_INTERESTS = """\
# About me
Demo profile used only for testing labdigest. It is not a real person.

# Literature: popgen
## What I work on
Coalescent models and Bayesian detection of polymorphism in small or low coverage sequence samples.
## Flag these
- New coalescent or Bayesian methods for polymorphism detection
- Phylogenetic inference methods that use coalescent priors
## Do not flag, even if keywords match
- Clinical trials
- Microbiome surveys
## Papers I would have wanted to see
- A Bayesian method for detecting polymorphism in low coverage data: it changed how I model variation
## Watch list
polymorphism, coalescent
"""


def sample_papers() -> list[Paper]:
    raw = json.loads(resources.files("labdigest").joinpath("data", "sample_papers.json").read_text(encoding="utf-8"))
    return [Paper.model_validate(p) for p in raw["papers"]]


def demo_profile(email: str = "") -> LoadedProfile:
    """An in-memory profile (nothing is written into profiles/)."""
    prof = Profile.model_validate({
        "name": "demo", "email": email, "enabled": True, "threshold": 7, "max_per_digest": 10,
        "near_miss": {"enabled": True, "count": 5, "min_score": 5},
        "literatures": [{"id": "popgen", "title": "Population genetics methods", "arxiv_categories": ["q-bio.PE"],
                         "biorxiv_categories": ["evolutionary_biology", "genomics"], "watch_keywords": ["polymorphism", "coalescent"]}],
    })
    return LoadedProfile(prof, Path("."), DEMO_INTERESTS, "", {})
