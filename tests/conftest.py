"""Shared test fixtures. No test touches the real network, a real mailbox or a real model."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from labdigest.config import Config, JudgeCfg, LlmCfg, load_config  # noqa: E402
from labdigest.models import Paper  # noqa: E402
from labdigest.profiles import LoadedProfile, load_profile  # noqa: E402
from labdigest.store import Store  # noqa: E402

FAKE_SERVER = ROOT / "tests" / "fake_llama_server.py"

SECRET_VALUES = {
    "SMTP_PASSWORD": "pw-secret-VALUE-1234",
    "OPENALEX_API_KEY": "oa-secret-KEY-5678",
    "FEEDBACK_SECRET": "fb-secret-HMAC-9999",
    "NCBI_API_KEY": "ncbi-secret-KEY-0000",
}

PROFILE_YAML = """\
name: me
email: reader@example.org
enabled: true
cadence: daily
threshold: 7
max_per_digest: 12
near_miss: {enabled: true, count: 8, min_score: 5}
literatures:
  - id: popgen
    title: Population genetics methods
    arxiv_categories: [q-bio.PE, stat.ME]
    biorxiv_categories: [evolutionary_biology, genomics]
    watch_keywords: [polymorphism]
"""

INTERESTS_MD = """\
# About me
I read methods papers on population genetics.

# Literature: popgen
## What I work on
Coalescent models and detecting polymorphism with Bayesian methods.
## Flag these
- New coalescent inference methods
- Polymorphism detection
## Do not flag, even if keywords match
- Clinical trials
## Papers I would have wanted to see
- A Bayesian method for polymorphism: it changed how I model variation
## Watch list
polymorphism, coalescent
"""


def make_papers() -> list[Paper]:
    return [
        Paper(source="biorxiv", title="A coalescent method for polymorphism detection",
              abstract="We present a coalescent based Bayesian method for detecting polymorphism in small samples of sequences.",
              authors=["Ada Lovelace", "Alan Turing", "Grace Hopper", "Edsger Dijkstra"], doi="10.1101/2026.01.01.100001",
              journal="bioRxiv", published_at="2026-12-01", categories=["evolutionary_biology"]),
        Paper(source="arxiv", title="Phylogenetic tree inference at scale",
              abstract="Phylogenetic inference with coalescent priors scales to thousands of taxa with a new sampler.",
              authors=["Barbara Liskov"], arxiv_id="2612.00002", journal="arXiv", published_at="2026-12-02", categories=["q-bio.PE"]),
        Paper(source="biorxiv", title="Gut microbiome shifts after antibiotics in mice",
              abstract="We measured gut microbiome composition in mice across antibiotic regimens over twelve weeks.",
              authors=["Rosalind Franklin"], doi="10.1101/2026.01.01.100003", journal="bioRxiv", published_at="2026-12-02"),
        Paper(source="arxiv", title="Graph neural networks for traffic prediction",
              abstract="A graph neural network predicts traffic flow in cities using sensor networks and attention.",
              authors=["Claude Shannon"], arxiv_id="2612.00004", journal="arXiv", published_at="2026-12-02", categories=["stat.ME"]),
    ]


@pytest.fixture
def env():
    return {**SECRET_VALUES, "OWNER_EMAIL": "owner@example.org", "ADMIN_EMAIL": "owner@example.org",
            "SMTP_USER": "labmail@example.org"}


@pytest.fixture
def cfg(tmp_path, env) -> Config:
    """A local-mode config rooted in tmp_path that starts the fake llama server as a real subprocess."""
    (tmp_path / "templates").mkdir()
    for f in (ROOT / "templates").iterdir():
        (tmp_path / "templates" / f.name).write_text(f.read_text())
    gguf = tmp_path / "models" / "fake.gguf"
    gguf.parent.mkdir()
    gguf.write_bytes(b"GGUF-fake")
    c = Config(
        mode="local",
        llm=LlmCfg(server_cmd=[sys.executable, str(FAKE_SERVER)], start_timeout_seconds=30,
                   judge=JudgeCfg(model="fake-model", gguf="models/fake.gguf")),
    )
    c.root, c.env = tmp_path, dict(env)
    c.feedback.address = "labmail@example.org"
    c.email.from_addr = "labmail@example.org"
    c.email.admin = "owner@example.org"
    return c


@pytest.fixture
def store(cfg) -> Store:
    s = Store(cfg.db_path)
    yield s
    s.close()


@pytest.fixture
def profile(cfg) -> LoadedProfile:
    d = cfg.profiles_dir / "me"
    d.mkdir(parents=True)
    (d / "profile.yaml").write_text(PROFILE_YAML)
    (d / "interests.md").write_text(INTERESTS_MD)
    return load_profile(d, cfg)


@pytest.fixture
def papers() -> list[Paper]:
    return make_papers()


@pytest.fixture(autouse=True)
def _no_leftover_ram_watchdog():
    """A test that arms the server-only RAM watchdog must not leave its thread running for the next test."""
    yield
    from labdigest import ramguard

    ramguard.disarm()
