"""tools (preview, suggest-edits, journals, status) and configuration (overlay, shipped files, no addresses in tracked files)."""
import datetime as dt
import json
import re
from pathlib import Path

import pytest
import yaml

from labdigest import tools
from labdigest.config import Config, load_config, save_override
from labdigest.judge import Judge
from labdigest.stages import Models

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def fake_keywords(monkeypatch):
    monkeypatch.setenv("FAKE_LLAMA_KEYWORDS", "coalescent,polymorphism")


def today_papers(papers):
    today = dt.date.today().isoformat()
    return [p.model_copy(update={"published_at": today}) for p in papers]


# --------------------------------------------------------------------------- preview / rescore / status
def test_preview_writes_a_preview_file_and_never_sends(cfg, store, profile, papers, monkeypatch):
    for p in today_papers(papers):
        store.upsert_paper(p)
    sent = []
    monkeypatch.setattr("labdigest.tools.deliver", lambda c, rd, name, to, send=False: sent.append(send) or
                        __import__("labdigest.mailer", fromlist=["deliver"]).deliver(c, rd, name, to, send=False))
    with Models(cfg).judge() as srv:
        pv = tools.preview(cfg, store, profile, Judge(srv, profile), days=3)
    assert pv.n_papers == 4 and pv.n_shown >= 1 and pv.path.endswith("-preview.html")
    assert sent == [False]
    assert store.last_digest(profile.name)["status"] == "preview"
    assert store.last_sent_digest_at(profile.name) is None  # previews never count as sent


def test_preview_max_papers_judges_only_the_newest_few_and_a_rerun_adds_the_rest(cfg, store, profile, papers):
    for p in today_papers(papers):
        store.upsert_paper(p)
    with Models(cfg).judge() as srv:
        first = tools.preview(cfg, store, profile, Judge(srv, profile), days=3, max_papers=2)
        again = tools.preview(cfg, store, profile, Judge(srv, profile), days=3, max_papers=4)
    assert (first.n_papers, first.judged_now) == (2, 2)
    assert (again.n_papers, again.judged_now) == (4, 2)  # the two judged before are not judged again


def test_preview_with_no_cached_papers_explains_what_to_do(cfg, store, profile):
    with Models(cfg).judge() as srv:
        pv = tools.preview(cfg, store, profile, Judge(srv, profile), days=3)
    assert pv.path == "" and "labdigest fetch" in pv.note


def _seed_scores(cfg, store, profile, papers):
    for p in today_papers(papers):
        store.upsert_paper(p)
    with Models(cfg).judge() as srv:
        return tools.preview(cfg, store, profile, Judge(srv, profile), days=3)


def test_stored_preview_writes_the_file_without_the_model_even_after_the_profile_changed(cfg, store, profile, papers):
    first = _seed_scores(cfg, store, profile, papers)
    assert first.n_shown >= 1
    (profile.path / "interests.md").write_text((profile.path / "interests.md").read_text() + "\n- another flag\n")
    from labdigest.profiles import load_profile
    edited = load_profile(profile.path, cfg)
    assert edited.profile_hash("fake-model") != profile.profile_hash("fake-model")  # cached scores no longer match
    pv = tools.preview(cfg, store, edited, None, days=3, stored=True)  # judge=None: the model cannot be used
    assert pv.stored and pv.judged_now == 0 and pv.n_shown >= 1
    assert pv.path.endswith("-output-test.html") and Path(pv.path).exists()
    assert store.last_digest(profile.name)["status"] == "preview"
    assert store.last_sent_digest_at(profile.name) is None


def test_stored_preview_lowers_the_threshold_just_enough_to_render_and_says_so(cfg, store, profile, papers):
    first = _seed_scores(cfg, store, profile, papers)
    profile.profile.threshold = 10  # nothing can reach this
    assert tools.preview(cfg, store, profile, None, days=3, stored=True, threshold=10).path == ""  # explicit wins, no auto-lowering
    pv = tools.preview(cfg, store, profile, None, days=3, stored=True)
    assert pv.n_shown >= 1 and pv.threshold_used is not None and pv.threshold_used < 10
    assert profile.threshold_for() == 10 and profile.threshold_override is None  # nothing was changed
    del first


def test_preview_threshold_override_is_for_that_run_only(cfg, store, profile, papers):
    _seed_scores(cfg, store, profile, papers)
    high = tools.preview(cfg, store, profile, None, days=3, stored=True, threshold=10)
    low = tools.preview(cfg, store, profile, None, days=3, stored=True, threshold=0)
    assert high.path == "" and "threshold 10" in high.note
    assert low.n_shown >= 1 and low.threshold_used == 0
    assert profile.threshold_override is None


def test_stored_preview_without_saved_scores_says_what_to_run(cfg, store, profile, papers):
    for p in today_papers(papers):
        store.upsert_paper(p)
    pv = tools.preview(cfg, store, profile, None, days=3, stored=True)
    assert pv.path == "" and "labdigest preview --profile me" in pv.note


def test_rescore_only_judges_what_is_not_scored_under_the_current_profile(cfg, store, profile, papers):
    for p in today_papers(papers):
        store.upsert_paper(p)
    with Models(cfg).judge() as srv:
        st, n = tools.rescore(cfg, store, profile, Judge(srv, profile), days=3)
        assert (st.attempted, n) == (4, 4)
        st2, _ = tools.rescore(cfg, store, profile, Judge(srv, profile), days=3)
    assert st2.attempted == 0


def test_status_text_lists_runs_profiles_and_pending_steps(cfg, store, profile, papers):
    store.upsert_paper(papers[0])
    rid = store.start_run(dry_run=True)
    store.finish_run(rid, "ok")
    out = tools.status_text(cfg, store, [profile], 5, ["llama-cpp"])
    assert "mode: local" in out and "dry-run" in out and profile.name in out and "llama-cpp" in out and "Papers stored: 1" in out
    assert "owner@example.org" not in out


def test_suggest_edits_is_a_diff_and_never_changes_the_file(cfg, store, profile, papers):
    pid, _ = store.upsert_paper(papers[0])
    store.add_feedback(profile.name, pid, 1, "great method", "test", "m1")
    before = (profile.path / "interests.md").read_text()
    s = tools.suggest_edits(store, profile, 30)
    assert "+++" in s.diff and papers[0].title in s.diff
    assert (profile.path / "interests.md").read_text() == before


# --------------------------------------------------------------------------- journal groups
def test_write_journal_group_merges_and_is_read_back_by_load_config(cfg):
    cfg.paths.data_dir = "data"
    p = tools.write_journal_group(cfg, "systematics", ["Syst Biol", "Evolution"])
    tools.write_journal_group(cfg, "systematics", ["Evolution", "Genetics"])
    assert json.loads(p.read_text())["systematics"] == ["Evolution", "Genetics", "Syst Biol"]
    assert cfg.journal_groups["systematics"] == ["Evolution", "Genetics", "Syst Biol"]


# --------------------------------------------------------------------------- configuration
def minimal_root(tmp_path, extra=""):
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / "src" / "labdigest").mkdir(parents=True)
    (tmp_path / "config.yaml").write_text("mode: local\npaths: {data_dir: data, profiles_dir: profiles, models_dir: models}\n" + extra)
    return tmp_path


def test_override_overlay_wins_without_rewriting_the_hand_written_file(tmp_path):
    root = minimal_root(tmp_path, "llm:\n  embed: {model: '', gguf: '', ctx_size: 2048}\nprefilter: {enabled: false}\n")
    original = (root / "config.yaml").read_text()
    save_override(root, "data", {"llm": {"embed": {"gguf": "models/e.gguf", "ctx_size": 512}}})
    save_override(root, "data", {"prefilter": {"enabled": True}})  # a second patch merges, not replaces
    cfg = load_config("config.yaml", root=root, env={})
    assert cfg.llm.embed.gguf == "models/e.gguf" and cfg.llm.embed.ctx_size == 512 and cfg.prefilter.enabled is True
    assert (root / "config.yaml").read_text() == original


def test_yaml_off_is_read_as_the_word_off(tmp_path):
    root = minimal_root(tmp_path, "email: {heartbeat: off}\n")
    assert load_config("config.yaml", root=root, env={}).email.heartbeat == "off"


def test_env_overrides_for_endpoint_and_model(tmp_path):
    root = minimal_root(tmp_path)
    cfg = load_config("config.yaml", root=root, env={"LABDIGEST_LLM_ENDPOINT": "http://127.0.0.1:9999/v1", "LABDIGEST_LLM_MODEL": "other"})
    assert cfg.llm.backend == "external" and cfg.llm.endpoint.endswith(":9999/v1") and cfg.llm.judge.model == "other"


def test_missing_config_file_is_a_plain_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="config file not found"):
        load_config("nope.yaml", root=minimal_root(tmp_path), env={})


@pytest.mark.parametrize("name,mode,guard,source", [("config.local.yaml", "local", False, "file"), ("config.server.yaml", "server", True, "imap"),
                                                      ("config.desktop.yaml", "server", False, "imap")])
def test_shipped_configs_load_and_guard_only_on_the_server(name, mode, guard, source):
    cfg = load_config(name, root=ROOT, env={"OWNER_EMAIL": "o@example.org", "SMTP_USER": "l@example.org"})
    assert cfg.mode == mode and cfg.guards_enforced is guard
    assert cfg.llm.host == "127.0.0.1" and cfg.llm.judge.model == "Inkling-2-Mini"
    assert cfg.retry_active is guard and cfg.feedback.source == source
    assert cfg.problems() == [] or all("model" in p.lower() or "gguf" in p.lower() or "file" in p.lower() for p in cfg.problems())


def test_local_config_points_at_the_model_already_in_the_repository():
    cfg = load_config("config.local.yaml", root=ROOT, env={})
    assert cfg.llm.judge.gguf.startswith("models--ggml-org--Inkling-2-Mini-GGUF/snapshots/") and cfg.llm.judge.gguf.endswith("IQ4_NL.gguf")


ADDRESS = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}")
HARMLESS = {"example.org", "example.com", "example.invalid", "gmail.com"}


def tracked_text_files():
    skip = {".git", ".venv", "data", "models", "bin", "__pycache__", ".pytest_cache"}
    for p in ROOT.rglob("*"):
        rel = p.relative_to(ROOT)
        if p.is_file() and not (set(rel.parts) & skip) and not rel.parts[0].startswith("models--") and rel.parts[0] != "tests" \
                and p.suffix in (".yaml", ".yml", ".md", ".example", ".sh", ".py", ".j2", ".toml", ".txt", ".json") \
                and not (rel.parts[0] == "profiles" and rel.parts[1:2] not in (("example",), ())) and rel.name != "Lab Paper Digest Build Spec.md" \
                and p.name not in (".env",) and not str(rel).startswith("config.sandbox"):
            yield p


def test_no_email_addresses_in_shipped_files():
    """Addresses belong in .env only. (Generic documentation placeholders such as user@server are fine.)"""
    found = []
    for p in tracked_text_files():
        for m in ADDRESS.findall(p.read_text(encoding="utf-8", errors="ignore")):
            domain = m.split("@", 1)[1].lower()
            if domain in HARMLESS or domain.startswith(("server", "host")):
                continue
            found.append((str(p.relative_to(ROOT)), m))
    assert found == []


def test_gitignore_covers_secrets_profiles_and_the_environment():
    lines = {l.strip() for l in (ROOT / ".gitignore").read_text().splitlines()}
    for must in (".venv/", ".env", "/data/", "profiles/*", "!profiles/example/", "!.env.example", "/models/", "/bin/"):
        assert must in lines, must
    # the model entries that were already there are kept
    assert any(l.startswith("models--ggml-org--Inkling-2-Mini-GGUF/") for l in lines) and ".DS_Store" in lines


def test_example_profile_is_disabled_and_has_no_address():
    prof = yaml.safe_load((ROOT / "profiles" / "example" / "profile.yaml").read_text())
    assert prof["enabled"] is False and prof["email"] == "${OWNER_EMAIL}"


def test_env_example_has_no_values_for_secrets():
    for line in (ROOT / ".env.example").read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            key, val = line.split("=", 1)
            assert val.strip() == "", key
