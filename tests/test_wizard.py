"""The setup wizard, driven by scripted answers: secrets are collected safely and recovery works."""
import stat
from pathlib import Path

import pytest
import yaml

from labdigest import wizard as wz
from labdigest.doctor import DoctorResult
from labdigest.store import Store

ROOT = Path(__file__).resolve().parents[1]


class ScriptedIO:
    def __init__(self, answers=(), secrets=()):
        self.answers, self.secrets, self.said, self.asked = list(answers), list(secrets), [], []

    def say(self, text=""):
        self.said.append(text)

    def ask(self, prompt):
        self.asked.append(prompt)
        return self.answers.pop(0) if self.answers else wz.QUIT

    def secret(self, prompt):
        self.asked.append(prompt)
        return self.secrets.pop(0) if self.secrets else ""

    @property
    def transcript(self):
        return "\n".join(self.said + self.asked)


def write_step(cfg, **over):
    d = cfg.root / "setup_steps"
    d.mkdir(exist_ok=True)
    step = dict(id="demo-key", order=1, milestone="M1", scope="both", optional=False, title="A demo key", why="Because.",
                ask="Do the demo key?", groups=[{"title": "Get it", "steps": ["Go to the page.", "Copy the key."]}],
                collect=[{"env": "OPENALEX_API_KEY", "prompt": "Paste the key (hidden):", "secret": True, "strip_spaces": True, "pattern": "^[A-Za-z0-9]{8,}$"}],
                verify={"manual": "Did it work?"}, troubleshoot=["Check the copy.", "Try again."])
    step.update(over)
    (d / f"{step['id']}.yaml").write_text(yaml.safe_dump(step), encoding="utf-8")


@pytest.fixture
def wiz_cfg(cfg):
    cfg.env.pop("OPENALEX_API_KEY", None)
    return cfg


def make_wizard(cfg, store, io, hooks=None):
    return wz.Wizard(cfg, store, io, hooks=hooks)


# --------------------------------------------------------------------------- the shipped steps
def test_shipped_steps_are_complete_and_ordered():
    steps = wz.load_steps(ROOT)
    assert [s.id for s in steps] == ["llama-cpp", "judge-model", "embed-model", "openalex-key", "ncbi-key", "first-user",
                                     "mail-account", "mail-test", "server-access", "server-install", "timer"]
    assert {s.id for s in steps if s.scope == "server"} == {"server-access", "server-install", "timer"}
    for s in steps:
        assert s.title and s.why and s.ask and (s.groups or s.collect or s.repo), s.id
        assert s.verify or s.id in ("embed-model",), s.id


def test_shipped_steps_never_ask_for_a_secret_in_chat():
    files = sorted((ROOT / "setup_steps").glob("*.yaml"))
    assert len(files) == 11
    for f in files:
        t = f.read_text(encoding="utf-8").lower()
        assert "paste it here" not in t and "send it to me" not in t and "tell me the password" not in t, f.name


def test_custom_hooks_in_shipped_steps_are_wired():
    from labdigest.setup_hooks import default_hooks

    hooks = default_hooks()
    for s in wz.load_steps(ROOT):
        if "custom" in (s.verify or {}):
            assert s.verify["custom"] in hooks, s.id


def test_markdown_chapter_covers_every_step():
    steps = wz.load_steps(ROOT)
    md = wz.markdown_chapter(steps)
    for s in steps:
        assert f"`{s.id}`" in md and s.title in md


def test_readme_chapter_matches_the_step_files():
    import importlib.util

    spec = importlib.util.spec_from_file_location("sync_readme", ROOT / "scripts" / "sync_readme.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert mod.render_readme(text) == text, "run: python scripts/sync_readme.py"


def test_list_text_marks_progress(wiz_cfg, store):
    import shutil

    shutil.copytree(ROOT / "setup_steps", wiz_cfg.root / "setup_steps")
    w = make_wizard(wiz_cfg, store, ScriptedIO())
    store.set_step("llama-cpp", "done")
    out = w.list_text()
    assert "[x] done" in out and "llama-cpp" in out and "server only" in out


# --------------------------------------------------------------------------- a full step
def test_secret_is_collected_with_hidden_prompt_saved_mode_600_and_never_echoed(wiz_cfg, store):
    write_step(wiz_cfg)
    io = ScriptedIO(answers=["y", "", "y"], secrets=["Abc 12345 Secret"])  # yes, Enter x1 (one group), verified
    w = make_wizard(wiz_cfg, store, io)
    out = w.run_step(w.get("demo-key"))
    assert out.status == "done"
    env_file = wiz_cfg.root / ".env"
    assert "OPENALEX_API_KEY=Abc12345Secret" in env_file.read_text()
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    assert wiz_cfg.env["OPENALEX_API_KEY"] == "Abc12345Secret"
    assert "Abc12345Secret" not in io.transcript and "Abc 12345 Secret" not in io.transcript
    assert store.step_states()["demo-key"]["status"] == "done"


def test_bad_secret_format_is_refused_and_asked_again(wiz_cfg, store):
    write_step(wiz_cfg)
    io = ScriptedIO(answers=["y", "", "y"], secrets=["short", "GoodKey1234"])
    w = make_wizard(wiz_cfg, store, io)
    assert w.run_step(w.get("demo-key")).status == "done"
    assert "does not look right" in io.transcript
    assert "OPENALEX_API_KEY=GoodKey1234" in (wiz_cfg.root / ".env").read_text()


def test_later_skips_and_records_it(wiz_cfg, store):
    write_step(wiz_cfg)
    w = make_wizard(wiz_cfg, store, ScriptedIO(answers=["l"]))
    assert w.run_step(w.get("demo-key")).status == "skipped"
    assert store.step_states()["demo-key"]["status"] == "skipped"
    assert not (wiz_cfg.root / ".env").exists()


def test_quit_stops_the_whole_run(wiz_cfg, store):
    write_step(wiz_cfg, id="a-first", order=1)
    write_step(wiz_cfg, id="b-second", order=2)
    io = ScriptedIO(answers=["y", "quit"])  # yes to step 1, then quit at its first pause
    w = make_wizard(wiz_cfg, store, io)
    outs = w.run()
    assert [o.status for o in outs] == ["quit"] and "Stopped" in io.transcript


def test_back_goes_to_the_previous_group(wiz_cfg, store):
    write_step(wiz_cfg, groups=[{"title": "One", "steps": ["a"]}, {"title": "Two", "steps": ["b"]}], collect=[])
    io = ScriptedIO(answers=["y", "", "back", "", "", "y"])
    w = make_wizard(wiz_cfg, store, io)
    assert w.run_step(w.get("demo-key")).status == "done"
    assert io.said.count("\n--- One (1 of 2) ---") == 2


def test_failed_check_shows_causes_and_can_be_retried_or_skipped(wiz_cfg, store):
    write_step(wiz_cfg, collect=[], verify={"custom": "demo"})
    calls = []

    def hook(wiz, step):
        calls.append(1)
        if len(calls) == 1:
            return [DoctorResult("demo", "FAIL", "it did not work", ["first cause", "second cause"], "demo-key")]
        return [DoctorResult("demo", "PASS", "fine")]
    io = ScriptedIO(answers=["y", "", "retry"])
    w = make_wizard(wiz_cfg, store, io, hooks={"demo": hook})
    assert w.run_step(w.get("demo-key")).status == "done"
    assert "What to check, most likely first" in io.transcript and "first cause" in io.transcript
    assert len(calls) == 2


def test_already_done_steps_are_detected_and_not_repeated(wiz_cfg, store):
    wiz_cfg.env["OPENALEX_API_KEY"] = "ExistingKey123"
    write_step(wiz_cfg, collect=[], detect="openalex-key-present", verify={"custom": "demo"})
    io = ScriptedIO()
    w = make_wizard(wiz_cfg, store, io, hooks={"demo": lambda wiz, step: [DoctorResult("demo", "PASS", "fine")]})
    out = w.run_step(w.get("demo-key"))
    assert out.status == "done" and out.note == "already present"
    assert io.asked == []  # nothing was asked
    assert "ExistingKey123" not in io.transcript


def test_existing_secret_is_replaced_only_after_asking(wiz_cfg, store):
    wiz_cfg.env["OPENALEX_API_KEY"] = "OldKey123456"
    (wiz_cfg.root / ".env").write_text("OPENALEX_API_KEY=OldKey123456\nOWNER_EMAIL=owner@example.org\n")
    write_step(wiz_cfg)
    io = ScriptedIO(answers=["y", "", "n", "y"], secrets=[])  # do the step; replace? n; verified
    w = make_wizard(wiz_cfg, store, io)
    assert w.run_step(w.get("demo-key")).status == "done"
    assert "OldKey123456" in (wiz_cfg.root / ".env").read_text()
    assert "OldKey123456" not in io.transcript


def test_server_steps_are_skipped_on_a_laptop_unless_asked_for(wiz_cfg, store):
    write_step(wiz_cfg, id="only-server", scope="server")
    io = ScriptedIO(answers=["quit"])
    w = make_wizard(wiz_cfg, store, io)
    assert w.run() == []
    assert "only-server" not in w.pending_ids()
    assert w.get("only-server").scope == "server"


def test_unknown_step_name_lists_the_real_ones(wiz_cfg, store):
    write_step(wiz_cfg)
    with pytest.raises(KeyError, match="demo-key"):
        make_wizard(wiz_cfg, store, ScriptedIO()).get("nope")


# --------------------------------------------------------------------------- the model download flow
def test_download_flow_shows_size_asks_then_saves_the_overlay(wiz_cfg, store, monkeypatch):
    import httpx

    data = b"G" * 3000

    def handler(req):
        if req.url.path.endswith("/tree/main"):
            return httpx.Response(200, json=[{"type": "file", "path": "tiny-q8_0.gguf", "size": len(data)}])
        return httpx.Response(200, content=data, headers={"content-length": str(len(data))})
    client = httpx.Client(transport=httpx.MockTransport(handler))
    write_step(wiz_cfg, id="embed-model", groups=[], collect=[], repo="org/tiny", file_pattern="*.gguf", config_key="embed",
               embed_defaults={"model": "tiny", "ctx_size": 512}, verify={"manual": "ok?"})
    io = ScriptedIO(answers=["y", "y", "n", "y"])  # do step; start download; prefilter on? n; verified
    w = wz.Wizard(wiz_cfg, store, io, http_client=client)
    assert w.run_step(w.get("embed-model")).status == "done"
    assert "tiny-q8_0.gguf" in io.transcript and "org/tiny" in io.transcript
    assert (wiz_cfg.models_dir / "tiny-q8_0.gguf").read_bytes() == data
    overlay = yaml.safe_load((wiz_cfg.data_dir / "settings.override.yaml").read_text())
    assert overlay["llm"]["embed"]["gguf"].endswith("tiny-q8_0.gguf") and overlay["llm"]["embed"]["ctx_size"] == 512


def test_download_is_not_started_without_a_yes(wiz_cfg, store):
    import httpx

    def handler(req):
        if req.url.path.endswith("/tree/main"):
            return httpx.Response(200, json=[{"type": "file", "path": "tiny.gguf", "size": 10}])
        pytest.fail("no download may start without a yes")
    write_step(wiz_cfg, id="embed-model", groups=[], collect=[], repo="org/tiny", file_pattern="*.gguf", config_key="embed", verify={"manual": "ok?"})
    io = ScriptedIO(answers=["y", "n", "y"])  # do step; download? n; verified
    w = wz.Wizard(wiz_cfg, store, io, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    w.run_step(w.get("embed-model"))
    assert not list(wiz_cfg.models_dir.glob("tiny*"))
    assert "Run this step again when you are ready" in io.transcript
