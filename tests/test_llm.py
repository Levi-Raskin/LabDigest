import os
import subprocess
import sys
import time

import psutil
import pytest

from labdigest.llm import LlmFatal, LlmServer, LlmStartError, kill_stale
from tests.conftest import FAKE_SERVER


def live_pids(cfg):
    return [p for p in psutil.process_iter(["cmdline"]) if p.info["cmdline"] and "fake_llama_server" in " ".join(p.info["cmdline"])]


def test_managed_server_starts_on_loopback_answers_and_stops_cleanly(cfg):
    srv = LlmServer(cfg, "judge")
    with srv:
        assert srv.base_url.startswith("http://127.0.0.1:")
        assert srv.pid_file.exists()
        r = srv.chat([{"role": "user", "content": "<<<PAPER>>>\nTitle: x\nAbstract: coalescent polymorphism study here\n<<<END PAPER>>>"}])
        assert "rationale" in r.content
        pid = srv.proc.pid
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    assert not srv.pid_file.exists()
    assert live_pids(cfg) == []


def test_flags_come_from_the_servers_help(cfg):
    srv = LlmServer(cfg, "judge")
    argv = srv.build_argv(12345)
    assert "--host" in argv and "127.0.0.1" in argv and "--port" in argv and "12345" in argv
    assert "--no-webui" in argv and "--jinja" in argv  # present in the fake --help, so used
    emb = LlmServer(cfg, "embed")
    assert "--embeddings" in emb.build_argv(1)


def test_non_loopback_host_is_refused(cfg):
    cfg.llm.host = "0.0.0.0"
    with pytest.raises(LlmStartError):
        LlmServer(cfg, "judge").build_argv(1)


def test_missing_model_file_names_the_fix(cfg):
    (cfg.root / "models" / "fake.gguf").unlink()
    with pytest.raises(LlmStartError) as e:
        LlmServer(cfg, "judge").start()
    assert "model file missing" in str(e.value) and "labdigest setup --only judge-model" in str(e.value)


def test_missing_llama_names_the_fix(cfg):
    cfg.llm.server_cmd = ["/definitely/not/here/llama-server"]
    with pytest.raises(LlmStartError) as e:
        LlmServer(cfg, "judge").start()
    assert "labdigest setup --only llama-cpp" in str(e.value)


def test_start_timeout_stops_the_process(cfg, monkeypatch):
    monkeypatch.setenv("FAKE_LLAMA_DELAY", "60")
    cfg.llm.start_timeout_seconds = 2
    srv = LlmServer(cfg, "judge")
    with pytest.raises(LlmStartError):
        srv.start()
    time.sleep(0.5)
    assert live_pids(cfg) == []


def test_stale_server_is_killed_at_next_start(cfg):
    # simulate a crashed run: a server is left behind with its id in data/llama.pid
    srv = LlmServer(cfg, "judge").start()
    stale_pid = srv.proc.pid
    srv.proc = None  # the "crash": we lose track of the process
    assert psutil.pid_exists(stale_pid)
    nxt = LlmServer(cfg, "judge")
    nxt.start()  # kill_stale runs first
    try:
        assert not psutil.pid_exists(stale_pid) or psutil.Process(stale_pid).status() == psutil.STATUS_ZOMBIE
    finally:
        nxt.stop()
    assert live_pids(cfg) == []


def test_dead_server_is_restarted_once(cfg, monkeypatch):
    monkeypatch.setenv("FAKE_LLAMA_MODE", "die_after_1")
    msgs = [{"role": "user", "content": "hello"}]
    srv = LlmServer(cfg, "judge", sleep=lambda s: None)
    try:
        srv.start()
        srv.chat(msgs)  # call 1 works
        assert "rationale" in srv.chat(msgs).content  # call 2 kills the server; one restart; it answers
        assert srv.stats.restarts == 1
    finally:
        srv.stop()
    assert live_pids(cfg) == []


def test_dead_server_twice_raises_fatal(cfg, monkeypatch):
    monkeypatch.setenv("FAKE_LLAMA_MODE", "die_after_1")
    msgs = [{"role": "user", "content": "hello"}]
    srv = LlmServer(cfg, "judge", sleep=lambda s: None)
    try:
        srv.start()
        srv.chat(msgs)
        srv.chat(msgs)
        with pytest.raises(LlmFatal):
            srv.chat(msgs)
    finally:
        srv.stop()
    assert live_pids(cfg) == []


def test_external_backend_uses_the_configured_endpoint(cfg):
    port = 0
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    p = subprocess.Popen([sys.executable, str(FAKE_SERVER), "--host", "127.0.0.1", "--port", str(port)])
    try:
        cfg.llm.backend, cfg.llm.endpoint = "external", f"http://127.0.0.1:{port}/v1"
        cfg.llm.judge.model = "my-model-name"
        srv = LlmServer(cfg, "judge")
        for _ in range(50):
            try:
                srv.start()
                break
            except LlmStartError:
                time.sleep(0.2)
        assert srv.model_name == "my-model-name" and srv.proc is None
        assert "rationale" in srv.chat([{"role": "user", "content": "coalescent polymorphism here please"}]).content
        srv.stop()
    finally:
        p.terminate()
        p.wait(10)


def test_child_process_gets_no_secrets(cfg, monkeypatch):
    from labdigest.llm import _child_env

    monkeypatch.setenv("SMTP_PASSWORD", "x-secret-value")
    monkeypatch.setenv("OPENALEX_API_KEY", "y-secret-value")
    env = _child_env()
    assert "SMTP_PASSWORD" not in env and "OPENALEX_API_KEY" not in env
