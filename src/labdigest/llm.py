"""The local LLM: labdigest starts llama.cpp's server itself, talks to it, and always stops it.

Nothing here downloads a model or opens a port to the network. The managed server listens on
the loopback address only, on a free port, for the length of one stage of a run.
"""
from __future__ import annotations

import atexit
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx
import numpy as np

from labdigest.config import Config
from labdigest.util import SECRET_KEYS, scrub, utcnow_iso

log = logging.getLogger("labdigest.llm")
_LOOPBACK = {"127.0.0.1", "localhost", "::1"}


class LlmError(RuntimeError):
    pass


class LlmStartError(LlmError):
    """The server binary is missing, the model file is missing, or it did not become healthy."""


class LlmRequestError(LlmError):
    def __init__(self, msg: str, status: int | None = None) -> None:
        super().__init__(msg)
        self.status = status


class LlmFatal(LlmError):
    """The server died and the one allowed restart did not help."""


@dataclass
class ChatResult:
    content: str  # the final message content only; reasoning text is never used as the answer
    reasoning_chars: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed: float = 0.0
    finish_reason: str = ""
    tokens_per_second: float = 0.0


@dataclass
class LlmStats:
    calls: int = 0
    completion_tokens: int = 0
    elapsed: float = 0.0
    restarts: int = 0
    history: list[tuple[int, float]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def add(self, r: ChatResult) -> None:
        with self._lock:  # several judge requests finish at the same time when judging in parallel
            self.calls += 1
            self.completion_tokens += r.completion_tokens
            self.elapsed += r.elapsed
            self.history.append((r.completion_tokens, r.elapsed))

    @property
    def tokens_per_second(self) -> float:
        return self.completion_tokens / self.elapsed if self.elapsed > 0 else 0.0


# --------------------------------------------------------------------------- finding llama.cpp
def candidate_server_cmds(cfg: Config) -> list[list[str]]:
    sc = cfg.llm.server_cmd
    if sc != "auto":
        cmd = [sc] if isinstance(sc, str) else list(sc)
        if cmd and ("/" in cmd[0] or "\\" in cmd[0]) and not Path(cmd[0]).is_absolute():
            cmd[0] = str(cfg.resolve(cmd[0]))
        return [cmd]
    out: list[list[str]] = []
    for name, extra in (("llama-server", []), ("llama", ["serve"])):
        p = cfg.root / "bin" / name
        if p.exists():
            out.append([str(p), *extra])
    for name, extra in (("llama-server", []), ("llama", ["serve"])):
        w = shutil.which(name)
        if w:
            out.append([w, *extra])
    return out


_HELP_CACHE: dict[tuple[str, ...], str] = {}


def server_help(cmd: list[str], timeout: float = 30.0) -> str:
    key = tuple(cmd)
    if key not in _HELP_CACHE:
        try:
            p = subprocess.run([*cmd, "--help"], capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
            _HELP_CACHE[key] = (p.stdout or "") + "\n" + (p.stderr or "")
        except (OSError, subprocess.TimeoutExpired):
            _HELP_CACHE[key] = ""
    return _HELP_CACHE[key]


def has_flag(help_text: str, *names: str) -> bool:
    import re

    return any(re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", help_text) for n in names)


def resolve_server_cmd(cfg: Config) -> list[str]:
    tried: list[str] = []
    for cmd in candidate_server_cmds(cfg):
        tried.append(" ".join(cmd))
        h = server_help(cmd)
        if has_flag(h, "--host") and has_flag(h, "--port"):
            return cmd
    where = f" (tried: {'; '.join(tried)})" if tried else ""
    raise LlmStartError(
        f"llama.cpp's server program was not found or did not answer --help{where}. "
        "Fix: run `labdigest setup --only llama-cpp`, or set llm.server_cmd in the config."
    )


# --------------------------------------------------------------------------- processes
def _free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def _child_env() -> dict[str, str]:
    """The environment handed to llama.cpp: no secrets."""
    env = dict(os.environ)
    for k in SECRET_KEYS:
        env.pop(k, None)
    return env


def kill_stale(pid_file: Path) -> bool:
    """Kill a llama.cpp server left behind by a crash (its id is in data/llama.pid)."""
    import psutil

    if not pid_file.exists():
        return False
    killed = False
    try:
        info = json.loads(pid_file.read_text(encoding="utf-8"))
        proc = psutil.Process(int(info["pid"]))
        cmdline = " ".join(proc.cmdline()).lower()
        if "llama" in cmdline or str(info.get("gguf", "\0")).lower() in cmdline:
            log.warning("killing stale llama.cpp server (pid %s)", proc.pid)
            for child in proc.children(recursive=True):
                child.kill()
            proc.terminate()
            try:
                proc.wait(15)
            except psutil.TimeoutExpired:
                proc.kill()
                proc.wait(15)
            killed = True
    except (ValueError, KeyError, psutil.NoSuchProcess, psutil.AccessDenied, OSError):
        pass
    finally:
        try:
            pid_file.unlink()
        except FileNotFoundError:
            pass
    return killed


class LlmServer:
    """One llama.cpp server for one job: either managed (we start/stop it) or an external endpoint."""

    def __init__(self, cfg: Config, kind: str = "judge", *, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if kind not in ("judge", "embed"):
            raise ValueError(kind)
        self.cfg, self.kind = cfg, kind
        self.managed = cfg.llm.backend == "managed"
        self.sub = cfg.llm.judge if kind == "judge" else cfg.llm.embed
        self.proc: subprocess.Popen | None = None
        self.base_url = cfg.llm.endpoint.rstrip("/") if not self.managed else ""
        self.stats = LlmStats()
        self._sleep, self._clock = sleep, clock
        self._restarts_left = 1
        self._restart_lock = threading.Lock()  # one worker restarts a dead server; the others wait and retry
        self._generation = 0  # counts restarts, so a worker can tell the server was already restarted
        self._restarting = False
        self._atexit = False
        self._log_path: Path | None = None
        self._http: httpx.Client | None = None

    # ------------------------------------------------------------------ naming
    @property
    def model_name(self) -> str:
        if self.sub.model:
            return self.sub.model
        if getattr(self.sub, "gguf", ""):
            return Path(self.sub.gguf).name
        return "model"

    @property
    def workers(self) -> int:
        """How many requests the judge sends at once (the number of llama.cpp slots). The embedder always uses one."""
        if self.kind != "judge":
            return 1
        return max(1, int(self.cfg.llm.judge.parallel))

    @property
    def pid_file(self) -> Path:
        return self.cfg.data_dir / "llama.pid"

    def gguf_path(self) -> Path:
        return self.cfg.resolve(self.sub.gguf)

    # ------------------------------------------------------------------ start / stop
    def build_argv(self, port: int) -> list[str]:
        cmd = resolve_server_cmd(self.cfg)
        h = server_help(cmd)
        host = self.cfg.llm.host
        if host not in _LOOPBACK:
            raise LlmStartError(f"llm.host must be a loopback address, got {host!r}")
        argv = [*cmd, "-m", str(self.gguf_path()), "--host", host, "--port", str(port)]
        if has_flag(h, "--ctx-size", "-c"):
            # llama.cpp divides --ctx-size among its parallel slots, so ctx_size in the config is per slot
            argv += ["--ctx-size", str(self.sub.ctx_size * self.workers)]
        threads = self.cfg.llm.threads
        if threads not in ("auto", None, 0) and has_flag(h, "--threads", "-t"):
            argv += ["--threads", str(threads)]
        if self.kind == "judge" and has_flag(h, "--parallel", "-np"):
            argv += ["--parallel", str(self.cfg.llm.judge.parallel)]
        if self.kind == "embed":
            if has_flag(h, "--embeddings"):
                argv += ["--embeddings"]
            elif has_flag(h, "--embedding"):
                argv += ["--embedding"]
            # an embedding model reads each input in one pass, so the physical batch must cover the whole context
            if has_flag(h, "--ubatch-size", "-ub"):
                argv += ["--ubatch-size", str(self.sub.ctx_size)]
            if has_flag(h, "--batch-size", "-b"):
                argv += ["--batch-size", str(self.sub.ctx_size)]
        if self.kind == "judge" and has_flag(h, "--jinja"):
            argv += ["--jinja"]
        if has_flag(h, "--no-webui"):
            argv += ["--no-webui"]  # no web page, only the API on loopback
        argv += list(self.cfg.llm.extra_server_args)
        return argv

    def start(self) -> "LlmServer":
        if self._http is None:
            # parallel requests share the CPU, so each one waits longer for its answer
            self._http = httpx.Client(timeout=self.cfg.llm.request_timeout_seconds * self.workers)
        if not self.managed:
            self._check_external()
            return self
        gguf = self.gguf_path()
        if not gguf.exists():
            raise LlmStartError(f"model file missing: {gguf}. Fix: labdigest setup --only "
                                f"{'judge-model' if self.kind == 'judge' else 'embed-model'}")
        self.cfg.data_dir.mkdir(parents=True, exist_ok=True)
        kill_stale(self.pid_file)
        port = self.cfg.llm.port or _free_port(self.cfg.llm.host)
        argv = self.build_argv(port)
        self.cfg.log_dir.mkdir(parents=True, exist_ok=True)
        self._prune_logs()
        self._log_path = self.cfg.log_dir / f"llama-{self.kind}-{int(time.time())}.log"
        logfh = open(self._log_path, "ab")
        log.info("starting llama.cpp (%s) on %s:%d", self.kind, self.cfg.llm.host, port)
        kwargs: dict[str, Any] = {"stdout": logfh, "stderr": subprocess.STDOUT, "stdin": subprocess.DEVNULL,
                                  "cwd": str(self.cfg.root), "env": _child_env()}
        if os.name == "posix":
            kwargs["start_new_session"] = True  # so the whole process group can be stopped
        try:
            self.proc = subprocess.Popen(argv, **kwargs)
        except OSError as e:
            logfh.close()
            raise LlmStartError(f"could not start llama.cpp: {e}") from e
        finally:
            logfh.close()
        self.base_url = f"http://{self.cfg.llm.host}:{port}/v1"
        self.pid_file.write_text(json.dumps({"pid": self.proc.pid, "port": port, "gguf": str(gguf),
                                             "started": utcnow_iso()}), encoding="utf-8")
        if not self._atexit:
            atexit.register(self.stop)
            self._atexit = True
        try:
            self._wait_healthy()
        except BaseException:
            self.stop()
            raise
        return self

    def _prune_logs(self, keep: int = 6) -> None:
        logs = sorted(self.cfg.log_dir.glob("llama-*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        for p in logs[keep:]:
            try:
                p.unlink()
            except OSError:
                pass

    def _root_url(self) -> str:
        return self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url

    def _wait_healthy(self) -> None:
        deadline = self._clock() + self.cfg.llm.start_timeout_seconds
        assert self._http is not None
        while True:
            if self.proc is not None and self.proc.poll() is not None:
                raise LlmStartError(f"llama.cpp exited during start (code {self.proc.returncode}). "
                                    f"Last log lines:\n{self._log_tail()}")
            try:
                r = self._http.get(self._root_url() + "/health", timeout=5)
                if r.status_code == 200:
                    return
            except httpx.TransportError:
                pass
            if self._clock() > deadline:
                raise LlmStartError(f"llama.cpp did not become healthy within {self.cfg.llm.start_timeout_seconds}s. "
                                    f"Last log lines:\n{self._log_tail()}")
            self._sleep(1.0)

    def _check_external(self) -> None:
        assert self._http is not None
        host = httpx.URL(self.base_url).host
        if host not in _LOOPBACK:
            log.warning("llm.endpoint is not a loopback address (%s): prompts leave this machine", host)
        try:
            r = self._http.get(self._root_url() + "/health", timeout=10)
            if r.status_code == 404:
                r = self._http.get(self.base_url + "/models", timeout=10)
            if r.status_code >= 400:
                raise LlmStartError(f"endpoint {self.base_url} answered HTTP {r.status_code}")
        except httpx.TransportError as e:
            raise LlmStartError(f"cannot reach llm.endpoint {self.base_url}: {type(e).__name__}") from e

    def _log_tail(self, n: int = 25) -> str:
        if not self._log_path or not self._log_path.exists():
            return "(no log)"
        lines = self._log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return scrub("\n".join(lines[-n:]))

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def memory_gb(self) -> float | None:
        """RAM the managed server uses right now, in GB (None when not managed or not measurable)."""
        if self.proc is None or self.proc.poll() is not None:
            return None
        try:
            import psutil

            p = psutil.Process(self.proc.pid)
            total = p.memory_info().rss + sum(c.memory_info().rss for c in p.children(recursive=True))
            return total / 1e9
        except Exception:
            return None

    def stop(self) -> None:
        """Stop the server and wait for the process to exit so its memory is released."""
        if self._http is not None:
            try:
                self._http.close()
            except Exception:  # pragma: no cover
                pass
            self._http = None
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                log.info("stopping llama.cpp (%s)", self.kind)
                self._signal(proc, signal.SIGTERM)
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    self._signal(proc, signal.SIGKILL if hasattr(signal, "SIGKILL") else signal.SIGTERM)
                    proc.wait(30)
        finally:
            try:
                self.pid_file.unlink()
            except FileNotFoundError:
                pass

    @staticmethod
    def _signal(proc: subprocess.Popen, sig: int) -> None:
        try:
            if os.name == "posix":
                os.killpg(os.getpgid(proc.pid), sig)
            else:  # pragma: no cover
                proc.terminate() if sig == signal.SIGTERM else proc.kill()
        except (ProcessLookupError, PermissionError):
            pass

    def __enter__(self) -> "LlmServer":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # ------------------------------------------------------------------ requests
    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        http = self._http
        if http is None:
            if self._restarting:
                raise _Transport("server is restarting")
            raise LlmError("server is not started")
        try:
            r = http.post(self.base_url + path, json=body)
        except httpx.TransportError as e:
            raise _Transport(str(e)) from e
        except RuntimeError as e:  # httpx: the client was closed by a restart in another worker
            raise _Transport(str(e)) from e
        if r.status_code >= 400:
            raise LlmRequestError(f"llama.cpp answered HTTP {r.status_code}: {scrub(r.text[:300])}", r.status_code)
        try:
            return r.json()
        except ValueError as e:
            raise LlmRequestError("llama.cpp returned non-JSON") from e

    def _with_recovery(self, fn: Callable[[], Any]) -> Any:
        """Retry an LLM call twice; restart a dead managed server once; then fail the run."""
        last: Exception | None = None
        for attempt in range(3):
            generation = self._generation
            try:
                return fn()
            except _Transport as e:
                last = e
                if self.managed and not self.alive():
                    with self._restart_lock:
                        if self._generation != generation and self.alive():
                            continue  # another worker already restarted the server: send the request again
                        if self._restarts_left <= 0:
                            raise LlmFatal("llama.cpp server died again after one restart") from e
                        self._restarts_left -= 1
                        self.stats.restarts += 1
                        log.error("llama.cpp server died; restarting it once")
                        self._restarting = True
                        try:
                            self.stop()
                            self.start()
                        finally:
                            self._restarting = False
                        self._generation += 1
                else:
                    self._sleep(2.0 * (attempt + 1))
            except LlmRequestError as e:
                if e.status is not None and 400 <= e.status < 500:
                    raise  # a bad request will not improve on retry (callers may change strategy)
                last = e
                self._sleep(2.0 * (attempt + 1))
        raise LlmError(f"LLM call failed after retries: {last}")

    def chat(self, messages: list[dict[str, str]], *, response_format: dict | None = None,
             max_tokens: int | None = None, temperature: float | None = None,
             reasoning_effort: str | None = None) -> ChatResult:
        j = self.cfg.llm.judge
        effort = reasoning_effort if reasoning_effort is not None else j.reasoning_effort
        body: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": j.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or j.max_output_tokens,
            "stream": False,
            "cache_prompt": True,  # lets the server reuse the stable prefix between papers
        }
        if effort:
            body["reasoning_effort"] = effort
            body["chat_template_kwargs"] = {"reasoning_effort": effort}
        if response_format:
            body["response_format"] = response_format
        t0 = self._clock()
        data = self._with_recovery(lambda: self._post("/chat/completions", body))
        elapsed = max(self._clock() - t0, 1e-6)
        try:
            ch = data["choices"][0]
            msg = ch.get("message") or {}
        except (KeyError, IndexError, TypeError) as e:
            raise LlmRequestError("unexpected response shape from llama.cpp") from e
        content = msg.get("content")
        if isinstance(content, list):  # some servers return content parts
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
        usage = data.get("usage") or {}
        timings = data.get("timings") or {}
        ctoks = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
        res = ChatResult(
            content=str(content or ""),
            reasoning_chars=len(str(msg.get("reasoning_content") or "")),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=ctoks,
            elapsed=elapsed,
            finish_reason=str(ch.get("finish_reason") or ""),
            tokens_per_second=float(timings.get("predicted_per_second") or (ctoks / elapsed)),
        )
        self.stats.add(res)
        return res

    def embed(self, texts: list[str], batch: int = 16) -> np.ndarray:
        """Unit-length float32 embeddings, one row per text."""
        rows: list[list[float]] = []
        for i in range(0, len(texts), batch):
            part = texts[i : i + batch]
            data = self._with_recovery(lambda part=part: self._post("/embeddings", {"model": self.model_name, "input": part}))
            items = sorted(data.get("data") or [], key=lambda d: d.get("index", 0))
            if len(items) != len(part):
                raise LlmRequestError("embedding count does not match input count")
            rows.extend(item["embedding"] for item in items)
        arr = np.asarray(rows, dtype=np.float32)
        if arr.ndim == 3:  # some builds return per-token vectors: average them
            arr = arr.mean(axis=1)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(norms, 1e-12)


class _Transport(LlmError):
    """Connection-level failure (server down, reset, timeout)."""


def install_signal_cleanup(servers: list[LlmServer]) -> None:
    """On SIGTERM/SIGINT, stop every server before the process dies."""
    def handler(signum: int, frame: Any) -> None:
        for s in servers:
            try:
                s.stop()
            finally:
                pass
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError):  # not the main thread
            pass
