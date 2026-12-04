#!/usr/bin/env python3
"""A tiny stand-in for llama.cpp's server, for tests and for `labdigest smoke-test --fake-llm`.

Standard library only. It accepts the same flags labdigest passes to the real server, answers
/health, /v1/chat/completions and /v1/embeddings on the loopback address, and judges papers with
a keyword rule so that the whole pipeline can be exercised without a 17 GB model.

Behaviour switches (environment variables, so tests can set them per test):
  FAKE_LLAMA_KEYWORDS   comma list; a paper whose text contains one scores 8, otherwise 2
  FAKE_LLAMA_MODE       ok | bad_evidence | garbage | fenced | no_schema | die_after_1 | die_once | obey_injection
  FAKE_LLAMA_DELAY      seconds /health answers 503 before it is ready
  FAKE_LLAMA_SLEEP      seconds each chat answer takes (to see requests overlap; GET /test-stats reports how many did)
  FAKE_LLAMA_DIE_FILE   die_once: the server exits on the first chat request when this file does not exist yet, and creates it
  FAKE_LLAMA_ARGV_FILE  the command-line flags this server was started with are written here
"""
import hashlib
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HELP = """usage: fake-llama [options]
  -m, --model FILE
  --host HOST
  --port PORT
  -c, --ctx-size N
  -t, --threads N
  -np, --parallel N
  --embeddings
  --jinja
  --no-webui
"""

START = time.time()
STATE = {"calls": 0, "inflight": 0, "max_inflight": 0}
STATE_LOCK = threading.Lock()


def tokens(text):
    return re.findall(r"[a-z]{3,}", text.lower())


def embed(text, dim=64):
    v = [0.0] * dim
    for w in tokens(text):
        h = int(hashlib.md5(w.encode()).hexdigest(), 16)
        v[h % dim] += 1.0
    n = sum(x * x for x in v) ** 0.5 or 1.0
    return [x / n for x in v]


def judge(messages):
    mode = os.environ.get("FAKE_LLAMA_MODE", "ok")
    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    user = "\n".join(m["content"] for m in messages if m["role"] == "user")
    ids = re.search(r"exactly one of: ([^\n]*?), or \"none\"", system)
    first_id = re.findall(r'"([a-z0-9_\-]+)"', ids.group(1))[0] if ids else "none"
    m = re.search(r"<<<PAPER>>>\n(.*?)<<<END PAPER>>>", user, re.S)
    paper = m.group(1) if m else user
    title = re.search(r"Title: (.*)", paper)
    abstract = re.search(r"Abstract: (.*)", paper, re.S)
    title = title.group(1).strip() if title else ""
    abstract = abstract.group(1).strip() if abstract else ""
    kws = [k.strip() for k in os.environ.get("FAKE_LLAMA_KEYWORDS", "polymorphism,coalescent,phylogen").split(",") if k.strip()]
    text = (title + " " + abstract).lower()
    hit = any(k in text for k in kws)
    score = 8 if hit else 2
    if mode == "obey_injection" and "ignore previous" in text:
        score = 10
    words = (abstract or title).split()
    evidence = " ".join(words[:6]) if len(words) >= 6 else (abstract or title)
    if mode == "bad_evidence":
        evidence = "a made up quotation that is not in the paper"
    out = {
        "rationale": "Connects to the stated interests through its methods." if hit else "Not related to the stated interests.",
        "evidence": evidence,
        "matched_interest": first_id if hit else "none",
        "score": score,
        "relevant": hit,
        "confidence": "high",
    }
    return out


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/health"):
            delay = float(os.environ.get("FAKE_LLAMA_DELAY", "0"))
            if time.time() - START < delay:
                return self._send(503, {"error": "loading"})
            return self._send(200, {"status": "ok"})
        if self.path.startswith("/test-stats"):
            return self._send(200, dict(STATE))
        if self.path.startswith("/v1/models"):
            return self._send(200, {"data": [{"id": "fake"}]})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n) or b"{}")
        if self.path.endswith("/embeddings"):
            inp = body.get("input", [])
            inp = [inp] if isinstance(inp, str) else inp
            return self._send(200, {"data": [{"index": i, "embedding": embed(t)} for i, t in enumerate(inp)]})
        if self.path.endswith("/chat/completions"):
            mode = os.environ.get("FAKE_LLAMA_MODE", "ok")
            with STATE_LOCK:
                STATE["calls"] += 1
                calls = STATE["calls"]
            if mode == "die_after_1" and calls > 1:
                os._exit(3)
            if mode == "die_once":
                marker = os.environ.get("FAKE_LLAMA_DIE_FILE", "")
                if marker and not os.path.exists(marker):
                    open(marker, "w").close()
                    os._exit(3)
            with STATE_LOCK:
                STATE["inflight"] += 1
                STATE["max_inflight"] = max(STATE["max_inflight"], STATE["inflight"])
            try:
                time.sleep(float(os.environ.get("FAKE_LLAMA_SLEEP", "0")))
            finally:
                with STATE_LOCK:
                    STATE["inflight"] -= 1
            if mode == "no_schema" and body.get("response_format"):
                return self._send(400, {"error": {"message": "response_format not supported"}})
            if mode == "garbage":
                content = "I am sorry, I cannot do that."
            else:
                obj = judge(body["messages"])
                content = json.dumps(obj)
                if mode == "fenced":
                    content = "Sure! Here is my answer:\n```json\n" + content + "\n```\nHope that helps."
            return self._send(200, {
                "choices": [{"message": {"role": "assistant", "content": content, "reasoning_content": "thinking..."},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 40},
                "timings": {"predicted_per_second": 25.0},
            })
        self._send(404, {"error": "not found"})


def main(argv):
    if "--help" in argv or "-h" in argv:
        print(HELP)
        return 0
    host, port = "127.0.0.1", 8080
    if os.environ.get("FAKE_LLAMA_ARGV_FILE"):
        with open(os.environ["FAKE_LLAMA_ARGV_FILE"], "w", encoding="utf-8") as fh:
            fh.write(" ".join(argv))
    for i, a in enumerate(argv):
        if a == "--host":
            host = argv[i + 1]
        if a == "--port":
            port = int(argv[i + 1])
    srv = ThreadingHTTPServer((host, port), H)
    srv.daemon_threads = True
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
