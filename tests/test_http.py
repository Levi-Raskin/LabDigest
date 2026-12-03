import httpx
import pytest

from labdigest.http import HostNotAllowed, HttpClient, HttpError, ReplayMiss

ATOM_EMPTY = b'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"></feed>'


class FakeClock:
    def __init__(self):
        self.t = 1000.0
        self.sleeps = []

    def now(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def client(handler, hosts=("export.arxiv.org", "api.biorxiv.org"), clock=None, **kw):
    clock = clock or FakeClock()
    return HttpClient(hosts, transport=httpx.MockTransport(handler), clock=clock.now, sleep=clock.sleep, **kw), clock


def test_refuses_host_not_on_allowlist():
    called = []
    c, _ = client(lambda r: called.append(r) or httpx.Response(200))
    with pytest.raises(HostNotAllowed):
        c.get("https://evil.example.com/steal")
    assert called == []  # no connection was attempted


def test_refuses_plain_http_for_remote_hosts():
    c, _ = client(lambda r: httpx.Response(200))
    with pytest.raises(HostNotAllowed):
        c.get("http://export.arxiv.org/api/query")


def test_arxiv_calls_are_at_least_three_seconds_apart():
    c, clock = client(lambda r: httpx.Response(200, content=ATOM_EMPTY))
    for _ in range(4):
        c.get("https://export.arxiv.org/api/query", {"search_query": "cat:q-bio.PE"})
    times = [t for h, t in c.request_log if h == "export.arxiv.org"]
    assert len(times) == 4
    assert all(b - a >= 3.0 for a, b in zip(times, times[1:]))


def test_retry_honors_retry_after_then_succeeds():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "7"})
        return httpx.Response(200, content=b"ok")

    c, clock = client(handler)
    assert c.get("https://api.biorxiv.org/x").content == b"ok"
    assert 7.0 in clock.sleeps


def test_gives_up_after_retries():
    c, _ = client(lambda r: httpx.Response(503), max_retries=2)
    with pytest.raises(HttpError):
        c.get("https://api.biorxiv.org/x")


def test_redirects_are_not_followed():
    c, _ = client(lambda r: httpx.Response(302, headers={"Location": "https://evil.example.com/"}))
    with pytest.raises(HttpError):
        c.get("https://api.biorxiv.org/x")


def test_cache_write_then_replay_without_network(tmp_path):
    c, _ = client(lambda r: httpx.Response(200, content=b"payload"), cache_dir=tmp_path, cache_mode="write")
    c.get("https://api.biorxiv.org/x", {"a": "1", "api_key": "SECRET-KEY-VALUE"})
    r, _ = client(lambda req: pytest.fail("network used in replay"), cache_dir=tmp_path, cache_mode="replay")
    assert r.get("https://api.biorxiv.org/x", {"a": "1", "api_key": "SECRET-KEY-VALUE"}).content == b"payload"
    # the key is not part of the cache key and not stored on disk
    assert r.get("https://api.biorxiv.org/x", {"a": "1", "api_key": "OTHER"}).from_cache
    assert all("SECRET-KEY-VALUE" not in p.read_text(errors="ignore") for p in tmp_path.rglob("*.json"))
    with pytest.raises(ReplayMiss):
        r.get("https://api.biorxiv.org/never-fetched")
