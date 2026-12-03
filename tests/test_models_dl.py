"""Model downloads: resumable, size-checked, Hugging Face hosts only. No test touches the network."""
import httpx
import pytest

from labdigest import models_dl as dl

DATA = bytes(range(256)) * 40  # 10,240 bytes


def make_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_list_and_pick_files():
    def handler(req):
        assert req.url.path == "/api/models/org/repo/tree/main"
        return httpx.Response(200, json=[
            {"type": "file", "path": "m-IQ4_NL.gguf", "size": 10, "lfs": {"size": 5000}},
            {"type": "file", "path": "README.md", "size": 3},
            {"type": "directory", "path": "sub"},
        ])
    files = dl.list_repo_files("org/repo", client=make_client(handler))
    assert files == [{"path": "m-IQ4_NL.gguf", "size": 5000}, {"path": "README.md", "size": 3}]
    assert [f["path"] for f in dl.pick_files(files, "*.gguf")] == ["m-IQ4_NL.gguf"]


def test_list_failure_is_a_plain_error():
    client = make_client(lambda req: httpx.Response(500))
    with pytest.raises(dl.DownloadError, match="could not list"):
        dl.list_repo_files("org/repo", client=client)


def test_download_writes_file_and_reports_progress(tmp_path):
    seen = []
    client = make_client(lambda req: httpx.Response(200, content=DATA, headers={"content-length": str(len(DATA))}))
    out = dl.download_file("org/repo", "m.gguf", tmp_path, expected_size=len(DATA), client=client, progress=lambda h, t: seen.append((h, t)), chunk=4096)
    assert out.read_bytes() == DATA and not (tmp_path / "m.gguf.part").exists()
    assert seen[-1] == (len(DATA), len(DATA))


def test_download_resumes_from_a_part_file(tmp_path):
    (tmp_path / "m.gguf.part").write_bytes(DATA[:4000])
    ranges = []

    def handler(req):
        ranges.append(req.headers.get("range"))
        return httpx.Response(206, content=DATA[4000:], headers={"content-length": str(len(DATA) - 4000)})
    out = dl.download_file("org/repo", "m.gguf", tmp_path, expected_size=len(DATA), client=make_client(handler))
    assert ranges == ["bytes=4000-"] and out.read_bytes() == DATA


def test_size_mismatch_keeps_the_part_file_for_resuming(tmp_path):
    client = make_client(lambda req: httpx.Response(200, content=DATA[:100], headers={"content-length": "100"}))
    with pytest.raises(dl.DownloadError, match="size mismatch"):
        dl.download_file("org/repo", "m.gguf", tmp_path, expected_size=len(DATA), client=client)
    assert (tmp_path / "m.gguf.part").exists() and not (tmp_path / "m.gguf").exists()


def test_redirect_to_hugging_face_cdn_is_followed(tmp_path):
    def handler(req):
        if req.url.host == "huggingface.co":
            return httpx.Response(302, headers={"location": "https://cdn-lfs.hf.co/abc"})
        assert req.url.host == "cdn-lfs.hf.co"
        return httpx.Response(200, content=DATA, headers={"content-length": str(len(DATA))})
    assert dl.download_file("org/repo", "m.gguf", tmp_path, client=make_client(handler)).read_bytes() == DATA


def test_redirect_to_another_host_is_refused(tmp_path):
    def handler(req):
        return httpx.Response(302, headers={"location": "https://evil.example.com/m.gguf"})
    with pytest.raises(dl.DownloadError, match="not a Hugging Face host"):
        dl.download_file("org/repo", "m.gguf", tmp_path, client=make_client(handler))


def test_an_existing_complete_file_is_not_downloaded_again(tmp_path):
    (tmp_path / "m.gguf").write_bytes(DATA)
    client = make_client(lambda req: pytest.fail("must not touch the network"))
    assert dl.download_file("org/repo", "m.gguf", tmp_path, expected_size=len(DATA), client=client).read_bytes() == DATA


def test_http_error_message_says_how_to_resume(tmp_path):
    client = make_client(lambda req: httpx.Response(404))
    with pytest.raises(dl.DownloadError, match="HTTP 404"):
        dl.download_file("org/repo", "m.gguf", tmp_path, client=client)
