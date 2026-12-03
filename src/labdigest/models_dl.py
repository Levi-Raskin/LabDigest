"""Download a model file from Hugging Face into models/ (resumable, size-checked, no account, no extra package).

Only called by the setup wizard, after the person has been told the exact repository, file and size and said yes.
Redirects are followed by hand and only to Hugging Face's own hosts.
"""
from __future__ import annotations

import fnmatch
import os
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import httpx

HF = "https://huggingface.co"
ALLOWED_SUFFIXES = (".huggingface.co", ".hf.co")


class DownloadError(RuntimeError):
    pass


def _host_ok(url: str) -> bool:
    u = urlparse(url)
    h = (u.hostname or "").lower()
    return u.scheme == "https" and (h == "huggingface.co" or h == "hf.co" or h.endswith(ALLOWED_SUFFIXES))


def list_repo_files(repo: str, *, client: httpx.Client | None = None) -> list[dict]:
    """[{'path','size'}] for the files in a public repository, read from the repository itself (never guessed)."""
    c = client or httpx.Client(timeout=30)
    try:
        r = c.get(f"{HF}/api/models/{repo}/tree/main", headers={"Accept": "application/json"})
        r.raise_for_status()
        return [{"path": f["path"], "size": int((f.get("lfs") or {}).get("size", f.get("size", 0)))}
                for f in r.json() if f.get("type") == "file"]
    except httpx.HTTPError as e:
        raise DownloadError(f"could not list the files of {repo}: {type(e).__name__}") from e
    finally:
        if client is None:
            c.close()


def pick_files(files: list[dict], pattern: str) -> list[dict]:
    return sorted((f for f in files if fnmatch.fnmatch(f["path"].lower(), pattern.lower())), key=lambda f: f["path"])


def download_file(repo: str, filename: str, dest_dir: Path, *, expected_size: int = 0, client: httpx.Client | None = None,
                  progress: Callable[[int, int], None] | None = None, chunk: int = 1 << 20) -> Path:
    """Resume-capable download to <dest_dir>/<filename>. Re-running continues where it stopped."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    final = dest_dir / Path(filename).name
    part = final.with_suffix(final.suffix + ".part")
    if final.exists() and (not expected_size or final.stat().st_size == expected_size):
        return final
    c = client or httpx.Client(timeout=httpx.Timeout(60, read=120))
    try:
        have = part.stat().st_size if part.exists() else 0
        url = f"{HF}/{repo}/resolve/main/{filename}"
        for _ in range(6):  # follow redirects by hand, only to Hugging Face hosts
            if not _host_ok(url):
                raise DownloadError(f"refusing to download from {urlparse(url).hostname}: not a Hugging Face host")
            headers = {"Range": f"bytes={have}-"} if have else {}
            with c.stream("GET", url, headers=headers, follow_redirects=False) as r:
                if r.status_code in (301, 302, 303, 307, 308):
                    url = str(httpx.URL(url).join(r.headers["location"]))
                    continue
                if r.status_code == 416 and have:  # already complete
                    break
                if r.status_code not in (200, 206):
                    raise DownloadError(f"download failed with HTTP {r.status_code} (the file may have moved: open {HF}/{repo})")
                if r.status_code == 200 and have:
                    have = 0  # the server ignored Range: start over
                    part.unlink(missing_ok=True)
                total = have + int(r.headers.get("content-length", 0))
                with open(part, "ab" if have else "wb") as fh:
                    for data in r.iter_bytes(chunk):
                        fh.write(data)
                        have += len(data)
                        if progress:
                            progress(have, total)
                break
        else:
            raise DownloadError("too many redirects")
        size = part.stat().st_size
        if expected_size and size != expected_size:
            raise DownloadError(f"size mismatch: got {size} bytes, repository lists {expected_size}. Run the step again to resume.")
        os.replace(part, final)
        return final
    except httpx.HTTPError as e:
        raise DownloadError(f"download interrupted ({type(e).__name__}). Run the step again: it resumes where it stopped.") from e
    finally:
        if client is None:
            c.close()
