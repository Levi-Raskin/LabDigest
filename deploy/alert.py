#!/usr/bin/env python3
"""Last-resort failure notice for the systemd unit (OnFailure=).

Standalone: standard library only. It runs src/labdigest/alert.py by file path, so it works even
when the project's virtual environment is broken. By default it only writes a file; add --send
(the example unit in deploy/ passes it) to email the admin address.
"""
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "src" / "labdigest" / "alert.py"
    sys.argv[0] = str(target)
    runpy.run_path(str(target), run_name="__main__")
