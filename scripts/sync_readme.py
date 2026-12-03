#!/usr/bin/env python3
"""Regenerate the setup chapter inside README.md from setup_steps/ (run after editing a step file)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from labdigest.wizard import load_steps, markdown_chapter  # noqa: E402

BEGIN, END = "<!-- BEGIN GENERATED SETUP CHAPTER -->", "<!-- END GENERATED SETUP CHAPTER -->"


def render_readme(text: str, root: Path = ROOT) -> str:
    head, _, rest = text.partition(BEGIN)
    _, _, tail = rest.partition(END)
    if not rest or not tail and END not in rest:
        raise SystemExit("README.md is missing the BEGIN/END markers for the generated chapter")
    return f"{head}{BEGIN}\n{markdown_chapter(load_steps(root))}{END}{tail}"


if __name__ == "__main__":
    p = ROOT / "README.md"
    new = render_readme(p.read_text(encoding="utf-8"))
    p.write_text(new, encoding="utf-8")
    print("README.md setup chapter updated")
