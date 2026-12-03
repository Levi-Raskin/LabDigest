"""`labdigest install-timer` / `uninstall-timer`: fill in the scheduler templates from deploy/.

labdigest never schedules itself. By default these commands only PRINT what they would install.
`--apply` writes three small text files into ~/.config/systemd/user/ (a folder outside the repository)
after asking, and still does not enable or start anything: the enable commands are printed for you to run.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from labdigest.config import Config
from labdigest.util import parse_hhmm

UNITS = {
    "labdigest.service": "labdigest.service.example",
    "labdigest.timer": "labdigest.timer.example",
    "labdigest-alert.service": "labdigest-alert.service.example",
}
CRON_TEMPLATE = "labdigest.cron.example"


@dataclass
class TimerPlan:
    units: dict[str, str]  # file name -> text
    cron_line: str
    commands: list[str]  # shown, never run
    notes: list[str]
    target_dir: Path


def user_unit_dir(home: Path | None = None) -> Path:
    return (home or Path.home()) / ".config" / "systemd" / "user"


def labdigest_executable(cfg: Config) -> str:
    return str(cfg.root / ".venv" / "bin" / "labdigest")


def _config_arg(cfg: Config) -> str:
    p = cfg.config_path
    if p is None:
        return "config.server.yaml"
    try:
        return str(p.relative_to(cfg.root))
    except ValueError:
        return str(p)


def _fill(text: str, values: dict[str, str]) -> str:
    for k, v in values.items():
        text = text.replace(f"@{k}@", v)
    return text


def build_plan(cfg: Config, *, home: Path | None = None) -> TimerPlan:
    deploy = cfg.root / "deploy"
    t = parse_hhmm(cfg.schedule.time)
    values = {
        "REPO": str(cfg.root),
        "LABDIGEST": labdigest_executable(cfg),
        "CONFIG": _config_arg(cfg),
        "TIME": f"{t.hour:02d}:{t.minute:02d}",
        "HOUR": str(t.hour),
        "MINUTE": str(t.minute),
    }
    units = {name: _fill((deploy / tpl).read_text(encoding="utf-8"), values) for name, tpl in UNITS.items()}
    cron = [ln for ln in _fill((deploy / CRON_TEMPLATE).read_text(encoding="utf-8"), values).splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]
    commands = [
        "systemctl --user daemon-reload",
        "systemctl --user enable --now labdigest.timer",
        "loginctl enable-linger $USER   # so the timer fires while you are logged out",
        "systemctl --user list-timers labdigest.timer   # shows the next run time",
    ]
    notes = [
        "The timer fires at the server's LOCAL time. Run `labdigest doctor --only timezone` on the server to check it.",
        "The service runs `labdigest run --send`: the --send flag is what makes the nightly run email real digests.",
    ]
    if sys.platform == "darwin":
        notes.append("This machine is a Mac: systemd units are for the Linux server. Print-only output is fine to read here.")
    return TimerPlan(units, cron[0] if cron else "", commands, notes, user_unit_dir(home))


def format_plan(plan: TimerPlan, *, applied: list[Path] | None = None) -> str:
    L: list[str] = []
    for name, text in plan.units.items():
        L += [f"--- {plan.target_dir / name} ---", text.rstrip(), ""]
    if applied:
        L.append("Wrote: " + ", ".join(p.name for p in applied))
    L.append("Then run these yourself (labdigest does not run them):")
    L += [f"  {c}" for c in plan.commands]
    L += ["", "No systemd user timers on this server? Use this cron line instead (add it with `crontab -e` yourself):", f"  {plan.cron_line}", ""]
    L += [f"Note: {n}" for n in plan.notes]
    return "\n".join(L)


def apply_plan(plan: TimerPlan) -> list[Path]:
    plan.target_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for name, text in plan.units.items():
        p = plan.target_dir / name
        p.write_text(text, encoding="utf-8")
        out.append(p)
    return out


def removal_plan(*, home: Path | None = None) -> tuple[list[Path], list[str]]:
    d = user_unit_dir(home)
    files = [d / n for n in UNITS if (d / n).exists()]
    cmds = ["systemctl --user disable --now labdigest.timer", "systemctl --user daemon-reload"]
    return files, cmds
