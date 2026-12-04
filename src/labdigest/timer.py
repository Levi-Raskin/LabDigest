"""`labdigest install-timer` / `uninstall-timer`: fill in the scheduler templates from deploy/.

labdigest never schedules itself. By default these commands only PRINT what they would install.
`--apply` writes three small text files into ~/.config/systemd/user/ (a folder outside the repository)
after asking, and still does not enable or start anything: the enable commands are printed for you to run.

On a Mac the same commands fill in a launchd agent instead (`--target launchd`, the default on macOS):
`--apply` writes ONE file into ~/Library/LaunchAgents/ after asking and creates data/logs/ inside the
repository. It never runs `launchctl`: the commands are printed for you to run.
"""
from __future__ import annotations

import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape as _xml_escape

from labdigest.config import Config
from labdigest.util import parse_hhmm

UNITS = {
    "labdigest.service": "labdigest.service.example",
    "labdigest.timer": "labdigest.timer.example",
    "labdigest-alert.service": "labdigest-alert.service.example",
}
CRON_TEMPLATE = "labdigest.cron.example"
LAUNCHD_LABEL = "local.labdigest.nightly"
LAUNCHD_TEMPLATE = "labdigest.launchd.plist.example"
TARGETS = ("auto", "systemd", "launchd")


@dataclass
class TimerPlan:
    units: dict[str, str]  # file name -> text
    cron_line: str
    commands: list[str]  # shown, never run
    notes: list[str]
    target_dir: Path
    kind: str = "systemd"  # or "launchd"
    make_dirs: list[Path] = field(default_factory=list)  # folders --apply creates (inside the repository)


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


def resolve_target(target: str = "auto", platform: str | None = None) -> str:
    """auto = launchd on a Mac, systemd everywhere else."""
    if target not in TARGETS:
        raise ValueError(f"--target must be one of {', '.join(TARGETS)}, not '{target}'.")
    if target != "auto":
        return target
    return "launchd" if (platform or sys.platform) == "darwin" else "systemd"


def launchd_agent_dir(home: Path | None = None) -> Path:
    return (home or Path.home()) / "Library" / "LaunchAgents"


def build_launchd_plan(cfg: Config, *, home: Path | None = None) -> TimerPlan:
    deploy = cfg.root / "deploy"
    t = parse_hhmm(cfg.schedule.time)
    values = {
        "LABEL": LAUNCHD_LABEL,
        "REPO": _xml_escape(str(cfg.root)),
        "CONFIG": _xml_escape(_config_arg(cfg)),
        "HOUR": str(t.hour),
        "MINUTE": str(t.minute),
    }
    name = f"{LAUNCHD_LABEL}.plist"
    text = _fill((deploy / LAUNCHD_TEMPLATE).read_text(encoding="utf-8"), values)
    target = launchd_agent_dir(home)
    plist = shlex.quote(str(target / name))
    domain = "gui/$(id -u)"
    logs = cfg.root / "data" / "logs"
    commands = [
        f"mkdir -p {shlex.quote(str(logs))}   # launchd writes its log here and will not create the folder",
        f"launchctl bootstrap {domain} {plist}",
        f"launchctl print {domain}/{LAUNCHD_LABEL} | head -25   # shows that it is loaded",
    ]
    notes = [
        f"The agent runs scripts/run_scheduled.sh at {t.hour:02d}:{t.minute:02d} Mac time, which is `labdigest run --send`. The --send flag is what makes the nightly run email real digests.",
        "It runs only while you are logged in (the screen may be locked). After a restart, log in once. If the Mac is asleep at that time the job runs when it wakes; if it is switched off, that night is skipped.",
        "Keep the Mac awake overnight: turn on the setting that stops it sleeping automatically when the display is off (System Settings, Energy or Displays > Advanced), or schedule a wake yourself with `sudo pmset repeat wakeorpoweron MTWRFSU 02:55:00`. labdigest does not run sudo.",
        f"To test the real nightly job right now (it really sends mail): launchctl kickstart -k {domain}/{LAUNCHD_LABEL}. For a run that only writes files, use scripts/run_nightly.sh.",
        "The log is data/logs/launchd.log. `labdigest status` shows the last run and its result.",
    ]
    if sys.platform != "darwin":
        notes.append("This computer is not a Mac: launchd files are for macOS. Print-only output is fine to read here.")
    return TimerPlan({name: text}, "", commands, notes, target, kind="launchd", make_dirs=[logs])


def format_plan(plan: TimerPlan, *, applied: list[Path] | None = None) -> str:
    if plan.kind == "launchd":
        L: list[str] = []
        for name, text in plan.units.items():
            L += [f"--- {plan.target_dir / name} ---", text.rstrip(), ""]
        if applied:
            L.append("Wrote: " + ", ".join(p.name for p in applied))
        L.append("Then run these yourself (labdigest does not run them):")
        L += [f"  {c}" for c in plan.commands]
        L += [""] + [f"Note: {n}" for n in plan.notes]
        return "\n".join(L)
    L = []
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
    for d in plan.make_dirs:
        d.mkdir(parents=True, exist_ok=True)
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



def removal_plan_launchd(*, home: Path | None = None) -> tuple[list[Path], list[str]]:
    f = launchd_agent_dir(home) / f"{LAUNCHD_LABEL}.plist"
    return ([f] if f.exists() else []), [f"launchctl bootout gui/$(id -u)/{LAUNCHD_LABEL}"]
