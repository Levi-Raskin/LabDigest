"""`labdigest setup`: the guided wizard for every step that needs a human.

The protocol for each step (spec section 14): ask, walk through, collect safely, verify, recover, confirm and record.
All instruction text lives in setup_steps/*.yaml. Secrets are read with getpass, written to a mode-600 .env and never
printed, logged or stored in the database. The wizard shows a command and explains it before it runs anything, and runs
it only after you confirm.
"""
from __future__ import annotations

import getpass
import logging
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import yaml

from labdigest.config import Config, save_override
from labdigest.doctor import DoctorResult, check_llama, format_results, run_doctor
from labdigest.models_dl import DownloadError, download_file, list_repo_files, pick_files
from labdigest.store import Store
from labdigest.util import env_get, register_secrets, scrub, update_env_file

log = logging.getLogger("labdigest.setup")
QUIT = "quit"


# --------------------------------------------------------------------------- the step records
@dataclass
class Step:
    id: str
    order: int
    milestone: str
    scope: str
    optional: bool
    title: str
    why: str
    ask: str
    cost: str = ""
    detect: str = ""
    custom: str = ""
    groups: list[dict] = field(default_factory=list)
    actions: list[dict] = field(default_factory=list)
    collect: list[dict] = field(default_factory=list)
    know: list[str] = field(default_factory=list)
    verify: dict = field(default_factory=dict)
    troubleshoot: list[str] = field(default_factory=list)
    unchecked: bool = False
    repo: str = ""
    file_pattern: str = ""
    config_key: str = ""
    embed_defaults: dict = field(default_factory=dict)


def steps_dir(root: Path) -> Path:
    return Path(root) / "setup_steps"


def load_steps(root: Path) -> list[Step]:
    out: list[Step] = []
    for f in sorted(steps_dir(root).glob("*.yaml")):
        d = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        known = {k: v for k, v in d.items() if k in Step.__dataclass_fields__}
        for k in ("why", "ask", "cost"):
            if k in known:
                known[k] = " ".join(str(known[k]).split())
        out.append(Step(**known))
    out.sort(key=lambda s: (s.order, s.id))
    return out


# --------------------------------------------------------------------------- input / output
class ConsoleIO:
    def say(self, text: str = "") -> None:
        print(text, flush=True)

    def ask(self, prompt: str) -> str:
        try:
            return input(prompt.rstrip() + " ").strip()
        except EOFError:
            return QUIT

    def secret(self, prompt: str) -> str:
        try:
            return getpass.getpass(prompt.rstrip() + " ")
        except EOFError:
            return ""


def _yes(answer: str, default: bool = False) -> bool:
    a = answer.strip().lower()
    return default if not a else a in ("y", "yes", "yeah", "ok", "sure", "go")


@dataclass
class Outcome:
    step: str
    status: str  # done | skipped | quit | failed | not-needed
    note: str = ""


Hook = Callable[["Wizard", Step], list[DoctorResult]]


class Wizard:
    def __init__(self, cfg: Config, store: Store, io=None, hooks: dict[str, Hook] | None = None,
                 http_client=None) -> None:
        self.cfg, self.store = cfg, store
        self.io = io or ConsoleIO()
        self.hooks = hooks or {}
        self.http_client = http_client
        self.steps = load_steps(cfg.root)

    # ------------------------------------------------------------------ listing and showing
    def status_of(self, step: Step) -> str:
        st = self.store.step_states().get(step.id)
        return st["status"] if st else "pending"

    def pending_ids(self) -> list[str]:
        """Steps still to do on THIS machine (server-only steps are not pending on a laptop)."""
        return [s.id for s in self.steps if self.status_of(s) not in ("done",) and not s.optional
                and not (s.scope == "server" and self.cfg.mode == "local")]

    def list_text(self) -> str:
        rows = ["Setup steps (labdigest setup --only <id> runs one; --show <id> prints its instructions):", ""]
        for s in self.steps:
            st = self.status_of(s)
            mark = {"done": "[x] done   ", "skipped": "[-] skipped", "pending": "[ ] to do  "}.get(st, f"[?] {st}")
            tags = [t for t in (("optional" if s.optional else ""), ("server only" if s.scope == "server" else "")) if t]
            rows.append(f"  {mark}  {s.id:<14} {s.title}" + (f"  ({', '.join(tags)})" if tags else ""))
        return "\n".join(rows)

    def get(self, step_id: str) -> Step:
        for s in self.steps:
            if s.id == step_id:
                return s
        raise KeyError(f"no setup step called '{step_id}'. Steps: {', '.join(s.id for s in self.steps)}")

    def show_text(self, step: Step | str) -> str:
        return render_step(self.get(step) if isinstance(step, str) else step)

    # ------------------------------------------------------------------ running
    def run(self, only: str | None = None) -> list[Outcome]:
        io = self.io
        io.say("labdigest setup. Type or paste secrets ONLY at the hidden prompts in this window, never into a chat or an email.")
        io.say("At any pause you can type: back, skip, or quit. Progress is saved after every step, and re-running is always safe.")
        io.say()
        outcomes: list[Outcome] = []
        todo = [self.get(only)] if only else list(self.steps)
        for step in todo:
            if not only:
                if self.status_of(step) == "done":
                    continue
                if step.scope == "server" and self.cfg.mode == "local":
                    continue  # reached with `--only` or on the server
            out = self.run_step(step, forced=bool(only))
            outcomes.append(out)
            if out.status == QUIT:
                io.say("Stopped. Run `labdigest setup` again whenever you like: finished steps are skipped.")
                break
        skipped = [o.step for o in outcomes if o.status == "skipped"]
        if skipped:
            io.say(f"Skipped for now: {', '.join(skipped)}. `labdigest setup --only <id>` does one later.")
        return outcomes

    def run_step(self, step: Step, forced: bool = False) -> Outcome:
        io = self.io
        io.say("=" * 72)
        io.say(f"{step.title}   [{step.id}, needed from {step.milestone}{', optional' if step.optional else ''}]")
        io.say(f"Why: {step.why}")
        if step.cost:
            io.say(f"Cost / time: {step.cost}")
        io.say()
        # 0. already done?
        if step.detect and self._detect(step):
            io.say("This looks already done on this machine.")
            res = self._verify(step, quick=True)
            if res and all(r.ok for r in res):
                io.say(format_results(res))
                return self._record(step, "done", "already present")
            io.say(format_results(res) if res else "")
            io.say("It is not quite right yet, so let's go through it.")
        # 1. ask
        if step.unchecked:
            io.say("(Heads-up: this part was not re-checked against the provider's website recently. If what you see on screen differs "
                   "from these instructions, tell me what you see, and the file setup_steps/%s.yaml is where it gets corrected.)" % step.id)
        ans = io.ask(step.ask.replace("{platform}", _platform_name()) + "\n  [y = yes, now / l = later / s = skip]")
        if ans == QUIT:
            return Outcome(step.id, QUIT)
        a = ans.strip().lower()
        if a in ("l", "later", "s", "skip", "n", "no"):
            io.say("Okay, skipping this for now. Everything that does not depend on it still works.")
            return self._record(step, "skipped", "")
        if a and not _yes(a, True):
            io.say("I took that as 'later'.")
            return self._record(step, "skipped", "")
        # 2. walk through, a short batch at a time
        verdict = self._walk(step)
        if verdict in (QUIT, "skip"):
            return Outcome(step.id, QUIT) if verdict == QUIT else self._record(step, "skipped", "")
        # 3. things the wizard can do for you, each shown and confirmed first
        self._actions(step)
        if step.repo:
            r = self._download_flow(step)
            if r == QUIT:
                return Outcome(step.id, QUIT)
        # 4. collect safely
        for item in step.collect:
            if self._collect(item) == QUIT:
                return Outcome(step.id, QUIT)
        # 5. verify, with recovery
        for attempt in range(1, 6):
            res = self._verify(step)
            if res is None:
                return self._record(step, "done", "confirmed by you")
            io.say(format_results(res))
            if all(r.ok for r in res):
                break
            self._recovery(step, res)
            nxt = io.ask("Type retry to check again, or describe what you see, skip, or quit:")
            if nxt == QUIT or nxt.lower() == "quit":
                return Outcome(step.id, QUIT)
            if nxt.lower() in ("skip", "s", "later"):
                return self._record(step, "skipped", "verification failed")
            if nxt.lower() not in ("", "retry", "r", "again"):
                io.say("Thanks. Compare it with the likely causes above; if it is still unclear, run `labdigest doctor` and share its output "
                       "(it never contains secrets).")
        else:
            return self._record(step, "failed", "verification did not pass")
        io.say(f"Done: {step.title}.")
        return self._record(step, "done", "verified")

    # ------------------------------------------------------------------ pieces
    def _record(self, step: Step, status: str, note: str) -> Outcome:
        self.store.set_step(step.id, status, scrub(note))
        return Outcome(step.id, status, note)

    def _detect(self, step: Step) -> bool:
        cfg, env = self.cfg, self.cfg.env
        d = step.detect
        try:
            if d == "llama":
                return check_llama(cfg).ok
            if d == "judge-model-file":
                return cfg.llm.backend == "external" or bool(cfg.llm.judge.gguf and cfg.resolve(cfg.llm.judge.gguf).exists())
            if d == "embed-model-file":
                return bool(cfg.llm.embed.gguf and cfg.resolve(cfg.llm.embed.gguf).exists())
            if d == "openalex-key-present":
                return bool(env_get(env, "OPENALEX_API_KEY"))
            if d == "ncbi-key-present":
                return bool(env_get(env, "NCBI_API_KEY"))
            if d == "mail-login-present":
                return bool(env_get(env, "SMTP_USER") and env_get(env, "SMTP_PASSWORD"))
            if d == "profile-exists":
                from labdigest.profiles import list_profile_dirs

                return bool(list_profile_dirs(cfg))
        except Exception:
            return False
        return False

    def _walk(self, step: Step) -> str:
        groups = step.groups
        i = 0
        while i < len(groups):
            g = groups[i]
            self.io.say(f"\n--- {g.get('title', 'Instructions')} ({i + 1} of {len(groups)}) ---")
            for n, text in enumerate(g.get("steps", []), 1):
                self.io.say(f"  {n}. {text}")
            ans = self.io.ask("\nPress Enter when done (or type back, skip, quit):").lower()
            if ans in ("quit", "q"):
                return QUIT
            if ans in ("skip", "s"):
                return "skip"
            if ans in ("back", "b"):
                i = max(0, i - 1)
                continue
            i += 1
        for k in step.know:
            self.io.say(f"\nGood to know: {k}")
        return "next"

    def _actions(self, step: Step) -> None:
        for act in step.actions:
            plat = act.get("platform")
            if plat and not sys.platform.startswith(plat):
                continue
            req = act.get("requires")
            if req and not shutil.which(req):
                continue
            self.io.say(f"\nI can run this for you:\n    {act['show']}\n  {act['explain']}")
            if not _yes(self.io.ask("Run it now? [y/N]")):
                continue
            try:
                subprocess.run(act["argv"], check=True, timeout=1800)
                self.io.say("That finished.")
            except (OSError, subprocess.SubprocessError) as e:
                self.io.say(f"That did not work ({type(e).__name__}). Follow the written steps above instead, and tell me what you see.")

    def _collect(self, item: dict) -> str:
        env_name = item["env"]
        secret = bool(item.get("secret"))
        current = env_get(self.cfg.env, env_name)
        if current:
            if item.get("skip_if_set"):
                return "ok"
            keep = not _yes(self.io.ask(f"{env_name} already has a value in .env. Replace it? [y/N]"))
            if keep:
                return "ok"
        for _ in range(3):
            raw = (self.io.secret if secret else self.io.ask)(item["prompt"])
            if raw == QUIT and not secret:
                return QUIT
            val = raw.replace(" ", "") if item.get("strip_spaces") else raw.strip()
            if not val:
                self.io.say("Nothing was entered. Leaving it unchanged.")
                return "ok"
            pat = item.get("pattern")
            if pat and not re.match(pat, val):
                self.io.say("That does not look right; please try again.")
                continue
            update_env_file(self.cfg.root / ".env", {env_name: val})
            self.cfg.env[env_name] = val
            register_secrets(self.cfg.env)
            self.io.say(f"Saved {env_name} to .env (file mode 600, never printed or committed).")
            return "ok"
        return "ok"

    def _verify(self, step: Step, quick: bool = False) -> list[DoctorResult] | None:
        v = step.verify or {}
        if "doctor" in v:
            items = v["doctor"] if isinstance(v["doctor"], list) else [v["doctor"]]
            out: list[DoctorResult] = []
            for it in items:
                heavy = it in ("judge-model", "embed-model")
                use_quick = quick or (heavy and not _yes(self.io.ask(
                    f"Run a real test of the {it} now? It loads the model once and takes a minute or so. [Y/n]"), True))
                out += run_doctor(self.cfg, only=it, quick=use_quick)
            return out
        if "custom" in v:
            hook = self.hooks.get(v["custom"])
            if hook is None:
                return [DoctorResult(step.id, "SKIP", f"'{v['custom']}' is run from `labdigest {step.custom or step.id}`.")]
            return hook(self, step)
        if "manual" in v:
            if _yes(self.io.ask(f"{v['manual']} [y/N]")):
                return None
            return [DoctorResult(step.id, "FAIL", "not confirmed yet", step.troubleshoot[:3])]
        return None

    def _recovery(self, step: Step, res: list[DoctorResult]) -> None:
        causes = [c for r in res if r.status == "FAIL" for c in r.causes] or step.troubleshoot
        if causes:
            self.io.say("What to check, most likely first:")
            for i, c in enumerate(causes[:3], 1):
                self.io.say(f"  {i}. {c}")
        self.io.say("Please describe what you see on screen (never a password or key).")

    # ------------------------------------------------------------------ downloads
    def _download_flow(self, step: Step) -> str:
        io, cfg = self.io, self.cfg
        key = step.config_key or "judge"
        sub = cfg.llm.judge if key == "judge" else cfg.llm.embed
        if sub.gguf and cfg.resolve(sub.gguf).exists():
            io.say(f"The model file is already here: {sub.gguf}")
            return "ok"
        try:
            files = pick_files(list_repo_files(step.repo, client=self.http_client), step.file_pattern or "*.gguf")
        except DownloadError as e:
            io.say(f"{e}. Open https://huggingface.co/{step.repo} in a browser and tell me what the page lists.")
            return "ok"
        if not files:
            io.say(f"No matching file was found in {step.repo}. Open https://huggingface.co/{step.repo} and tell me what it lists.")
            return "ok"
        gb = lambda n: f"{n / 1e9:.1f} GB" if n > 5e8 else f"{n / 1e6:.1f} MB"  # noqa: E731
        io.say(f"\nFiles in {step.repo}:")
        for i, f in enumerate(files, 1):
            io.say(f"  {i}. {f['path']}  ({gb(f['size'])})")
        choice = 1
        if len(files) > 1:
            pref = next((i for i, f in enumerate(files, 1) if "nvfp4" in f["path"].lower()), 1)
            ans = io.ask(f"Which one? Enter a number [{pref}]:")
            if ans == QUIT:
                return QUIT
            choice = int(ans) if ans.isdigit() and 1 <= int(ans) <= len(files) else pref
        first = files[choice - 1]
        m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", first["path"])
        parts = [f for f in files if m and f["path"].startswith(first["path"][: m.start()]) and re.search(r"-\d{5}-of-" + m.group(2) + r"\.gguf$", f["path"])] if m else [first]
        parts = parts or [first]
        total = sum(p["size"] for p in parts)
        models = cfg.models_dir
        models.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(models).free
        io.say(f"\nThis will download {len(parts)} file(s), {gb(total)} in total, into {models.name}/ (free disk space: {gb(free)}).")
        if free < total * 1.15:
            io.say("There does not seem to be enough free disk space. Free some up and run this step again.")
            return "ok"
        if not _yes(io.ask("Start the download now? It can be stopped and resumed. [y/N]")):
            io.say("Okay. Run this step again when you are ready.")
            return "ok"
        last = [0.0]

        def progress(have: int, tot: int) -> None:
            pct = have * 100 // tot if tot else 0
            if pct - last[0] >= 5 or have == tot:
                last[0] = pct
                io.say(f"    {pct}%  ({gb(have)} of {gb(tot)})")

        try:
            paths = [download_file(step.repo, p["path"], models, expected_size=p["size"], client=self.http_client, progress=progress)
                     for p in parts]
        except DownloadError as e:
            io.say(f"{e}")
            return "ok"
        rel = str(paths[0].relative_to(cfg.root)) if paths[0].is_relative_to(cfg.root) else str(paths[0])
        patch: dict = {"llm": {key: {"gguf": rel}}}
        if key == "embed":
            patch["llm"]["embed"].update(step.embed_defaults or {})
        save_override(cfg.root, cfg.paths.data_dir, patch)
        sub.gguf = rel
        for k, v in (step.embed_defaults or {}).items() if key == "embed" else []:
            setattr(sub, k, v)
        io.say(f"Downloaded. Saved the file location in {cfg.paths.data_dir}/settings.override.yaml.")
        if key == "embed" and not cfg.prefilter.enabled and _yes(io.ask("Turn the prefilter on now (skips obviously unrelated papers before the big model)? [y/N]")):
            save_override(cfg.root, cfg.paths.data_dir, {"prefilter": {"enabled": True}})
            cfg.prefilter.enabled = True
            io.say("Prefilter is on. Run `labdigest calibrate` after adding a profile so it is checked on your own papers.")
        return "ok"


def _platform_name() -> str:
    return {"darwin": "Mac", "linux": "Linux", "win32": "Windows"}.get(sys.platform, sys.platform)


# --------------------------------------------------------------------------- text output
def render_step(s: Step) -> str:
    L = [f"{s.title}   [{s.id}; needed from {s.milestone}{'; optional' if s.optional else ''}{'; server only' if s.scope == 'server' else ''}]",
         f"Why: {s.why}"]
    if s.cost:
        L.append(f"Cost / time: {s.cost}")
    L += ["", "Ask: " + s.ask.replace("{platform}", "your system")]
    for g in s.groups:
        L += ["", f"{g.get('title', '')}"] + [f"  {n}. {t}" for n, t in enumerate(g.get("steps", []), 1)]
    for it in s.actions:
        L += ["", f"The wizard can run (after you confirm): {it['show']}  ({it['explain']})"]
    for it in s.collect:
        L += ["", f"Collected: {it['env']} ({'hidden prompt, saved to .env with mode 600' if it.get('secret') else 'saved to .env'})"]
    for k in s.know:
        L += ["", f"Good to know: {k}"]
    v = s.verify or {}
    if v:
        L += ["", "Verified by: " + (f"labdigest doctor --only {v['doctor']}" if "doctor" in v and isinstance(v["doctor"], str)
                                     else "labdigest doctor --only " + " and --only ".join(v["doctor"]) if "doctor" in v
                                     else v.get("manual", v.get("custom", "")))]
    if s.troubleshoot:
        L += ["", "If it fails, check in this order:"] + [f"  {n}. {t}" for n, t in enumerate(s.troubleshoot, 1)]
    if s.unchecked:
        L += ["", "(Not re-checked against the provider's website recently: if the page differs, correct setup_steps/%s.yaml.)" % s.id]
    return "\n".join(L)


def markdown_chapter(steps: list[Step]) -> str:
    """The README's setup chapter, generated from setup_steps/ so the two can never drift apart."""
    out: list[str] = []
    for s in steps:
        out.append(f"#### `{s.id}`: {s.title}")
        out.append("")
        meta = [f"needed from {s.milestone}"] + (["optional"] if s.optional else []) + (["server only"] if s.scope == "server" else [])
        out.append(f"*{', '.join(meta)}.* {s.why}" + (f" **Cost / time:** {s.cost}." if s.cost else ""))
        out.append("")
        for g in s.groups:
            out.append(f"**{g.get('title', '')}**")
            out.append("")
            out += [f"{n}. {t}" for n, t in enumerate(g.get("steps", []), 1)]
            out.append("")
        for k in s.know:
            out += [f"> {k}", ""]
        v = s.verify or {}
        if "doctor" in v:
            items = v["doctor"] if isinstance(v["doctor"], list) else [v["doctor"]]
            out += ["Check: " + " and ".join(f"`labdigest doctor --only {i}`" for i in items), ""]
        elif v:
            out += [f"Check: {v.get('manual', 'run from the matching command')}", ""]
        if s.troubleshoot:
            out += ["If it fails, check in this order:", ""] + [f"- {t}" for t in s.troubleshoot] + [""]
    return "\n".join(out).rstrip() + "\n"
