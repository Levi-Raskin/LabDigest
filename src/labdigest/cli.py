"""The `labdigest` command line.

Rules every command follows:
* nothing is ever emailed unless you pass --send (run, digest, alert); the default writes files into data/outbox/;
* errors are short plain sentences naming the fix (`labdigest setup --only <step>` or `labdigest doctor`);
  add --verbose to see the traceback;
* --config and --verbose work both before and after the command name.
"""
import datetime as dt
import functools
import re
import sys
from pathlib import Path
from typing import Annotated, Callable, Optional

import typer

from labdigest import __version__
from labdigest.config import Config, load_config
from labdigest.util import scrub, setup_logging

app = typer.Typer(
    name="labdigest",
    help="Nightly literature digest judged by a local model. Nothing is emailed unless you pass --send.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
profile_app = typer.Typer(help="List, validate, enable or disable profiles.", no_args_is_help=True)
feedback_app = typer.Typer(help="Read or record Useful / Not useful feedback.", no_args_is_help=True)
app.add_typer(profile_app, name="profile")
app.add_typer(feedback_app, name="feedback")

ConfigOpt = Annotated[Optional[Path], typer.Option("--config", "-c", help="Config file (default: $LABDIGEST_CONFIG, else config.local.yaml).")]
VerboseOpt = Annotated[bool, typer.Option("--verbose", "-v", help="Show details, and the traceback if something fails.")]
ProfileOpt = Annotated[Optional[str], typer.Option("--profile", "-p", help="Profile name (a folder under profiles/).")]
SkipGatesOpt = Annotated[bool, typer.Option("--skip-gates", help="Override the server resource guard (for testing on another computer).")]

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_VERBOSE = {"on": False}


class UserError(Exception):
    """An expected problem with a plain-language message."""


# --------------------------------------------------------------------------- plumbing
def friendly_error(e: BaseException) -> str:
    """One short message that names the fix. Never includes secrets."""
    from pydantic import ValidationError

    from labdigest import bootstrap as bs
    from labdigest.http import HostNotAllowed, HttpError, ReplayMiss
    from labdigest.llm import LlmError
    from labdigest.mailer import MailError, SendRefused
    from labdigest.runner import LockHeld

    if isinstance(e, UserError):
        return str(e)
    if isinstance(e, FileNotFoundError) and "config file not found" in str(e):
        return f"{e}. Pass --config <file> or set LABDIGEST_CONFIG (the default is config.local.yaml)."
    if isinstance(e, ValidationError):
        lines = ["The config file has a problem:"] + [f"  {'.'.join(str(x) for x in err['loc'])}: {err['msg']}" for err in e.errors()[:8]]
        return "\n".join(lines)
    if isinstance(e, LlmError):
        low = str(e).lower()
        step = "judge-model" if ("gguf" in low or "model file" in low) else "llama-cpp"
        return f"{scrub(str(e))}\nFix: run `labdigest doctor`, then `labdigest setup --only {step}`."
    if isinstance(e, MailError):
        return f"{scrub(str(e))}\nFix: `labdigest setup --only mail-account`, then `labdigest doctor --only smtp`."
    if isinstance(e, SendRefused):
        return scrub(str(e))
    if isinstance(e, HostNotAllowed):
        return f"{scrub(str(e))}\nThe program only talks to the sites on its allowlist; nothing was sent."
    if isinstance(e, (HttpError, ReplayMiss)):
        return f"{scrub(str(e))}\nIs this computer online? Run `labdigest doctor` to see which service fails."
    if isinstance(e, LockHeld):
        return "Another labdigest run holds data/run.lock; try again when it has finished."
    if isinstance(e, bs.BootstrapError):
        return scrub(str(e))
    if isinstance(e, (ValueError, KeyError)):
        return scrub(str(e).strip("'\""))
    return f"{type(e).__name__}: {scrub(str(e))[:300]}\nRun again with --verbose for details, or run `labdigest doctor`."


def guarded(fn: Callable) -> Callable:
    @functools.wraps(fn)
    def inner(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (typer.Exit, typer.Abort):
            raise
        except KeyboardInterrupt:
            typer.echo("\nStopped.", err=True)
            raise typer.Exit(130)
        except Exception as e:  # noqa: BLE001 - the user sees a sentence, not a traceback
            if kwargs.get("verbose") or _VERBOSE["on"]:
                raise
            typer.echo(f"labdigest: {friendly_error(e)}", err=True)
            raise typer.Exit(1)

    return inner


class Session:
    def __init__(self, cfg: Config, verbose: bool) -> None:
        self.cfg, self.verbose = cfg, verbose

    def store(self):
        from labdigest.store import Store

        return Store(self.cfg.db_path)


def open_session(ctx: typer.Context, config: Optional[Path], verbose: bool, skip_gates: bool = False) -> Session:
    obj = ctx.obj or {}
    verbose = bool(verbose or obj.get("verbose"))
    _VERBOSE["on"] = verbose
    cfg = load_config(config or obj.get("config"))
    setup_logging(cfg.log_dir, verbose)
    # Server mode only: watch memory for as long as this command runs (never armed in local mode).
    from labdigest import ramguard

    ramguard.arm(cfg, skip_gates=skip_gates)
    return Session(cfg, verbose)


def say(text: str = "") -> None:
    typer.echo(text)


def parse_date(s: Optional[str], what: str = "date") -> Optional[dt.date]:
    if not s:
        return None
    try:
        return dt.date.fromisoformat(s)
    except ValueError:
        raise UserError(f"'{s}' is not a {what}; write it as YYYY-MM-DD, for example 2026-12-01") from None


def pick_profiles(cfg: Config, name: Optional[str], *, enabled_only: bool = True, one: bool = False):
    from labdigest.profiles import list_profile_dirs, load_profiles

    found = load_profiles(cfg, enabled_only=enabled_only, name=name)
    if name and not found:
        have = ", ".join(p.name for p in list_profile_dirs(cfg)) or "none yet"
        raise UserError(f"no {'enabled ' if enabled_only else ''}profile called '{name}'. Profiles: {have}. (`labdigest add-user` adds one.)")
    if one:
        if len(found) == 1:
            return found[0]
        if not found:
            raise UserError("there is no profile yet: run `labdigest add-user` first")
        raise UserError("more than one profile exists: choose one with --profile NAME (" + ", ".join(p.name for p in found) + ")")
    return found


def wizard_for(sess: Session, store=None):
    from labdigest.setup_hooks import default_hooks
    from labdigest.wizard import ConsoleIO, Wizard

    return Wizard(sess.cfg, store or sess.store(), ConsoleIO(), hooks=default_hooks())


def _show_version(value: bool) -> None:
    if value:
        say(f"labdigest {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    ctx: typer.Context,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
    version: Annotated[bool, typer.Option("--version", help="Show the version and exit.", callback=_show_version, is_eager=True)] = False,
) -> None:
    ctx.obj = {"config": config, "verbose": verbose}


# --------------------------------------------------------------------------- setup and checks
@app.command()
@guarded
def setup(
    ctx: typer.Context,
    only: Annotated[Optional[str], typer.Option("--only", help="Run just this step (see --list).")] = None,
    list_: Annotated[bool, typer.Option("--list", help="Show every step and whether it is done.")] = False,
    show: Annotated[Optional[str], typer.Option("--show", help="Print one step's instructions and exit.")] = None,
    markdown: Annotated[bool, typer.Option("--markdown", help="Print the setup chapter in Markdown (this is what the README embeds).")] = False,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Guided setup: walks you through each step, checks it, and shows how to fix what fails."""
    sess = open_session(ctx, config, verbose)
    if markdown:
        from labdigest.wizard import load_steps, markdown_chapter

        say(markdown_chapter(load_steps(sess.cfg.root)))
        return
    wiz = wizard_for(sess)
    try:
        if list_:
            say(wiz.list_text())
        elif show:
            say(wiz.show_text(show))
        else:
            wiz.run(only)
    finally:
        wiz.store.close()


@app.command()
@guarded
def doctor(
    ctx: typer.Context,
    only: Annotated[Optional[str], typer.Option("--only", help="Check one item: python, llama, judge-model, embed-model, smtp, imap, feedback, openalex, pubmed, gates, disk, timezone.")] = None,
    quick: Annotated[bool, typer.Option("--quick", help="Do not load the models (file checks only).")] = False,
    send_test: Annotated[bool, typer.Option("--send-test", help="Also send one short test message, to OWNER_EMAIL only.")] = False,
    skip_gates: SkipGatesOpt = False,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Check every dependency and say, in plain words, what to do about each failure."""
    from labdigest.doctor import format_results, run_doctor

    sess = open_session(ctx, config, verbose, skip_gates=skip_gates)
    results = run_doctor(sess.cfg, only=only, quick=quick, send_test=send_test)
    say(format_results(results))
    if any(r.status == "FAIL" for r in results):
        raise typer.Exit(1)


@app.command()
@guarded
def preflight(
    ctx: typer.Context,
    skip_gates: SkipGatesOpt = False,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Measure the resource gates and check the dependencies, as a run would, without running anything."""
    from labdigest.preflight import run_preflight

    sess = open_session(ctx, config, verbose, skip_gates=skip_gates)
    with sess.store() as store:
        res = run_preflight(sess.cfg, store, skip_gates=skip_gates)
    if sess.cfg.mode == "local":
        say("Local mode: the resource guard is off (it exists only in the server config).")
    elif skip_gates:
        say("--skip-gates: the resource guard was not applied.")
    from labdigest import ramguard

    say(ramguard.describe(sess.cfg, skip_gates=skip_gates))
    if res.measured:
        say("Measured: " + ", ".join(f"{k}={v}" for k, v in res.measured.items()))
    for c in res.checks:
        say(f"[{'PASS' if c.ok else 'FAIL'}] {c.name:<14} {c.detail or 'ok'}" + (f"  Fix: {c.fix}" if not c.ok and c.fix else ""))
    say("Ready to run." if res.ok else "Not ready: " + res.reason)
    if not res.ok:
        raise typer.Exit(1)


@app.command("smoke-test")
@guarded
def smoke_test(
    ctx: typer.Context,
    offline: Annotated[bool, typer.Option("--offline", help="Skip the live fetch; use only the bundled sample papers.")] = False,
    skip_gates: SkipGatesOpt = False,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """A small end-to-end test with a PASS/FAIL checklist. Sends nothing; uses its own folder data/smoke/."""
    from labdigest.smoke import format_smoke, run_smoke

    sess = open_session(ctx, config, verbose, skip_gates=skip_gates)
    say("Smoke test: judges a handful of papers with the real model and writes one sample digest. Nothing is emailed.")
    rep = run_smoke(sess.cfg, offline=offline, skip_gates=skip_gates, progress=lambda m: say("  ... " + m))
    say("")
    say(format_smoke(rep))
    if not rep.ok:
        raise typer.Exit(1)


@app.command()
@guarded
def benchmark(
    ctx: typer.Context,
    papers: Annotated[int, typer.Option("--papers", "-n", help="How many papers to time.")] = 20,
    profile: ProfileOpt = None,
    no_embed: Annotated[bool, typer.Option("--no-embed", help="Skip the embedding timing.")] = False,
    skip_gates: SkipGatesOpt = False,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Time the judge on real papers and project how long a typical night takes."""
    from labdigest.benchmark import format_benchmark, run_benchmark
    from labdigest.profiles import load_profiles

    sess = open_session(ctx, config, verbose, skip_gates=skip_gates)
    profiles = load_profiles(sess.cfg, enabled_only=True)
    lp = pick_profiles(sess.cfg, profile, enabled_only=False)[0] if profile else (profiles[0] if profiles else None)
    with sess.store() as store:
        rep = run_benchmark(sess.cfg, store, lp, n_papers=papers, embed=not no_embed, n_profiles=max(len(profiles), 1))
    say(format_benchmark(rep))


@app.command()
@guarded
def status(
    ctx: typer.Context,
    n: Annotated[int, typer.Option("-n", help="How many recent runs to list.")] = 10,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Recent runs, last fetch per source, profiles and any setup steps still to do."""
    from labdigest.profiles import load_profiles
    from labdigest.tools import status_text

    sess = open_session(ctx, config, verbose)
    with sess.store() as store:
        pending = wizard_for(sess, store).pending_ids()
        say(status_text(sess.cfg, store, load_profiles(sess.cfg), n, pending))
    from labdigest import ramguard

    killed = ramguard.last_kill(sess.cfg)
    if killed:
        say(f"\nLast time the RAM guard ended a run: {killed}\n(Every such event is listed in data/ram-guard-kill.txt.)")


# --------------------------------------------------------------------------- the nightly pipeline
def format_run(rep) -> str:
    L = [f"Run {'FAILED' if rep.status == 'failed' else 'finished'}: {rep.status}" + (f" ({rep.reason})" if rep.reason else "")]
    L.append("DRY RUN: nothing was emailed. The digest files are in data/outbox/. To send for real, add --send." if rep.dry_run
             else "SEND mode: digests were emailed to each profile's own address.")
    L += [f"Note: {n}" for n in rep.notes]
    if rep.fetch:
        f = rep.fetch
        L.append(f"Fetched: {f.total_new} new paper(s); {f.attempted - f.failed} of {f.attempted} sources answered"
                 + (f" ({f.failed} failed: " + "; ".join(r.key.split(':')[0] for r in f.results if not r.ok) + ")" if f.failed else ""))
    j = rep.judged
    if j.attempted or j.pending:
        L.append(f"Judged: {j.attempted} paper(s), {j.ok} valid, {j.failed} failed, {j.pending} left pending, {j.flagged} held back for instruction-like text"
                 + (f"; {j.tokens_per_second:.1f} tokens/s overall" if j.tokens_per_second else ""))
    for d in rep.digests:
        L.append(f"  {d.profile}: {d.status}" + (f", {d.n_shown} shown, {d.n_near} near miss(es) from {d.n_screened} screened" if d.n_screened else "")
                 + (f"  {d.path}" if d.path else "") + (f"  ({d.note})" if d.note else ""))
    if rep.alert:
        L.append(f"Failure notice: {rep.alert}")
    return "\n".join(L)


@app.command()
@guarded
def run(
    ctx: typer.Context,
    profile: ProfileOpt = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Explicit no-email run (this is already the default).")] = False,
    send: Annotated[bool, typer.Option("--send", help="Really email the digests (only to the owner and listed extra recipients).")] = False,
    since: Annotated[Optional[str], typer.Option("--since", help="Fetch papers published since YYYY-MM-DD.")] = None,
    replay: Annotated[bool, typer.Option("--replay", help="Use only cached web responses (no network).")] = False,
    no_retry: Annotated[bool, typer.Option("--no-retry", help="Do not wait and retry when a resource check fails.")] = False,
    no_fetch: Annotated[bool, typer.Option("--no-fetch", help="Skip fetching; judge and digest what is already stored.")] = False,
    max_papers: Annotated[Optional[int], typer.Option("--max-papers", min=1, help="Judge at most this many papers per profile (for a trial run). Papers already judged are kept, so a later run carries on.")] = None,
    skip_gates: SkipGatesOpt = False,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """The full nightly run: checks, fetch, judge, digest. A dry run (files only) unless you pass --send."""
    from labdigest.runner import RunOptions
    from labdigest.runner import run as run_pipeline

    if send and dry_run:
        raise UserError("--send and --dry-run contradict each other; pick one")
    sess = open_session(ctx, config, verbose, skip_gates=skip_gates)
    opts = RunOptions(profile=profile, send=send, since=parse_date(since), replay=replay, no_retry=no_retry,
                      skip_gates=skip_gates, no_fetch=no_fetch, max_papers=max_papers)
    say("Starting a SEND run: real email goes to each profile's own address." if send else "Starting a dry run: digests are written to data/outbox/, nothing is emailed.")
    rep = run_pipeline(sess.cfg, opts)
    say(format_run(rep))
    if rep.exit_code:
        raise typer.Exit(rep.exit_code)


@app.command()
@guarded
def fetch(
    ctx: typer.Context,
    source: Annotated[Optional[str], typer.Option("--source", help="One source: arxiv, biorxiv, pubmed, openalex, rss.")] = None,
    since: Annotated[Optional[str], typer.Option("--since", help="Fetch papers published since YYYY-MM-DD.")] = None,
    replay: Annotated[bool, typer.Option("--replay", help="Use only cached web responses.")] = False,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Fetch new papers into the local database (public sites only; nothing is judged or sent)."""
    from labdigest.fetcher import run_fetch
    from labdigest.http import make_http
    from labdigest.profiles import load_profiles

    sess = open_session(ctx, config, verbose)
    profiles = load_profiles(sess.cfg, enabled_only=True) or load_profiles(sess.cfg)
    if not profiles:
        raise UserError("there is no profile yet, so there is nothing to fetch for: run `labdigest add-user` first")
    with sess.store() as store, make_http(sess.cfg, replay=replay) as http:
        summary = run_fetch(sess.cfg, store, profiles, http, since=parse_date(since), only=source)
    for r in summary.results:
        say(f"  {r.key.split(':')[0]:<42} {'ok  ' if r.ok else 'FAIL'} {r.fetched:>5} fetched, {r.new:>5} new  {r.error}")
    say(f"{summary.total_new} new paper(s); {summary.failed} of {summary.attempted} source(s) failed.")
    if summary.all_failed:
        raise typer.Exit(1)


@app.command("judge")
@guarded
def judge_cmd(
    ctx: typer.Context,
    profile: ProfileOpt = None,
    days: Annotated[int, typer.Option("--days", help="Judge stored papers published in the last N days.")] = 7,
    skip_gates: SkipGatesOpt = False,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Judge stored papers that a profile has not scored yet (starts the local model, stops it afterwards)."""
    from labdigest.stages import judge_stored

    sess = open_session(ctx, config, verbose, skip_gates=skip_gates)
    with sess.store() as store:
        for lp in pick_profiles(sess.cfg, profile):
            r = judge_stored(sess.cfg, store, lp, days=days)
            say(f"{lp.name}: {r.stats.attempted} judged ({r.stats.ok} valid, {r.stats.failed} failed) of {r.n_candidates} candidates among {r.n_pool} recent papers."
                + (f" {r.note}" if r.note else ""))


@app.command()
@guarded
def digest(
    ctx: typer.Context,
    profile: ProfileOpt = None,
    send: Annotated[bool, typer.Option("--send", help="Really email it (default: write files into data/outbox/).")] = False,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Build the digest from scores already stored. A dry run unless you pass --send."""
    from labdigest.runner import make_digest

    sess = open_session(ctx, config, verbose)
    model = sess.cfg.llm.judge.model or "model"
    with sess.store() as store:
        for lp in pick_profiles(sess.cfg, profile):
            d = make_digest(sess.cfg, store, lp, lp.profile_hash(model), send=send)
            say(f"{lp.name}: {d.status}" + (f", {d.n_shown} shown, {d.n_near} near miss(es)" if d.n_shown else "") + (f"\n  {d.path}" if d.path else "") + (f"  {d.note}" if d.note else ""))
    if not send:
        say("Dry run: nothing was emailed. Add --send to email it.")


# --------------------------------------------------------------------------- people and profiles
def _inputs_from_options(*, name, orcid, openalex_author, full_name, institution, pick, dois, bib, docs, notes, since_year, max_works,
                         literatures, email):
    from labdigest import bootstrap as bs

    if email and not EMAIL_RE.match(email):
        raise UserError("--email does not look like an email address")
    if orcid and not re.fullmatch(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]", orcid):
        raise UserError("an ORCID iD is four groups of four digits, like 0000-0000-0000-0000 (the last character may be X)")
    all_dois: list[str] = []
    if dois:
        all_dois += bs.doi_list_from_text(dois if not Path(dois).is_file() else Path(dois).read_text(encoding="utf-8", errors="replace"))
    if bib:
        if not Path(bib).is_file():
            raise UserError(f"--bib file not found: {bib}")
        all_dois += bs.doi_list_from_text(Path(bib).read_text(encoding="utf-8", errors="replace"))
    for d in docs or []:
        if not Path(d).is_file():
            raise UserError(f"--docs file not found: {d}")
    inp = bs.Inputs(name=name or "", orcid=orcid or "", openalex_author=openalex_author or "", full_name=full_name or "",
                    institution=institution or "", pick=pick, dois=list(dict.fromkeys(all_dois)), docs=[Path(d) for d in docs or []],
                    notes=notes or "", max_works=max_works, n_literatures=literatures, email=email or "")
    if since_year:
        inp.since_year = since_year
    return inp


@app.command("add-user")
@guarded
def add_user_cmd(
    ctx: typer.Context,
    name: Annotated[Optional[str], typer.Option("--name", help="The person's full name (also used to name their profile folder).")] = None,
    email: Annotated[Optional[str], typer.Option("--email", help="Where their digest goes (default: OWNER_EMAIL from .env).")] = None,
    orcid: Annotated[Optional[str], typer.Option("--orcid", help="ORCID iD, 0000-0000-0000-0000.")] = None,
    openalex_author: Annotated[Optional[str], typer.Option("--openalex-author", help="An OpenAlex author id, e.g. A5012345678.")] = None,
    institution: Annotated[Optional[str], typer.Option("--institution", help="Helps order name-search matches.")] = None,
    pick: Annotated[Optional[int], typer.Option("--pick", help="Which name-search match is the person (the first run lists them).")] = None,
    profile: ProfileOpt = None,
    skip_gates: SkipGatesOpt = False,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Add a person: finds their papers, drafts their profile for review, calibrates, previews, and only then asks to enable. Sends nothing."""
    from labdigest.onboard import add_user, slug_name
    from labdigest.stages import Models
    from labdigest.wizard import ConsoleIO

    sess = open_session(ctx, config, verbose, skip_gates=skip_gates)
    inp = _inputs_from_options(name=profile or (slug_name(name) if name else ""), orcid=orcid, openalex_author=openalex_author,
                               full_name=name, institution=institution, pick=pick, dois=None, bib=None, docs=None, notes=None,
                               since_year=None, max_works=80, literatures=None, email=email)
    with sess.store() as store:
        add_user(sess.cfg, store, ConsoleIO(), inp, models=Models(sess.cfg))


@app.command()
@guarded
def bootstrap(
    ctx: typer.Context,
    profile: Annotated[str, typer.Option("--profile", "-p", help="Profile folder to write drafts into (profiles/NAME/).")],
    orcid: Annotated[Optional[str], typer.Option("--orcid")] = None,
    openalex_author: Annotated[Optional[str], typer.Option("--openalex-author")] = None,
    name: Annotated[Optional[str], typer.Option("--name", help="The author's full name, for a name search.")] = None,
    institution: Annotated[Optional[str], typer.Option("--institution")] = None,
    pick: Annotated[Optional[int], typer.Option("--pick", help="Which name-search match is the author (required after a name search).")] = None,
    dois: Annotated[Optional[str], typer.Option("--dois", help="DOIs (comma or space separated) or a text file containing them.")] = None,
    bib: Annotated[Optional[Path], typer.Option("--bib", help="A BibTeX or reference-list file; DOIs are picked out of it.")] = None,
    docs: Annotated[Optional[list[Path]], typer.Option("--docs", help="PDF or text files (a grant, a statement) to learn from; repeat the flag.")] = None,
    notes: Annotated[Optional[str], typer.Option("--notes", help="A few sentences about what you work on.")] = None,
    since_year: Annotated[Optional[int], typer.Option("--since-year", help="Only works from this year on.")] = None,
    max_works: Annotated[int, typer.Option("--max-works")] = 80,
    literatures: Annotated[Optional[int], typer.Option("--literatures", help="Force this many literature sections (default: chosen automatically).")] = None,
    email: Annotated[Optional[str], typer.Option("--email")] = None,
    accept: Annotated[bool, typer.Option("--accept", help="Promote the reviewed drafts to the live files (live files are backed up first).")] = False,
    skip_gates: SkipGatesOpt = False,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Draft a profile from your own papers. Writes only *.draft.* files; --accept promotes them. Never enables the profile."""
    from labdigest import bootstrap as bs
    from labdigest.http import make_http
    from labdigest.stages import Models, chat_fn
    from labdigest.util import env_get

    sess = open_session(ctx, config, verbose, skip_gates=skip_gates)
    cfg = sess.cfg
    if accept:
        files = bs.accept(cfg, profile)
        for f in files:
            say(f"  wrote {f.relative_to(cfg.root) if f.is_relative_to(cfg.root) else f}")
        problems = [i for i in bs.validate_loaded(cfg, profile) if i.level == "error"]
        for i in problems:
            say(f"  problem: {i.message}")
        say("Accepted. The profile is still DISABLED. Next: `labdigest calibrate --profile %s`, `labdigest preview --profile %s`, "
            "then `labdigest profile enable %s`." % (profile, profile, profile))
        if problems:
            raise typer.Exit(1)
        return
    inp = _inputs_from_options(name=profile, orcid=orcid, openalex_author=openalex_author, full_name=name, institution=institution, pick=pick,
                               dois=dois, bib=str(bib) if bib else None, docs=docs, notes=notes, since_year=since_year,
                               max_works=max_works, literatures=literatures, email=email)
    key, mail = env_get(cfg.env, "OPENALEX_API_KEY"), cfg.owner_email or cfg.admin_email
    if not key:
        raise UserError("OpenAlex needs a free key before it can look up publications: run `labdigest setup --only openalex-key`.")
    models = Models(cfg)
    with make_http(cfg) as http:
        try:
            author = bs.resolve_author(http, inp, key, mail)  # settle who this is BEFORE any model is started
        except bs.AmbiguousAuthor as e:
            say("Several authors match. Re-run with --pick N for the one that is you (this only confirms identity):")
            for i, c in enumerate(e.candidates, 1):
                say(f"  {i}. {c['name']}, {c['institution'] or 'no institution listed'}; {c['works_count']} works; ORCID: {c['orcid'] or 'none listed'}")
            raise typer.Exit(2)
        say("Drafting from your papers with the local models (several minutes). Nothing is sent anywhere but public sites.")
        with models.embedder() as emb, models.judge() as srv:
            r = bs.bootstrap(cfg, inp, http, embed=emb, chat=chat_fn(srv), embed_name="embedding model" if emb else "")
    say(f"Drafted {r.n_literatures} literature section(s) from {r.n_works} work(s).")
    say("\n".join(r.checklist))
    if r.diff:
        say("\nDifferences from the live files:\n" + r.diff)
    say(f"\nEdit profiles/{profile}/interests.draft.md and profile.draft.yaml, then run: labdigest bootstrap --profile {profile} --accept")


@profile_app.command("list")
@guarded
def profile_list(ctx: typer.Context, config: ConfigOpt = None, verbose: VerboseOpt = False) -> None:
    """Every profile, whether it is enabled or paused, and its threshold."""
    sess = open_session(ctx, config, verbose)
    profiles = pick_profiles(sess.cfg, None, enabled_only=False)
    if not profiles:
        say("No profiles yet. `labdigest add-user` adds one.")
        return
    with sess.store() as store:
        for lp in profiles:
            say(f"  {lp.name:<16} {'enabled ' if lp.profile.enabled else 'disabled'} {'PAUSED ' if store.is_paused(lp.name) else '       '}"
                f"threshold {lp.threshold_for()}  {len(lp.profile.literatures)} literature section(s)")


@profile_app.command("validate")
@guarded
def profile_validate(ctx: typer.Context, name: Annotated[Optional[str], typer.Argument(help="Profile name (default: all).")] = None,
                     config: ConfigOpt = None, verbose: VerboseOpt = False) -> None:
    """Check a profile: matching headings, valid categories, resolved journals."""
    from labdigest.profiles import validate_profile

    sess = open_session(ctx, config, verbose)
    bad = 0
    for lp in pick_profiles(sess.cfg, name, enabled_only=False):
        issues = validate_profile(lp, sess.cfg)
        say(f"{lp.name}: " + ("OK" if not issues else f"{len(issues)} issue(s)"))
        for i in issues:
            say(f"  {i.level}: {i.message}")
        bad += sum(1 for i in issues if i.level == "error")
    if bad:
        raise typer.Exit(1)


@profile_app.command("enable")
@guarded
def profile_enable(ctx: typer.Context, name: Annotated[str, typer.Argument()], config: ConfigOpt = None, verbose: VerboseOpt = False) -> None:
    """Include a profile in nightly runs (it is validated first)."""
    from labdigest import bootstrap as bs

    sess = open_session(ctx, config, verbose)
    pick_profiles(sess.cfg, name, enabled_only=False)
    errors = [i for i in bs.validate_loaded(sess.cfg, name) if i.level == "error"]
    if errors:
        for i in errors:
            say(f"  problem: {i.message}")
        raise UserError(f"'{name}' has problems (above); fix them, then run `labdigest profile validate {name}`")
    bs.set_enabled(sess.cfg, name, True)
    say(f"'{name}' is enabled. Nothing is emailed until a run uses --send (or the server timer runs).")


@profile_app.command("disable")
@guarded
def profile_disable(ctx: typer.Context, name: Annotated[str, typer.Argument()], config: ConfigOpt = None, verbose: VerboseOpt = False) -> None:
    """Leave a profile out of nightly runs."""
    from labdigest import bootstrap as bs

    sess = open_session(ctx, config, verbose)
    pick_profiles(sess.cfg, name, enabled_only=False)
    bs.set_enabled(sess.cfg, name, False)
    say(f"'{name}' is disabled.")


@app.command()
@guarded
def calibrate(
    ctx: typer.Context,
    profile: ProfileOpt = None,
    stream_limit: Annotated[int, typer.Option("--stream-limit", help="At most this many recent papers are judged for the volume estimate.")] = 300,
    negatives: Annotated[Optional[int], typer.Option("--negatives", min=0, help="Judge at most this many obviously unrelated papers (default: 3 per positive).")] = None,
    dry: Annotated[bool, typer.Option("--no-write", help="Show the report without saving the threshold.")] = False,
    skip_gates: SkipGatesOpt = False,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Choose the score threshold from your own papers, with no hand labelling, and report the recall it gives."""
    from labdigest.calibrate import format_report
    from labdigest.stages import calibrate_profile

    sess = open_session(ctx, config, verbose, skip_gates=skip_gates)
    lp = pick_profiles(sess.cfg, profile, enabled_only=False, one=True)
    with sess.store() as store:
        res = calibrate_profile(sess.cfg, store, lp, progress=lambda m: say("  " + m), stream_limit=stream_limit,
                                judge_negatives=negatives, write=not dry)
    say(format_report(res))
    say("(not saved: --no-write)" if dry else f"Saved to profiles/{lp.name}/calibration.json.")


@app.command("prepare-calibration")
@guarded
def prepare_calibration(
    ctx: typer.Context,
    profile: ProfileOpt = None,
    max_cited: Annotated[Optional[int], typer.Option("--max-cited", min=0, help="Use at most this many cited works (default: from tuning.yaml, else 40).")] = None,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Choose which of your own and cited works `calibrate` uses (drops cited topics you would not read). No model, no network."""
    from labdigest.tuning import format_result, prepare

    sess = open_session(ctx, config, verbose)
    lp = pick_profiles(sess.cfg, profile, enabled_only=False, one=True)
    try:
        res = prepare(lp, max_cited=max_cited)
    except ValueError as e:
        raise UserError(str(e)) from None
    say(format_result(res))


@app.command()
@guarded
def preview(
    ctx: typer.Context,
    profile: ProfileOpt = None,
    days: Annotated[int, typer.Option("--days")] = 7,
    max_papers: Annotated[int, typer.Option("--max-papers", min=1, help="Judge at most this many of the newest cached papers. Papers already judged are free, so a later run with a larger number only judges the extra ones.")] = 200,
    stored: Annotated[bool, typer.Option("--stored", help="Build the digest from scores already saved (no model, takes seconds). For testing the output file only: if nothing reaches your threshold it lowers it just enough to show the best paper.")] = False,
    threshold: Annotated[Optional[int], typer.Option("--threshold", min=0, max=10, help="Use this score threshold for this preview only. Nothing is saved.")] = None,
    skip_gates: SkipGatesOpt = False,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """The digest this profile WOULD have received over the last N days, from cached papers. Never sent."""
    from labdigest.judge import Judge
    from labdigest.stages import Models
    from labdigest.tools import preview as make_preview

    sess = open_session(ctx, config, verbose, skip_gates=skip_gates)
    lp = pick_profiles(sess.cfg, profile, enabled_only=False, one=True)
    with sess.store() as store:
        if stored:
            pv = make_preview(sess.cfg, store, lp, None, days=days, max_papers=max_papers, stored=True, threshold=threshold)
        else:
            with Models(sess.cfg).judge() as srv:
                pv = make_preview(sess.cfg, store, lp, Judge(srv, lp), days=days, max_papers=max_papers, threshold=threshold)
    if pv.stored:
        say(f"Output test: {pv.n_shown} shown, {pv.n_near} near miss(es), built from scores already saved ({pv.n_papers} papers in the window; the model was not used)."
            + (f"\n  Open: {pv.path}" if pv.path else f"\n  {pv.note}"))
    else:
        say(f"Preview: {pv.n_shown} shown, {pv.n_near} near miss(es) from {pv.n_papers} papers ({pv.judged_now} judged now, {pv.failed} failed)."
            + (f"\n  Open: {pv.path}" if pv.path else f"\n  {pv.note}"))
    if pv.threshold_used is not None:
        say(f"Threshold for this preview was {pv.threshold_used} (your profile's real threshold is {lp.threshold_for()}; nothing was changed).")
    if pv.stored and pv.path:
        say("These scores may predate your latest interests.md, so this file tests the output only; it is not a real digest.")
    say("Nothing was emailed.")


@app.command()
@guarded
def rescore(
    ctx: typer.Context,
    profile: ProfileOpt = None,
    days: Annotated[int, typer.Option("--days")] = 7,
    skip_gates: SkipGatesOpt = False,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Score recent papers again after editing interests.md or changing the model. Nothing is sent."""
    from labdigest.judge import Judge
    from labdigest.stages import Models
    from labdigest.tools import rescore as do_rescore

    sess = open_session(ctx, config, verbose, skip_gates=skip_gates)
    lp = pick_profiles(sess.cfg, profile, enabled_only=False, one=True)
    with sess.store() as store, Models(sess.cfg).judge() as srv:
        st, n_recent = do_rescore(sess.cfg, store, lp, Judge(srv, lp), days=days)
    say(f"Rescored {st.attempted} of {n_recent} recent paper(s) under the current profile: {st.ok} valid, {st.failed} failed.")


# --------------------------------------------------------------------------- journals
@app.command("resolve-journals")
@guarded
def resolve_journals_cmd(ctx: typer.Context, config: ConfigOpt = None, verbose: VerboseOpt = False) -> None:
    """Look up each journal named in a profile (PubMed name and OpenAlex source) and save what resolves."""
    from labdigest.http import make_http
    from labdigest.profiles import load_profiles
    from labdigest.tools import resolve_journals

    sess = open_session(ctx, config, verbose)
    with make_http(sess.cfg) as http:
        out = resolve_journals(sess.cfg, http, load_profiles(sess.cfg))
    for r in out:
        say(f"  {'ok  ' if r.ok or r.note == 'already resolved' else 'FAIL'} {r.name:<40} pubmed={r.pubmed or '-'} openalex={r.openalex or '-'} {r.note}")
    if not out:
        say("No journals are named in any profile yet.")
    elif any(not (r.ok or r.note == "already resolved") for r in out):
        say("Journals marked FAIL need the exact PubMed or OpenAlex name, or an rss: feed URL under `journals:` in the config file.")
        raise typer.Exit(1)


@app.command("suggest-journals")
@guarded
def suggest_journals_cmd(
    ctx: typer.Context,
    seed: Annotated[str, typer.Option("--seed", help="A journal you already read, by exact name.")],
    n: Annotated[int, typer.Option("-n")] = 12,
    write_group: Annotated[Optional[str], typer.Option("--write-group", help="Save the suggestions as this journal group (data/journal_groups.json).")] = None,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Journals on similar topics to one you read (a list to choose from; --write-group saves it as a group)."""
    from labdigest.http import make_http
    from labdigest.tools import suggest_journals, write_journal_group
    from labdigest.util import env_get

    sess = open_session(ctx, config, verbose)
    cfg = sess.cfg
    with make_http(cfg) as http:
        found = suggest_journals(http, seed, env_get(cfg.env, "OPENALEX_API_KEY"), cfg.owner_email or cfg.admin_email, n)
    for s in found:
        say(f"  {s['name']:<50} {s['works']:>9} works")
    if write_group and found:
        path = write_journal_group(cfg, write_group, [s["name"] for s in found] + [seed])
        say(f"Saved as group '{write_group}' in {path.relative_to(cfg.root)}. Use it in a literature's journal_groups, then run `labdigest resolve-journals`.")
    elif found:
        say("Add --write-group NAME to save these as a journal group.")


# --------------------------------------------------------------------------- feedback
@feedback_app.command("poll")
@guarded
def feedback_poll(
    ctx: typer.Context,
    source: Annotated[Optional[str], typer.Option("--source", help="file, imap or maildir (default: from the config).")] = None,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Read feedback replies now (IMAP only reads and files your own mail account)."""
    from labdigest.feedback import poll
    from labdigest.profiles import load_profiles

    sess = open_session(ctx, config, verbose)
    with sess.store() as store:
        r = poll(sess.cfg, store, load_profiles(sess.cfg), source=source)
    if r.error:
        raise UserError(f"feedback poll ({r.source}) failed: {r.error}\nFix: `labdigest doctor --only imap` and `labdigest setup --only mail-account`.")
    say(f"{r.source}: {r.messages} message(s) read, {r.recorded} rating(s) recorded, {r.commands} command(s), {r.ignored} ignored.")


@feedback_app.command("simulate")
@guarded
def feedback_simulate(
    ctx: typer.Context,
    digest_id: Annotated[int, typer.Option("--digest", help="Digest number (see `labdigest status`).")],
    item: Annotated[int, typer.Option("--item", help="Item number inside that digest.")],
    rating: Annotated[str, typer.Option("--rating", help="+ (useful) or - (not useful).")] = "+",
    note: Annotated[str, typer.Option("--note")] = "",
    style: Annotated[str, typer.Option("--style", help="link (a clicked Useful link) or reply (a hand-written reply).")] = "link",
    profile: ProfileOpt = None,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Write a realistic reply .eml into data/inbox/ (what a click would send), then run `feedback poll`."""
    from labdigest.feedback import simulate

    sess = open_session(ctx, config, verbose)
    lp = pick_profiles(sess.cfg, profile, enabled_only=False, one=True)
    with sess.store() as store:
        path = simulate(sess.cfg, store, lp, digest_id, item, rating, note, style)
    say(f"Wrote {path.relative_to(sess.cfg.root)}. Now run: labdigest feedback poll")


@feedback_app.command("add")
@guarded
def feedback_add(
    ctx: typer.Context,
    paper_id: Annotated[str, typer.Option("--paper", help="Paper id as shown in `labdigest preview` or the database.")],
    rating: Annotated[str, typer.Option("--rating", help="+ (useful) or - (not useful).")] = "+",
    note: Annotated[str, typer.Option("--note")] = "",
    profile: ProfileOpt = None,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Record a rating from the terminal (the email links are the normal way)."""
    from labdigest.feedback import add_manual

    sess = open_session(ctx, config, verbose)
    lp = pick_profiles(sess.cfg, profile, enabled_only=False, one=True)
    with sess.store() as store:
        ok = add_manual(store, lp.name, paper_id, 1 if rating.strip() in ("+", "+1", "1", "useful") else -1, note)
    say("Recorded." if ok else "That rating was already recorded.")


@feedback_app.command("report")
@guarded
def feedback_report_cmd(
    ctx: typer.Context,
    days: Annotated[int, typer.Option("--days")] = 60,
    profile: ProfileOpt = None,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """What the feedback says, per literature, over the last N days."""
    from labdigest.feedback import feedback_report

    sess = open_session(ctx, config, verbose)
    lp = pick_profiles(sess.cfg, profile, enabled_only=False, one=True)
    with sess.store() as store:
        say(feedback_report(store, lp, days))


@app.command("suggest-edits")
@guarded
def suggest_edits_cmd(
    ctx: typer.Context,
    profile: ProfileOpt = None,
    days: Annotated[int, typer.Option("--days")] = 90,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Propose interests.md changes from your feedback as a diff. It never edits the file."""
    from labdigest.tools import suggest_edits

    sess = open_session(ctx, config, verbose)
    lp = pick_profiles(sess.cfg, profile, enabled_only=False, one=True)
    with sess.store() as store:
        s = suggest_edits(store, lp, days)
    say(s.diff or "No changes suggested from the feedback so far.")
    for n in s.notes:
        say(f"Note: {n}")
    if s.diff:
        say(f"\nThis is only a suggestion. Apply the lines you agree with to profiles/{lp.name}/interests.md yourself, then run `labdigest rescore`.")


# --------------------------------------------------------------------------- scheduler files (print-only by default)
TargetOpt = Annotated[str, typer.Option("--target", help="Which scheduler: auto (launchd on a Mac, systemd elsewhere), systemd or launchd.")]


@app.command("install-timer")
@guarded
def install_timer(
    ctx: typer.Context,
    print_only: Annotated[bool, typer.Option("--print-only/--apply", help="Print the scheduler files (the default), or write them after asking.")] = True,
    target: TargetOpt = "auto",
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Show the nightly timer: launchd on a Mac, systemd on the Linux server. Writes nothing unless you pass --apply, and never enables or starts anything."""
    from labdigest import timer as tm

    try:
        kind = tm.resolve_target(target)
    except ValueError as e:
        raise UserError(str(e)) from e
    sess = open_session(ctx, config, verbose)
    plan = tm.build_launchd_plan(sess.cfg) if kind == "launchd" else tm.build_plan(sess.cfg)
    if print_only:
        say(tm.format_plan(plan))
        say("\nNothing was installed. To write these files, run again with --apply.")
        return
    if kind == "launchd" and sys.platform != "darwin":
        raise UserError("--apply writes a launchd agent, which only makes sense on a Mac. Use --print-only here, or --target systemd on the Linux server.")
    if kind == "systemd" and not sys.platform.startswith("linux"):
        raise UserError("--apply writes systemd user units, which only make sense on the Linux server. On a Mac, use --target launchd (the default there). Use --print-only to read the output anywhere.")
    say(f"This will write {len(plan.units)} small text file{'s' if len(plan.units) != 1 else ''} into {plan.target_dir} (outside the repository):")
    for n in plan.units:
        say(f"  {n}")
    for d in plan.make_dirs:
        say(f"and create the folder {d} (inside the repository) if it is missing.")
    say("It does not enable or start anything.")
    if typer.prompt("Write them now? [y/N]", default="n", show_default=False).strip().lower() not in ("y", "yes"):
        say("Nothing was written.")
        return
    written = tm.apply_plan(plan)
    say(tm.format_plan(plan, applied=written))


@app.command("uninstall-timer")
@guarded
def uninstall_timer(
    ctx: typer.Context,
    print_only: Annotated[bool, typer.Option("--print-only/--apply", help="Show what would be removed (the default), or remove the files after asking.")] = True,
    target: TargetOpt = "auto",
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Show (or, with --apply, remove) the timer's files. Never touches anything else."""
    from labdigest import timer as tm

    try:
        kind = tm.resolve_target(target)
    except ValueError as e:
        raise UserError(str(e)) from e
    open_session(ctx, config, verbose)
    files, cmds = tm.removal_plan_launchd() if kind == "launchd" else tm.removal_plan()
    where = "~/Library/LaunchAgents/" if kind == "launchd" else "~/.config/systemd/user/"
    if not files:
        say(f"No labdigest timer files are installed in {where}.")
        return
    say("Files found:\n" + "\n".join(f"  {f}" for f in files))
    say("Run these yourself first:\n" + "\n".join(f"  {c}" for c in cmds))
    if print_only:
        say("\nNothing was removed. Run again with --apply to delete the files listed above.")
        return
    if typer.prompt("Delete those files now? [y/N]", default="n", show_default=False).strip().lower() in ("y", "yes"):
        for f in files:
            f.unlink()
        say("Removed.")


@app.command()
@guarded
def alert(
    ctx: typer.Context,
    reason: Annotated[str, typer.Option("--reason", help="Short reason for the notice.")] = "test notice",
    send: Annotated[bool, typer.Option("--send", help="Really email the admin (default: write data/ALERT-*.txt only).")] = False,
    config: ConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Send (or, by default, only write) a failure notice, to check that the alert path works."""
    from labdigest.alert import deliver_alert
    from labdigest.util import RING

    sess = open_session(ctx, config, verbose)
    cfg = sess.cfg
    where = deliver_alert(f"Paper digest ALERT TEST {cfg.now_local().date()}: {reason}"[:200],
                          f"{reason}\n\nLast log lines:\n" + "\n".join(RING.tail(40)), env=cfg.env, data_dir=cfg.data_dir, send=send,
                          host=cfg.email.smtp.host, port=cfg.email.smtp.port, security=cfg.email.smtp.security)
    say("Notice sent to the admin address." if where == "sent" else f"Notice written to {where} (nothing emailed" + ("" if not send else "; sending failed, see `labdigest setup --only mail-account`") + ").")
    if send and where != "sent":
        raise typer.Exit(1)


if __name__ == "__main__":  # pragma: no cover
    app()
