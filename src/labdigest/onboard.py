"""`labdigest add-user`: from a name to an enabled profile, as a guided conversation (spec section 7).

Order: create the profile folder (disabled) -> confirm who the person is -> bootstrap drafts -> review and accept ->
fetch recent papers (asks first) -> calibrate -> preview -> enable only after the person says yes.
Nothing here sends email, and nobody is ever asked to score a paper.
"""
from __future__ import annotations

import datetime as dt
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from labdigest import bootstrap as bs
from labdigest.calibrate import calibrate, format_report
from labdigest.config import Config
from labdigest.fetcher import run_fetch
from labdigest.http import HttpClient, make_http
from labdigest.judge import Judge
from labdigest.llm import LlmError
from labdigest.profiles import load_profile
from labdigest.stages import Models, chat_fn
from labdigest.store import Store
from labdigest.tools import preview
from labdigest.util import env_get

log = logging.getLogger("labdigest.onboard")
ORCID_RE = re.compile(r"^\d{4}-\d{4}-\d{4}-\d{3}[\dX]$")


@dataclass
class OnboardResult:
    profile: str
    accepted: bool = False
    calibrated: bool = False
    preview_path: str = ""
    enabled: bool = False
    notes: list[str] | None = None


def _yes(s: str, default: bool = False) -> bool:
    s = s.strip().lower()
    return default if not s else s in ("y", "yes", "ok", "sure")


def slug_name(full_name: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", full_name.lower()).strip("-")
    return (base or "user")[:40]


def pick_identity(io, http: HttpClient, inp: bs.Inputs, key: str | None, email: str) -> dict | None:
    """Explain ORCID, ask for it, or search by name and make the person pick. Returns the matched author (or None)."""
    if not (inp.orcid or inp.openalex_author or inp.full_name):
        io.say("To learn what you work on, the program starts from your own publications.")
        io.say("An ORCID iD looks like four groups of four digits (0000-0000-0000-0000) and is shown at the top of your page on https://orcid.org.")
        io.say("If you do not have one it is free at https://orcid.org/register. You can also say 'none' and a name search will be offered.")
        ans = io.ask("Your ORCID iD (or 'none'):").strip()
        if ORCID_RE.match(ans):
            inp.orcid = ans
        elif ans.lower() in ("none", "no", "n", ""):
            inp.full_name = io.ask("Your full name, as it appears on your papers:").strip()
            inp.institution = io.ask("Your institution (helps order the matches; press Enter to skip):").strip()
        else:
            io.say("That does not look like an ORCID (four groups of four digits, the last may be an X). Let's use a name search.")
            inp.full_name = io.ask("Your full name, as it appears on your papers:").strip()
    for _ in range(3):
        try:
            author = bs.resolve_author(http, inp, key, email)
            break
        except bs.AmbiguousAuthor as e:
            io.say("\nThese authors match. This only confirms who you are; it is not rating papers.")
            for i, c in enumerate(e.candidates, 1):
                io.say(f"  {i}. {c['name']}, {c['institution'] or 'no institution listed'}; {c['works_count']} works; "
                       f"topics: {', '.join(c['topics']) or 'none listed'}; ORCID: {c['orcid'] or 'none listed'}")
            ans = io.ask("Enter the number of the match that is you, or 'none':").strip()
            if ans.isdigit() and 1 <= int(ans) <= len(e.candidates):
                inp.pick = int(ans)
            else:
                io.say("Okay: none of them. Try an ORCID, or give a list of DOIs with `labdigest bootstrap --dois`.")
                return None
    else:
        return None
    if author:
        io.say(f"\nMatched author: {author['name']}, {author['institution'] or 'no institution listed'}; {author['works_count']} works in OpenAlex.")
    return author


def confirm_works(io, http: HttpClient, inp: bs.Inputs, author: dict | None, key: str | None, email: str) -> bool:
    if not author:
        return True
    works = bs.collect_works(http, bs.Inputs(**{**inp.__dict__, "dois": []}), author, key, email)
    io.say(f"Found {len(works)} work(s) since {inp.since_year}. The five newest:")
    for w in sorted(works, key=lambda w: w.paper.published_at, reverse=True)[:5]:
        io.say(f"  - {w.paper.title[:100]} ({w.paper.published_at[:4]})")
    ans = io.ask("Is this you, and is anything missing? [y = this is me / n = not me]").strip().lower()
    if ans in ("n", "no"):
        return False
    more = io.ask("Anything to add? A file of DOIs (a path), or press Enter to continue:").strip()
    if more:
        p = Path(more).expanduser()
        if p.exists():
            inp.dois = bs.doi_list_from_text(p.read_text(encoding="utf-8", errors="replace"))
            io.say(f"Added {len(inp.dois)} DOI(s).")
        else:
            io.say("That file was not found; continuing without it.")
    yrs = io.ask(f"How many years back should I look? [{dt.date.today().year - inp.since_year}]").strip()
    if yrs.isdigit() and 1 <= int(yrs) <= 40:
        inp.since_year = dt.date.today().year - int(yrs)
    return True


def add_user(cfg: Config, store: Store, io, inp: bs.Inputs, *, models: Models | None = None, http: HttpClient | None = None,
             fetch_days: int | None = None) -> OnboardResult:
    models = models or Models(cfg)
    own_http = http is None
    http = http or make_http(cfg)
    res = OnboardResult(inp.name, notes=[])
    key, email = env_get(cfg.env, "OPENALEX_API_KEY"), cfg.owner_email or cfg.admin_email
    try:
        if not inp.name:
            inp.name = slug_name(inp.full_name or io.ask("Short name for the profile folder (letters, digits, - or _):"))
        folder = cfg.profiles_dir / inp.name
        if (folder / "profile.yaml").exists() and load_profile(folder, cfg).profile.literatures:
            io.say(f"A profile called '{inp.name}' already exists with content. Nothing was changed. Use `labdigest bootstrap --profile {inp.name}` "
                   "to draft new versions (it never overwrites the live files) or pick another name.")
            return res
        if not key:
            io.say("OpenAlex needs a free key before it can look up publications. Run `labdigest setup --only openalex-key` first.")
            return res
        # 1. profile folder, disabled
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / "profile.yaml").exists():
            (folder / "profile.yaml").write_text(yaml.safe_dump(
                {"name": inp.name, "email": inp.email or "${OWNER_EMAIL}", "enabled": False, "literatures": []}, sort_keys=False), encoding="utf-8")
        io.say(f"Created profile folder profiles/{inp.name}/ (disabled; nothing is sent until you enable it).")
        # 2. who is this?
        author = pick_identity(io, http, inp, key, email)
        if author is None and not (inp.dois or inp.docs or inp.notes):
            io.say("No author was chosen and there is nothing else to work from, so I stopped here. The folder is left disabled.")
            return res
        if not confirm_works(io, http, inp, author, key, email):
            io.say("Okay, not you. Try again with an ORCID, or a name and institution.")
            return res
        # 3. bootstrap: embedding model (if installed), then the judge model drafts the sections
        io.say("\nDrafting your profile from your own papers. This uses the local models only; it can take several minutes.")
        with models.embedder() as emb:
            if emb is None:
                io.say("(No embedding model is installed, so your papers are grouped with a simpler method. "
                       "`labdigest setup --only embed-model` adds the better one.)")
            with models.judge() as srv:
                r = bs.bootstrap(cfg, inp, http, embed=emb, chat=chat_fn(srv), embed_name="embedding model" if emb else "")
        io.say(f"\nDrafted {r.n_literatures} literature section(s) from {r.n_works} work(s) ({r.n_no_abstract} without an abstract were skipped).")
        io.say("\n".join(r.checklist))
        if r.diff:
            io.say("\nDifferences from the live files:\n" + r.diff)
        io.say(f"\nOpen profiles/{inp.name}/interests.draft.md and profile.draft.yaml in your editor and edit anything that is wrong.")
        if not _yes(io.ask("When you are happy with the drafts, accept them now? (live files are backed up first) [y/N]")):
            io.say(f"Okay. Edit the drafts, then run: labdigest bootstrap --profile {inp.name} --accept   (and `labdigest add-user` can be re-run).")
            return res
        bs.accept(cfg, inp.name)
        res.accepted = True
        issues = [i for i in bs.validate_loaded(cfg, inp.name) if i.level == "error"]
        for i in issues:
            io.say(f"  problem: {i.message}")
        if issues:
            io.say("Fix those in interests.md / profile.yaml, then run `labdigest profile validate " + inp.name + "`, `calibrate` and `preview`.")
            return res
        # 4. recent papers for the profile's categories (asks first), then calibrate
        lp = load_profile(cfg.profiles_dir / inp.name, cfg)
        days = fetch_days or cfg.calibration.stream_days
        if _yes(io.ask(f"To set the threshold and show a preview I need the last {days} days of papers for your categories. "
                       "Fetch them now from arXiv, bioRxiv and your journals? (public sites only) [Y/n]"), True):
            since = dt.date.today() - dt.timedelta(days=days)
            summary = run_fetch(cfg, store, [lp], http, since=since)
            io.say(f"Fetched: {summary.total_new} new paper(s); {summary.failed} source(s) failed.")
        io.say("\nCalibrating the threshold from your own papers (no labelling needed). This runs the judge on a few hundred papers.")
        with models.embed_server() as emb, models.judge() as srv:
            judge = Judge(srv, lp)
            cal = calibrate(cfg, store, lp, judge, embed_llm=emb, progress=lambda m: io.say("  " + m))
            res.calibrated = True
            io.say("\n" + format_report(cal))
            io.say("\nBuilding a preview: the digest you would have received over the last week (never sent).")
            pv = preview(cfg, store, lp, judge, days=7)
        res.preview_path = pv.path
        io.say(f"Preview: {pv.n_shown} shown, {pv.n_near} near miss(es) from {pv.n_papers} papers." + (f"\n  Open: {pv.path}" if pv.path else f"\n  {pv.note}"))
        # 5. enable only after a yes
        if _yes(io.ask(f"Enable the profile '{inp.name}' so it is included in nightly runs? [y/N]")):
            bs.set_enabled(cfg, inp.name, True)
            res.enabled = True
            io.say(f"Enabled. Nothing has been emailed: real email needs `labdigest run --send` (or the timer on the server).")
        else:
            io.say(f"Left disabled. When you are ready: labdigest profile enable {inp.name}")
        return res
    except (bs.BootstrapError, LlmError) as e:
        io.say(f"Stopped: {e}")
        return res
    finally:
        if own_http:
            http.close()
