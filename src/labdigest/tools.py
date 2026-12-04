"""Smaller commands: preview, rescore, suggest-edits, resolve/suggest journals, status.

None of these sends email. `preview` and `rescore` use the local model through the same Judge as the nightly run.
"""
from __future__ import annotations

import datetime as dt
import difflib
import json
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path

from labdigest.config import Config
from labdigest.digest import render_digest
from labdigest.feedback import feedback_examples
from labdigest.http import HttpClient
from labdigest.judge import Judge
from labdigest.mailer import deliver
from labdigest.models import Paper
from labdigest.profiles import LoadedProfile, parse_interests
from labdigest.runner import candidates_from_latest_scores, candidates_from_scores, judge_papers
from labdigest.selection import select
from labdigest.sources import openalex as oa
from labdigest.sources.pubmed import count_journal
from labdigest.store import Store
from labdigest.util import env_get, utcnow

log = logging.getLogger("labdigest.tools")


# --------------------------------------------------------------------------- recent papers from the cache
def recent_papers(store: Store, days: int, limit: int | None = None) -> list[Paper]:
    since = (dt.date.today() - dt.timedelta(days=days)).isoformat()
    papers = sorted(store.papers_published_since(since), key=lambda p: (p.published_at, p.id), reverse=True)
    return papers[:limit] if limit else papers


@dataclass
class PreviewResult:
    path: str
    n_papers: int
    n_shown: int
    n_near: int
    judged_now: int
    failed: int
    note: str = ""
    threshold_used: int | None = None  # set when it differs from the profile's own threshold (override or auto-lowered)
    stored: bool = False  # built from saved scores without starting the model


def _lowest_useful_threshold(lp: LoadedProfile, cands: list) -> int | None:
    """The highest threshold at which at least one paper would be shown, or None if no paper is relevant at all."""
    best = [c.score for c in cands if c.relevant and c.evidence_ok and not c.suspect and c.literature_id != "none"]
    return max(best) if best else None


def preview(cfg: Config, store: Store, lp: LoadedProfile, judge: Judge | None, *, days: int = 7, max_papers: int = 200,
            stored: bool = False, threshold: int | None = None) -> PreviewResult:
    """The digest this profile WOULD have received over the last `days` days, from cached papers. Never sends.

    `threshold` applies to this preview only; nothing is saved. `stored=True` builds the digest from the scores already
    saved (newest per paper, any profile version) without starting the model, to test the output file; if nothing
    reaches the threshold it lowers it just enough to show the best paper, and says so.
    """
    papers = recent_papers(store, days, max_papers)
    if not papers:
        return PreviewResult("", 0, 0, 0, 0, 0, "no cached papers in that window: run `labdigest fetch --since YYYY-MM-DD` first")
    own_threshold = lp.threshold_for()
    if threshold is not None:
        lp = replace(lp, threshold_override=threshold)
    judged = failed = 0
    if stored:
        cands, n_screened = candidates_from_latest_scores(store, lp, papers)
        if not cands:
            return PreviewResult("", len(papers), 0, 0, 0, 0, stored=True,
                                 note="no saved scores for these papers yet: run `labdigest preview --profile "
                                      f"{lp.name}` once (it judges papers and saves the scores), then try this again")
    else:
        if judge is None:
            raise ValueError("preview needs the judge unless stored=True")
        model = cfg.llm.judge.model or "model"
        phash = lp.profile_hash(model)
        done = store.scored_ids(lp.name, phash)
        todo = [p for p in papers if p.id not in done]
        st = judge_papers(store, lp, judge, todo, phash=phash, model=model, deadline=None, now=cfg.now_local)
        judged, failed = st.attempted, st.failed
        cands, n_screened = candidates_from_scores(store, lp, phash, papers)
    sel = select(lp, cands)
    if sel.empty and stored and threshold is None:
        best = _lowest_useful_threshold(lp, cands)
        if best is not None:
            lp = replace(lp, threshold_override=best)
            sel = select(lp, cands)
    if sel.empty:
        return PreviewResult("", len(papers), 0, 0, judged, failed, stored=stored,
                             note=f"nothing would have been shown over the last {days} days at threshold {lp.threshold_for()}")
    digest_id = store.create_digest(lp.name, n_screened, status="preview")  # 'preview' rows never suppress real digests
    rd = render_digest(cfg, lp, sel, digest_id, n_screened)
    store.add_digest_items(digest_id, [(i.number, i.candidate.paper.id, i.kind, i.token, i.score) for i in rd.items])
    d = deliver(cfg, rd, f"{lp.name}-{'output-test' if stored else 'preview'}", lp.profile.email, send=False)  # always a dry run
    store.finish_digest(digest_id, status="preview", n_shown=len(rd.shown), n_near=len(rd.near), path=d.html_path,
                        message_id=rd.message_id)
    used = lp.threshold_for()
    return PreviewResult(d.html_path, len(papers), len(rd.shown), len(rd.near), judged, failed, stored=stored,
                         threshold_used=used if used != own_threshold else None)


def rescore(cfg: Config, store: Store, lp: LoadedProfile, judge: Judge, *, days: int):
    """Score recent papers again under the CURRENT profile hash (after editing interests.md or changing the model)."""
    model = cfg.llm.judge.model or "model"
    phash = lp.profile_hash(model)
    papers = recent_papers(store, days)
    todo = [p for p in papers if p.id not in store.scored_ids(lp.name, phash)]
    return judge_papers(store, lp, judge, todo, phash=phash, model=model, deadline=None, now=cfg.now_local), len(papers)


# --------------------------------------------------------------------------- suggest-edits
@dataclass
class EditSuggestion:
    diff: str
    new_text: str
    notes: list[str] = field(default_factory=list)


def suggest_edits(store: Store, lp: LoadedProfile, days: int = 90) -> EditSuggestion:
    """Propose interests.md changes from feedback, as a diff. Never edits the live file.

    A Useful paper becomes an entry under 'Papers I would have wanted to see' (in the literature that matched it).
    A Not-useful paper with a comment becomes a 'Do not flag' guess for the person to confirm or delete.
    """
    since = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)).replace(microsecond=0).isoformat()
    rows = store.feedback_rows(lp.name, since)
    papers = store.get_papers([r["paper_id"] for r in rows])
    parsed = parse_interests(lp.interests)
    model = ""  # scores are looked up by paper only
    wanted: dict[str, list[str]] = {}
    avoid: dict[str, list[str]] = {}
    notes: list[str] = []
    for r in rows:
        p = papers.get(r["paper_id"])
        if not p:
            continue
        lit = _latest_literature(store, lp.name, r["paper_id"]) or (lp.literature_ids[0] if lp.literature_ids else "")
        if lit not in parsed["literatures"]:
            continue
        if r["rating"] > 0:
            line = f"{p.title}: {r['note'] or '(you marked this useful; say in a few words why)'}"
            if p.title not in lp.interests:
                wanted.setdefault(lit, []).append(line)
        elif r["note"]:
            avoid.setdefault(lit, []).append(f"{r['note']} (guess: confirm or delete)")
    text = lp.interests
    for lit, lines in wanted.items():
        text = _append_to_section(text, lit, "Papers I would have wanted to see", lines)
    for lit, lines in avoid.items():
        text = _append_to_section(text, lit, "Do not flag", lines)
    if not wanted and not avoid:
        notes.append("No feedback yet suggests a change (a Useful paper not already listed, or a Not useful with a comment).")
    diff = "\n".join(difflib.unified_diff(lp.interests.splitlines(), text.splitlines(), "interests.md", "interests.suggested.md", lineterm=""))
    del model
    return EditSuggestion(diff, text, notes)


def _latest_literature(store: Store, profile: str, paper_id: str) -> str:
    r = store.conn.execute(
        "SELECT matched_interest FROM scores WHERE profile=? AND paper_id=? AND matched_interest IS NOT NULL "
        "AND matched_interest!='none' ORDER BY id DESC LIMIT 1", (profile, paper_id)).fetchone()
    return r[0] if r else ""


def _append_to_section(md: str, lit: str, section_prefix: str, bullets: list[str]) -> str:
    lines = md.splitlines()
    in_lit = in_sec = False
    last_content = None
    insert_at = None
    for i, line in enumerate(lines):
        if line.startswith("# "):
            if in_lit and in_sec:
                insert_at = insert_at if insert_at is not None else (last_content + 1 if last_content is not None else i)
            in_lit = line[2:].strip().lower() == f"literature: {lit}".lower()
            in_sec = False
            continue
        if in_lit and line.startswith("## "):
            if in_sec and insert_at is None:
                insert_at = (last_content + 1) if last_content is not None else i
            in_sec = line[3:].strip().lower().startswith(section_prefix.lower())
            last_content = i if in_sec else last_content
            continue
        if in_lit and in_sec and line.strip():
            last_content = i
    if in_lit and in_sec and insert_at is None:
        insert_at = (last_content + 1) if last_content is not None else len(lines)
    if insert_at is None:
        return md
    new = [f"- {b}" for b in bullets]
    return "\n".join(lines[:insert_at] + new + lines[insert_at:]) + ("\n" if md.endswith("\n") else "")


# --------------------------------------------------------------------------- journals
@dataclass
class JournalResolution:
    name: str
    pubmed: str = ""
    openalex: str = ""
    note: str = ""

    @property
    def ok(self) -> bool:
        return bool(self.pubmed or self.openalex)


def resolve_journal(http: HttpClient, name: str, key: str | None, email: str, ncbi_key: str | None = None) -> JournalResolution:
    """Resolve to a PubMed journal name (it must return papers) and an OpenAlex source id (exact name match only)."""
    r = JournalResolution(name)
    try:
        if count_journal(http, name, api_key=ncbi_key, email=email) > 0:
            r.pubmed = name
    except Exception as e:
        r.note = f"PubMed lookup failed ({type(e).__name__})"
    try:
        for s in oa.search_journal_sources(http, name, api_key=key, email=email):
            if (s.get("display_name") or "").casefold() == name.casefold():
                r.openalex = (s.get("id") or "").rsplit("/", 1)[-1]
                break
    except Exception as e:
        r.note = (r.note + "; " if r.note else "") + f"OpenAlex lookup failed ({type(e).__name__})"
    if not r.ok and not r.note:
        r.note = "not found in PubMed or OpenAlex under that exact name (add an rss: feed URL by hand if it has one)"
    return r


def resolve_journals(cfg: Config, http: HttpClient, profiles: list[LoadedProfile]) -> list[JournalResolution]:
    names: set[str] = set()
    for lp in profiles:
        names |= lp.journal_names(cfg)
    names |= set(cfg.journals)
    key, email = env_get(cfg.env, "OPENALEX_API_KEY"), cfg.owner_email or cfg.admin_email
    out: list[JournalResolution] = []
    path = cfg.data_dir / "journals.json"
    cur = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for n in sorted(names):
        have = cfg.journals.get(n)
        if have and (have.pubmed or have.openalex or have.rss):
            out.append(JournalResolution(n, have.pubmed, have.openalex, "already resolved"))
            continue
        r = resolve_journal(http, n, key, email, env_get(cfg.env, "NCBI_API_KEY"))
        out.append(r)
        if r.ok:
            cur[n] = {"pubmed": r.pubmed, "openalex": r.openalex, "rss": ""}
    if cur:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cur, indent=1, sort_keys=True), encoding="utf-8")
    return out


def suggest_journals(http: HttpClient, seed: str, key: str | None, email: str, n: int = 12) -> list[dict]:
    """Journals that share the seed journal's topics, from OpenAlex. A suggestion list only: nothing is written here."""
    src = None
    for s in oa.search_journal_sources(http, seed, api_key=key, email=email):
        if (s.get("display_name") or "").casefold() == seed.casefold():
            src = s
            break
    if not src:
        raise ValueError(f"'{seed}' was not found as a journal in OpenAlex (check the exact name)")
    sid = src["id"].rsplit("/", 1)[-1]
    full = http.get(f"{oa.BASE}/sources/{sid}", {k: v for k, v in {"api_key": key, "mailto": email}.items() if v}).json()
    topics = [t["id"].rsplit("/", 1)[-1] for t in (full.get("topics") or [])[:3] if t.get("id")]
    if not topics:
        raise ValueError(f"OpenAlex lists no topics for '{seed}', so related journals cannot be suggested")
    d = http.get(f"{oa.BASE}/sources", {"filter": "type:journal,topics.id:" + "|".join(topics), "sort": "works_count:desc",
                                        "per-page": n + 1, "select": "id,display_name,works_count",
                                        **{k: v for k, v in {"api_key": key, "mailto": email}.items() if v}}).json()
    return [{"name": s["display_name"], "openalex": s["id"].rsplit("/", 1)[-1], "works": s.get("works_count", 0)}
            for s in d.get("results", []) if s["id"].rsplit("/", 1)[-1] != sid][:n]


def write_journal_group(cfg: Config, group: str, names: list[str]) -> Path:
    """Add journals to a named group in data/journal_groups.json (read by the config loader)."""
    path = cfg.data_dir / "journal_groups.json"
    cur = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    cur[group] = sorted(set(cur.get(group, [])) | set(names))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cur, indent=1, sort_keys=True), encoding="utf-8")
    cfg.journal_groups[group] = cur[group]
    return path


# --------------------------------------------------------------------------- status
def status_text(cfg: Config, store: Store, profiles: list[LoadedProfile], n: int = 10, setup_pending: list[str] | None = None) -> str:
    L: list[str] = [f"labdigest status  (mode: {cfg.mode}, timezone: {cfg.timezone or 'UTC'}, now {cfg.now_local():%Y-%m-%d %H:%M})", ""]
    L.append(f"Last {n} runs:")
    runs = store.recent_runs(n)
    for r in runs:
        L.append(f"  #{r['id']} {r['started_at'][:16]}  {r['status']:<8} {'dry-run' if r['dry_run'] else 'real   '} {r['reason'] or ''}")
    if not runs:
        L.append("  (none yet: try `labdigest smoke-test`, then `labdigest run`)")
    L += ["", "Last fetch per source:"]
    fl = store.last_fetch_per_source()
    for r in fl:
        L.append(f"  {r['source'][:48]:<48} {'ok ' if r['ok'] else 'FAIL'} {r['n_papers']:>5} papers  window ended {r['window_end']}"
                 + (f"  ({r['detail'][:60]})" if not r["ok"] and r["detail"] else ""))
    if not fl:
        L.append("  (nothing fetched yet)")
    L += ["", f"Papers stored: {store.count_papers()}", "", "Profiles:"]
    for lp in profiles:
        phash = lp.profile_hash(cfg.llm.judge.model or "model")
        pend = len([p for p in recent_papers(store, 7) if p.id not in store.scored_ids(lp.name, phash)])
        fb = store.feedback_rows(lp.name)
        cal = lp.calibration
        stale = " (STALE: interests changed since the last calibration; re-run `labdigest calibrate`)" if cal and cal.get("profile_hash") != phash else ""
        L.append(f"  {lp.name:<14} {'enabled ' if lp.profile.enabled else 'disabled'} {'PAUSED ' if store.is_paused(lp.name) else ''}"
                 f"threshold {lp.threshold_for()}  pending to judge: {pend}  feedback: {sum(1 for r in fb if r['rating'] > 0)} useful / "
                 f"{sum(1 for r in fb if r['rating'] < 0)} not useful{stale}")
    if not profiles:
        L.append("  (none: add yourself with `labdigest add-user`)")
    if setup_pending:
        L += ["", "Setup steps not done yet (labdigest setup --list):  " + ", ".join(setup_pending)]
    return "\n".join(L)
