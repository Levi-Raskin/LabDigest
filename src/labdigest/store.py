"""SQLite store with simple versioned migrations. One file, no server."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterable, Sequence

from labdigest.models import Paper
from labdigest.util import utcnow_iso

MIGRATIONS: list[str] = [
    # ---- v1: initial schema
    """
    CREATE TABLE papers (
        id TEXT PRIMARY KEY,
        source TEXT NOT NULL,
        title TEXT NOT NULL,
        abstract TEXT NOT NULL DEFAULT '',
        authors TEXT NOT NULL DEFAULT '[]',
        url TEXT NOT NULL DEFAULT '',
        doi TEXT, pmid TEXT, arxiv_id TEXT,
        journal TEXT NOT NULL DEFAULT '',
        categories TEXT NOT NULL DEFAULT '[]',
        published_at TEXT NOT NULL DEFAULT '',
        published_doi TEXT,
        abstract_missing INTEGER NOT NULL DEFAULT 0,
        first_seen_at TEXT NOT NULL,
        fingerprint TEXT NOT NULL DEFAULT '',
        embedding BLOB,
        embed_model TEXT
    );
    CREATE INDEX idx_papers_doi ON papers(doi);
    CREATE INDEX idx_papers_pdoi ON papers(published_doi);
    CREATE INDEX idx_papers_pmid ON papers(pmid);
    CREATE INDEX idx_papers_arxiv ON papers(arxiv_id);
    CREATE INDEX idx_papers_fp ON papers(fingerprint);
    CREATE INDEX idx_papers_seen ON papers(first_seen_at);

    CREATE TABLE fetch_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        source TEXT NOT NULL, window_start TEXT NOT NULL, window_end TEXT NOT NULL,
        ok INTEGER NOT NULL, n_papers INTEGER NOT NULL DEFAULT 0, ts TEXT NOT NULL, detail TEXT NOT NULL DEFAULT ''
    );
    CREATE INDEX idx_fetch_source ON fetch_log(source, ok, window_end);

    CREATE TABLE scores (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        paper_id TEXT NOT NULL, profile TEXT NOT NULL, profile_hash TEXT NOT NULL,
        model TEXT NOT NULL, prompt_version TEXT NOT NULL,
        score INTEGER, matched_interest TEXT NOT NULL DEFAULT '', rationale TEXT NOT NULL DEFAULT '',
        evidence TEXT NOT NULL DEFAULT '', evidence_ok INTEGER NOT NULL DEFAULT 0,
        strategy TEXT NOT NULL DEFAULT '', relevant INTEGER NOT NULL DEFAULT 0,
        confidence TEXT NOT NULL DEFAULT '', flags TEXT NOT NULL DEFAULT '',
        failure TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL,
        UNIQUE(paper_id, profile, profile_hash)
    );
    CREATE INDEX idx_scores_profile ON scores(profile, created_at);

    CREATE TABLE digests (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        profile TEXT NOT NULL, created_at TEXT NOT NULL, sent_at TEXT,
        n_screened INTEGER NOT NULL DEFAULT 0, n_shown INTEGER NOT NULL DEFAULT 0, n_near INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL DEFAULT 'rendered', message_id TEXT NOT NULL DEFAULT '', path TEXT NOT NULL DEFAULT ''
    );
    CREATE TABLE digest_items (
        digest_id INTEGER NOT NULL, rank INTEGER NOT NULL, paper_id TEXT NOT NULL,
        kind TEXT NOT NULL, token TEXT NOT NULL DEFAULT '', score INTEGER,
        PRIMARY KEY (digest_id, rank)
    );
    CREATE INDEX idx_items_paper ON digest_items(paper_id);

    CREATE TABLE feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        profile TEXT NOT NULL, paper_id TEXT NOT NULL, rating INTEGER NOT NULL, note TEXT NOT NULL DEFAULT '',
        source TEXT NOT NULL DEFAULT '', message_id TEXT UNIQUE, received_at TEXT NOT NULL
    );
    CREATE INDEX idx_feedback_profile ON feedback(profile, received_at);

    CREATE TABLE runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        started_at TEXT NOT NULL, finished_at TEXT, status TEXT NOT NULL DEFAULT 'running',
        reason TEXT NOT NULL DEFAULT '', attempts TEXT NOT NULL DEFAULT '[]', dry_run INTEGER NOT NULL DEFAULT 1
    );

    CREATE TABLE calibration_runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        profile TEXT NOT NULL, profile_hash TEXT NOT NULL, model TEXT NOT NULL, ran_at TEXT NOT NULL,
        n_positives INTEGER, n_negatives INTEGER, prefilter_recall REAL,
        recall_by_threshold TEXT, weekly_volume_by_threshold TEXT, chosen_threshold INTEGER, warnings TEXT
    );

    CREATE TABLE setup_state (
        step TEXT PRIMARY KEY, status TEXT NOT NULL, updated_at TEXT NOT NULL, note TEXT NOT NULL DEFAULT ''
    );

    CREATE TABLE profile_state (
        profile TEXT PRIMARY KEY, paused INTEGER NOT NULL DEFAULT 0, updated_at TEXT NOT NULL
    );

    CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    """,
]

_PAPER_COLS = (
    "id,source,title,abstract,authors,url,doi,pmid,arxiv_id,journal,categories,"
    "published_at,published_doi,abstract_missing,first_seen_at,fingerprint"
)


def row_to_paper(r: sqlite3.Row) -> Paper:
    return Paper(
        id=r["id"], source=r["source"], title=r["title"], abstract=r["abstract"],
        authors=json.loads(r["authors"] or "[]"), url=r["url"], doi=r["doi"], pmid=r["pmid"],
        arxiv_id=r["arxiv_id"], journal=r["journal"], categories=json.loads(r["categories"] or "[]"),
        published_at=r["published_at"], published_doi=r["published_doi"],
        abstract_missing=bool(r["abstract_missing"]), first_seen_at=r["first_seen_at"],
    )


class Store:
    def __init__(self, path: Path | str) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, timeout=60)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.migrate()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ migrations
    def migrate(self) -> None:
        cur = self.conn.execute("PRAGMA user_version").fetchone()[0]
        for i in range(cur, len(MIGRATIONS)):
            with self.conn:
                self.conn.executescript(MIGRATIONS[i])
                self.conn.execute(f"PRAGMA user_version={i + 1}")

    @property
    def schema_version(self) -> int:
        return self.conn.execute("PRAGMA user_version").fetchone()[0]

    # ------------------------------------------------------------------ papers
    def find_existing(self, p: Paper) -> str | None:
        c = self.conn
        checks: list[tuple[str, tuple]] = []
        if p.id:
            checks.append(("SELECT id FROM papers WHERE id=?", (p.id,)))
        if p.doi:
            checks.append(("SELECT id FROM papers WHERE doi=? OR published_doi=?", (p.doi, p.doi)))
        if p.published_doi:
            checks.append(("SELECT id FROM papers WHERE doi=? OR published_doi=?", (p.published_doi, p.published_doi)))
        if p.arxiv_id:
            checks.append(("SELECT id FROM papers WHERE arxiv_id=?", (p.arxiv_id,)))
        if p.pmid:
            checks.append(("SELECT id FROM papers WHERE pmid=?", (p.pmid,)))
        if p.fingerprint:
            checks.append(("SELECT id FROM papers WHERE fingerprint=?", (p.fingerprint,)))
        for sql, args in checks:
            r = c.execute(sql + " ORDER BY first_seen_at LIMIT 1", args).fetchone()
            if r:
                return r["id"]
        return None

    def upsert_paper(self, p: Paper) -> tuple[str, bool]:
        """Insert a paper or merge it into the existing record. Returns (canonical id, is_new)."""
        if not p.id:
            raise ValueError("paper has no usable identifier")
        existing = self.find_existing(p)
        now = utcnow_iso()
        if existing is None:
            with self.conn:
                self.conn.execute(
                    f"INSERT INTO papers ({_PAPER_COLS}) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (p.id, p.source, p.title, p.abstract, json.dumps(p.authors), p.url, p.doi, p.pmid,
                     p.arxiv_id, p.journal, json.dumps(p.categories), p.published_at, p.published_doi,
                     int(p.abstract_missing), now, p.fingerprint),
                )
            return p.id, True
        row = self.conn.execute("SELECT * FROM papers WHERE id=?", (existing,)).fetchone()
        upd: dict[str, object] = {}
        preprint = row["source"] in ("arxiv", "biorxiv", "medrxiv")
        if p.doi and not row["doi"]:
            upd["doi"] = p.doi
        elif p.doi and row["doi"] and p.doi != row["doi"] and preprint and p.source not in ("arxiv", "biorxiv", "medrxiv"):
            upd["published_doi"] = p.doi  # a later journal version of the same work
            if p.journal:
                upd["journal"] = p.journal
        if p.published_doi and not row["published_doi"]:
            upd["published_doi"] = p.published_doi
        if p.pmid and not row["pmid"]:
            upd["pmid"] = p.pmid
        if p.arxiv_id and not row["arxiv_id"]:
            upd["arxiv_id"] = p.arxiv_id
        if len(p.abstract) > len(row["abstract"]):
            upd["abstract"] = p.abstract
            upd["abstract_missing"] = int(p.abstract_missing)
            upd["embedding"] = None  # text changed: embed again
        if not row["url"] and p.url:
            upd["url"] = p.url
        if upd:
            sets = ",".join(f"{k}=?" for k in upd)
            with self.conn:
                self.conn.execute(f"UPDATE papers SET {sets} WHERE id=?", (*upd.values(), existing))
        return existing, False

    def get_paper(self, pid: str) -> Paper | None:
        r = self.conn.execute("SELECT * FROM papers WHERE id=?", (pid,)).fetchone()
        return row_to_paper(r) if r else None

    def get_papers(self, ids: Sequence[str]) -> dict[str, Paper]:
        out: dict[str, Paper] = {}
        for i in range(0, len(ids), 500):
            part = list(ids[i : i + 500])
            q = ",".join("?" * len(part))
            for r in self.conn.execute(f"SELECT * FROM papers WHERE id IN ({q})", part):
                out[r["id"]] = row_to_paper(r)
        return out

    def papers_seen_since(self, iso_ts: str) -> list[Paper]:
        rows = self.conn.execute("SELECT * FROM papers WHERE first_seen_at>=? ORDER BY first_seen_at, id", (iso_ts,))
        return [row_to_paper(r) for r in rows]

    def papers_published_since(self, date_iso: str) -> list[Paper]:
        rows = self.conn.execute(
            "SELECT * FROM papers WHERE published_at>=? ORDER BY published_at, id", (date_iso,)
        )
        return [row_to_paper(r) for r in rows]

    def count_papers(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]

    def set_embeddings(self, items: Iterable[tuple[str, bytes]], model: str) -> None:
        with self.conn:
            self.conn.executemany(
                "UPDATE papers SET embedding=?, embed_model=? WHERE id=?", [(b, model, i) for i, b in items]
            )

    def papers_needing_embedding(self, model: str, ids: Sequence[str]) -> list[str]:
        out: list[str] = []
        for i in range(0, len(ids), 500):
            part = list(ids[i : i + 500])
            q = ",".join("?" * len(part))
            for r in self.conn.execute(
                f"SELECT id FROM papers WHERE id IN ({q}) AND (embedding IS NULL OR embed_model IS NOT ?)",
                (*part, model),
            ):
                out.append(r["id"])
        return out

    def get_embeddings(self, ids: Sequence[str], model: str) -> dict[str, bytes]:
        out: dict[str, bytes] = {}
        for i in range(0, len(ids), 500):
            part = list(ids[i : i + 500])
            q = ",".join("?" * len(part))
            for r in self.conn.execute(
                f"SELECT id, embedding FROM papers WHERE id IN ({q}) AND embed_model=? AND embedding IS NOT NULL",
                (*part, model),
            ):
                out[r["id"]] = r["embedding"]
        return out

    # ------------------------------------------------------------------ fetch log
    def log_fetch(self, source: str, start: str, end: str, ok: bool, n: int, detail: str = "") -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO fetch_log (source,window_start,window_end,ok,n_papers,ts,detail) VALUES (?,?,?,?,?,?,?)",
                (source, start, end, int(ok), n, utcnow_iso(), detail[:500]),
            )

    def last_ok_window_end(self, source: str) -> str | None:
        r = self.conn.execute(
            "SELECT MAX(window_end) AS e FROM fetch_log WHERE source=? AND ok=1", (source,)
        ).fetchone()
        return r["e"] if r and r["e"] else None

    def last_fetch_per_source(self) -> list[sqlite3.Row]:
        """The latest fetch_log row for each source (ok flag, paper count, window end, time, detail)."""
        return list(self.conn.execute(
            "SELECT f.source, f.ok, f.n_papers, f.window_end, f.ts, f.detail FROM fetch_log f "
            "JOIN (SELECT source, MAX(id) AS mid FROM fetch_log GROUP BY source) m ON f.id=m.mid ORDER BY f.source"))

    # ------------------------------------------------------------------ scores
    def add_score(self, **kw: object) -> None:
        cols = ["paper_id", "profile", "profile_hash", "model", "prompt_version", "score", "matched_interest",
                "rationale", "evidence", "evidence_ok", "strategy", "relevant", "confidence", "flags", "failure"]
        vals = [kw.get(c, "" if c not in ("score", "evidence_ok", "relevant") else (None if c == "score" else 0)) for c in cols]
        with self.conn:
            self.conn.execute(
                f"INSERT OR REPLACE INTO scores ({','.join(cols)},created_at) VALUES ({','.join('?' * len(cols))},?)",
                (*vals, utcnow_iso()),
            )

    def scored_ids(self, profile: str, profile_hash: str) -> set[str]:
        rows = self.conn.execute(
            "SELECT paper_id FROM scores WHERE profile=? AND profile_hash=?", (profile, profile_hash)
        )
        return {r["paper_id"] for r in rows}

    def scores_for(self, profile: str, profile_hash: str, ids: Sequence[str]) -> dict[str, sqlite3.Row]:
        out: dict[str, sqlite3.Row] = {}
        for i in range(0, len(ids), 500):
            part = list(ids[i : i + 500])
            q = ",".join("?" * len(part))
            for r in self.conn.execute(
                f"SELECT * FROM scores WHERE profile=? AND profile_hash=? AND paper_id IN ({q})",
                (profile, profile_hash, *part),
            ):
                out[r["paper_id"]] = r
        return out

    def latest_scores_for(self, profile: str, ids: Sequence[str]) -> dict[str, sqlite3.Row]:
        """The newest saved score for each paper, whatever version of the profile produced it (failed rows skipped)."""
        out: dict[str, sqlite3.Row] = {}
        for i in range(0, len(ids), 500):
            part = list(ids[i : i + 500])
            q = ",".join("?" * len(part))
            for r in self.conn.execute(
                f"SELECT s.* FROM scores s JOIN (SELECT paper_id, MAX(id) AS mid FROM scores "
                f"WHERE profile=? AND score IS NOT NULL AND paper_id IN ({q}) GROUP BY paper_id) m ON s.id=m.mid",
                (profile, *part),
            ):
                out[r["paper_id"]] = r
        return out

    # ------------------------------------------------------------------ digests
    def create_digest(self, profile: str, n_screened: int, status: str = "rendered") -> int:
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO digests (profile, created_at, n_screened, status) VALUES (?,?,?,?)",
                (profile, utcnow_iso(), n_screened, status),
            )
        return int(cur.lastrowid)

    def add_digest_items(self, digest_id: int, items: Iterable[tuple[int, str, str, str, int | None]]) -> None:
        with self.conn:
            self.conn.executemany(
                "INSERT INTO digest_items (digest_id, rank, paper_id, kind, token, score) VALUES (?,?,?,?,?,?)",
                [(digest_id, *it) for it in items],
            )

    def finish_digest(self, digest_id: int, *, status: str, n_shown: int, n_near: int, path: str = "",
                      message_id: str = "", sent: bool = False) -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE digests SET status=?, n_shown=?, n_near=?, path=?, message_id=?, sent_at=? WHERE id=?",
                (status, n_shown, n_near, path, message_id, utcnow_iso() if sent else None, digest_id),
            )

    def get_digest(self, digest_id: int) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM digests WHERE id=?", (digest_id,)).fetchone()

    def last_digest(self, profile: str | None = None) -> sqlite3.Row | None:
        if profile:
            return self.conn.execute(
                "SELECT * FROM digests WHERE profile=? ORDER BY id DESC LIMIT 1", (profile,)
            ).fetchone()
        return self.conn.execute("SELECT * FROM digests ORDER BY id DESC LIMIT 1").fetchone()

    def digest_items(self, digest_id: int) -> list[sqlite3.Row]:
        return list(self.conn.execute("SELECT * FROM digest_items WHERE digest_id=? ORDER BY rank", (digest_id,)))

    def listed_paper_ids(self, profile: str, real_only: bool = False) -> set[str]:
        """Every paper already listed (shown or near miss) in a digest for this profile."""
        sql = ("SELECT DISTINCT i.paper_id FROM digest_items i JOIN digests d ON d.id=i.digest_id WHERE d.profile=?")
        if real_only:
            sql += " AND d.status='sent'"
        return {r[0] for r in self.conn.execute(sql, (profile,))}

    def last_sent_digest_at(self, profile: str) -> str | None:
        r = self.conn.execute(
            "SELECT MAX(COALESCE(sent_at, created_at)) FROM digests WHERE profile=? AND status IN ('sent','rendered','dry-run')",
            (profile,),
        ).fetchone()
        return r[0] if r and r[0] else None

    # ------------------------------------------------------------------ feedback
    def add_feedback(self, profile: str, paper_id: str, rating: int, note: str, source: str,
                     message_id: str | None) -> bool:
        try:
            with self.conn:
                self.conn.execute(
                    "INSERT INTO feedback (profile,paper_id,rating,note,source,message_id,received_at) VALUES (?,?,?,?,?,?,?)",
                    (profile, paper_id, rating, note[:2000], source, message_id, utcnow_iso()),
                )
            return True
        except sqlite3.IntegrityError:
            return False  # duplicate Message-ID: safe re-poll

    def feedback_rows(self, profile: str, since_iso: str | None = None) -> list[sqlite3.Row]:
        sql = "SELECT * FROM feedback WHERE profile=?"
        args: list[object] = [profile]
        if since_iso:
            sql += " AND received_at>=?"
            args.append(since_iso)
        return list(self.conn.execute(sql + " ORDER BY received_at DESC, id DESC", args))

    def disliked_paper_ids(self, profile: str) -> set[str]:
        return {r[0] for r in self.conn.execute(
            "SELECT DISTINCT paper_id FROM feedback WHERE profile=? AND rating<0", (profile,))}

    # ------------------------------------------------------------------ calibration
    def add_calibration_run(self, *, profile: str, profile_hash: str, model: str, n_positives: int, n_negatives: int,
                            prefilter_recall: float | None, recall_by_threshold: dict, weekly_volume_by_threshold: dict,
                            chosen_threshold: int, warnings: list[str]) -> None:
        import json

        with self.conn:
            self.conn.execute(
                "INSERT INTO calibration_runs (profile,profile_hash,model,ran_at,n_positives,n_negatives,prefilter_recall,"
                "recall_by_threshold,weekly_volume_by_threshold,chosen_threshold,warnings) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (profile, profile_hash, model, utcnow_iso(), n_positives, n_negatives, prefilter_recall,
                 json.dumps(recall_by_threshold), json.dumps(weekly_volume_by_threshold), chosen_threshold,
                 json.dumps(warnings)),
            )

    def last_calibration(self, profile: str) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM calibration_runs WHERE profile=? ORDER BY id DESC LIMIT 1", (profile,)).fetchone()

    # ------------------------------------------------------------------ profile state
    def is_paused(self, profile: str) -> bool:
        r = self.conn.execute("SELECT paused FROM profile_state WHERE profile=?", (profile,)).fetchone()
        return bool(r and r["paused"])

    def set_paused(self, profile: str, paused: bool) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO profile_state (profile,paused,updated_at) VALUES (?,?,?) "
                "ON CONFLICT(profile) DO UPDATE SET paused=excluded.paused, updated_at=excluded.updated_at",
                (profile, int(paused), utcnow_iso()),
            )

    # ------------------------------------------------------------------ runs
    def start_run(self, dry_run: bool) -> int:
        with self.conn:
            cur = self.conn.execute("INSERT INTO runs (started_at, dry_run) VALUES (?,?)", (utcnow_iso(), int(dry_run)))
        return int(cur.lastrowid)

    def finish_run(self, run_id: int, status: str, reason: str = "", attempts: list | None = None) -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE runs SET finished_at=?, status=?, reason=?, attempts=? WHERE id=?",
                (utcnow_iso(), status, reason[:1000], json.dumps(attempts or []), run_id),
            )

    def recent_runs(self, n: int = 10) -> list[sqlite3.Row]:
        return list(self.conn.execute("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (n,)))

    # ------------------------------------------------------------------ setup steps
    def set_step(self, step: str, status: str, note: str = "") -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO setup_state (step,status,updated_at,note) VALUES (?,?,?,?) "
                "ON CONFLICT(step) DO UPDATE SET status=excluded.status, updated_at=excluded.updated_at, note=excluded.note",
                (step, status, utcnow_iso(), note[:300]),
            )

    def step_states(self) -> dict[str, sqlite3.Row]:
        return {r["step"]: r for r in self.conn.execute("SELECT * FROM setup_state")}

    # ------------------------------------------------------------------ meta
    def meta_get(self, key: str, default: str = "") -> str:
        r = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return r["value"] if r else default

    def meta_set(self, key: str, value: str) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO meta (key,value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )
