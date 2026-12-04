"""Configuration: one YAML file per mode (local/server). Secrets and addresses come from .env."""
from __future__ import annotations

import datetime as dt
import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from labdigest.util import env_get, find_repo_root, load_env, register_secrets

_HHMM = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
# Innermost-first: ${NAME} or ${NAME:-default}, where the default holds no "$" or "}".
_INTERP = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}$]*))?\}")

BASE_HTTP_HOSTS = (
    "export.arxiv.org",
    "api.biorxiv.org",
    "eutils.ncbi.nlm.nih.gov",
    "api.openalex.org",
)


MAX_PARALLEL = 32  # a sanity limit, far above what one CPU can use


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class JudgeCfg(_Strict):
    model: str = "Inkling-2-Mini"  # name sent to the endpoint and recorded with every score
    gguf: str = ""  # model file (managed backend only)
    ctx_size: int = 16384  # per parallel request: the server is started with ctx_size * parallel in total
    max_output_tokens: int = 1500  # reasoning tokens count against this
    reasoning_effort: str = "minimal"  # sent as the per-request `reasoning_effort` field
    temperature: float = 0.0
    parallel: int = 1  # papers judged at the same time: that many slots in ONE llama.cpp server (one copy of the model)


class EmbedCfg(_Strict):
    model: str = ""
    gguf: str = ""
    ctx_size: int = 2048


class LlmCfg(_Strict):
    backend: Literal["managed", "external"] = "managed"
    # "auto" looks for bin/llama-server, bin/llama, then llama-server / llama on PATH.
    server_cmd: list[str] | str = "auto"
    host: str = "127.0.0.1"
    port: int = 0  # 0 = pick a free port for every start (managed backend)
    endpoint: str = ""  # external backend: e.g. http://127.0.0.1:8080/v1
    threads: int | str = "auto"
    start_timeout_seconds: int = 300
    request_timeout_seconds: int = 900
    extra_server_args: list[str] = Field(default_factory=list)
    judge: JudgeCfg = Field(default_factory=JudgeCfg)
    embed: EmbedCfg = Field(default_factory=EmbedCfg)


class ResourcesCfg(_Strict):
    # The resource guard exists only for mode: server. In mode: local it is never run.
    enforce: bool = False
    min_ram_gb: float = 50
    min_cpu_cores: float = 5
    cpu_mode: Literal["idle", "total"] = "idle"
    cpu_sample_seconds: float = 10
    min_free_disk_gb: float = 5
    # RAM watchdog (see ramguard.py): ends the run when used memory goes over this many GB. 0 = off.
    max_used_ram_gb: float = Field(100, ge=0)
    ram_scope: Literal["process", "system"] = "process"  # labdigest + its model servers, or the whole machine
    ram_check_seconds: float = Field(5, gt=0)


class RetryCfg(_Strict):
    enabled: bool = False
    interval_minutes: float = 30
    give_up_at: str = "06:00"

    @field_validator("give_up_at")
    @classmethod
    def _hhmm(cls, v: str) -> str:
        if not _HHMM.match(v):
            raise ValueError("expected HH:MM")
        return v


class ScheduleCfg(_Strict):
    time: str = "03:00"


class RunCfg(_Strict):
    time_budget_until: str = "06:30"
    max_papers: int = 5000

    @field_validator("time_budget_until")
    @classmethod
    def _hhmm(cls, v: str) -> str:
        if not _HHMM.match(v):
            raise ValueError("expected HH:MM")
        return v


class FetchCfg(_Strict):
    initial_days: int = 3
    overlap_days: dict[str, int] = Field(
        default_factory=lambda: {"arxiv": 2, "biorxiv": 2, "pubmed": 3, "openalex": 14, "rss": 3}
    )
    biorxiv_servers: list[str] = Field(default_factory=lambda: ["biorxiv"])
    arxiv_page_size: int = 500
    max_total_per_source: int = 30000


class CalibrationCfg(_Strict):
    target_recall: float = 0.90
    min_recall: float = 0.75
    max_items_per_week: int | None = None  # None = no weekly volume cap (the daily email limit, max_per_digest, bounds volume)
    stream_days: int = 14
    negatives_per_positive: int = 3


class SmtpCfg(_Strict):
    host: str = "smtp.gmail.com"
    port: int = 587
    security: Literal["starttls", "ssl"] = "starttls"


class EmailCfg(_Strict):
    smtp: SmtpCfg = Field(default_factory=SmtpCfg)
    from_addr: str = Field("${SMTP_USER}", alias="from")
    admin: str = "${ADMIN_EMAIL:-${OWNER_EMAIL}}"
    heartbeat: Literal["weekly", "off"] = "weekly"
    max_items: int = 40

    @field_validator("heartbeat", mode="before")
    @classmethod
    def _yaml_booleans(cls, v):  # YAML 1.1 reads a bare `off` as False and `on` as True
        return {False: "off", True: "weekly"}.get(v, v) if isinstance(v, bool) else v


class FeedbackCfg(_Strict):
    source: Literal["file", "imap", "maildir"] = "file"
    imap_host: str = "imap.gmail.com"
    imap_port: int = 993
    address: str = "${SMTP_USER}"  # where Useful / Not useful replies are sent
    max_examples: int = 8
    maildir: str = ""
    processed_folder: str = "labdigest-processed"


class PrefilterCfg(_Strict):
    enabled: bool = False
    top_n: int = 150
    min_sim: float = 0.35


class JournalCfg(_Strict):
    pubmed: str = ""  # PubMed journal name, e.g. "Syst Biol"
    openalex: str = ""  # OpenAlex source id, e.g. "S123456"
    rss: str = ""  # feed URL (only when PubMed and OpenAlex both miss the journal)


class PathsCfg(_Strict):
    data_dir: str = "data"
    profiles_dir: str = "profiles"
    models_dir: str = "models"


class Config(_Strict):
    mode: Literal["local", "server"] = "local"
    timezone: str = ""
    paths: PathsCfg = Field(default_factory=PathsCfg)
    llm: LlmCfg = Field(default_factory=LlmCfg)
    resources: ResourcesCfg = Field(default_factory=ResourcesCfg)
    retry: RetryCfg = Field(default_factory=RetryCfg)
    schedule: ScheduleCfg = Field(default_factory=ScheduleCfg)
    run: RunCfg = Field(default_factory=RunCfg)
    fetch: FetchCfg = Field(default_factory=FetchCfg)
    calibration: CalibrationCfg = Field(default_factory=CalibrationCfg)
    email: EmailCfg = Field(default_factory=EmailCfg)
    feedback: FeedbackCfg = Field(default_factory=FeedbackCfg)
    prefilter: PrefilterCfg = Field(default_factory=PrefilterCfg)
    journals: dict[str, JournalCfg] = Field(default_factory=dict)
    journal_groups: dict[str, list[str]] = Field(default_factory=dict)

    # --- runtime-only fields (never read from YAML)
    root: Path = Field(default=Path("."), exclude=True)
    env: dict[str, str] = Field(default_factory=dict, exclude=True, repr=False)
    config_path: Path | None = Field(default=None, exclude=True)

    # ------------------------------------------------------------------ paths
    def resolve(self, rel: str | Path) -> Path:
        p = Path(rel).expanduser()
        return p if p.is_absolute() else (self.root / p)

    @property
    def data_dir(self) -> Path:
        return self.resolve(self.paths.data_dir)

    @property
    def profiles_dir(self) -> Path:
        return self.resolve(self.paths.profiles_dir)

    @property
    def models_dir(self) -> Path:
        return self.resolve(self.paths.models_dir)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "labdigest.db"

    @property
    def outbox_dir(self) -> Path:
        return self.data_dir / "outbox"

    @property
    def inbox_dir(self) -> Path:
        return self.data_dir / "inbox"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def log_dir(self) -> Path:
        return self.data_dir / "logs"

    # ------------------------------------------------------------------ behaviour switches
    @property
    def guards_enforced(self) -> bool:
        """The memory/CPU guard runs only on the server and only when enabled there."""
        return self.mode == "server" and self.resources.enforce

    @property
    def retry_active(self) -> bool:
        return self.guards_enforced and self.retry.enabled

    # ------------------------------------------------------------------ addresses (from .env)
    @property
    def owner_email(self) -> str:
        return env_get(self.env, "OWNER_EMAIL", "") or ""

    @property
    def admin_email(self) -> str:
        return self.email.admin or self.owner_email

    def allowed_recipients(self) -> set[str]:
        """Real email goes only to these addresses: the owner, plus anyone deliberately listed."""
        out = {self.owner_email.lower()} if self.owner_email else set()
        for a in (env_get(self.env, "LABDIGEST_EXTRA_RECIPIENTS", "") or "").split(","):
            if a.strip():
                out.add(a.strip().lower())
        return out

    def allowed_http_hosts(self) -> set[str]:
        from urllib.parse import urlparse

        hosts = set(BASE_HTTP_HOSTS)
        for j in self.journals.values():
            if j.rss:
                h = urlparse(j.rss).hostname
                if h:
                    hosts.add(h)
        return hosts

    # ------------------------------------------------------------------ time
    def tzinfo(self) -> dt.tzinfo:
        if self.timezone:
            try:
                from zoneinfo import ZoneInfo

                return ZoneInfo(self.timezone)
            except Exception:
                pass
        return dt.datetime.now().astimezone().tzinfo or dt.timezone.utc

    def now_local(self) -> dt.datetime:
        return dt.datetime.now(self.tzinfo())

    def problems(self) -> list[str]:
        out: list[str] = []
        if self.llm.backend == "external" and not self.llm.endpoint:
            out.append("llm.backend is external but llm.endpoint is empty")
        if self.llm.backend == "managed" and not self.llm.judge.gguf:
            out.append("llm.judge.gguf is empty (managed backend needs a model file)")
        if self.prefilter.enabled and self.llm.backend == "managed" and not self.llm.embed.gguf:
            out.append("prefilter.enabled is true but llm.embed.gguf is empty")
        if not isinstance(self.llm.judge.parallel, int) or isinstance(self.llm.judge.parallel, bool) \
                or not 1 <= self.llm.judge.parallel <= MAX_PARALLEL:
            out.append(f"llm.judge.parallel must be a whole number from 1 to {MAX_PARALLEL}")
        return out


def _interpolate(obj: Any, env: dict[str, str]) -> Any:
    if isinstance(obj, str):
        for _ in range(3):  # resolves nesting such as ${A:-${B}} from the inside out
            new = _INTERP.sub(lambda m: env.get(m.group(1)) or (m.group(2) if m.group(2) is not None else ""), obj)
            if new == obj:
                break
            obj = new
        return obj
    if isinstance(obj, list):
        return [_interpolate(x, env) for x in obj]
    if isinstance(obj, dict):
        return {k: _interpolate(v, env) for k, v in obj.items()}
    return obj


OVERRIDE_FILE = "settings.override.yaml"


def deep_merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in extra.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def save_override(cfg_root: Path, data_dir: str, patch: dict) -> Path:
    """Merge `patch` into data/settings.override.yaml (created if needed). Used by the setup wizard."""
    path = Path(cfg_root) / data_dir / OVERRIDE_FILE
    cur = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(deep_merge(cur or {}, patch), sort_keys=False), encoding="utf-8")
    return path


def load_config(path: str | Path | None = None, *, root: Path | None = None, env: dict[str, str] | None = None) -> Config:
    root = Path(root) if root else find_repo_root()
    env = env if env is not None else load_env(root)
    chosen = path or env.get("LABDIGEST_CONFIG") or os.environ.get("LABDIGEST_CONFIG") or "config.local.yaml"
    cpath = Path(chosen)
    if not cpath.is_absolute():
        cpath = root / cpath
    if not cpath.exists():
        raise FileNotFoundError(f"config file not found: {cpath}")
    raw = yaml.safe_load(cpath.read_text(encoding="utf-8")) or {}
    # Settings the setup wizard saved (for example the embedding model it downloaded) live in a small overlay
    # file inside data/, so your own hand-written config file is never rewritten.
    ov = root / ((raw.get("paths") or {}).get("data_dir", "data")) / OVERRIDE_FILE
    if ov.exists():
        raw = deep_merge(raw, yaml.safe_load(ov.read_text(encoding="utf-8")) or {})
    # Interpolate the whole tree; defaults such as ${ADMIN_EMAIL:-${OWNER_EMAIL}} resolve inside-out.
    raw = _interpolate(raw, env)
    cfg = Config.model_validate(raw)
    cfg.root = root
    cfg.env = env
    cfg.config_path = cpath
    # Endpoint / model overrides from the environment (still no secrets involved).
    ep = env_get(env, "LABDIGEST_LLM_ENDPOINT")
    if ep:
        cfg.llm.endpoint = ep
        cfg.llm.backend = "external"
    mdl = env_get(env, "LABDIGEST_LLM_MODEL")
    if mdl:
        cfg.llm.judge.model = mdl
    # Fill journals the user resolved with `labdigest resolve-journals`.
    jpath = cfg.data_dir / "journals.json"
    if jpath.exists():
        import json

        try:
            for name, v in json.loads(jpath.read_text(encoding="utf-8")).items():
                cur = cfg.journals.get(name)
                if cur is None:
                    cfg.journals[name] = JournalCfg(**{k: v.get(k, "") for k in ("pubmed", "openalex", "rss")})
                else:
                    cur.pubmed = cur.pubmed or v.get("pubmed", "")
                    cur.openalex = cur.openalex or v.get("openalex", "")
        except (ValueError, TypeError):
            pass
    gpath = cfg.data_dir / "journal_groups.json"  # written by `labdigest suggest-journals --write-group`
    if gpath.exists():
        import json as _json

        try:
            for g, names in _json.loads(gpath.read_text(encoding="utf-8")).items():
                cfg.journal_groups[g] = sorted(set(cfg.journal_groups.get(g, [])) | set(names))
        except (ValueError, TypeError):
            pass
    register_secrets(env)
    return cfg
