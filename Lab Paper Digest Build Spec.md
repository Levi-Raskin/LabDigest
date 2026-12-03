# Lab Paper Digest: Build Spec

Dec 2, 2026 · @Levi

## 1. How to use this spec

You are building `labdigest`, a nightly literature digest that runs entirely on one machine. Read this whole spec before writing code, then build it in the milestones of section 13, in order. After each milestone, run its acceptance tests, show me the results, and wait for my go-ahead. I am not a systems person: I have never created an API key, set up a mailbox for a program or used IMAP, so sections 14 and 15 tell you how to guide me through every step that needs me.

Working rules:

- Ask me the questions below before writing any code.
- Use boring, standard tools: Python 3.11+, `uv`, SQLite, `httpx`, `pydantic`, `PyYAML`, `typer`, `psutil`, `numpy`, `jinja2`, `pytest`, plus the llama.cpp program for models. Add `scikit-learn` and `pypdf` only for bootstrapping. Ask before adding anything else.
- Never hit arXiv, bioRxiv, PubMed or OpenAlex in a loop while developing. Cache raw responses on disk, replay them in tests, and mark live-network tests `@pytest.mark.network` (skipped by default).
- Keep secrets in `.env` only (SMTP, IMAP, API keys, feedback secret). Never put them in config files, logs or emails, and never ask me to paste one into chat.
- If a requirement seems to need something section 2 forbids, stop and ask me.
- Every step that needs me (accounts, keys, mailboxes, downloads, the server) follows section 14: ask me first, walk me through it with the instructions in section 15, then verify it.
- Never ask me to score or label papers. Calibration is automatic (section 8) and email feedback is optional (section 10).
- Write a README covering install, config, every CLI command, and the port-to-server steps.

Ask me first:

1. Laptop operating system, Python version, how much RAM and how much free disk it has.
2. Server distro, whether I have root, how many cores and how much RAM it has, whether it has a GPU, and whether llama.cpp is already installed there. If I do not know, give me the commands to run and tell me what to look for.
3. Whether I accept Inkling-2-Mini (about 17.6 GB) as the model on both machines. Confirm the exact files and sizes with me before any download (section 15.2).
4. Whether I already have a mailbox for the digest account. If not, walk me through creating a dedicated Gmail account (section 15.6). You know the server names and ports, so do not ask me for them.
5. Whether I already have an OpenAlex API key and an NCBI API key. If not, walk me through getting them (sections 15.4 and 15.5).
6. Where digests go: my email address, plus the admin address for failure notices (they can be the same).
7. My timezone and the server's timezone.
8. My ORCID iD, or my full name and institution, so `add-user` can bootstrap my own profile (sections 7 and 15.8). Onboarding always starts from bootstrap.

## 2. Hard constraints

Everything runs on one machine, started by one timer. The project adds no infrastructure. These rules are not negotiable.

- No web server, website, web app, dashboard, webhook or port reachable from the network. The project accepts zero inbound connections. The only socket is the llama.cpp server that labdigest itself starts on `127.0.0.1` for the length of a run (section 8).
- No extra services: no Docker requirement, database server, Redis, queue, hosted vector store or cloud function. State is one SQLite file plus files under `data/`.
- No hosted LLM or embedding API. Every model call goes to a llama.cpp server process that labdigest starts itself on a free loopback port and stops when the run ends (section 8). The model is Inkling-2-Mini on both machines.
- Outbound traffic goes only to these hosts, enforced by an allowlist inside the one shared HTTP client and listed in the README: `export.arxiv.org`, `api.biorxiv.org`, `eutils.ncbi.nlm.nih.gov`, `api.openalex.org`, RSS hosts I list in config, my SMTP server and my IMAP server. Downloads of tools and model files from GitHub, Hugging Face and astral.sh are made only by the setup wizard, only after I confirm (section 14), and never by the nightly run.
- No root. Install with `uv` inside the project directory, keep the llama.cpp program in `bin/` and the model files in `models/`. Schedule with a systemd user timer, with cron as the fallback.
- Feedback travels by email only (section 10).
- The same code runs on the laptop and the server. Only config files differ (section 3).

Non-goals: no GUI, no PDF or full-text processing (titles, abstracts and metadata only), no automatic edits to a profile without my approval, no telemetry, no multi-server support.

## 3. Two-stage plan: local first, then server

Build and verify everything on my laptop (Stage 1), then port the same code to the Linux server (Stage 2). Nothing is rewritten between stages. Only the config file changes.

```text
STAGE 1: LOCAL (laptop)                    STAGE 2: SERVER (Linux)
config.local.yaml                          config.server.yaml
- Inkling-2-Mini through llama.cpp         - the same model and program
- resource gates measured, never block     - resource gates ENFORCED (50 GB RAM, 5 cores)
- email written to data/outbox/            - email sent through SMTP
- feedback read from .eml files            - feedback read from IMAP
- run by hand                              - systemd user timer at 03:00
- my bootstrapped profile plus two         - real profiles, each added with add-user
  fake test profiles
          |                                          ^
          |  smoke-test + calibrate + benchmark      |
          |  pass, I sign off                        |
          +---- copy repo + profiles/ + config ------+
                  setup -> doctor -> smoke-test -> dry run -> enable timer
```

| Setting | Stage 1: local | Stage 2: server |
| --- | --- | --- |
| `mode` | `local` | `server` |
| LLM judge model | Inkling-2-Mini, the quantization I confirm | the same model and quantization |
| `resources.enforce` | `false`: measure and print only | `true`: min 50 GB RAM, 5 cores |
| `retry` | off | on (section 11) |
| `email.transport` | `file`: write to `data/outbox/` | `smtp` |
| `feedback.source` | `file`: read `.eml` from `data/inbox/` | `imap` |
| Scheduler | none, I run commands | systemd user timer |
| Fetching | live, or `--replay` from cache | live |
| Database | `data/labdigest.db`, throwaway | fresh file on the server |

Stage 1 exit criteria. All must hold before porting:

1. `labdigest smoke-test --config config.local.yaml` passes every check.
2. `labdigest calibrate` has run for my profile with no hand-made labels, I have read its report (recall on my own works, projected papers per week), and I accept the threshold it chose.
3. `labdigest benchmark` shows a judge speed that finishes a typical night's papers well before `run.time_budget_until`, and I accept the projected runtime.
4. I have read a dry-run digest and approved its look and content.
5. The feedback round trip works from a `.eml` file.
6. Unit tests prove the resource gates: 49.9 GB RAM fails and 50 GB passes; 4.9 idle cores fails and 5.0 passes.
7. `labdigest setup --list` shows every local step done.

Port steps (Stage 2):

1. Copy the repo, `profiles/` and `config.server.yaml` to the server with the `rsync` command in section 15.9. Do not copy `data/`, `models/`, `bin/` or `.env`.
2. On the server run `uv sync`, then `labdigest setup` to install llama.cpp, download the model files and enter the secrets (section 15.10). Use a second app password for the server.
3. Run `labdigest doctor --config config.server.yaml`.
4. Run `labdigest benchmark --config config.server.yaml`: the server's speed differs from the laptop's.
5. Run `labdigest smoke-test --config config.server.yaml`.
6. Run `labdigest run --dry-run`: a full real run that sends nothing. I review `data/outbox/`.
7. Run `labdigest install-timer`.
8. Watch the first two nights with `labdigest status`.

## 4. Architecture

One Python package, one CLI, one SQLite file. Each stage is its own module and its own CLI command, and each is safe to re-run.

```text
timer
  -> preflight   resource gates, dependency checks, retries      (section 11)
  -> feedback    read new feedback emails                        (section 10)
  -> fetch       arXiv, bioRxiv, PubMed, OpenAlex, RSS           (section 5)
  -> store       SQLite, dedupe by ID and title fingerprint
  -> prefilter   embeddings vs each profile                      (section 8)
  -> judge       local LLM, JSON output, one paper per call      (section 8)
  -> select      threshold, caps, near misses
  -> render      HTML + plain text                               (section 9)
  -> send        SMTP, or write to data/outbox in local mode
```

Design rules:

- Fetch once, score per profile. Papers are stored once. Scores are stored per paper and profile.
- Use overlapping windows. Each source fetches from its last successful end minus an overlap (arXiv 2 days, bioRxiv 2, PubMed 3, OpenAlex 14), and dedupe absorbs the repeats. This survives weekends, missed nights and downtime. On the very first run, fetch only `--initial-days` (default 3).
- Store every score, including rejects, so I can audit what was dropped.
- Never send the same work twice to one profile. Dedupe by DOI, then by a title fingerprint (the lowercase letters and digits of the title plus the first author's surname), so a preprint and its later journal version count as one.
- IDs are `arxiv:<id>`, `doi:<doi>` or `pmid:<n>`. Prefer the DOI when one exists.

Repo layout:

```text
labdigest/
  pyproject.toml  README.md  .env.example
  config.local.yaml  config.server.yaml
  profiles/<name>/profile.yaml  interests.md  [current_research.md]  calibration.json  [reference/]
  src/labdigest/
    cli.py config.py models.py store.py http.py llm.py
    sources/{arxiv,biorxiv,pubmed,openalex,rss}.py
    setup.py bootstrap.py calibrate.py prefilter.py judge.py select.py
    digest.py mailer.py feedback.py preflight.py runner.py deploy.py
  setup_steps/               # wizard instruction text and checks (section 15)
  deploy/alert.py            # stdlib only, no third-party imports
  templates/digest.html.j2  digest.txt.j2
  tests/  tests/fixtures/    # recorded API responses and sample .eml files
  bin/  models/              # gitignored: llama.cpp program and GGUF model files
  data/                      # gitignored: labdigest.db cache/ outbox/ inbox/ logs/ llama.pid
```

Config file (`config.<mode>.yaml`, server values shown; secrets come from `.env`):

```yaml
mode: server                     # local | server
paths: {data_dir: data, profiles_dir: profiles, models_dir: models}
llm:
  backend: llama_cpp_managed     # labdigest starts and stops the server itself (section 8)
  server_cmd: [bin/llama-server] # or [bin/llama, serve]; setup records the one that works (15.1)
  host: 127.0.0.1                # loopback only; a free port is chosen at start
  threads: auto
  start_timeout_seconds: 300
  judge:
    gguf: models/<Inkling-2-Mini GGUF file>   # the quantization chosen in setup (15.2)
    ctx_size: 16384
    max_output_tokens: 1500      # reasoning tokens count against this
    reasoning_effort: minimum    # reasoning cannot be fully disabled (section 8)
    temperature: 0
    parallel: 1
  embed:
    gguf: models/<embedding GGUF file>
    ctx_size: 2048
resources:
  enforce: true
  min_ram_gb: 50
  min_cpu_cores: 5
  cpu_mode: idle                 # idle | total (section 11)
  cpu_sample_seconds: 10
  min_free_disk_gb: 5
retry: {interval_minutes: 30, give_up_at: '06:00'}
schedule: {time: '03:00'}
run: {time_budget_until: '06:30', max_papers: 5000}
fetch: {initial_days: 3}
calibration: {target_recall: 0.90, min_recall: 0.75, max_items_per_week: 25, stream_days: 14, negatives_per_positive: 3}
email:
  transport: smtp                # smtp | file
  smtp: {host: smtp.gmail.com, port: 587, security: starttls}
  from: <lab mailbox address>    # also the SMTP and IMAP login name
  admin: <my address>
  heartbeat: weekly              # weekly | off
feedback: {source: imap, imap_host: imap.gmail.com, imap_port: 993, address: <lab mailbox address>, max_examples: 8}
prefilter: {enabled: true, top_n: 150, min_sim: 0.35}
journal_groups:
  systematics: [Systematic Biology, Evolution, Molecular Biology and Evolution]
```

SQLite tables (create them with simple versioned migrations):

| Table | Holds |
| --- | --- |
| `papers` | id, source, title, abstract, authors, url, doi, pmid, arxiv\_id, journal, categories, published\_at, first\_seen\_at, fingerprint, embedding (BLOB), embed\_model |
| `fetch_log` | source, window\_start, window\_end, ok, n\_papers, ts |
| `scores` | paper\_id, profile, profile\_hash, model, prompt\_version, score, matched\_interest, rationale, evidence, evidence\_ok, strategy, relevant, confidence, created\_at |
| `digests` | id, profile, sent\_at, n\_screened, n\_shown, status, message\_id |
| `digest_items` | digest\_id, rank, paper\_id, kind (`shown` or `near_miss`), token |
| `feedback` | id, profile, paper\_id, rating (+1 or -1), note, source, message\_id (unique), received\_at |
| `runs` | id, started\_at, finished\_at, status, reason, attempts (JSON) |
| `calibration_runs` | id, profile, profile\_hash, model, ran\_at, n\_positives, n\_negatives, prefilter\_recall, recall\_by\_threshold (JSON), weekly\_volume\_by\_threshold (JSON), chosen\_threshold, warnings |
| `setup_state` | step, status (`done`, `skipped` or `pending`), updated\_at, note (never a secret) |

## 5. Data sources

Use titles, abstracts and metadata only. Every request goes through the shared HTTP client: host allowlist, per-host rate limit, retry with backoff, and a disk cache that tests can replay. Send a `User-Agent` that names the tool and my contact email.

**arXiv.** Use the Atom API at `https://export.arxiv.org/api/query`, the host arXiv documents for programmatic use.

- Query `cat:A OR cat:B` for the union of all enabled profiles' categories, sorted by `submittedDate` descending. Page with `start` and `max_results` (at most 2000 per page) until entries are older than the window.
- Hard limits: one request every 3 seconds, one connection at a time, 30,000 results maximum per query. Enforce the 3-second spacing in the client and test it with a fake clock.
- arXiv has returned HTTP 429 to heavy users and has said API keys are coming. Retry 429 and 503 with exponential backoff and honor `Retry-After`. Keep all arXiv calls in `sources/arxiv.py` so adding a key later is a one-line change.
- Metadata is CC0. Put 'Thank you to arXiv for use of its open access interoperability.' in the email footer, as arXiv requests.
- OAI-PMH is arXiv's preferred bulk route, but the API is simpler for a nightly category pull. Do not build OAI-PMH.

**bioRxiv and medRxiv.** Call `https://api.biorxiv.org/details/{server}/{start}/{end}/{cursor}` with dates as `YYYY-MM-DD`. An optional `?category=` filter exists. Loop the cursor until the reported total is reached. Responses include title, abstract, authors, DOI, category, version and date. Keep the latest version per DOI. If a record names a published journal DOI, store it as a link to the journal version. Limit yourself to 1 request per second.

**PubMed (E-utilities).** For biology journals. Use `esearch` then `efetch` (XML) with `db=pubmed`, a term like `'Syst Biol'[Journal]`, and the Entrez date (`datetype=edat`) for the window, so newly indexed papers appear whatever their issue date. Join multi-section abstracts. Send `tool` and `email` parameters. Stay at or below 2.5 requests per second without an NCBI key and 8 with `NCBI_API_KEY` (NCBI's limits are 3 and 10). Keep records without abstracts but mark them `abstract_missing`.

**OpenAlex.** For journals PubMed does not cover (statistics, CS, physics and others). A free API key is required (`OPENALEX_API_KEY`, sent as `api_key`). The free key gives a $1 daily budget, and plain list calls cost about $0.0001, so nightly polling stays far inside it. Do not use search or semantic endpoints in the nightly job; they cost more.

- Query `works` with `filter=primary_location.source.id:<id>|<id>,from_publication_date:<date>` and cursor paging at 100 per page. Use a 14-day overlap, because OpenAlex can index papers late.
- OpenAlex returns abstracts as `abstract_inverted_index` (each word mapped to its positions). Rebuild the text by placing every word at its positions.
- Resolve journal names to source IDs once with `labdigest resolve-journals`, cache them in `data/journals.json`, and print them for me to confirm.

**RSS (optional).** Use `feedparser`, one feed URL per journal in config, only when PubMed and OpenAlex both miss that journal.

**Journals and related journals.** Journals are config, not magic:

```yaml
journals:
  Systematic Biology: {pubmed: Syst Biol}
  Evolution: {pubmed: Evolution}
journal_groups:
  systematics: [Systematic Biology, Evolution, Molecular Biology and Evolution]
```

A profile lists `journals` and `journal_groups`, and the fetcher takes the union. `labdigest suggest-journals --seed 'Systematic Biology'` asks the local LLM for about eight related journals, drops any it cannot resolve in PubMed or OpenAlex (this guards against invented names), prints a table with works per year, and writes nothing until I approve with `--write-group <name>`.

## 6. Profiles and the interests document

A profile is one person: an email address, an interests document and settings. Build for many profiles from day one, even though only mine is enabled at first.

`profiles/<name>/profile.yaml`:

```yaml
name: me
email: <recipient address>
enabled: true
cadence: daily                  # daily | weekdays | weekly
threshold: auto                 # auto = set by calibrate (section 8), or a number 0-10
max_per_digest: 12
near_miss: {enabled: true, count: 8, min_score: 5}
literatures:
  - id: popgen                  # must match a 'Literature: popgen' heading
    title: Population genetics methods
    arxiv_categories: [q-bio.PE, stat.ME]
    biorxiv_categories: [evolutionary_biology, genomics]
    journals: [Genetics]
    journal_groups: [systematics]
    watch_keywords: [polymorphism, coalescent]   # prefilter safety net only
    threshold: 7                # optional per-literature override (a number)
    max_per_digest: 5
```

`profiles/<name>/interests.md` is plain markdown. Bootstrap writes its first draft (section 7), and I can edit it by hand at any time. It has one section per literature, so a few very different fields stay separate:

```markdown
# About me
(One paragraph: who I am and how I read.)

# Literature: popgen
## What I work on
## Flag these
## Do not flag, even if keywords match
## Papers I would have wanted to see
- <title>: <why it mattered>
## Watch list
authors, taxa, methods, datasets
```

An optional `current_research.md` holds current projects and open questions. The judge prompt includes `interests.md` and `current_research.md` in full. Warn if the two together exceed about 6,000 tokens.

`labdigest profile validate` checks four things: every literature id has a heading and every heading has a literature; arXiv and bioRxiv categories exist in lists shipped in the repo; journals resolve; enabled profiles have an email address.

`profile_hash` is a SHA-256 over `interests.md`, `current_research.md`, the scoring fields of `profile.yaml`, the prompt version and the judge model. Scores are stored per hash. Editing a profile never re-scores old papers by itself; `labdigest rescore --days N` does that on request.

## 7. Profile bootstrapping

**Onboarding starts here.** `labdigest add-user --name '<Full Name>' --email <address> [--orcid <id>]` is the only way to add a person, and I use it for myself first. It creates the profile folder (disabled), runs the bootstrap below as a guided conversation (section 14: it asks for the ORCID, explains what that is and how to find it, then shows the matched author for me to confirm), presents the drafts for review, runs `calibrate` (section 8) and `preview`, and runs `profile enable` only after I say yes. Nobody writes an `interests.md` from scratch, and nobody scores papers by hand.

`labdigest bootstrap` drafts a profile from a person's own publications and documents. It only ever writes drafts. A human reviews and accepts them.

Inputs (any combination):

- `--orcid <id>` or `--openalex-author <id>`: preferred, because they are unambiguous.
- `--name '<Full Name>' --institution '<name>'`: searches OpenAlex authors and prints candidates (name, institution, works count, top topics, ORCID). Never continue without my pick: `--pick <n>`, or the interactive prompt in `add-user`. This confirms who the person is; it is not rating papers.
- `--dois <file>` or `--bib <file>`: a list of key papers.
- `--docs <paths>`: reference documents such as a research statement, grant abstract or notes on current projects (`.md`, `.txt`, `.pdf`).
- `--notes '<text>'`, `--since-year <yyyy>` (default: ten years back), `--max-works <n>` (default 80), `--literatures <n>` (default: choose 2 to 5), `--email <address>`.

Steps. Each one leaves inspectable files in `profiles/<name>/.bootstrap/`:

1. Collect works from OpenAlex (author works, or batch DOI lookups at up to 100 DOIs per call), rebuild abstracts, and weight recent works more. Works without abstracts are listed but not clustered.
2. Embed title plus abstract with the local embedding model and cluster with k-means. Pick k by silhouette score within the allowed range unless `--literatures` is given.
3. For each cluster, take the five most central works as exemplars, count the venues it publishes in, and collect its frequent terms (TF-IDF) for the watch list.
4. Ask the local LLM to draft each literature section in the `interests.md` template, using only the supplied works and documents. Anything the model had to guess goes under the label '(guess: confirm or delete)', and the 'Do not flag' list is always marked that way. Exemplar titles become 'Papers I would have wanted to see'.
5. Propose categories and journals. The LLM may suggest arXiv and bioRxiv categories only from the shipped valid lists; reject anything else. Resolve the cluster's top venues to PubMed or OpenAlex sources and propose journal groups.
6. Set aside calibration material in `.bootstrap/calibration.json` (section 8): the person's works that are not exemplars, and the works their own papers cite (OpenAlex `referenced_works`, looked up in batches, abstracts only). This material is never used to draft `interests.md`.
7. Write `interests.draft.md` and `profile.draft.yaml`. Never overwrite live files. If live files exist, show a diff.
8. Print a review checklist. `labdigest bootstrap --profile <name> --accept` backs up any live files with a timestamp and promotes the drafts. The profile stays `enabled: false` until I run `labdigest profile enable <name>`; `add-user` asks me at that point, after `calibrate` and `preview`.

Before enabling, `labdigest calibrate --profile <name>` sets the threshold (section 8), and `labdigest preview --profile <name> --days 7` runs the profile over the last week of papers (from cache) and writes the digest that person would have received into `data/outbox/`.

Rules: use only public bibliographic metadata and the documents I pass in. Every model call is local. `bootstrap` and `preview` never send email.

## 8. Triage: prefilter and local LLM judge

Two steps keep nightly runtime small without hiding good papers. Every default below is a starting point that `labdigest calibrate` (below) checks and tunes without any hand-made labels.

**Prefilter (cheap).** Embed each new paper (title plus abstract) once with the local embedding model and store the vector in `papers.embedding` (float32 bytes, with `embed_model`; re-embed if the model changes). For each literature, build query vectors from its 'What I work on' and 'Flag these' text, each 'Papers I would have wanted to see' entry, and the papers I marked useful (section 10). A paper is a candidate when its best cosine similarity is at least `prefilter.min_sim`, or it is in the top `prefilter.top_n` for that profile (default 150 per night), or it contains a `watch_keywords` term. A keyword hit only guarantees the judge sees the paper; it never puts the paper in a digest. Use numpy for similarity and no vector database. `prefilter.enabled: false` sends everything to the judge, which is fine for low volume.

**Judge (accurate).** One paper per call.

- Message order: system rules, then a stable prefix (`interests.md`, `current_research.md`, feedback examples), then the paper (title, first three authors, source or journal, date, abstract). Keep the prefix first so the server can reuse its cached prefix.
- Rules in the system prompt: judge only from the title and abstract; invent nothing; 'relevant' means a researcher with these interests would want to read the paper, not keyword overlap; obey 'Do not flag'; if the abstract is missing, say so and lower confidence; `matched_interest` must be one of the literature ids or `none`; the `evidence` phrase must be copied exactly from the title or abstract.
- Scale: 9 to 10 must-read, 7 to 8 relevant, 5 to 6 tangential, 0 to 4 not relevant.
- Output: call the server's OpenAI-compatible `/v1/chat/completions` endpoint with `response_format` set to a JSON schema, and validate with pydantic. Fields in this order: `rationale` (one or two sentences naming the specific connection), `evidence` (a phrase of at most 15 words copied from the title or abstract), `matched_interest`, `score` (integer 0 to 10), `relevant` (bool), `confidence` (`low`, `medium` or `high`). Putting the rationale first improves calibration. Code checks that `evidence` appears in the title or abstract after normalizing case and whitespace.
- Settings: temperature 0, one request at a time (`llm.judge.parallel: 1`). Inkling-2-Mini always reasons before it answers, and the reasoning cannot be fully turned off. So set `reasoning_effort` to the lowest level the installed server accepts, cap `max_output_tokens` (reasoning tokens count against it), and read the answer only from the final message content, never from the reasoning text. Record the model file name, prompt version and strategy with every score.
- JSON strategies, tried in this order on each call: (1) the schema-constrained `response_format`; (2) the same request with the schema written into the prompt and the instruction 'reply with the JSON object only'; (3) the last complete JSON object found in the returned text. Start the next paper with the strategy that worked, and store it in `scores.strategy`. If all three fail, the output is invalid.
- On invalid output (bad JSON, or `evidence` not found in the paper), retry once with a short correction message. If it fails again, store a failure row and continue. A paper whose evidence cannot be verified is never shown.
- The model is known to invent details, which is why the abstract-only rule and the evidence check exist. Never relax them to gain speed.

**LLM server (managed by labdigest).** The run starts the llama.cpp server itself, using `llm.server_cmd`, the model file from `models/`, `--host 127.0.0.1`, a free port it picks, `llm.judge.ctx_size` and `llm.threads`, and waits up to `llm.start_timeout_seconds` for the server's health check to answer. Inside a run: start the embedding server (the small embedding model, in embedding mode), embed the new papers, stop it; then start the judge server, judge, and stop it. Always stop the server when the run ends, including on any exception, and record its process id in `data/llama.pid` so the next start can kill a leftover process. Never download models or use auto-download options at run time: the only model files are the ones in `models/`. Nothing stays in memory after a run. Check every flag name against the installed server's `--help` before using it.

**Selection.** Show papers with a score at least the threshold, highest first, within the per-literature and overall caps. The near-miss list holds the top papers scoring from `near_miss.min_score` up to threshold minus one. Zero shown papers is a valid result and sends no email.

**Time budget.** Stop judging at `run.time_budget_until`. Mark the remainder `pending` and score them first on the next run, oldest first, dropping anything older than 7 days.

**Automatic calibration (no hand labels).** `labdigest calibrate --profile <name>` chooses the threshold and checks the prefilter using proxy labels built from material the person already has. Nobody labels anything. It uses three sets:

- Positives: the person's own works that bootstrap held back as non-exemplars, and the works their papers cite (`.bootstrap/calibration.json`). Report the two groups separately, because cited works are weaker positives: a paper can cite things outside the person's current interests.
- Distant negatives: cached papers from arXiv and bioRxiv categories unrelated to every literature in the profile, about `calibration.negatives_per_positive` per positive. These are easy negatives. They show that the judge rejects the obviously irrelevant, not that its precision is good.
- The real stream: the last `calibration.stream_days` of papers already fetched, used to project how many papers a week each threshold would show.

Run the prefilter and the judge on all three sets with the real prompt, then:

1. Prefilter: report the share of positives that the prefilter passes to the judge. The target is at least 0.98. If it is lower, loosen `prefilter.min_sim` and raise `prefilter.top_n` for this profile and repeat.
2. Threshold: take the highest value from 5 to 9 at which at least `calibration.target_recall` (default 0.90) of own-work positives score at or above it. If the projected weekly volume at that value exceeds `calibration.max_items_per_week`, raise it one step at a time until the volume fits, but never to a value where recall on own works falls below `calibration.min_recall` (default 0.75). If no value satisfies both, keep the target-recall value and warn that the profile is broad, with the expected number of items per week.
3. Write the result to `profiles/<name>/calibration.json` and the `calibration_runs` table. With `threshold: auto`, every mention of 'the threshold' in this spec means this value. Before the first calibration, `auto` means 7.
4. Print a plain-language report: recall on own works and on cited works, the projected papers per week at each threshold, and the five highest-scoring stream papers and the five lowest-scoring positives with their rationales. These are for me to read, not to rate.

These are proxy labels. They measure whether the judge recognizes work the person has already done and ignores obviously unrelated papers. They do not prove that tomorrow's papers will be useful, and the report must say so. The optional feedback in section 10 refines this over time: `feedback report` shows what a different threshold would have changed. Re-run `calibrate` after editing `interests.md` or changing the model. The weekly heartbeat warns when a profile's `profile_hash` differs from the one in its latest calibration, and never recalibrates by itself.

**Benchmark.** `labdigest benchmark` runs 20 recent papers through the judge with each JSON strategy and prints tokens per second, seconds per paper, the share of valid answers per strategy, how often evidence verification fails, and the projected judge time for a night of the current stream volume. Use it in Stage 1 to choose the quantization and to set `ctx_size` and `max_output_tokens`, and again on the server, where the speed will differ.

## 9. Digest email

Send one email per profile per run, and only when there is something to show.

- Subject: `Paper digest {YYYY-MM-DD}: {n} papers`.
- Build HTML plus a plain-text alternative from Jinja templates. Group by literature title, highest score first. Each item shows its item number, a linked title (DOI link when available), the first three authors plus 'et al.', the source or journal and date, a one-to-two sentence 'Why this matters to you' taken from the judge's rationale, the score, and the two feedback links (section 10).
- After the main list, add a 'Near misses' section of up to `near_miss.count` items: titles and links only, with the same feedback links. It is collapsed in HTML and a plain list in text.
- Footer: 'Screened N papers; showing M; K near misses', the arXiv acknowledgment, and one line on how to reply with feedback, including the words `PAUSE` and `RESUME`.
- Cap an email at 40 items.
- Save every rendered digest to `data/outbox/<date>-<profile>.html` and `.eml`, whether or not it is sent. In local mode those files are the only output.
- Send nothing on an empty day. Once a week (`email.heartbeat: weekly`) send me, as admin, a short summary: runs and failures, papers screened, digests sent, feedback received, and any source fetches or IMAP polls that failed.
- Never put credentials, file paths or hostnames in a digest.

## 10. Feedback loop using only email

Feedback is optional. Nothing waits for it and no one is asked to score papers; the links are there for when a reader feels like using them. It must not need a site, an endpoint or any new service. It arrives as ordinary email in the lab mailbox the server can already read, and the nightly run ingests it.

How a reader gives feedback (support all three):

1. **One-click drafts.** Every item, including near misses, carries two `mailto:` links to `feedback.address`: Useful and Not useful. Each opens a draft with the subject `LD <token> +` or `LD <token> -` and a body that says 'Optional comment below this line'. The reader presses Send. Say in the footer that Send is the second click.
2. **Reply with item numbers.** The reader replies to the digest and writes lines such as `3 +`, `5 -` or `7 - too methods-heavy`. This works in mail clients that strip `mailto:` links. The parser finds the digest from the token in the subject, the `X-Labdigest-Digest` header, or the token printed in the footer.
3. **Commands.** `PAUSE` or `RESUME` on a line of its own sets `a paused flag on the profile in the database (never edit profile.yaml)`.

For near misses, Useful means 'this should have been shown'.

**Tokens.** `<digest id in base36>-<item number>-<6 hex characters of HMAC-SHA256>`. The HMAC covers digest id, item number and profile, keyed with `FEEDBACK_SECRET` from `.env`. Ignore and log feedback with a bad HMAC. Accept feedback only when the From address matches the profile's `email` or a listed alias. That filters noise; it is not strong authentication, which is acceptable inside a lab.

**Ingesting.**

- At the start of every nightly run, before judging, `feedback.poll()` connects with `imaplib` over TLS, searches unread messages whose subject or body carries a token, stores one `feedback` row per item (unique by Message-ID, so re-polling is safe), and moves processed messages to a folder named `labdigest-processed`. Leave unrecognized mail untouched.
- An IMAP failure is logged and noted in the admin heartbeat. It never blocks the digest.
- `feedback.source` can also be `file` (read `.eml` files from `data/inbox/`, used in Stage 1) or `maildir` (read a local Maildir with the stdlib `mailbox` module; optional).
- `labdigest feedback simulate --digest last --item 3 --rating +` writes a realistic `.eml` into `data/inbox/` for testing. `labdigest feedback add --profile <name> --paper <id> --rating +1 --note '...'` records feedback straight from a terminal.

**How feedback is used.**

1. Judge prompt: add up to `feedback.max_examples` of each kind (most recent first, balanced across literatures) as a 'Papers I marked' block with the title, the first 300 characters of the abstract, and my note.
2. Prefilter: papers marked useful become extra query vectors for their literature.
3. Resurfacing: a paper marked Not useful never appears again, including a later version.
4. `labdigest feedback report --profile <name> --days 60` prints, per literature, items shown, the share marked useful, near misses marked useful, and the score distribution of useful versus not useful items. It states what a lower or higher threshold would have changed, for example 'threshold 6 would have added 5 papers you marked useful and 3 you marked not useful'.
5. `labdigest suggest-edits --profile <name>` needs at least 20 feedback items. The local LLM reads `interests.md`, the marked papers and the notes, and writes proposed changes as a diff to `interests.suggested.md`. Never apply them automatically. I review and merge by hand.

Feedback is stored only in the local database.

## 11. Scheduling, resource gates, retries and failure email

A run starts only when the machine has the capacity I set. If it does not, the run waits, tries again later, and emails me the reason if it never gets going.

**Resource gates.** Run them first, on every run. In server mode they block the run. In local mode (`resources.enforce: false`) they are measured and printed but never block.

| Gate | Rule | How to measure |
| --- | --- | --- |
| RAM | Available RAM at least `min_ram_gb` (default 50) | `psutil.virtual_memory().available`. On Linux this is MemAvailable, which counts reclaimable cache. In a container or cgroup, also read the cgroup limit and usage and use the smaller number. |
| CPU | At least `min_cpu_cores` (default 5) available cores | Sample `psutil.cpu_percent(percpu=True)` over `cpu_sample_seconds` (default 10). Idle cores = the sum of (1 minus busy fraction) over all cores. Cap that by the cores this process may use (`os.sched_getaffinity` and any cgroup CPU quota). Compare the floor of the result with the minimum. |

Define 1 GB as 1024^3 bytes and use 'GB' with that meaning in every message. By 'available cores' I mean idle capacity right now, not installed cores. `resources.cpu_mode: total` switches the gate to installed cores in case I want that. Log the one-minute load average beside each CPU reading.

**Dependency checks.** These also fail the preflight: the llama.cpp program exists and starts (`llm.server_cmd`), the judge and embedding GGUF files exist in `models/` with the sizes recorded at setup (reason `model file missing`), and `data/` is writable with at least `min_free_disk_gb` free. The preflight does not load the model. The run starts the server (section 8), and a server that fails to start within `llm.start_timeout_seconds` counts as a failed attempt and is retried like any other check. Individual source outages do not fail the preflight; sources fail one at a time (below).

**Retry.** If any check fails, record the reason and the measured values, sleep `retry.interval_minutes` (default 30), and check again. Always make at least one retry. Keep retrying until the clock passes `retry.give_up_at` (default 06:00 local time). This is a plain sleep loop inside `labdigest run`, with no extra timers or services. After the last failed check, send the failure email and exit non-zero.

**After the run starts.**

- A source that fails is logged and skipped; the overlapping window recovers its papers the next night. If every source fails, treat the run as failed.
- Retry an LLM call twice. If the llama.cpp server exits during the run, restart it once and continue; if it dies again, fail the run and send the failure email at once. Do not restart the whole run.
- Stop judging at `run.time_budget_until` (section 8).
- Take a file lock on `data/run.lock`. If it is already held, log that and exit 0.
- When the run ends, or on any exception, stop the llama.cpp server and wait for the process to exit so its memory is released. At the next start, kill any server process left behind by a crash (its id is in `data/llama.pid`).

**Failure email.** Send it to the admin address. Subject: `Paper digest FAILED {date}: {short reason}`, with reasons such as `insufficient RAM`, `insufficient CPU`, `LLM server failed to start`, `all sources failed` or `unhandled error`. The body states:

- the reason in plain words with numbers, for example 'Available RAM was 31.2 GB; 50 GB required';
- every attempt with its timestamp and its measured RAM, idle cores and load average;
- the last 40 log lines, the host name and the config file used;
- what happens next: the next scheduled run time, and that the overlapping fetch window will catch up the missed papers.

Send it with stdlib `smtplib` only, through a code path that imports nothing third-party, so it still works when the rest is broken. If SMTP fails, write `data/ALERT-<timestamp>.txt` and exit non-zero. Record every run in the `runs` table.

**Last-resort alert.** The systemd service has `OnFailure=labdigest-alert.service`, which runs `deploy/alert.py`: a standalone stdlib script that reads SMTP settings from `.env` and emails 'systemd unit failed' with the last journal lines. This covers a broken Python environment.

**Scheduling.** `labdigest install-timer` writes user units to `~/.config/systemd/user/`:

- `labdigest.timer`: `OnCalendar=*-*-* 03:00:00` (from `schedule.time`) and `Persistent=true`, so a missed night runs when the server returns.
- `labdigest.service`: `WorkingDirectory=<repo>`, `EnvironmentFile=<repo>/.env`, `Nice=19`, `IOSchedulingClass=idle`, `TimeoutStartSec=5h` (long enough for the retry loop), `OnFailure=labdigest-alert.service`.
- It prints `systemctl --user enable --now labdigest.timer`, a reminder to run `loginctl enable-linger $USER` so the timer fires while I am logged out, and a cron fallback line: `0 3 * * * cd <repo> && flock -n data/run.lock uv run labdigest run >> data/logs/cron.log 2>&1`.
- The timer's time is in the server's local timezone. `doctor` prints the timezone and warns if the server is on UTC while my profile timezone differs.
- Logs go to `data/logs/labdigest.log` through `RotatingFileHandler`, and to stdout for journald.

## 12. CLI reference

One console script, `labdigest`, built with `typer`. Every command accepts `--config <path>` (default: `$LABDIGEST_CONFIG`, else `config.local.yaml`) and `--verbose`.

| Command | What it does |
| --- | --- |
| `setup [--only STEP] [--list] [--show STEP]` | The guided setup wizard (sections 14 and 15). |
| `doctor [--only ITEM]` | Checks Python, the llama.cpp program and model files (with a test load), SMTP login, IMAP login, OpenAlex and PubMed access, resource gates (measured), timezone, disk and write access. Prints PASS or FAIL per item, with the likely fix and the `setup` step that repairs it. Items: `python`, `llama`, `judge-model`, `embed-model`, `smtp`, `imap`, `feedback`, `openalex`, `pubmed`, `gates`, `disk`, `timezone`. |
| `preflight` | Runs only the gates and dependency checks. Exit 0 or 1, with measured values. |
| `smoke-test` | Tiny end-to-end run (milestone M8) with a PASS/FAIL checklist. |
| `benchmark` | Time the judge and the embedder on recent papers: tokens per second, seconds per paper, valid-answer rate per JSON strategy, projected nightly time (section 8). |
| `run [--profile N] [--dry-run] [--since DATE] [--replay] [--no-retry] [--skip-gates]` | The full nightly pipeline. `--skip-gates` is for manual debugging only; the timer never uses it. |
| `fetch [--source S] [--since DATE]` | Fetch and store papers only. |
| `judge [--profile N] [--days N]` | Prefilter and judge stored papers. |
| `digest [--profile N] [--send]` | Render from stored scores; write to `data/outbox/`, send only with `--send`. |
| `add-user --name N --email E [--orcid ID]` | Onboard a person: bootstrap, review drafts, calibrate, preview, enable (section 7). |
| `bootstrap ...` | Draft a profile from publications and documents (section 7). |
| `calibrate --profile N` | Choose the threshold and check the prefilter automatically, with no hand labels (section 8). |
| `preview --profile N --days 7` | Sample digest for a draft or live profile; never sends. |
| `profile list / validate / enable / disable N` | Manage profiles. |
| `resolve-journals` | Resolve journal names to PubMed names and OpenAlex source IDs. |
| `suggest-journals --seed J [--write-group G]` | Propose related journals; write only on approval. |
| `rescore --profile N --days N` | Re-score recent papers under the current profile hash. |
| `feedback poll / simulate / add / report` | Ingest, test, record and summarize feedback (section 10). |
| `suggest-edits --profile N` | Propose `interests.md` changes from feedback, as a diff. |
| `status [-n 10]` | Last runs, last fetch per source, pending papers, feedback counts, and any setup steps not yet done. |
| `install-timer [--print-only]` / `uninstall-timer` | Manage the systemd user units; print the cron fallback. |
| `alert --reason TEXT` | Send a failure email by hand (the same code path as section 11). |

## 13. Milestones and acceptance tests

Build in this order. Stop after each milestone, run its acceptance tests, show me the output, and wait for my go-ahead.

**Stage 1: local (laptop)**

1. **M0, setup and model runtime.** A bare `uv` project with the `labdigest setup` wizard (step records in `setup_steps/`, the `setup_state` table, hidden-prompt secret entry into a mode-600 `.env`, `--list`, `--show` and `--only`), then the steps `llama-cpp`, `judge-model` and `embed-model`, the managed start and stop of the llama.cpp server in `llm.py`, and `benchmark`. Walk me through every step (section 14). Accept: setup completes those three steps with me; the managed server starts on `127.0.0.1`, answers one schema-constrained judge request about a sample paper, and stops with no process left behind; `benchmark` prints tokens per second and the success rate of each JSON strategy; re-running `setup` skips finished steps; a secret I enter never appears in logs, shell history or `git status`. If this laptop cannot run Inkling-2-Mini at a usable speed, stop and tell me. Do not switch to another model without asking.
2. **M1, skeleton.** Config loader with validation, SQLite store with migrations, the shared HTTP client (allowlist, per-host rate limit, backoff, disk cache and replay), the `Paper` model. Accept: `pytest` is green; `labdigest doctor` prints a checklist; a test shows the client refuses a host that is not on the allowlist.
3. **M2, sources.** bioRxiv, arXiv, PubMed, OpenAlex (with abstract reconstruction), optional RSS, and windowed fetching with overlap and dedupe. I create the OpenAlex key (and the optional NCBI key) here, with your walk-through. Accept, using recorded fixtures: `fetch` stores N papers and a second `fetch` stores none; a preprint and its journal version dedupe to one; a fake-clock test proves at least 3.0 seconds between arXiv calls.
4. **M3, profiles and judge.** Profile loader and `profile validate`, the judge on the managed llama.cpp client (schema-constrained output, the fallback strategies and evidence verification from section 8), selection, scores stored. Accept: on 100 saved papers every judge call yields valid JSON by some strategy; the invalid-output path retries once and records a failure row; a made-up `evidence` quote is rejected; a fixture produces the expected shown and near-miss sets; an empty result produces no digest.
5. **M4, embeddings and prefilter.** Embeddings from the local embedding model, stored with `embed_model`, and the prefilter. Accept: on fixtures the prefilter keeps papers by similarity, top-N and `watch_keywords` as section 8 describes; changing the embedding model triggers re-embedding; `prefilter.enabled: false` sends everything to the judge.
6. **M5, digest and feedback.** HTML and text rendering, `data/outbox/` files, tokens with HMAC, `mailto:` links, the reply parser, the `file` and `maildir` sources, `feedback simulate / add / report`, and feedback in the prompt and prefilter. Accept: render a digest, simulate replies `3 +` and `5 -`, and see two `feedback` rows; the next judge prompt contains those examples (a test inspects it); a forged HMAC, a wrong From address and a duplicate Message-ID are each ignored.
7. **M6, bootstrap, onboarding and calibration.** `bootstrap`, `add-user`, `calibrate`, `preview` and `suggest-edits`. Accept, using recorded OpenAlex fixtures for a fake author: the drafts pass `profile validate`; `--accept` backs up and promotes them; the profile stays disabled until `profile enable`; no command in this milestone sends email; an ambiguous name search refuses to continue without my pick; `add-user` runs from name to enabled profile with no hand-made label file; `calibrate` builds its positives and negatives from the fixtures, reports prefilter recall on the positives (at least 0.98), picks the threshold that the rules in section 8 give on synthetic scores (including the volume-cap case), and writes `calibration.json`. Then, walked through step by step (section 14), I run `add-user` for myself with my ORCID, read the drafts, the calibration report and a preview digest, and decide whether to enable my profile.
8. **M7, gates, retry and alerts.** Preflight, retry loop, failure email, lock file and `deploy/alert.py`. Accept, with mocked `psutil` and a fake clock: 49.9 GB RAM fails and 50.0 GB passes; 4.9 idle cores fails and 5.0 passes; a first failed check followed by a pass lets the run proceed; checks that fail until `give_up_at` send exactly one failure email naming the reason and listing every attempt's measured values; a missing model file fails the preflight with reason `model file missing`; an SMTP failure writes an `ALERT-<timestamp>.txt` file; a second concurrent run exits on the lock; a simulated crash mid-run leaves no llama.cpp process behind, and the next start kills a stale one.
9. **M8, smoke test and README.** Accept: on my laptop, `labdigest smoke-test --config config.local.yaml` passes. It runs the preflight (report only), a tiny live fetch (bioRxiv for the last 2 days and one arXiv category, capped at 20 papers), judges 5 papers, renders a digest into `data/outbox/`, and completes a simulated feedback round trip. The README includes a setup chapter generated from `setup_steps/`. This is the Stage 1 sign-off.

**Stage 2: server**

1. **S1, port.** Follow the port steps in section 3 and walk me through the server steps in section 15 (access, install, secrets). Accept: `doctor`, `benchmark` and `smoke-test` all pass with `config.server.yaml`.
2. **S2, real mail.** Walk me through creating the lab mailbox and its app password (section 15.6), then send a test digest to me over SMTP. I click a Useful link and send the draft. Accept: the next `feedback poll` ingests it.
3. **S3, scheduling and gates.** Run `install-timer` and `loginctl enable-linger`, then start the service once by hand. Next set `min_ram_gb: 9999` temporarily. Accept: the run waits, retries after the interval, and then emails me a failure notice that names RAM with the measured numbers. Restore the setting.
4. **S4, first nights.** Watch two nights with `status` and the weekly heartbeat. Then add each lab member one at a time with `add-user` (section 7): bootstrap, review, calibrate, `preview`, and `profile enable` once I agree.

Definition of done: both stages pass their acceptance tests, the README matches the code, `labdigest setup --list` shows every step done on both machines, nothing in the project listens on a port reachable from the network or runs as an extra service (the llama.cpp server on `127.0.0.1` during a run is the only socket), no non-allowlisted host appears in the nightly run, and I never had to label a paper or paste a secret into chat.

## 14. Guided setup: ask me, then walk me through

I have not created API keys, set up a mailbox for a program, used IMAP, installed llama.cpp or scheduled a job on a Linux server before. Treat every step that needs a human as a guided task. This section binds you, the coding agent, while we build, and it binds the `labdigest setup` wizard in the finished program.

**The protocol for every human step.** Never skip a part.

1. **Ask.** Say in one sentence what is needed and why, how long it takes, and whether it costs anything. Then ask whether I want to do it now. Never start a task that needs me without asking first.
2. **Walk me through.** Give numbered, click-by-click instructions from section 15, a short batch at a time, written for someone who has never done it. Name the exact buttons, menus and web addresses, say what I should see after each step, and define any jargon the first time you use it. Check each instruction against the provider's current documentation before showing it, and tell me when what you give me no longer matches reality.
3. **Collect safely.** Never ask me to paste a password, API key or app password into the chat. Secrets go in through a hidden prompt in `labdigest setup`, or I open `.env` in my own editor, and they end up in `.env` with file mode 600. If I paste a secret into chat anyway, say so, tell me to revoke and recreate it, and do not repeat it.
4. **Verify.** Run the matching check yourself (for example `labdigest doctor --only imap`) and show PASS or FAIL in plain words.
5. **Recover.** On a FAIL, name the two or three most likely causes in order, tell me exactly what to check, and ask me to describe what I see on screen. Never guess silently or move on.
6. **Confirm and record.** Say what is now done and what comes next, and record the step as done in the `setup_state` table so it is never asked again.

If I say 'skip' or 'later', carry on with whatever does not depend on that step and remind me once at the next natural point.

**The `labdigest setup` wizard.** Build the framework in milestone M0 and add each step in the milestone that first needs it.

- `labdigest setup` walks through every step not yet done, in order. `--only <step>` runs one step, `--list` shows every step with its status, and `--show <step>` prints just its instructions.
- Each step is a small record: id, the milestone that first needs it, why it is needed, an 'ask' text, numbered instructions (the section 15 text), what to collect, a verification function, and a troubleshooting list. Keep all instruction text in one `setup_steps/` data folder so it is easy to correct when a website changes.
- It pauses after each group of instructions for me to press Enter, accepts `back`, `skip` and `quit`, and saves progress after every step. Re-running is always safe.
- Secrets are read with `getpass`, written to `.env` (created with mode 600), and never printed, logged or stored in the database.
- When the wizard could do something for me, such as run an install command, it first shows the command, explains it in one sentence, and runs it only after I confirm. Ask before any large download and state its size.
- Every error message, failure email and digest footer that points to a fix names the `labdigest setup --only <step>` command to run.

**Steps that need me.** Section 15 holds the instructions for each.

| Id | First needed | What I do | Verified by |
| --- | --- | --- | --- |
| `llama-cpp` | M0 | Install llama.cpp (latest release, section 15.1) | its version or help output, then a test load |
| `judge-model` | M0 | Download the Inkling-2-Mini GGUF (about 17.6 GB for the 4-bit file) | file size and a one-paper judge test |
| `embed-model` | M0 | Download the embedding model the agent picks | one test embedding |
| `openalex-key` | M2 | Create a free OpenAlex account and key | `doctor --only openalex` |
| `ncbi-key` | M2 (optional) | Create a free NCBI key | `doctor --only pubmed` |
| `first-user` | M6 | Run `add-user` for myself with my ORCID | preview digest in `data/outbox/` |
| `mail-account` | S2 | Create a dedicated Gmail account, turn on 2-Step Verification, create an app password | SMTP login test |
| `mail-test` | S2 | Receive a test digest and click Useful | IMAP read of my reply |
| `server-access` | S1 | Log in over SSH and copy the project | `doctor` on the server |
| `server-install` | S1 | Repeat `llama-cpp`, `judge-model` and `embed-model` on the server | `smoke-test` on the server |
| `timer` | S3 | Turn on the nightly timer and `enable-linger` | `status` after a forced run |

## 15. Human-step playbook

These are the instructions behind the wizard steps in section 14. Store them as data in `setup_steps/`, show them a few lines at a time, and say each action in plain words. Checked against the providers' own pages on 2026-12-02: OpenAlex authentication, the NCBI API key article, Google's app password, 2-Step Verification and Gmail IMAP articles, the Hugging Face CLI guide, the `ggml-org/Inkling-2-Mini-GGUF` model card, and the llama.cpp install and server docs. **Not re-checked, so verify before showing them:** ORCID, NCBI account registration, Google account sign-up, SSH and systemd details, the `uv` installer. If a live page no longer matches, tell me, use what the page says now, and update `setup_steps/`.

### 15.1 llama.cpp (`llama-cpp`)

**Ask:** 'llama.cpp is the free program that runs the AI model on this computer. Installing it takes about five minutes and costs nothing. Want to do it now? Which system is this: Mac, Windows or Linux?'

**Walk-through, by system.** Pick the first that works for me.

- **Mac or Linux with Homebrew:** open Terminal and run `brew install llama.cpp`. If `brew` is not found, use the prebuilt download below.
- **Windows:** open PowerShell and run `winget install llama.cpp`.
- **Prebuilt download (also the way to install on the Linux server without admin rights):** open https://github.com/ggml-org/llama.cpp/releases, pick the newest release, and download the file for the system: `llama-b<number>-bin-macos-arm64.tar.gz` for an Apple-silicon Mac, `llama-b<number>-bin-ubuntu-x64.tar.gz` for Linux (the `vulkan` variant only if the machine has a supported GPU), or `llama-b<number>-bin-win-cpu-x64.zip` for Windows. Extract it into the project's `bin/` folder and confirm where the program files landed. If the release page shows no file for the system, ask me to describe what the page lists.
- **Build from source (last resort):** `git clone https://github.com/ggml-org/llama.cpp.git`, then `cd llama.cpp`, `cmake -B build`, `cmake --build build -j`. This needs `git`, `cmake` and a C++ compiler, so walk me through installing those first.

**Which command starts the server.** The llama.cpp pages disagree: the server README and release notes use a program called `llama-server`, while the Inkling model card uses a `llama serve` subcommand of a newer single program. The model card gives no minimum version. So install the newest release, run each candidate with `--help`, and record the one that works in `llm.server_cmd` (for example `[bin/llama-server]` or `[bin/llama, serve]`). Treat the test load in 15.2 as the real version check. Earlier research suggested a minimum near build b12600, which I could not confirm, so do not hard-code a build number.

**Verify:** the program prints its version or help, then the 15.2 test load passes. If a package-manager install loads fine but the model fails with an unknown-architecture error, the package is too old: switch to the prebuilt download or a source build.

### 15.2 The Inkling-2-Mini model file (`judge-model`)

**Ask:** 'The AI model is one large file, about 17.6 GB, so it needs roughly 25 GB of free disk space and may take from ten minutes to a few hours depending on the connection. It is free, and it must be downloaded once on this computer and once on the server. Want to start now?' Check free disk space first and say how much there is.

**Which file.** The model card at https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF lists these sizes: 27.8 GB for Q8\_0 (near-lossless), 17.6 GB for NVFP4 (the original expert weights; the card's own example uses it), 17.6 GB for IQ4\_NL (4-bit, calibrated), and 52.2 GB for BF16. Default to NVFP4. Never guess the exact file name: list the repository's files and read the name off, and download every part if the file is split. `labdigest benchmark` later compares speed and answer quality across the quants I have, so no one needs to guess which is best.

**Walk-through:**

1. Install the Hugging Face download tool (the wizard shows each command and runs it only after I say yes). Mac or Linux: `curl -LsSf https://hf.co/cli/install.sh | bash`. Windows PowerShell: `powershell -ExecutionPolicy ByPass -c "irm https://hf.co/cli/install.ps1 | iex"`. Anywhere with Python: `pip install -U huggingface_hub`. Check with `hf --help`.
2. Download into the project's `models/` folder: `hf download ggml-org/Inkling-2-Mini-GGUF <file name> --local-dir models`. The repository is public, so no account or login is needed.
3. If it stops, run the same command again: it skips finished files and picks up the rest. On a slow connection, first run `export HF_HUB_DOWNLOAD_TIMEOUT=30` (macOS/Linux) and then retry.
4. If it ever asks for a login, make a free Hugging Face account, create a token with read access at https://huggingface.co/settings/tokens, and run `hf auth login`. The token goes into the hidden prompt, never into chat.

**Verify:** the file size matches the repository listing, `labdigest doctor --only judge-model` starts the server on loopback, loads the file and judges one example paper, and `labdigest benchmark` prints tokens per second. If the server cannot reach the Hugging Face site from the Linux server, download on the laptop and copy the file over with `rsync -avP --partial models/<file name> user@server:~/labdigest/models/`.

### 15.3 The embedding model (`embed-model`)

**Ask:** 'The program also needs a small second model to pre-sort papers. It is under about 1 GB. Want to download it now?' Choose a small embedding GGUF, name the exact repository and size before downloading, and wait for my yes. Download it the same way as 15.2 into `models/`. **Verify:** one test sentence turns into a vector of the expected length.

### 15.4 OpenAlex API key (`openalex-key`)

**Ask:** 'OpenAlex is a free index of scholarly papers. The program needs a free key to read it, and also to look up your own publications when it builds your profile. Takes about two minutes, no cost. Want to do it now?'

**Walk-through:**

1. In a web browser go to https://openalex.org/signup and create an account (OpenAlex says it takes about 30 seconds). If it emails a confirmation link, click it.
2. Sign in and open https://openalex.org/settings/api-key (in the site menus: Settings, then API key). Your key appears there. Copy it.
3. Return to the terminal where `labdigest setup` is waiting. Paste the key at the hidden prompt and press Enter. Nothing shows on screen while pasting. That is normal.

**What to know:** a free account gets a daily budget of $1 of API use, and a free key gives ten times the budget of using no key. A brand-new account may spend its first dollar slowly, so the first bootstrap can take longer. `labdigest doctor` shows the remaining budget through `https://api.openalex.org/rate-limit?api_key=<key>`, which does not use any budget.

**Verify:** `labdigest doctor --only openalex` makes one small request. If it fails, the likely causes are a stray space or missing characters in the pasted key, an unconfirmed account email, or a blocked network connection, in that order.

### 15.5 NCBI API key for PubMed (`ncbi-key`, optional)

**Ask:** 'PubMed works without this, but a free key raises the speed limit from 3 requests per second to 10, which makes nightly runs faster. Totally optional. Want to set it up, or skip?'

**Walk-through:**

1. Go to https://www.ncbi.nlm.nih.gov/ and click Log in. Choose to register if I have no account; the page offers sign-in through existing accounts such as Google or ORCID. Describe what I see if it is unclear.
2. Once signed in, click my username at the top right of any NCBI page and choose Account settings.
3. Scroll to API Key Management and click Create an API Key. Copy the key.
4. Paste it at the hidden prompt.

**Verify:** `labdigest doctor --only pubmed`. The program stays at 2.5 requests per second without a key and 8 with one, below the published limits.

### 15.6 The lab's own email account (`mail-account`)

**Ask:** 'The program sends the digest from an email account of its own and reads your feedback replies there. I recommend a brand-new free Gmail account just for this, because its password will be stored on the lab server and should never be your personal or university password. It takes about ten minutes and I will need a phone for one verification code. Want to do it now?'

**Part A: create the account.**

1. Open https://accounts.google.com/signup in a browser, ideally a private window so it does not mix with my own accounts.
2. Choose a name and address like `labdigest.yourlab@gmail.com`. Write the address down: it is the sender, and the place feedback replies go.
3. Finish the sign-up. Google may ask for a phone number to verify the account.

Work, school and other organization accounts often do not offer the app-password feature, and neither do accounts enrolled in Google's Advanced Protection. That is why this must be a plain personal Gmail account.

**Part B: turn on 2-Step Verification.** Google requires this before it will create an app password.

1. Go to https://myaccount.google.com and open the Security section.
2. Under how you sign in to Google, choose 2-Step Verification and follow the prompts.
3. Pick a method that uses my phone: Google prompts on the phone, an authenticator app, or text-message codes. Do not set up security keys or passkeys only: Google hides app passwords if security keys are the only second step.
4. Save the backup codes somewhere safe, for example a password manager or printed paper.

**Part C: create the app password.** An app password is a 16-character password that lets one program use the account without the real password and without the phone prompt.

1. Go to https://myaccount.google.com/apppasswords and sign in if asked. If the page says the setting is not available, the likely causes are: 2-Step Verification is not on, only security keys were set up, this is a work or school account, or Advanced Protection is on.
2. Name it `labdigest` and click Create.
3. Google shows the 16-character password once. Copy it now. If I lose it, delete it on the same page and create a new one.
4. Paste it at the hidden prompt in `labdigest setup`. Spaces are ignored.

Create a **second** app password named `labdigest-server` when setting up the server, because Google shows each one only once and separate ones can be revoked separately. Changing the Google account's own password revokes all app passwords. If that ever happens, the failure email names `labdigest setup --only mail-account`.

Google's own page says app passwords are unnecessary in most cases and not recommended where "Sign in with Google" exists. A program with no browser, running at 3am on a server, is the case they are still for. If Google removes the feature, the fallback is any mail provider or university mail server that allows a password login for SMTP and IMAP: ask me for its server names and ports, and walk me through asking the IT department, with a draft message.

**IMAP, the part I have no experience with.** IMAP is the way a program reads a mailbox, and the program needs it only to read feedback replies. On a personal Gmail account there is nothing to switch on: Google says IMAP is always on, and the old 'Enable IMAP' button in Settings was removed in January 2025. Ignore older guides that say to turn it on. On a Google Workspace account, an administrator may need to enable it.

The wizard fills in these values, which I never type by hand:

| Setting | Value |
| --- | --- |
| Sending (SMTP) server | `smtp.gmail.com`, port 587, STARTTLS (port 465 with SSL as the fallback) |
| Reading (IMAP) server | `imap.gmail.com`, port 993, SSL/TLS |
| Username | the full Gmail address |
| Password | the app password |

**Verify:** `labdigest doctor --only smtp` logs in and sends a short message to my own address, and `labdigest doctor --only imap` logs in and lists the inbox. On a login failure, check in order: the address typed correctly, the app password pasted without a missing character, 2-Step Verification still on, and the app password not revoked. Ask me to describe the exact error text, never the password.

### 15.7 First test digest and feedback (`mail-test`)

**Ask:** 'I will send you a test email in a moment. Please open it and click the Useful link, or just reply to it with a line that reads `1 +`. Ready?'

Explain what happens: clicking a link opens my mail program with a pre-filled reply to the lab account, and I only have to press Send. If clicking does nothing (common when mail is read in a web browser), reply to the email by hand with the line `1 +` instead; it works everywhere. The first message may land in spam: open it from the spam folder, click Not spam, and add the lab address to my contacts. **Verify:** within a few minutes `labdigest doctor --only feedback` finds my reply by IMAP and reports PASS. If not, run `labdigest doctor --only imap` and use its recovery list.

### 15.8 Adding me as the first user (`first-user`)

**Ask:** 'To learn what you work on, the program starts from your own publications. Do you have an ORCID iD? It looks like four groups of four digits, for example 0000-0000-0000-0000, and is shown at the top of your page on https://orcid.org once signed in. If you do not have one, it is free and takes a few minutes at https://orcid.org/register.'

If I do not have one, offer a name search instead: the wizard searches OpenAlex for my name and shows the best few matches, each with institution, number of works and recent titles, and I pick by number or say none. This is identity confirmation, not rating papers. After I pick, the wizard shows my total works and the five newest titles and asks 'Is this you? Anything missing?' I can add more through DOIs or PDFs, and I can say how many years back to look. Then the bootstrap in section 7 runs and shows the drafts for approval. Nobody ever scores papers. For later lab members, `add-user` runs the same flow for them with their ORCID, and they never need keys, since all server-side steps stay with me.

### 15.9 Server access and copying the project (`server-access`)

**Ask:** 'Now the Linux server. I need three things: its address, my username on it, and a way to log in. Have you logged into it before? If not, I can write a message to your lab's system administrator asking for these.'

For the message, draft this and let me edit it: access to run a small nightly job under my own account with no admin rights; about 50 GB of free memory, 5 free CPU cores and 25 GB of disk overnight starting at 03:00; outgoing connections to arxiv.org, biorxiv.org, ncbi.nlm.nih.gov, openalex.org and huggingface.co on the web port, and to smtp.gmail.com (port 587) and imap.gmail.com (port 993); and permission to keep user services running while I am logged out (`loginctl enable-linger`).

**Walk-through:** open Terminal (Mac or Linux) or PowerShell (Windows) and run `ssh username@server-address`. A first-time question about trusting the server is normal: type `yes`. Then, from the laptop, copy the project without the heavy and secret parts: `rsync -av --exclude data --exclude models --exclude .env --exclude bin ./labdigest/ username@server-address:~/labdigest/`. Explain each part of the command. If `rsync` is missing, use `scp -r`.

**Verify:** `ssh` login works and `ls ~/labdigest` shows the project. Ask me to run `nproc` and `free -g` on the server and read the results, so I can see whether the 5-core and 50 GB gates are realistic.

### 15.10 Installing on the server (`server-install`)

**Ask:** 'We repeat three installs, this time on the server: the Python tool `uv`, llama.cpp, and the model files. All stay inside your home folder and need no admin rights. Want to go through them now?'

1. `uv` (the Python tool): `curl -LsSf https://astral.sh/uv/install.sh | sh`, then open a new terminal window so it is found. Check with `uv --version`.
2. llama.cpp: follow 15.1, using the Linux prebuilt download extracted into `~/labdigest/bin/`.
3. Model files: follow 15.2 and 15.3, directly on the server if it can reach Hugging Face, otherwise copy from the laptop with `rsync` as shown there.
4. Secrets: run `labdigest setup --only mail-account` and `--only openalex-key` (and `--only ncbi-key` if used) on the server. Use the second app password. Never copy `.env` through chat.

**Verify:** `labdigest doctor` and then `labdigest smoke-test` on the server pass, which also confirms the gates read the server's real memory and cores.

### 15.11 Turning on the nightly timer (`timer`)

**Ask:** 'The last step is switching on the 03:00 schedule. I will show the commands first. OK?'

The wizard enables the user timer with `systemctl --user enable --now labdigest.timer` and `loginctl enable-linger $USER`. If linger says authentication is required, send me the one-line request for the administrator (`loginctl enable-linger <username>`), or fall back to the cron entry from section 11. Then run `labdigest run` once by hand, explain that the gates may delay it with a plain-language reason, and show `labdigest status`. **Verify:** `status` shows the timer armed, the next run time and the last run result. Tell me what email I should expect tomorrow morning, and that no email is also a valid outcome when nothing was relevant.
