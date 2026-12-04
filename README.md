# labdigest

A nightly literature digest for a lab. Each night it fetches new papers (arXiv, bioRxiv, PubMed, OpenAlex and
journal RSS feeds), asks a **local** language model (Inkling-2-Mini through llama.cpp, on this computer) whether
each paper matters to each person, and writes an email digest of the ones that do. Replies to the email
("Useful" / "Not useful") teach it, with nothing to score by hand.

**Safe by default**

* Nothing is emailed unless you pass `--send`. The default is a dry run that writes the digest into `data/outbox/`.
* Real email goes only to the address in `OWNER_EMAIL` and to addresses you list in `LABDIGEST_EXTRA_RECIPIENTS`.
* Secrets and addresses live only in `.env` (gitignored, mode 600). They are never printed, logged or committed.
* Fetched titles and abstracts are untrusted text: they are fenced off from the model's instructions, the model's
  answer is validated as data, and everything put into an email is HTML-escaped.
* No web server and no open ports. The only socket is the llama.cpp server on `127.0.0.1` while a stage runs.
* Outbound connections go only to the hosts listed under [Network](#network).

---

## 1. Quick start (Mac)

```bash
bash scripts/setup.sh              # makes .venv, installs packages there, creates .env (no sudo, nothing global)
# open .env in your own editor and fill in OWNER_EMAIL
source .venv/bin/activate
labdigest setup                    # guided: llama.cpp, model, OpenAlex key, your profile, mail account
labdigest doctor                   # every dependency, with plain-language fixes
labdigest smoke-test               # judges a handful of papers and writes one sample digest (sends nothing)
labdigest run                      # a full DRY RUN: read the files in data/outbox/
labdigest run --send               # the same, but really emails the digests
```

`labdigest setup --list` shows which steps are done; `labdigest status` shows runs, fetches and profiles.

## 2. Install

Needs **Python 3.11 or newer** and `bash`. `scripts/setup.sh`:

1. finds a Python 3.11+ and prints which one (`--python PATH` or `PYTHON=...` to choose);
2. creates `./.venv` (it never touches your global Python and never uses `sudo`);
3. installs `requirements.txt` **into `.venv` only** (`--dev` adds `requirements-dev.txt` for the tests);
4. installs this project into `.venv` in editable mode (`pip install -e . --no-deps`);
5. creates `.env` from `.env.example` with mode 600 and generates `FEEDBACK_SECRET` (never shown);
6. creates `data/`, `models/`, `profiles/` and `bin/`.

It is safe to run again. It does not edit shell settings, schedule anything, or download models; model and
llama.cpp downloads are made by `labdigest setup`, only after you confirm.

Packages are recorded in `requirements.txt` (runtime) and `requirements-dev.txt` (tests). Optional heavy packages
(`scikit-learn`, `pypdf`) are used only by `bootstrap` / `add-user`.

Manual install, if you prefer: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e . --no-deps`.

## 3. Configuration

| File | Purpose |
| --- | --- |
| `config.local.yaml` | Laptop settings: `mode: local`, no resource guard. This is the default config. |
| `config.server.yaml` | Server settings: `mode: server`, the resource guard enforced, retries on, IMAP feedback. |
| `config.desktop.yaml` | A Mac or desktop that does nothing else and runs the nightly job: no resource guard, no RAM watchdog, IMAP feedback, launchd schedule (see "Running nightly on a Mac" below). |
| `.env` | Secrets and addresses (see below). Gitignored. |
| `profiles/NAME/` | One folder per person ([profiles/README.md](profiles/README.md)). Gitignored except `example/`. |
| `data/settings.override.yaml` | Small overlay the setup wizard writes (for example the embedding model it downloaded), so your hand-written config file is never rewritten. |

Choose a config with `--config FILE` (before or after the command) or `LABDIGEST_CONFIG=config.server.yaml`.
No config file contains an email address or a secret: values such as `${SMTP_USER}` are read from `.env`.

### `.env`

| Key | What it is |
| --- | --- |
| `OWNER_EMAIL` | Where your digest goes. Real email is only ever sent here (plus the extras below). |
| `ADMIN_EMAIL` | Where failure notices go (empty = `OWNER_EMAIL`). |
| `LABDIGEST_EXTRA_RECIPIENTS` | Comma-separated lab members who may receive real email. Empty until you add people. |
| `SMTP_USER`, `SMTP_PASSWORD` | The lab's own Gmail account and its app password: `labdigest setup --only mail-account`. |
| `IMAP_USER`, `IMAP_PASSWORD` | Only if reading mail uses a different login than sending. |
| `OPENALEX_API_KEY` | Free key: `labdigest setup --only openalex-key`. |
| `NCBI_API_KEY` | Optional free key for PubMed: `labdigest setup --only ncbi-key`. |
| `FEEDBACK_SECRET` | Signs the feedback links. `scripts/setup.sh` generates it. |
| `LABDIGEST_LLM_ENDPOINT`, `LABDIGEST_LLM_MODEL` | Optional: use a llama.cpp server you already run, or another model name. |

Fill `.env` in your own editor, or let `labdigest setup` ask with hidden prompts. Never paste a value into a chat.

### The model: name and endpoint are configurable

In the config file under `llm:`

* `backend: managed` (default): labdigest starts llama.cpp itself on `127.0.0.1` with a free port when a stage
  begins, and stops it, waiting for the process to exit, when the stage ends. You never start a server.
  `server_cmd: auto` looks for `bin/llama-server`, `bin/llama`, then your `PATH`, or set it explicitly, for example
  `server_cmd: [/opt/homebrew/bin/llama-server]`.
* `backend: external`: use a server you run yourself, with `endpoint: http://127.0.0.1:8080/v1`
  (or `LABDIGEST_LLM_ENDPOINT`). The name sent to the server is `llm.judge.model` (or `LABDIGEST_LLM_MODEL`).
  The endpoint must be a loopback address.
* `llm.judge.gguf`: the model file (the Inkling-2-Mini IQ4_NL file in this repository by default).
* `llm.judge.parallel`: how many papers are judged at the same time (1 to 32). They are slots in one llama.cpp
  server, so the model's weights are loaded once and shared; this needs much less RAM than running that many copies
  of the model. `llm.judge.ctx_size` is the window of each slot, and the server is started with `ctx_size x parallel`
  in total. `config.desktop.yaml` uses 8 slots of 12288. A run logs "the judge server is using N GB of RAM" after its
  first paper. The first paper in each slot has to read the profile text again, so a run starts a little slower
  than it continues. With `backend: external` this setting only controls how many requests are sent at once; start
  your own server with at least that many slots.
* `llm.embed`: an optional small embedding model for the prefilter (`labdigest setup --only embed-model`).
  The prefilter is off by default; with it off every new paper goes to the judge.

### Resource guard

The guard (minimum free RAM and idle CPU cores before a nightly run starts) exists **only in server mode**
(`config.server.yaml`). In local mode nothing is checked or blocked; `doctor` and `preflight` only print the
measurements. On the server the guard blocks the run and the run retries every 30 minutes until 06:00, then emails
the reason. To test the guard from another computer without enough memory, pass **`--skip-gates`**
(every command that can load the model takes it: `run`, `preflight`, `smoke-test`, `doctor`, `benchmark`, `judge`,
`add-user`, `bootstrap`, `calibrate`, `preview`, `rescore`); the run then says it was skipped.
`1 GB` means 1024³ bytes everywhere.

**RAM watchdog (server only).** While any command runs in server mode, memory is checked every 5 seconds. If it goes
over `resources.max_used_ram_gb` (100 in `config.server.yaml`), the llama.cpp servers are killed, the reason is written
to the log and to `data/ram-guard-kill.txt`, and then the run itself is killed (exit status 137, as for any SIGKILL; under
systemd that triggers the failure alert). By default (`resources.ram_scope: process`) it counts the memory of labdigest
plus the model servers it started, including memory-mapped model pages, so other people's jobs on a shared server cannot
make it kill itself; `ram_scope: system` counts the whole machine instead. `max_used_ram_gb: 0` turns it off, and
`--skip-gates` skips it for one command. It is never armed in local mode. `labdigest status` shows the last time it fired,
and `doctor --only gates` / `preflight` say whether it is armed.

## 4. Your first run, step by step

1. `labdigest setup`: the wizard covers every human step (it skips what is already done).
2. `labdigest doctor`: all PASS, or each FAIL lists likely causes and names `labdigest setup --only <step>`.
3. `labdigest smoke-test`: PASS on every line (about two minutes).
4. `labdigest add-user` (or the `first-user` setup step): finds your papers from your ORCID, drafts your profile,
   lets you review it, calibrates the threshold from your own papers (no labelling) and shows a preview. It
   enables the profile only if you say yes.
5. `labdigest calibrate` and `labdigest benchmark`: read the recall and the projected nightly runtime.
6. `labdigest run`: a full dry run. Open `data/outbox/*.html`.
7. `labdigest setup --only mail-test`: one sample digest to **your own** address, then your reply is read back.
8. `labdigest run --send` when you are happy.

## 5. Command reference

Every command accepts `--config FILE` and `--verbose`. Errors are one plain sentence with the fix; `--verbose`
shows the traceback.

| Command | What it does |
| --- | --- |
| `setup [--only STEP] [--list] [--show STEP] [--markdown]` | Guided setup wizard. `--list` shows progress, `--show` prints one step, `--markdown` prints the chapter embedded below. |
| `doctor [--only ITEM] [--quick] [--send-test]` | Checks python, llama, judge-model, embed-model, smtp, imap, feedback, openalex, pubmed, gates, disk, timezone. `--send-test` sends one short message to `OWNER_EMAIL` only. |
| `preflight [--skip-gates]` | Measures the resource gates and dependencies like a run would. |
| `smoke-test [--offline] [--skip-gates]` | Small end-to-end test (preflight, live fetch capped at 20 papers, judge 5, render a digest, feedback round trip, clean stop). Uses its own `data/smoke/`; sends nothing. |
| `benchmark [-n N] [-p NAME] [--no-embed]` | Times the judge strategies and projects the nightly runtime. |
| `status [-n N]` | Recent runs, last fetch per source, profiles, pending setup steps. |
| `run [-p NAME] [--send] [--dry-run] [--since DATE] [--replay] [--no-retry] [--no-fetch] [--skip-gates]` | The nightly pipeline. **Dry run unless `--send`.** `--replay` uses cached web responses only. |
| `fetch [--source S] [--since DATE] [--replay]` | Fetch papers into the database (no judging, no email). |
| `judge [-p NAME] [--days N]` | Judge stored papers a profile has not scored yet. |
| `digest [-p NAME] [--send]` | Build the digest from stored scores. Dry run unless `--send`. |
| `add-user [--name N] [--email E] [--orcid ID] [--openalex-author ID] [--institution I] [--pick N]` | Onboard a person end to end. Sends nothing. `--email` defaults to `OWNER_EMAIL`. |
| `bootstrap -p NAME [--orcid ID] [--openalex-author ID] [--name N] [--institution I] [--pick N] [--dois X] [--bib FILE] [--docs FILE ...] [--notes T] [--since-year Y] [--max-works N] [--literatures K] [--email E]` | Draft `interests.draft.md` and `profile.draft.yaml` (live files are never overwritten). A name search needs `--pick`. |
| `bootstrap -p NAME --accept` | Promote the reviewed drafts (live files are backed up under `.backup/`); the profile stays disabled. |
| `calibrate [-p NAME] [--stream-limit N] [--no-write]` | Choose the score threshold from your own works, cited works and the recent stream; prints recall and weekly volume. |
| `preview [-p NAME] [--days N]` | The digest you would have received over the last N days. Never sent. |
| `rescore [-p NAME] [--days N]` | Score recent papers again after editing `interests.md` or changing the model. |
| `profile list` / `validate [NAME]` / `enable NAME` / `disable NAME` | Manage profiles. `enable` validates first. |
| `resolve-journals` | Resolve journal names to PubMed names and OpenAlex sources. |
| `suggest-journals --seed J [-n N] [--write-group G]` | Journals on similar topics (a suggestion list; `--write-group` saves it). |
| `feedback poll [--source file\|imap\|maildir]` | Read replies now. |
| `feedback simulate --digest ID --item N [--rating +\|-] [--note T] [--style link\|reply]` | Write a realistic reply `.eml` into `data/inbox/` for testing. |
| `feedback add --paper ID [--rating +\|-] [--note T]` | Record a rating from the terminal. |
| `feedback report [--days N]` | What feedback says, per literature. |
| `suggest-edits [-p NAME] [--days N]` | Propose `interests.md` changes from feedback, as a diff. Never edits the file. |
| `install-timer [--print-only\|--apply] [--target auto\|systemd\|launchd]` | Shows the nightly timer: a launchd agent on a Mac, systemd units elsewhere (`--target` overrides). `--apply` writes the files after asking; it never enables or starts anything. |
| `uninstall-timer [--print-only\|--apply] [--target ...]` | Shows, or with `--apply` removes, those timer files. |
| `alert [--reason T] [--send]` | Writes (default) or sends a test failure notice. |

`-p` is `--profile`. Dates are `YYYY-MM-DD`.

### Feedback

Each paper in a digest has **Useful** and **Not useful** links that open a pre-filled reply (the subject carries a
signed token). If the link does nothing in your mail program, reply to the digest with a line such as `1 +` or
`3 - too clinical`. Reply `PAUSE` or `RESUME` on its own line to pause or restart a profile. Feedback is optional.
Locally the replies are `.eml` files in `data/inbox/` (`feedback simulate` writes them); on the server they are
read over IMAP.

## 6. Network

The shared HTTP client refuses every host not on this list, and the nightly run downloads no tools or models:

`export.arxiv.org`, `api.biorxiv.org`, `eutils.ncbi.nlm.nih.gov`, `api.openalex.org`, the RSS hosts you list under
`journals:` in the config, and `smtp.gmail.com` / `imap.gmail.com`. Only the setup wizard, only after you confirm,
also contacts `huggingface.co` and GitHub for llama.cpp and model files.

## 7. Porting to the Linux server

Everything is the same code; only the config file changes. Do these in order.

1. **Local sign-off first:** `smoke-test` passes, you have read `calibrate`'s report and a dry-run digest, and
   `feedback simulate` + `feedback poll` work.
2. **Copy the project** from the laptop (leaving out the heavy and secret parts):

   ```bash
   rsync -av --exclude /data --exclude '/models*' --exclude /.env --exclude /.venv --exclude /bin \
         --exclude /.git --exclude __pycache__ ./ username@server-address:~/labdigest/
   ```

   The leading `/` means only the top-level folder of that name. (A plain `--exclude data` would also skip the
   program's own `src/labdigest/data`.) `models*` also covers the Hugging Face cache folder in this repository.
3. **On the server**, in `~/labdigest`: `bash scripts/setup.sh`, then `export LABDIGEST_CONFIG=config.server.yaml`.
4. `labdigest setup`: walks you through installing llama.cpp (the Linux build, into `bin/`), downloads the model files
   after you confirm (or copy the file from the laptop with `rsync -avP --partial`), and asks for the secrets with hidden prompts.
   Use a **second app password** for the server.
5. `labdigest doctor`, then `labdigest benchmark` (the server's speed differs from the laptop's), then
   `labdigest smoke-test`.
6. `labdigest run`: a full real dry run. Review `data/outbox/`.
7. `labdigest install-timer --print-only` and read it. When you are ready, `labdigest install-timer --apply`, then run
   the printed `systemctl --user enable --now labdigest.timer` and `loginctl enable-linger $USER`
   (no systemd user timers? the print-out has a cron line too). The service runs `labdigest run --send`.
8. Watch the first two nights with `labdigest status`.

Server specifics: the resource guard is enforced (50 GB RAM, 5 idle cores; the run waits and retries until
06:00, then emails the reason) and the RAM watchdog kills a run that uses more than 100 GB, the timer fires at the server's local time (`doctor --only timezone` checks it), and
`deploy/alert.py` (a standard-library-only script) emails a last-resort alert if the Python environment itself is
broken. The files in `deploy/*.example` are inert templates; nothing in this project schedules itself.

### Running nightly on a Mac (no server)

A desktop Mac that does nothing else can run the whole job itself. It needs its own llama.cpp and model files
(they are specific to the machine), your `.env`, and your `profiles/NAME/` folder; it does not need the resource guard.

1. `bash scripts/setup.sh`, then add one line to `.env`: `LABDIGEST_CONFIG=config.desktop.yaml`
   (`config.desktop.yaml` has no guard and no RAM watchdog, reads feedback over IMAP, and keeps the retry loop off).
2. `labdigest setup`: install llama.cpp (an Intel Mac uses the prebuilt `macos-x64` download, which runs on the CPU only), download the model
   after you confirm, and skip the two server-only steps (type `s`).
3. `labdigest doctor`, `labdigest smoke-test`, then a first dry run (`scripts/run_nightly.sh`, which writes files and sends nothing).
4. `labdigest install-timer --print-only` and read it. Then `labdigest install-timer --apply`, and load the agent with the
   printed `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.labdigest.nightly.plist`.
   The agent runs `scripts/run_scheduled.sh` (that is `labdigest run --send`) at the time in `schedule.time`, with `caffeinate`
   so the Mac cannot sleep mid-run, and writes `data/logs/launchd.log`.
5. Keep the Mac awake and logged in overnight. launchd runs a missed job when the Mac wakes, but a switched-off Mac skips that night.
   Turn on the energy setting that stops automatic sleeping when the display is off, or schedule a wake yourself:
   `sudo pmset repeat wakeorpoweron MTWRFSU 02:55:00` (labdigest never runs `sudo`).

## 8. Guided setup chapter

Generated from `setup_steps/` by `scripts/sync_readme.py` (a test fails if it is out of date). In the program the
same steps run as `labdigest setup`.

<!-- BEGIN GENERATED SETUP CHAPTER -->
#### `llama-cpp`: Install llama.cpp

*needed from M0.* llama.cpp is the free program that runs the AI model on this computer. labdigest starts and stops it for you, so you never run a server yourself. **Cost / time:** free, about five minutes.

**Pick the first option that works for you**

1. Mac or Linux with Homebrew: open Terminal and run `brew install llama.cpp`. If `brew` is not found, use the prebuilt download below.
2. Windows: open PowerShell and run `winget install llama.cpp`.
3. Prebuilt download (also the way to install on the Linux server without admin rights): open https://github.com/ggml-org/llama.cpp/releases and pick the newest release.
4. Download the file for your system: `llama-b<number>-bin-macos-arm64.tar.gz` for an Apple-silicon Mac, `llama-b<number>-bin-macos-x64.tar.gz` for an Intel Mac (it runs on the CPU only), `llama-b<number>-bin-ubuntu-x64.tar.gz` for Linux (the `vulkan` variant only if the machine has a supported GPU), or `llama-b<number>-bin-win-cpu-x64.zip` for Windows.
5. Extract it into this project's `bin/` folder and check where the program files landed (you should see a file called `llama-server`, or a program called `llama` that has a `serve` command). If the release page shows no file for your system, describe what the page lists.
6. Last resort, build from source: `git clone https://github.com/ggml-org/llama.cpp.git`, then `cd llama.cpp`, `cmake -B build`, `cmake --build build -j`. This needs `git`, `cmake` and a C++ compiler, so ask for help installing those first.

> The llama.cpp pages disagree about the command that starts the server: some use a program called `llama-server`, the Inkling model card uses a `llama serve` subcommand of a newer single program. labdigest tries each candidate with `--help` and uses the one that works (or the one you set in `llm.server_cmd`). No build number is hard-coded.

Check: `labdigest doctor --only llama`

If it fails, check in this order:

- If a package-manager install runs but the model later fails with an unknown-architecture error, the package is too old: switch to the prebuilt download or a source build.
- On an Intel Mac, `brew install llama.cpp` may have no ready-made package and start compiling for a long time. Press Ctrl-C and use the prebuilt `macos-x64` download instead.
- If the program is installed but labdigest cannot find it, set `llm.server_cmd` in your config file, for example `[/opt/homebrew/bin/llama-server]` or `[bin/llama, serve]`.

#### `judge-model`: The Inkling-2-Mini model file

*needed from M0.* This is the AI model that reads each abstract and decides whether it matters to you. It is one large file, downloaded once per machine. **Cost / time:** free; about 17.6 GB for the 4-bit file (roughly 25 GB of free disk), ten minutes to a few hours depending on your connection.

**Which file**

1. The model card at https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF lists these sizes: 27.8 GB for Q8_0 (near-lossless), 17.6 GB for NVFP4 (the original expert weights), 17.6 GB for IQ4_NL (4-bit, calibrated), and 52.2 GB for BF16.
2. The wizard lists the repository's real files and reads the exact name off the list; it never guesses a file name. If the file is split into parts, every part is downloaded.
3. `labdigest benchmark` later compares speed and answer quality across the quantizations you have, so nobody has to guess which is best.

**Download (the wizard can do it for you)**

1. The wizard downloads the file straight into this project's `models/` folder. The repository is public, so no account or login is needed. It shows the exact file name and size and asks before it starts.
2. If the download stops, run `labdigest setup --only judge-model` again: it resumes where it stopped and skips finished files.
3. If you prefer the official tool: install it with `pip install -U huggingface_hub` (Mac, Linux and Windows) and run `hf download ggml-org/Inkling-2-Mini-GGUF <file name> --local-dir models`.
4. If it ever asks for a login, make a free Hugging Face account, create a token with read access at https://huggingface.co/settings/tokens, and run `hf auth login`. The token goes into the hidden prompt, never into chat.

> On the Linux server, if it cannot reach the Hugging Face site, download on the laptop and copy the file with `rsync -avP --partial models/<file name> user@server:~/labdigest/models/`.

Check: `labdigest doctor --only judge-model`

If it fails, check in this order:

- The file size must match the repository listing; the wizard checks it.
- `labdigest doctor --only judge-model` starts the server on loopback, loads the file and judges one sample paper. If it fails with an unknown-architecture error, llama.cpp is too old (see the llama-cpp step).
- If it says the output limit was reached while reasoning, raise `llm.judge.max_output_tokens` in your config.

#### `embed-model`: The small embedding model

*needed from M0, optional.* A second, tiny model turns each paper into a list of numbers so that obviously unrelated papers can be skipped before the big model reads them (the prefilter). It is also used to group your own publications when your profile is drafted. Without it everything still works: the judge reads every paper, and drafting falls back to a simpler method. **Cost / time:** free; 36.7 MB.

**Download**

1. The wizard shows the exact repository, file name and size, then downloads the file into this project's `models/` folder after you say yes.
2. Afterwards it records the model in `data/settings.override.yaml` (your own config file is not touched) and offers to turn the prefilter on.
3. To use a different embedding model, put its `.gguf` in `models/` and set `llm.embed.gguf`, `llm.embed.model` and `llm.embed.ctx_size` in your config.

Check: `labdigest doctor --only embed-model`

If it fails, check in this order:

- A test sentence must turn into a vector (the check prints its length). If the server fails to start, llama.cpp may be too old: see the llama-cpp step.

#### `openalex-key`: OpenAlex API key

*needed from M2.* OpenAlex is a free index of scholarly papers. labdigest needs a free key to read it, and also to look up your own publications when it builds your profile. **Cost / time:** free, about two minutes.

**Create the account and copy the key**

1. In a web browser go to https://openalex.org/signup and create an account (OpenAlex says it takes about 30 seconds). If it emails a confirmation link, click it.
2. Sign in and open https://openalex.org/settings/api-key (in the site menus: Settings, then API key). Your key appears there. Copy it.
3. Come back to this terminal. Paste the key at the hidden prompt below and press Enter. Nothing shows on screen while you paste; that is normal.

> A free account gets a daily budget of $1 of API use, and a free key gives ten times the budget of using no key. A brand-new account may spend its first dollar slowly, so the first profile bootstrap can take longer.

> `labdigest doctor` shows the remaining budget through https://api.openalex.org/rate-limit?api_key=<key>, which does not use any budget.

Check: `labdigest doctor --only openalex`

If it fails, check in this order:

- A stray space or missing characters in the pasted key (paste it again).
- The account email was never confirmed (open the confirmation email from OpenAlex).
- A blocked network connection (describe the error text you see; never the key).

#### `ncbi-key`: NCBI API key for PubMed

*needed from M2, optional.* PubMed works without a key. A free key raises the speed limit from 3 requests per second to 10, which makes nightly runs faster. **Cost / time:** free, about three minutes.

**Create the key**

1. Go to https://www.ncbi.nlm.nih.gov/ and click Log in. Choose to register if you have no account; the page offers sign-in through existing accounts such as Google or ORCID. Describe what you see if it is unclear.
2. Once signed in, click your username at the top right of any NCBI page and choose Account settings.
3. Scroll to API Key Management and click Create an API Key. Copy the key.
4. Paste it at the hidden prompt below.

> labdigest stays at 2.5 requests per second without a key and 8 with one, below the published limits.

Check: `labdigest doctor --only pubmed`

If it fails, check in this order:

- The key was pasted with a mistake: run this step again, or remove the NCBI_API_KEY line from .env (PubMed works without it).

#### `first-user`: Add yourself as the first user

*needed from M6.* To learn what you work on, labdigest starts from your own publications and drafts your profile for you to review. Nobody writes a profile from scratch and nobody scores papers by hand. **Cost / time:** free, about ten to twenty minutes including reading the drafts.

**What happens**

1. The wizard runs `labdigest add-user` for you. It asks for your name, your email address and your ORCID (or searches OpenAlex for your name and shows the best few matches for you to pick by number; this only confirms who you are, it is not rating papers).
2. It shows your total works and the five newest titles and asks: Is this you? Anything missing? You can add more through DOIs or PDFs, and say how many years back to look.
3. It drafts `interests.md` and `profile.yaml` from your own papers, lets you review them, runs `calibrate` (it sets the threshold from your own work, no labelling) and `preview` (the digest you would have received over the last week), and only then asks whether to enable your profile.
4. Nothing in this step sends email.

> For later lab members, `labdigest add-user` runs the same flow with their ORCID. They never need keys: all server-side steps stay with you.

Check: run from the matching command

If it fails, check in this order:

- If OpenAlex finds no works for the ORCID, the ORCID record may have no works linked yet: use the name search, or give a list of DOIs with `--dois`.
- If the drafts say 'guess: confirm or delete', that is intended: read each one and confirm or delete it.

#### `mail-account`: The lab's own email account

*needed from S2.* labdigest sends the digest from an email account of its own and reads your feedback replies there. Its password is stored on the lab server, so it must never be your personal or university password. **Cost / time:** free, about ten minutes, and a phone for one verification code.

**Part A: create the account**

1. Open https://accounts.google.com/signup in a browser, ideally a private window so it does not mix with your own accounts.
2. Choose a name and address like `labdigest.yourlab@gmail.com`. Write the address down: it is the sender, and the place feedback replies go.
3. Finish the sign-up. Google may ask for a phone number to verify the account.
4. Work, school and other organization accounts often do not offer the app-password feature, and neither do accounts enrolled in Google's Advanced Protection. That is why this must be a plain personal Gmail account.

**Part B: turn on 2-Step Verification (Google requires this before it will create an app password)**

1. Go to https://myaccount.google.com and open the Security section.
2. Under how you sign in to Google, choose 2-Step Verification and follow the prompts.
3. Pick a method that uses your phone: Google prompts on the phone, an authenticator app, or text-message codes. Do not set up security keys or passkeys only: Google hides app passwords if security keys are the only second step.
4. Save the backup codes somewhere safe, for example a password manager or printed paper.

**Part C: create the app password (a 16-character password that lets one program use the account without the real password and without the phone prompt)**

1. Go to https://myaccount.google.com/apppasswords and sign in if asked. If the page says the setting is not available, the likely causes are: 2-Step Verification is not on, only security keys were set up, this is a work or school account, or Advanced Protection is on.
2. Name it `labdigest` and click Create.
3. Google shows the 16-character password once. Copy it now. If you lose it, delete it on the same page and create a new one.
4. Paste it at the hidden prompt below. Spaces are ignored.

> Create a second app password named `labdigest-server` when setting up the server: Google shows each one only once and separate ones can be revoked separately. Changing the Google account's own password revokes all app passwords; if that ever happens, the failure email names `labdigest setup --only mail-account`.

> Google's own page says app passwords are unnecessary in most cases. A program with no browser running at 3am on a server is the case they are still for. If Google removes the feature, the fallback is any mail provider or university mail server that allows a password login for SMTP and IMAP: ask for its server names and ports (the wizard can write a draft message to your IT department).

> IMAP is the way a program reads a mailbox; labdigest needs it only to read your feedback replies. On a personal Gmail account there is nothing to switch on: Google says IMAP is always on, and the old 'Enable IMAP' button in Settings was removed in January 2025. Ignore older guides that say to turn it on. On a Google Workspace account an administrator may need to enable it.

> These values are already set in the config, so you never type them: sending server smtp.gmail.com port 587 (STARTTLS, with port 465 SSL as the fallback); reading server imap.gmail.com port 993 (SSL/TLS); username the full Gmail address; password the app password.

Check: `labdigest doctor --only smtp` and `labdigest doctor --only imap`

If it fails, check in this order:

- The address typed with a mistake.
- The app password pasted with a character missing (spaces are ignored).
- 2-Step Verification no longer on, or the app password revoked.
- Describe the exact error text you see. Never paste the password.

#### `mail-test`: First test digest and feedback

*needed from S2.* This proves the whole mail loop end to end: a digest arrives in your inbox, you click Useful, and labdigest reads your reply. **Cost / time:** free, about five minutes.

**What to do when the email arrives**

1. Open the test email (it contains fictional sample papers and says so).
2. Click the Useful link. It opens your mail program with a pre-filled reply to the lab account; you only press Send.
3. If clicking does nothing (common when mail is read in a web browser), reply to the email by hand with the line `1 +` instead; it works everywhere.
4. The first message may land in spam: open it from the spam folder, click Not spam, and add the lab address to your contacts.

Check: run from the matching command

If it fails, check in this order:

- Run `labdigest doctor --only imap` and use its list of likely causes.
- Check the spam folder, and that you replied from the address in your profile.

#### `server-access`: Server access and copying the project

*needed from S1, server only.* Moving labdigest to the lab's Linux server needs a login there and a copy of the project (without the large and secret parts). **Cost / time:** free; depends on your administrator.

**Message to the administrator (if you need access)**

1. Ask for: access to run a small nightly job under your own account with no admin rights; about 50 GB of free memory, 5 free CPU cores and 25 GB of disk overnight starting at 03:00; outgoing connections to arxiv.org, biorxiv.org, ncbi.nlm.nih.gov, openalex.org and huggingface.co on the web port, and to smtp.gmail.com (port 587) and imap.gmail.com (port 993); and permission to keep user services running while you are logged out (`loginctl enable-linger`).

**Log in and copy the project**

1. Open Terminal (Mac or Linux) or PowerShell (Windows) and run `ssh username@server-address`. A first-time question about trusting the server is normal: type `yes`.
2. From the laptop, copy the project without the heavy and secret parts: `rsync -av --exclude /data --exclude '/models*' --exclude /.env --exclude /.venv --exclude /bin --exclude /.git --exclude __pycache__ ./ username@server-address:~/labdigest/`. (Each --exclude skips something: `/data` is your database, `/models*` the big model files, `/.env` your secrets, `/.venv` the laptop's Python environment, `/bin` the laptop's llama.cpp, `/.git` the history. The leading slash means only the top-level folder of that name: a plain `--exclude data` would also skip the program's own `src/labdigest/data` and break it.) If `rsync` is missing, use `scp -r` for the folders you need, leaving out the same ones.
3. On the server run `nproc` and `free -g` and read the results, so you can see whether the 5-core and 50 GB gates are realistic.

> If this Mac or PC is itself the machine that runs the nightly job (a desktop that does nothing else), there is nothing to copy: type `s` to skip this step, and use `config.desktop.yaml`.

Check: Does `ssh` log in, and does `ls ~/labdigest` show the project?

If it fails, check in this order:

- If ssh says 'permission denied', ask the administrator whether your account is enabled and which key or password to use.

#### `server-install`: Installing on the server

*needed from S1, server only.* The server needs its own Python environment, llama.cpp and model files. Everything stays inside your home folder and needs no admin rights. **Cost / time:** free; the model download is about 17.6 GB.

**On the server**

1. In `~/labdigest` run `bash scripts/setup.sh`. It checks Python 3.11+, makes the `.venv`, installs the packages there, and creates `.env` (mode 600) from `.env.example`. If the server has no Python 3.11+, the script says so and what to ask for.
2. llama.cpp: run `labdigest setup --only llama-cpp` and use the Linux prebuilt download extracted into `~/labdigest/bin/`.
3. Model files: run `labdigest setup --only judge-model` (and `--only embed-model`) directly on the server if it can reach Hugging Face; otherwise copy from the laptop with `rsync -avP --partial models/<file name> user@server:~/labdigest/models/`.
4. Secrets: run `labdigest setup --only mail-account` and `--only openalex-key` (and `--only ncbi-key` if used) on the server. Use the SECOND app password (`labdigest-server`). Never copy `.env` through chat.
5. Always run with the server config: `labdigest --config config.server.yaml ...` (or `export LABDIGEST_CONFIG=config.server.yaml`).

> If this Mac or PC is itself the machine that runs the nightly job, you have already done these installs here: type `s` to skip this step and go on to the timer step.

Check: Do `labdigest --config config.server.yaml doctor` and then `labdigest --config config.server.yaml smoke-test` both pass on the server?

If it fails, check in this order:

- If the doctor says the gates fail, read the measured numbers: they come from the server's real memory and cores.

#### `timer`: Turning on the nightly timer

*needed from S3, server only.* The last step is switching on the 03:00 schedule. labdigest never schedules itself: you run the commands below yourself. **Cost / time:** free, about five minutes.

**Switch it on (on the server)**

1. Print what would be installed, without installing anything: `labdigest --config config.server.yaml install-timer --print-only`.
2. Install the user units: `labdigest --config config.server.yaml install-timer --apply` (it asks you to confirm), then `systemctl --user enable --now labdigest.timer` and `loginctl enable-linger $USER`.
3. If linger says authentication is required, send your administrator the one-line request `loginctl enable-linger <username>`, or fall back to the cron entry that `install-timer --print-only` prints.
4. Run `labdigest --config config.server.yaml run` once by hand. The resource gates may delay it with a plain-language reason. Then run `labdigest status`.

**Switch it on (on a Mac that runs it every night)**

1. Use `config.desktop.yaml` (no resource guard, mail read over IMAP): add the line `LABDIGEST_CONFIG=config.desktop.yaml` to `.env`, or add `--config config.desktop.yaml` to each command below.
2. Print what would be installed, without installing anything: `labdigest install-timer --print-only`. On a Mac this shows a launchd agent that runs `scripts/run_scheduled.sh` (that is `labdigest run --send`) at 03:00 Mac time.
3. Write it: `labdigest install-timer --apply` (it asks you to confirm). It puts one file in `~/Library/LaunchAgents/` and creates `data/logs/`; it never runs `launchctl` for you.
4. Load it yourself with the line the print-out shows: `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.labdigest.nightly.plist`.
5. Keep the Mac awake overnight and stay logged in (the screen may lock): turn on the setting that stops it sleeping automatically when the display is off, or schedule a wake with `sudo pmset repeat wakeorpoweron MTWRFSU 02:55:00`. A sleeping Mac runs the job when it wakes; a switched-off Mac skips that night.
6. Take it off again with `launchctl bootout gui/$(id -u)/local.labdigest.nightly` and then `labdigest uninstall-timer --apply`.

> Expect an email the next morning only if something was relevant: no email is also a valid outcome.

Check: Does `labdigest status` show the timer armed, the next run time and the last run result?

If it fails, check in this order:

- On a Mac, `launchctl print gui/$(id -u)/local.labdigest.nightly` shows whether the agent is loaded and its `last exit code`; `data/logs/launchd.log` holds the output of the last run.
- `systemctl --user status labdigest.timer` shows whether the timer is armed; `journalctl --user -u labdigest` shows the last run's log.
<!-- END GENERATED SETUP CHAPTER -->

## 9. Files and folders

```text
src/labdigest/     the program            templates/      email templates (HTML and plain text)
setup_steps/       one YAML per setup step (the wizard and the chapter above are generated from these)
deploy/            inert scheduler templates (systemd, cron, launchd) and the standalone alert script
scripts/           setup.sh, run_nightly.sh (dry run), run_scheduled.sh (the Mac's nightly command), smoke_test.sh, sync_readme.py
profiles/          one folder per person (gitignored except example/)
data/              database, cache, logs, outbox/, inbox/ (gitignored)
models/, bin/      model files and the llama.cpp program (gitignored)
tests/             the test suite (python -m pytest, from the activated .venv; needs --dev install)
```

## 10. Troubleshooting

* `labdigest doctor` first: each failure lists likely causes, most likely first, and the matching `labdigest setup --only <step>`.
* "LLM server failed to start": `labdigest doctor --only llama` and `--only judge-model`. The first load of a 17 GB
  file can take minutes; `llm.start_timeout_seconds` sets the wait.
* Parallel judging ran out of memory or is slower than before: lower `llm.judge.parallel` (4 first) or
  `llm.judge.ctx_size`; `parallel: 1` is the old one-at-a-time behaviour. The judge's memory is in the log line
  "the judge server is using N GB of RAM" and in "KV buffer size" in `data/logs/llama-judge-*.log`.
* A model that answers wrongly or in the wrong shape: `labdigest benchmark` compares the three answer strategies.
* A run on the server ended with exit status 137 and `RAM guard` in the log: the watchdog saw more than `resources.max_used_ram_gb` in use (see `data/ram-guard-kill.txt` for the numbers). Find out why the memory grew (`labdigest benchmark`, a smaller `llm.judge.ctx_size`), or raise the limit on purpose; `--skip-gates` skips it for one command.
* On a Mac, no digest arrived and `data/logs/launchd.log` has no entry for last night: the Mac was off, or nobody was logged in. `launchctl print gui/$(id -u)/local.labdigest.nightly` shows whether the agent is loaded and its `last exit code`.
* Two runs at once are impossible: a second one logs that and exits (lock file `data/run.lock`).
* Logs are in `data/logs/labdigest.log`; secrets are masked there.
* Tests: `bash scripts/setup.sh --dev`, then `.venv/bin/python -m pytest`. They use a fake model server and never touch the
  network, a mailbox or a real model.
