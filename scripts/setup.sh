#!/usr/bin/env bash
# labdigest: one-time setup for this folder (Mac or Linux). Safe to run again.
#
# What it does, and nothing else:
#   1. looks for Python 3.11 or newer and tells you which one it found;
#   2. creates a virtual environment in ./.venv (never touches your global Python);
#   3. installs the packages listed in requirements.txt INTO that .venv only;
#   4. creates .env from .env.example (file mode 600) and generates the secret that signs feedback links;
#   5. creates the empty working folders (data/, models/, profiles/).
#
# It never uses sudo, never installs anything globally, never edits your shell settings, never schedules
# anything, and never prints a secret. Options:
#   --dev            also install the test tools (pytest)
#   --python PATH    use this Python instead of searching (also: PYTHON=/path/to/python3.12)
#
# Works with the Bash that ships with macOS (3.2).
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

DEV=0
PY="${PYTHON:-}"
while [ $# -gt 0 ]; do
  case "$1" in
    --dev) DEV=1 ;;
    --python) shift; PY="${1:-}" ;;
    -h|--help) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown option: $1 (try --help)"; exit 2 ;;
  esac
  shift
done

say() { printf '%s\n' "$*"; }
die() { printf '\nSetup stopped: %s\n' "$*" >&2; exit 1; }

if [ "$(id -u)" = "0" ] && [ "${LABDIGEST_ALLOW_ROOT:-}" != "1" ]; then
  die "do not run this as root or with sudo. Run it as your normal user (everything is installed inside this folder)."
fi

say "labdigest setup in: $ROOT"
say ""

# ---------------------------------------------------------------- 1. Python
is_ok_python() {
  "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1
}
if [ -n "$PY" ]; then
  command -v "$PY" >/dev/null 2>&1 || die "the Python you named ($PY) was not found."
  is_ok_python "$PY" || die "$PY is older than Python 3.11. labdigest needs 3.11 or newer."
else
  for cand in python3.13 python3.12 python3.11 python3 python; do
    if command -v "$cand" >/dev/null 2>&1 && is_ok_python "$cand"; then PY="$cand"; break; fi
  done
  if [ -z "$PY" ]; then
    say "Found: $(command -v python3 >/dev/null 2>&1 && python3 --version 2>&1 || echo 'no python3')"
    die "Python 3.11 or newer is needed. On a Mac: 'brew install python@3.12' (needs Homebrew, https://brew.sh). On Ubuntu/Debian: 'sudo apt install python3.12 python3.12-venv' (your administrator may need to do this). Then run this script again."
  fi
fi
PY_PATH="$(command -v "$PY")"
say "Python: $("$PY" --version 2>&1)  ($PY_PATH)"

# ---------------------------------------------------------------- 2. virtual environment (inside this folder only)
if [ -d .venv ]; then
  if [ -x .venv/bin/python ] && is_ok_python .venv/bin/python; then
    say "Virtual environment: .venv already exists ($(.venv/bin/python --version 2>&1)); reusing it."
  else
    die ".venv exists but its Python is missing or older than 3.11. Delete the folder (rm -rf .venv) and run this script again."
  fi
else
  say "Creating the virtual environment in .venv ..."
  "$PY" -m venv .venv || die "could not create .venv. On Ubuntu/Debian this usually means the 'python3-venv' package is missing."
fi
VPY="$ROOT/.venv/bin/python"

# ---------------------------------------------------------------- 3. packages (into .venv only)
say ""
say "Installed in .venv before this run:"
"$VPY" -m pip list --format=columns 2>/dev/null | sed 's/^/  /' | head -40 || true
say ""
say "Installing packages from requirements.txt into .venv (this needs the internet and takes a minute) ..."
"$VPY" -m pip install --disable-pip-version-check -r requirements.txt || die "pip could not install the requirements. Check your internet connection and run this script again."
if [ "$DEV" = "1" ]; then
  "$VPY" -m pip install --disable-pip-version-check -r requirements-dev.txt || die "pip could not install the test tools."
fi
"$VPY" -m pip install --disable-pip-version-check -e . --no-deps || die "pip could not install labdigest itself into .venv."

# ---------------------------------------------------------------- 4. .env (secrets and addresses live only here)
if [ ! -f .env ]; then
  cp .env.example .env
  say "Created .env from .env.example."
else
  say ".env already exists: left as it is."
fi
chmod 600 .env
"$VPY" - <<'PY'
import secrets
from pathlib import Path
from labdigest.util import load_env, update_env_file

root = Path(".").resolve()
env = load_env(root, environ={})
if env.get("FEEDBACK_SECRET"):
    print("FEEDBACK_SECRET: already set.")
else:
    update_env_file(root / ".env", {"FEEDBACK_SECRET": secrets.token_hex(32)})
    print("FEEDBACK_SECRET: generated and saved to .env (not shown).")
PY

# ---------------------------------------------------------------- 5. folders
mkdir -p data/logs data/outbox data/inbox models profiles bin
say "Working folders are ready: data/, models/, profiles/, bin/ (all gitignored except profiles/example)."

# ---------------------------------------------------------------- done
say ""
say "Setup finished. Two things are left for YOU to do:"
say ""
say "  1. Open .env in your own editor and fill in OWNER_EMAIL (the address your digests go to)."
say "     Do not paste any value from .env into a chat or an email."
say ""
say "  2. Start the guided setup. It walks through every remaining step, one at a time:"
say "         source .venv/bin/activate"
say "         labdigest setup"
say "     (Without activating, use:  .venv/bin/labdigest setup )"
say ""
say "Afterwards:  labdigest doctor   then   labdigest smoke-test"
