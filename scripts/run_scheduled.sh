#!/bin/bash
# The command the Mac's launchd agent runs every night (see `labdigest install-timer` and README.md).
# It runs `labdigest run --send`, which REALLY EMAILS the digests (only to the addresses in .env).
# For a dry run that only writes files, use scripts/run_nightly.sh instead.
#
# While it runs, `caffeinate` stops the Mac from going to sleep. It cannot wake a sleeping Mac.
# If the run fails, a last-resort notice goes to the admin address (deploy/alert.py, standard library only),
# including the end of data/logs/launchd.log. This script schedules nothing by itself.
#
# Written for the bash 3.2 that ships with macOS: no arrays, no [[ ]], no ${var,,}.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1
CONFIG="${LABDIGEST_CONFIG:-config.desktop.yaml}"
LOG="data/logs/launchd.log"
LD=".venv/bin/labdigest"
CAFFEINATE="${CAFFEINATE:-/usr/bin/caffeinate}"   # the tests point this at a stand-in

if [ ! -x "$LD" ]; then
  echo "labdigest: there is no .venv here yet. Run: bash scripts/setup.sh" >&2
  exit 1
fi
mkdir -p data/logs

echo "=== $(date '+%Y-%m-%d %H:%M:%S') nightly run starts (config $CONFIG) ==="
if [ -x "$CAFFEINATE" ]; then
  "$CAFFEINATE" -i -s "$LD" --config "$CONFIG" run --send
else
  "$LD" --config "$CONFIG" run --send
fi
rc=$?
echo "=== $(date '+%Y-%m-%d %H:%M:%S') nightly run ended with exit status $rc ==="

if [ "$rc" -ne 0 ]; then
  PY=".venv/bin/python"
  [ -x "$PY" ] || PY="python3"
  "$PY" deploy/alert.py --send --log-file "$LOG" --reason "the nightly run ended with exit status $rc" || true
fi
exit "$rc"
