#!/usr/bin/env bash
# Runs `labdigest run` from this folder's .venv. Any options are passed straight through.
#
#   scripts/run_nightly.sh              a DRY RUN: digests are written to data/outbox/, nothing is emailed
#   scripts/run_nightly.sh --send       really emails the digests (only to the addresses in .env)
#
# Which config file: LABDIGEST_CONFIG in your shell, e.g.  LABDIGEST_CONFIG=config.server.yaml scripts/run_nightly.sh --send
# If it is not set, labdigest decides: a LABDIGEST_CONFIG line in .env, else config.local.yaml.
# This script schedules nothing. For the nightly timer see README.md and `labdigest install-timer --print-only`.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
[ -x .venv/bin/labdigest ] || { echo "No .venv yet: run scripts/setup.sh first." >&2; exit 1; }
if [ -n "${LABDIGEST_CONFIG:-}" ]; then
  exec .venv/bin/labdigest --config "$LABDIGEST_CONFIG" run "$@"
fi
exec .venv/bin/labdigest run "$@"
