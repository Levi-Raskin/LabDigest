#!/usr/bin/env bash
# Runs the small end-to-end test (`labdigest smoke-test`) from this folder's .venv. Sends no email.
# Options pass through, e.g.  scripts/smoke_test.sh --offline   or   --skip-gates
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
[ -x .venv/bin/labdigest ] || { echo "No .venv yet: run scripts/setup.sh first." >&2; exit 1; }
exec .venv/bin/labdigest --config "${LABDIGEST_CONFIG:-config.local.yaml}" smoke-test "$@"
