#!/usr/bin/env bash
# Finishes setting up your profile and produces a first digest as a LOCAL HTML FILE. With --tune it also
# tunes the score threshold from your own papers and the papers you cite (see scripts/tune_and_digest.sh).
#
# What it does, in order:
#   1. looks up the journals named in the profile (PubMed / OpenAlex)
#   2. validates the profile
#   3. enables the profile (nothing is emailed by enabling; only `run --send` sends)
#   4. fetches recent papers (retries arXiv and other sites when they answer "too many requests")
#   5. with --tune: picks the papers to tune on, then runs `labdigest calibrate` (hours; see below)
#   6. judges the newest few papers with the local model and writes the digest to data/outbox/
#
# It sends NO email, installs nothing, edits nothing outside this folder, and sets up no scheduler.
# It never reads .env. Safe to run again: papers already judged are not judged again.
#
# Tuning (--tune) in plain words:
#   * Your own papers are the positives the threshold is set from. Dataset records and duplicates are left out,
#     plus any title you list under `own: exclude:` in profiles/NAME/tuning.yaml.
#   * Papers you cite are weaker positives. Cited paleoanthropology and bioanthropology is dropped unless it is
#     about phylogenetic or hominin inference or develops a new method. The rules are in tuning.yaml.
#   * Every decision is written to profiles/NAME/.bootstrap/tuning-report.txt. Read it.
#   * Judging takes about 1.5 minutes per paper on a laptop: roughly (cited + your papers + stream) x 1.5 minutes.
#
# Usage:  scripts/first_digest.sh [options]
#   --tune            also tune the threshold (fetches 14 days by default, then calibrates; takes hours)
#   --cited N         use at most N cited papers for tuning (default: tuning.yaml, else 40)
#   --stream N        judge N recent papers to project the weekly volume (default 100; --tune only)
#   --negatives N     judge up to N obviously unrelated papers as a sanity check (default 20; --tune only)
#   --papers N        judge at most the newest N cached papers for the digest (default 40)
#   --since YYYY-MM-DD  fetch papers published since this date (default: 3 days ago, or 14 with --tune)
#   --profile NAME    which profile (default: the only profile in profiles/ other than "example")
#   --open            open the digest in your browser when it is ready
#   --no-enable       do not enable the profile
#   --skip-journals   skip step 1 (journals already resolved)
#   --skip-fetch      skip step 4 (use the papers already stored)
#   -h, --help        show this text
#
# Typical second run, after the first one worked:  scripts/first_digest.sh --skip-journals --skip-fetch --papers 150
# Config: LABDIGEST_CONFIG in your shell, else a LABDIGEST_CONFIG line in .env, else config.local.yaml.

set -u
set -o pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1

usage() { sed -n '2,/^# Config:/p' "$0" | sed 's/^# \{0,1\}//'; }
die() { echo "ERROR: $*" >&2; exit 1; }
say() { echo "$*"; }
step() { echo; echo "== $* =="; }

PROFILE=""
SINCE=""
PAPERS=40
CITED=""
STREAM=100
NEGATIVES=20
DO_TUNE=0
DO_ENABLE=1
DO_JOURNALS=1
DO_FETCH=1
DO_OPEN=0

need_value() { [ "$2" -ge 2 ] || die "$1 needs a value"; }

while [ $# -gt 0 ]; do
  case "$1" in
    --profile)  need_value "$1" $#; PROFILE="$2"; shift 2 ;;
    --since)    need_value "$1" $#; SINCE="$2"; shift 2 ;;
    --papers)   need_value "$1" $#; PAPERS="$2"; shift 2 ;;
    --cited)    need_value "$1" $#; CITED="$2"; shift 2 ;;
    --stream)   need_value "$1" $#; STREAM="$2"; shift 2 ;;
    --negatives) need_value "$1" $#; NEGATIVES="$2"; shift 2 ;;
    --tune)     DO_TUNE=1; shift ;;
    --open)     DO_OPEN=1; shift ;;
    --no-enable) DO_ENABLE=0; shift ;;
    --skip-journals) DO_JOURNALS=0; shift ;;
    --skip-fetch) DO_FETCH=0; shift ;;
    -h|--help)  usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; echo >&2; usage >&2; exit 2 ;;
  esac
done

whole_number() { case "$2" in ''|*[!0-9]*) die "$1 must be a whole number, got '$2'" ;; esac; }
whole_number --papers "$PAPERS"; [ "$PAPERS" -ge 1 ] || die "--papers must be at least 1"
whole_number --stream "$STREAM"; [ "$STREAM" -ge 1 ] || die "--stream must be at least 1"
whole_number --negatives "$NEGATIVES"
[ -z "$CITED" ] || whole_number --cited "$CITED"
if [ -n "$SINCE" ]; then
  case "$SINCE" in [0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]) ;; *) die "--since must look like 2026-12-01, got '$SINCE'" ;; esac
fi

LD=".venv/bin/labdigest"
PY=".venv/bin/python"
[ -x "$LD" ] && [ -x "$PY" ] || die "No .venv yet: run scripts/setup.sh first."

CFG=()
if [ -n "${LABDIGEST_CONFIG:-}" ]; then CFG=(--config "$LABDIGEST_CONFIG"); fi
lab() { "$LD" ${CFG[@]+"${CFG[@]}"} "$@"; }

# ---- which profile
if [ -z "$PROFILE" ]; then
  FOUND=""
  COUNT=0
  for d in profiles/*/; do
    n="$(basename "$d")"
    [ "$n" = "example" ] && continue
    [ -f "${d}profile.yaml" ] || continue
    FOUND="$n"
    COUNT=$((COUNT + 1))
  done
  if [ "$COUNT" -eq 1 ]; then
    PROFILE="$FOUND"
  elif [ "$COUNT" -eq 0 ]; then
    die "No profile found in profiles/. If you have a draft, run: labdigest bootstrap --profile NAME --accept"
  else
    die "More than one profile found; say which with --profile NAME."
  fi
fi
PROFILE_DIR="profiles/$PROFILE"
[ -f "$PROFILE_DIR/profile.yaml" ] || die "profiles/$PROFILE/profile.yaml does not exist. If a draft is waiting, run: labdigest bootstrap --profile $PROFILE --accept"

# ---- the dates
SINCE_CHECK='import sys, datetime as d
try:
    s = d.date.fromisoformat(sys.argv[1])
except ValueError:
    sys.exit(1)
print(max(1, (d.date.today() - s).days + 1))'
if [ -z "$SINCE" ]; then
  BACK=3
  [ "$DO_TUNE" -eq 1 ] && BACK=14   # the stream the volume is projected from covers 14 days
  SINCE="$("$PY" -c 'import sys, datetime as d; print((d.date.today() - d.timedelta(days=int(sys.argv[1]))).isoformat())' "$BACK")" || die "could not work out today's date"
fi
DAYS="$("$PY" -c "$SINCE_CHECK" "$SINCE")" || die "--since is not a real date: '$SINCE'"

TMPD="$(mktemp -d "${TMPDIR:-/tmp}/labdigest-first.XXXXXX")" || die "could not make a temporary folder"
trap 'rm -rf "$TMPD"' EXIT

say "Profile: $PROFILE    Papers since: $SINCE    Digest: at most $PAPERS papers"
if [ "$DO_TUNE" -eq 1 ]; then
  EST=$(( (${CITED:-30} + 10 + STREAM + NEGATIVES + PAPERS) * 3 / 2 ))
  say "Tuning is on: roughly $EST minutes of judging in total ($(( (EST + 30) / 60 )) hours). Ctrl-C is safe; the digest step carries on from what is stored."
fi
say "Nothing in this script sends email."

# ---- 1. journals
step "1/6  Look up the journals in the profile"
if [ "$DO_JOURNALS" -eq 1 ]; then
  if ! lab resolve-journals; then
    say
    say "Some journals did not resolve (the FAIL lines above). The ones that did resolve work fine, and the"
    say "unresolved ones are simply not fetched. To fix one, put its exact PubMed or OpenAlex name, or an"
    say "rss: feed URL, under \`journals:\` in your config file, then run this script again."
  fi
else
  say "skipped (--skip-journals)"
fi

# ---- 2. validate
step "2/6  Validate the profile"
VALID=1
lab profile validate "$PROFILE" || VALID=0

# ---- 3. enable
step "3/6  Enable the profile"
ENABLED_NOTE="not changed"
if [ "$DO_ENABLE" -eq 0 ]; then
  say "skipped (--no-enable)"
elif [ "$VALID" -eq 0 ]; then
  say "Not enabled: the profile has errors (above). Fix them, then run: labdigest profile enable $PROFILE"
  ENABLED_NOTE="NOT enabled (validation errors)"
elif lab profile enable "$PROFILE"; then
  ENABLED_NOTE="enabled (undo with: labdigest profile disable $PROFILE)"
else
  ENABLED_NOTE="NOT enabled (see the message above)"
fi

# ---- 4. fetch
step "4/6  Fetch recent papers"
RETRY_WAITS="${FIRST_DIGEST_RETRY_WAITS:-90 180 300}"
FETCH_OUT="$TMPD/fetch.txt"

# Source names whose result line says FAIL, minus the ones that fail for a missing key (retrying cannot help).
failed_in() { grep -E '^  [A-Za-z0-9_.-]+ +FAIL' "$1" | grep -v 'is not set' | sed 's/^  \([A-Za-z0-9_.-]*\) .*/\1/' | tr '\n' ' ' | sed 's/ *$//'; }

retry_sources() {  # $1 = failed source names; prints the ones that still fail, shows each attempt on the screen
  local s tmp still=""
  for s in $1; do
    tmp="$TMPD/retry-$s.txt"
    lab fetch --source "$s" --since "$SINCE" > "$tmp" 2>&1
    cat "$tmp" >&2
    if grep -Eq "^  $s +FAIL" "$tmp"; then still="$still $s"; fi
  done
  echo "${still# }"
}

if [ "$DO_FETCH" -eq 1 ]; then
  lab fetch --since "$SINCE" 2>&1 | tee "$FETCH_OUT"
  if grep -q 'OPENALEX_API_KEY is not set' "$FETCH_OUT"; then
    say
    say "OpenAlex needs a free API key for the journals that resolved through it. To add it: labdigest setup --only openalex-key"
  fi
  FAILED="$(failed_in "$FETCH_OUT")"
  for WAIT in $RETRY_WAITS; do
    [ -n "$FAILED" ] || break
    say
    say "These sources answered 'too many requests' or timed out: $FAILED"
    say "arXiv does this on busy or shared networks. Waiting ${WAIT}s, then trying them again."
    sleep "$WAIT"
    FAILED="$(retry_sources "$FAILED")"
  done
  if [ -n "$FAILED" ]; then
    say
    say "Still failing after the retries: $FAILED"
    say "Continuing with the papers already stored. To try again later:"
    for s in $FAILED; do say "  labdigest fetch --source $s --since $SINCE"; done
  fi
else
  say "skipped (--skip-fetch): using the papers already stored."
fi

# ---- 5. tuning
step "5/6  Tune the threshold"
THRESHOLD_NOTE="default of 7 (profile.yaml says threshold: auto)"
if [ "$DO_TUNE" -eq 0 ]; then
  say "skipped. The threshold stays at the default of 7. To tune it from your own and your cited papers:"
  say "  scripts/tune_and_digest.sh"
else
  PREP_ARGS=(--profile "$PROFILE")
  [ -z "$CITED" ] || PREP_ARGS+=(--max-cited "$CITED")
  say "5a. Choosing the papers to tune on (no model, no network):"
  if lab prepare-calibration "${PREP_ARGS[@]}"; then
    say
    say "Read profiles/$PROFILE/.bootstrap/tuning-report.txt to see what was used and what was left out."
    say "To change it, edit profiles/$PROFILE/tuning.yaml and run this script again with --skip-journals --skip-fetch."
    say
    say "5b. Judging them with the local model (the slow part):"
    CAL="$TMPD/calibrate.txt"
    if lab calibrate --profile "$PROFILE" --stream-limit "$STREAM" --negatives "$NEGATIVES" 2>&1 | tee "$CAL"; then
      T="$(sed -n 's/^Chosen threshold: \([0-9][0-9]*\).*/\1/p' "$CAL" | head -n 1)"
      if [ -n "$T" ]; then THRESHOLD_NOTE="$T (tuned from your papers; saved in profiles/$PROFILE/calibration.json)"; fi
    else
      say
      say "Calibration did not finish, so the threshold stays at its default of 7. Run it again with:"
      say "  scripts/tune_and_digest.sh --skip-journals --skip-fetch"
    fi
  else
    say
    say "Could not prepare the tuning inputs (the message above says why). Skipping calibration; the threshold stays at 7."
  fi
fi

# ---- 6. preview (the digest)
step "6/6  Judge the newest $PAPERS papers and write the digest"
MINUTES=$((PAPERS * 3 / 2))
say "The local model reads each paper in turn: about $MINUTES minutes for $PAPERS papers on a laptop."
say "You can stop with Ctrl-C; what is already judged is kept, and a second run carries on from there."
PV="$TMPD/preview.txt"
PV_FAILED=0
lab preview --profile "$PROFILE" --days "$DAYS" --max-papers "$PAPERS" 2>&1 | tee "$PV" || PV_FAILED=1

DIGEST_PATH="$(sed -n 's/^  Open: //p' "$PV" | tail -n 1)"
echo
echo "================================================================"
echo "Profile $PROFILE: $ENABLED_NOTE"
echo "Score threshold: $THRESHOLD_NOTE"
if [ -n "$DIGEST_PATH" ] && [ -f "$DIGEST_PATH" ]; then
  echo "Your digest (a local file; nothing was emailed):"
  echo "  $DIGEST_PATH"
  if [ "$DO_OPEN" -eq 1 ]; then
    if command -v open >/dev/null 2>&1; then open "$DIGEST_PATH"
    elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$DIGEST_PATH" >/dev/null 2>&1
    else echo "  (no 'open' command found; open the file yourself)"; fi
  else
    echo "  Open it with:  open \"$DIGEST_PATH\""
  fi
  echo "For more papers (only the extra ones are judged):  scripts/first_digest.sh --skip-journals --skip-fetch --papers 150"
  exit 0
fi

if grep -q 'nothing would have been shown' "$PV"; then
  echo "None of the papers judged reached the score threshold, so there is no digest file yet."
  echo "That is normal for a small sample. Judge more of them (the ones already done are kept):"
  echo "  scripts/first_digest.sh --skip-journals --skip-fetch --papers $((PAPERS * 4))"
  exit 0
fi
if grep -q 'no cached papers' "$PV"; then
  echo "No papers are stored for the last $DAYS day(s), so there was nothing to judge."
  echo "Fetch some, then run again (arXiv may have been refusing requests; wait a few minutes first):"
  echo "  labdigest fetch --since $SINCE"
  echo "  scripts/first_digest.sh --skip-journals --skip-fetch"
  exit 1
fi
[ "$PV_FAILED" -eq 1 ] && echo "The preview stopped with an error (above)."
echo "No digest file was written. Run  labdigest doctor  to check the model and settings."
exit 1
