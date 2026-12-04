#!/usr/bin/env bash
# A TRIAL of the real nightly run, with a REAL email to your own address, before anything is scheduled.
#
# It runs the same command the 3am job will run (`labdigest --config config.desktop.yaml run --send`, see
# scripts/run_scheduled.sh), with three differences you control:
#   * it judges at most --papers papers (default 60, roughly an hour), so you are not waiting on the whole backlog
#   * it asks you to type "yes" before it sends anything (skip with --yes)
#   * it keeps a copy of everything it prints in data/logs/trial-run-DATE.txt, so you can look back at it
#
# What happens, in order (this is the nightly pipeline, nothing special):
#   1. reads feedback replies from the lab mailbox (IMAP), when the config uses IMAP
#   2. fetches new papers (skip with --no-fetch)
#   3. prefilters, then judges the papers with the local model (at most --papers of them)
#   4. builds the digest: at most 5 top hits and 10 near misses
#   5. EMAILS it to the address in OWNER_EMAIL, and only there. If no paper reaches the threshold, no email is
#      sent (by design) and the script says so.
#
# It sets up no scheduler, installs nothing, and never reads .env (labdigest reads it itself; nothing from it is
# printed). Safe to run again: papers already judged are not judged again, and papers already emailed are not
# emailed again.
#
# Usage:  scripts/trial_run.sh [options]
#   --papers N      judge at most N papers (default 60; about 1 minute each)
#   --no-fetch      do not fetch; use the papers already stored
#   --since DATE    fetch papers published since DATE (YYYY-MM-DD)
#   --profile NAME  only this profile (default: every enabled profile)
#   --config FILE   config file (default: $LABDIGEST_CONFIG, else config.desktop.yaml, the nightly job's config)
#   --yes           do not ask for confirmation
#   -h, --help      show this text
#
# Next steps after it worked: check your inbox (and spam), click Useful on one paper (or reply with a line
# such as "1 +"), then run: labdigest feedback poll

set -u
set -o pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1

usage() { sed -n '2,/^# such as/p' "$0" | sed 's/^# \{0,1\}//'; }
die() { echo "ERROR: $*" >&2; exit 1; }
say() { echo "$*"; }

PAPERS=60
DO_FETCH=1
SINCE=""
PROFILE=""
CONFIG="${LABDIGEST_CONFIG:-config.desktop.yaml}"
ASSUME_YES=0

need_value() { [ "$2" -ge 2 ] || die "$1 needs a value"; }

while [ $# -gt 0 ]; do
  case "$1" in
    --papers)   need_value "$1" $#; PAPERS="$2"; shift 2 ;;
    --no-fetch) DO_FETCH=0; shift ;;
    --since)    need_value "$1" $#; SINCE="$2"; shift 2 ;;
    --profile)  need_value "$1" $#; PROFILE="$2"; shift 2 ;;
    --config)   need_value "$1" $#; CONFIG="$2"; shift 2 ;;
    --yes)      ASSUME_YES=1; shift ;;
    -h|--help)  usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; echo >&2; usage >&2; exit 2 ;;
  esac
done

case "$PAPERS" in ''|*[!0-9]*) die "--papers must be a whole number, got '$PAPERS'" ;; esac
[ "$PAPERS" -ge 1 ] || die "--papers must be at least 1"
if [ -n "$SINCE" ]; then
  case "$SINCE" in [0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]) ;; *) die "--since must look like 2026-12-01, got '$SINCE'" ;; esac
fi

LD=".venv/bin/labdigest"
[ -x "$LD" ] || die "No .venv yet: run scripts/setup.sh first."
[ -f "$CONFIG" ] || die "Config file '$CONFIG' not found. Use --config FILE (config.desktop.yaml is the one the nightly job uses)."

ARGS=(--config "$CONFIG" run --send --max-papers "$PAPERS")
[ "$DO_FETCH" -eq 1 ] || ARGS+=(--no-fetch)
[ -z "$SINCE" ] || ARGS+=(--since "$SINCE")
[ -z "$PROFILE" ] || ARGS+=(--profile "$PROFILE")

say "Config: $CONFIG    Profile: ${PROFILE:-every enabled profile}    Judging at most $PAPERS papers (about $PAPERS minutes)"
if [ "$DO_FETCH" -eq 1 ]; then say "Fetching new papers first${SINCE:+ (since $SINCE)}."; else say "Not fetching: using the papers already stored."; fi
say
say "This SENDS a real email to the address in OWNER_EMAIL if any paper reaches the threshold."
say "It is sent from the lab mailbox and goes nowhere else. If nothing qualifies, nothing is sent."
if [ "$ASSUME_YES" -ne 1 ]; then
  [ -t 0 ] || die "Not running in a terminal: pass --yes to confirm."
  printf 'Type yes to start: '
  read -r ANSWER
  case "$ANSWER" in yes|YES|Yes) ;; *) say "Not started (you did not type yes). Nothing was sent."; exit 0 ;; esac
fi

mkdir -p data/logs
LOG="data/logs/trial-run-$(date '+%Y%m%d-%H%M%S').txt"
say
say "Started $(date '+%H:%M'). Judging can take a long time; Ctrl-C is safe and the next run carries on."
say "A copy of this output is going to $LOG"
say

CAFFEINATE="${CAFFEINATE:-/usr/bin/caffeinate}"   # keeps the Mac awake while it works (macOS only)
if [ -x "$CAFFEINATE" ]; then
  "$CAFFEINATE" -i -s "$LD" "${ARGS[@]}" 2>&1 | tee "$LOG"
else
  "$LD" "${ARGS[@]}" 2>&1 | tee "$LOG"
fi
RC=${PIPESTATUS[0]}

say
say "================ Result ================"
if grep -Eq '^  [^ ]+: sent' "$LOG"; then
  say "An email was sent to your own address. Check the inbox, and the spam folder the first time:"
  say "if it is in spam, click Not spam and add the lab address to your contacts."
  say
  say "Then test feedback: click Useful (or Not useful) on one paper and press Send on the draft that opens,"
  say "or reply with a line such as   1 +   and afterwards run:"
  say "    $LD --config $CONFIG feedback poll"
elif grep -Eq '^  [^ ]+: empty' "$LOG"; then
  say "No email was sent: none of the papers judged reached the score threshold. That is how it is meant to behave."
  say "Judge more papers (the ones already judged are kept):"
  say "    scripts/trial_run.sh --no-fetch --papers $((PAPERS * 3))"
  say "To prove that email delivery itself works whatever the scores, send a sample digest to yourself:"
  say "    $LD setup --only mail-test"
elif grep -Eq 'another labdigest run|run\.lock|: locked|\(locked\)' "$LOG"; then
  say "Another labdigest run is still going (probably scripts/first_digest.sh). Wait for it to finish, or stop it with"
  say "Ctrl-C in its window, then run this again."
elif grep -Eq '^  [^ ]+: refused' "$LOG"; then
  say "The send was refused: the digest address is not on the allowed list. Check OWNER_EMAIL in .env (in your own editor)."
elif [ "$RC" -ne 0 ]; then
  say "The run did not finish cleanly (exit status $RC). The lines above say why; show me $LOG."
else
  say "The run finished but no digest line was found above. Show me $LOG."
fi
exit "$RC"
