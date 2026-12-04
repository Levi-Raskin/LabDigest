#!/usr/bin/env bash
# Tunes your profile's score threshold from your own papers and the papers you cite (leaving out cited
# paleoanthropology you would not read), then writes a test digest as a local file. Sends NO email.
# Same options as scripts/first_digest.sh (--stream, --cited, --papers, --since, --skip-fetch, ...); try --help.
exec "$(cd "$(dirname "$0")" && pwd)/first_digest.sh" --tune "$@"
