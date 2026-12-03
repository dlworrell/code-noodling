#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 Donovan Worrell
#
# SPDX-License-Identifier: Apache-2.0
# Catalyst-File-ID: urn:uuid:405aa9b5-725e-46f0-95d4-70f160e60162

# Run one SecLists check and report its outcome (ADR-0001 in docs/adr/).
# Usage: seclists_run.sh <label> <command> [args...]
#
# The command's exit status maps to the program's three outcomes (Catylist
# ADR-0007 §2.3): 0 pass, 1 violation, anything else indeterminate. While
# SECLISTS_MODE is "report-only" (the default) the outcome is written to the
# job summary and as an annotation, and this script exits 0, so the pilot
# never blocks a merge (ADR-0007 §2.5). SECLISTS_MODE=enforce returns the
# command's status; it is set only after AES adopts the checks.
set -uo pipefail
(( $# >= 2 )) || { echo "usage: $0 <label> <command> [args...]" >&2; exit 2; }
label=$1
shift
"$@"
status=$?
case $status in
  0) outcome=pass ;;
  1) outcome=violation ;;
  *) outcome=indeterminate ;;
esac
mode=${SECLISTS_MODE:-report-only}
printf '%s: %s (exit %s, mode %s)\n' "$label" "$outcome" "$status" "$mode"
if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
  printf -- '- **%s**: %s (exit %s, %s)\n' "$label" "$outcome" "$status" "$mode" >> "$GITHUB_STEP_SUMMARY"
fi
if [[ $outcome != pass && -n "${GITHUB_ACTIONS:-}" ]]; then
  echo "::warning title=SecLists ${label}::${outcome}; see the job log and summary"
fi
if [[ $mode == enforce ]]; then
  exit "$status"
fi
exit 0
