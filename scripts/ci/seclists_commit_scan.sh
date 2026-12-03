#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 Donovan Worrell
#
# SPDX-License-Identifier: Apache-2.0
# Catalyst-File-ID: urn:uuid:8bae7995-329f-4a46-b84f-fe9b80662fa6

# Choose the commit range for the SecLists commit scan and run it.
# Reads EVENT, PR_BASE and BEFORE from the environment (set by
# .github/workflows/seclists-security.yml from github.* contexts, never
# interpolated into the script). A pull request scans base..HEAD, a push scans
# before..HEAD; a manual or scheduled run, a new branch or a missing base
# scans every tracked file, so a doubtful case is scanned more, not less.
set -uo pipefail
here=$(dirname "$0")
case "${EVENT:-}" in
  pull_request) base=${PR_BASE:-} ;;
  push) base=${BEFORE:-} ;;
  *) base= ;;
esac
if [[ "$base" =~ ^[0-9a-f]{40}$ && ! "$base" =~ ^0+$ ]] && git cat-file -e "${base}^{commit}" 2>/dev/null; then
  exec "$here/seclists_run.sh" "commit scan" python3 "$here/commit_secret_scan.py" --base "$base" --head HEAD
fi
exec "$here/seclists_run.sh" "tree scan" python3 "$here/commit_secret_scan.py" --tree
