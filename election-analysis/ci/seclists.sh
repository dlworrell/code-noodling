#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 Donovan Worrell
#
# SPDX-License-Identifier: Apache-2.0
# Catalyst-File-ID: urn:uuid:05ca6d13-e7c4-4a83-8b5d-90bd8d60269c

# SecLists input fuzzing for election-analysis, run by
# .github/workflows/seclists-security.yml (ADR-0001 in the root docs/adr/).
# The root workflow fetches the pinned corpus and sets SECLISTS_DIR; the logic
# lives here (Catylist ADR-0004). Exit status: 0 pass, 1 violation,
# 2 indeterminate (no corpus). Paths are relative to the repository root.
set -uo pipefail
if [[ -z "${SECLISTS_DIR:-}" || ! -d "$SECLISTS_DIR" ]]; then
  echo "indeterminate: SECLISTS_DIR is not a fetched corpus" >&2
  exit 2
fi
cd "$(dirname "$0")/.."
SECLISTS_REQUIRED=1 python3 -m unittest -v tests/seclists_fuzz_inputs.py
status=$?
(( status == 0 )) || exit 1
