#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 Donovan Worrell
#
# SPDX-License-Identifier: Apache-2.0
# Catalyst-File-ID: urn:uuid:d22cb86b-26cc-4ba6-b40d-3bbf353af83e

# SecLists boundary fuzzing for the crypto_pipeline ctypes binding, run by
# .github/workflows/seclists-security.yml (ADR-0001 in the root docs/adr/).
# The root workflow fetches the pinned corpus and sets SECLISTS_DIR; the logic
# lives here (Catylist ADR-0004). Exit status: 0 pass, 1 violation,
# 2 indeterminate (no corpus, or a library that does not build or load).
# Paths are relative to the repository root.
set -uo pipefail
if [[ -z "${SECLISTS_DIR:-}" || ! -d "$SECLISTS_DIR" ]]; then
  echo "indeterminate: SECLISTS_DIR is not a fetched corpus" >&2
  exit 2
fi
cd "$(dirname "$0")/.."
make clean >/dev/null && make shared || exit 2
# A library that builds but does not load must not let the tests skip and
# report pass (ADR-0001: a missing prerequisite is indeterminate).
if ! python3 -c 'import linking_ctypes'; then
  echo "indeterminate: libcryptomult.so does not load" >&2
  exit 2
fi
SECLISTS_REQUIRED=1 python3 -m unittest -v tests/seclists_fuzz_binding.py
status=$?
(( status == 0 )) || exit 1
