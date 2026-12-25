<!--
SPDX-FileCopyrightText: 2026 Donovan Worrell

SPDX-License-Identifier: Apache-2.0
Catalyst-File-ID: urn:uuid:e4a7b1c9-52d0-4f8e-a3b6-7c19d0e2f5a8
-->

# SecLists Security Checks

Status: report-only pilot
Decision: [ADR-0001](../adr/ADR-0001-seclists-security-assessment-corpus.md) (Proposed)
Workflow: [`.github/workflows/seclists-security.yml`](../../.github/workflows/seclists-security.yml)

These checks apply [SecLists](https://github.com/danielmiessler/SecLists), the
security tester's list collection, to this repository's commits, its CI, and the
places where each codebase reads input it does not control.

## What runs, and which lists it reads

| Check | Target | SecLists lists (pinned in `scripts/ci/seclists.toml`) | Code |
|---|---|---|---|
| Commit scan | Lines, paths and commit messages a change adds; `--tree` scans every tracked file | `Discovery/Variables/secret-keywords.txt`, `Passwords/Common-Credentials/10k-most-common.txt`, `Discovery/Web-Content/{UnixDotfiles.fuzz,versioning_metafiles,Common-DB-Backups}.txt` | `scripts/ci/commit_secret_scan.py` |
| Workflow lint | `.github/workflows/*.yml` | (static rules; tests use SecLists-style hostile contexts) | `scripts/ci/workflow_security_lint.py` |
| CI hostile inputs | `scripts/ci/scope_changed.sh`, `scripts/ci/check_public_runners.py` | `Fuzzing/command-injection-commix.txt`, `Fuzzing/Metacharacters.fuzzdb.txt`, `Fuzzing/big-list-of-naughty-strings.txt` | `tests/ci/test_ci_hostile_inputs.py` |
| election-analysis fuzz | HTML report, URL allowlist, vote-count parsers, XLSX XML | `Fuzzing/XSS/...`, `Fuzzing/LFI/LFI-Jhaddix.txt`, `Fuzzing/curl-protocols.txt`, `Fuzzing/numeric-fields-only.txt`, `Fuzzing/XXE-Fuzzing.txt`, naughty strings | `election-analysis/tests/seclists_fuzz_inputs.py` via `election-analysis/ci/seclists.sh` |
| crypto_pipeline fuzz | `linking_ctypes.secure_multiply_wrapper` (Python to C) | `Fuzzing/numeric-fields-only.txt`, naughty strings | `crypto_pipeline/tests/seclists_fuzz_binding.py` via `crypto_pipeline/ci/seclists.sh` |
| dice_cpu fuzz | `--spec`, `--faces`, `--count` | command injection, format strings, metacharacters, numeric edges, naughty strings | `prime-number-suite/tests/seclists_fuzz_dice.py` |

Every check reports one of three outcomes (Catylist ADR-0007 §2.3): `pass`,
`violation`, or `indeterminate` (for example, the corpus could not be fetched).
`scripts/ci/seclists_run.sh` writes the outcome to the job summary. While
`SECLISTS_MODE=report-only`, it exits 0.

## Running locally

```bash
python3 scripts/ci/seclists.py fetch                   # pinned subset into .cache/seclists/<commit>
export SECLISTS_DIR=$(python3 scripts/ci/seclists.py path)

python3 scripts/ci/commit_secret_scan.py --base origin/dev-daily   # or --tree
python3 scripts/ci/workflow_security_lint.py
python3 -m pip install PyYAML==6.0.2
SECLISTS_REQUIRED=1 python3 -m unittest discover -s tests/ci

election-analysis/ci/seclists.sh
crypto_pipeline/ci/seclists.sh
cmake -S prime-number-suite -B build -DBUILD_CUDA_SIEVE_MGPU=OFF -DBUILD_PHYSX_DICE=OFF
cmake --build build --target dice_cpu
DICE_CPU=$PWD/build/dice_cpu python3 prime-number-suite/tests/seclists_fuzz_dice.py
```

If `SECLISTS_DIR` is not set, the scope fuzz files fall back to a small set of
built-in seed payloads, so they still exercise each boundary offline. CI sets
`SECLISTS_REQUIRED=1`, which turns a missing corpus into a failure instead.

## Updating the corpus

1. Choose a new SecLists commit and check out those files.
2. Run `python3 scripts/ci/seclists.py pin --from <checkout>` and copy the
   digests into `scripts/ci/seclists.toml` together with the new `commit`.
3. Review the list diffs in the pull request. This is a dependency change
   (Code Law 1, ADR-0001).

## Waivers

Accepted commit-scan findings go in `scripts/ci/seclists-allowlist.toml`. Each
entry needs a rule, path, owner, reason and expiry date. An expired or
incomplete entry is reported as a violation.

## Promotion

Report-only results never block a merge. To make a check blocking:

1. AES adopts the rule;
2. the first-run findings below are fixed or waived;
3. the owner approves the transition;
4. the check name is added to the ruleset;
5. `SECLISTS_MODE` is set to `enforce`.

This follows Catylist ADR-0007 §2.5 and ADR-0009 decision 8.

## First-run findings (2026-12-03, SecLists `c4a05c45d5d2`)

Clean results:

- The commit scan finds nothing in the tracked tree or in the last 30 commits.
- The workflow lint finds no violations. It reports 8 advisories, all
  `persisted-credentials`: `crypto_ci`, `crypto_constant_flow` (3),
  `crypto_formal`, `dice-autotools` and `prime-suite` (2) check out without
  `persist-credentials: false`.
  **Fixed:** all eight now set it, and the lint reports no advisories of this kind.
- The report renderer escaped every payload in the full XSS and polyglot lists.
- No XXE payload read a local file.
- The ctypes binding matched Python on every numeric edge case and refused
  every non-integer.
- The CI helpers never executed a hostile file name.

Defects found. All six have since been fixed on `dev-daily` (the fix commits
are listed below the table); the Finding and Reproduce columns describe the
code as it was at the first run, and Reproduce also gives the current result:

| ID | Severity | Where | Finding (at the first run) | Reproduce | Suggested fix (at the first run) |
|---|---|---|---|---|---|
| SL-1 | Medium (availability) | `prime-number-suite/dice/src/dice_cpu.cpp` `main` | **Fixed:** strict bounded parsing and size limits; `dice/tests/limits.sh`. `--faces` and `--count` used `std::stoi` with no exception handling, so a non-numeric or out-of-range value aborted with SIGABRT. A huge face count (`--faces 2147483647`, `--spec 1d1000000000`) also aborted on `std::bad_alloc` from `counts(faces)`. This was 260 SecLists cases. | `dice_cpu --faces abc`; `dice_cpu --spec 1d1000000000` aborted before the fix; both now exit 2 | Parse with `std::from_chars` and check the range. Cap faces (for example at 2^20) and exit 2 on bad input. |
| SL-2 | Low (input validation, UB) | same file, `parse_spec` | **Fixed:** the whole spec must match and numbers past `INT_MAX` are refused; cases in `dice/tests/spec_parsing.sh`. Text after a valid spec was ignored, so `3d6;id`, `3d6%n` and `3d6"><script>` were accepted (106 cases). `read_int` accumulated in a `long` with no overflow check, which was undefined behavior for long digit strings. | `dice_cpu --spec '3d6;id' --count 1` exited 0 before the fix; it now exits 2 | Reject trailing characters (`i != s.size()`). Bound the digits before multiplying. |
| SL-3 | Medium (fail-closed) | `election-analysis/election_reporting/areas.py` `_votes` | **Fixed:** exact integer parse, finite whole floats only; `election-analysis/tests/test_input_hardening.py`. `inf`, `Infinity` and `NaN` passed `float()`. Then `int()` raised `OverflowError` or `ValueError` instead of `ElectionReportError`, so a malformed workbook crashed the run instead of being refused with a message. | `areas._votes("inf", "x")` raised `OverflowError` before the fix; it now raises `ElectionReportError` | Use `math.isfinite()` before `int()`, or parse with `int()` / `Decimal` the way `ingest._parse_int` does. |
| SL-4 | Low | `election-analysis/election_reporting/ingest.py` `_parse_float` | **Fixed:** non-finite results raise `ElectionReportError`; `test_input_hardening.py`. It returned `inf`, `-inf` and `nan` for "Infinity" and "NaN". These reached contest ordering as non-finite floats. | `ingest._parse_float("NaN", "x")` returned `nan` before the fix; it now raises `ElectionReportError` | Reject non-finite results with `ElectionReportError`. |
| SL-5 | Low (fail-closed) | same file, `_xlsx_shared_strings` | **Fixed:** `ET.ParseError` becomes `ElectionReportError`; `test_input_hardening.py`. `ET.fromstring` was not wrapped, so a malformed or entity-bearing `xl/sharedStrings.xml` raised `xml.etree.ElementTree.ParseError` instead of `ElectionReportError` (both XLSX readers, 30 XXE-list payloads). No local file was read. | An XLSX with a SecLists XXE payload as `sharedStrings.xml` raised `ParseError` before the fix; it is now refused with `ElectionReportError` | Catch `ET.ParseError` as `_xlsx_sheet_paths` already does. |
| SL-6 | Low (SSRF hardening) | `election-analysis/election_reporting/watch/http.py` `check_url` | **Fixed:** the decoded path must stay under its prefix; `test_input_hardening.py`. The capture-prefix branch rejected a literal `..` but accepted `%2e%2e/` (and `%252e`), which many servers decode into a path outside the prefix, on the same host. | `check_url("https://results.sos.ga.gov/results/public/%2e%2e/%2e%2e/x")` was accepted before the fix; it is now refused with `ElectionReportError` | Percent-decode the path, normalize it, and require that it stays under the prefix. Also reject `%2f` and backslashes. |

Each fix was a separate topic change from `dev-daily` (Catylist ADR-0013):
SL-1 `3a50fc6`, SL-2 `5126234`, SL-3 `c77a032`, SL-4 `8430b66`, SL-5
`f4d370d` and SL-6 `7be7cf5`, merged into `dev-daily` with pull request
#322 and promoted to `fitment` with #321. The matching fuzz cases have
passed since those fixes landed, and the regression tests named in each row
keep the fixed behavior in place.
