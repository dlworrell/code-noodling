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
- The report renderer escaped every payload in the full XSS and polyglot lists.
- No XXE payload read a local file.
- The ctypes binding matched Python on every numeric edge case and refused
  every non-integer.
- The CI helpers never executed a hostile file name.

Defects found:

| ID | Severity | Where | Finding | Reproduce | Suggested fix |
|---|---|---|---|---|---|
| SL-1 | Medium (availability) | `prime-number-suite/dice/src/dice_cpu.cpp` `main` | **Fixed:** strict bounded parsing and size limits; `dice/tests/limits.sh`. `--faces` and `--count` use `std::stoi` with no exception handling, so a non-numeric or out-of-range value aborts with SIGABRT. A huge face count (`--faces 2147483647`, `--spec 1d1000000000`) also aborts on `std::bad_alloc` from `counts(faces)`. This is 260 SecLists cases. | `dice_cpu --faces abc`; `dice_cpu --spec 1d1000000000` | Parse with `std::from_chars` and check the range. Cap faces (for example at 2^20) and exit 2 on bad input. |
| SL-2 | Low (input validation, UB) | same file, `parse_spec` | **Fixed:** the whole spec must match and numbers past `INT_MAX` are refused; cases in `dice/tests/spec_parsing.sh`. Text after a valid spec is ignored, so `3d6;id`, `3d6%n` and `3d6"><script>` are accepted (106 cases). `read_int` accumulates in a `long` with no overflow check, which is undefined behavior for long digit strings. | `dice_cpu --spec '3d6;id' --count 1` exits 0 | Reject trailing characters (`i != s.size()`). Bound the digits before multiplying. |
| SL-3 | Medium (fail-closed) | `election-analysis/election_reporting/areas.py` `_votes` | **Fixed:** exact integer parse, finite whole floats only; `election-analysis/tests/test_input_hardening.py`. `inf`, `Infinity` and `NaN` pass `float()`. Then `int()` raises `OverflowError` or `ValueError` instead of `ElectionReportError`, so a malformed workbook crashes the run instead of being refused with a message. | `areas._votes("inf", "x")` | Use `math.isfinite()` before `int()`, or parse with `int()` / `Decimal` the way `ingest._parse_int` does. |
| SL-4 | Low | `election-analysis/election_reporting/ingest.py` `_parse_float` | **Fixed:** non-finite results raise `ElectionReportError`; `test_input_hardening.py`. Returns `inf`, `-inf` and `nan` for "Infinity" and "NaN". These reach contest ordering as non-finite floats. | `ingest._parse_float("NaN", "x")` | Reject non-finite results with `ElectionReportError`. |
| SL-5 | Low (fail-closed) | same file, `_xlsx_shared_strings` | **Fixed:** `ET.ParseError` becomes `ElectionReportError`; `test_input_hardening.py`. `ET.fromstring` is not wrapped, so a malformed or entity-bearing `xl/sharedStrings.xml` raises `xml.etree.ElementTree.ParseError` instead of `ElectionReportError` (both XLSX readers, 30 XXE-list payloads). No local file is read. | XLSX with SecLists XXE payload as `sharedStrings.xml` | Catch `ET.ParseError` as `_xlsx_sheet_paths` already does. |
| SL-6 | Low (SSRF hardening) | `election-analysis/election_reporting/watch/http.py` `check_url` | **Fixed:** the decoded path must stay under its prefix; `test_input_hardening.py`. The capture-prefix branch rejects a literal `..` but accepts `%2e%2e/` (and `%252e`), which many servers decode into a path outside the prefix, on the same host. | `check_url("https://results.sos.ga.gov/results/public/%2e%2e/%2e%2e/x")` is accepted | Percent-decode the path, normalize it, and require that it stays under the prefix. Also reject `%2f` and backslashes. |

Each fix is a separate topic change from `dev-daily` (Catylist ADR-0013). Once
a fix lands, the matching fuzz case starts passing.
