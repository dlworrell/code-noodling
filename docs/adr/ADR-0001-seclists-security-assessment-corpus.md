<!--
SPDX-FileCopyrightText: 2026 Donovan Worrell

SPDX-License-Identifier: Apache-2.0
Catalyst-File-ID: urn:uuid:3f1d9a52-6c84-4e0b-b7a2-0d5e8c41f9a6
-->

# ADR-0001: SecLists Security-Assessment Corpus for Commit and CI Checks

Status: Proposed
Date: 2026-12-03
Owner: dlworrell
Decision authority: Donovan Worrell
AI-assisted drafting: Claude; no independent review asserted (Catylist ADR-0007 §2.6).
Implements: [Catylist Code of Conduct](https://github.com/dlworrell/Catylist/blob/main/CODE_OF_CONDUCT.md)
Law 5 (secrets) and Law 6 (evidence); Catylist
[ADR-0004](https://github.com/dlworrell/Catylist/blob/main/docs/adr/ADR-0004-governed-project-scopes.md),
[ADR-0007](https://github.com/dlworrell/Catylist/blob/main/docs/adr/ADR-0007-governed-check-in-and-shared-automation.md),
[ADR-0009](https://github.com/dlworrell/Catylist/blob/main/docs/adr/ADR-0009-codeql-assisted-security-review.md);
AES-SEC-001 and AES-SEC-002 (complementary evidence, not new obligations).

## Context

The repository already has strong platform controls: signed, pull-request-only
default branches (Catylist ADR-0006), SHA-pinned actions, an AES-SEC-001 C/C++
scan, a public-runner policy, and per-scope provenance. Three gaps remain.

1. **Commits.** Law 5 forbids committing a secret, private key or token. It is
   enforced by GitHub secret scanning and review. Nothing in this repository
   checks a change for weak credentials, secret-shaped assignments or
   sensitive files (`.env`, `id_rsa`, `.git/config`, database dumps) before
   it reaches review.
2. **Trust boundaries.** Each codebase reads input it does not control:
   election-analysis fetches official result files over HTTPS, parses XLSX
   XML and numeric fields, and writes HTML reports; crypto_pipeline exposes a
   ctypes boundary into C; `dice_cpu` parses its command line. Existing tests
   use hand-picked inputs. None feed them the hostile inputs a security tester
   would use.
3. **Testing infrastructure.** Workflow invariants (no `pull_request_target`,
   pinned actions, no untrusted `${{ }}` in `run:`) are followed today but are
   checked only by review. CI helper scripts receive attacker-chosen file
   names from pull requests.

[SecLists](https://github.com/danielmiessler/SecLists) (MIT License) is the
widely used collection of security-assessment lists: secret keywords, common
and default passwords, sensitive file names, and fuzzing payloads (XSS, LFI,
command injection, format strings, XXE, numeric edge cases, naughty strings).
Catylist ADR-0007 §2.4 prefers an established, maintained resource to a
Catalyst-specific one.

## Decision

1. **Adopt a pinned SecLists subset as test data.** `scripts/ci/seclists.toml`
   names one full SecLists commit and, for each list used, its path, SHA-256
   and the checks that read it. `scripts/ci/seclists.py fetch` downloads only
   those files from `raw.githubusercontent.com` at that commit and refuses any
   file whose digest differs. Nothing is vendored; the cache (`.cache/`) is
   git-ignored. Changing the commit or a list is a dependency change made in a
   reviewed pull request that refreshes every digest.
2. **Checks.** Each check names its rule and its SecLists source:
   - *commit scan* (`scripts/ci/commit_secret_scan.py`): the lines, paths and
     commit messages a change adds; or every tracked file (`--tree`). Rules:
     `token`, `secret-assignment`, `weak-credential`, `sensitive-file`,
     `expired-waiver`. Matched values are never printed (Law 5).
   - *workflow lint* (`scripts/ci/workflow_security_lint.py`): privileged
     triggers, unpinned actions, expression injection, missing permissions,
     pipe-to-shell; advisories for persisted checkout credentials and secrets
     in pull-request-reachable jobs.
   - *hostile-input tests*: SecLists payloads as committed file names for
     `scope_changed.sh` and as runner labels for `check_public_runners.py`.
   - *scope fuzzing*, logic inside each scope's `ci/` (ADR-0004):
     election-analysis (HTML report, URL allowlist, numeric fields, XLSX XML),
     crypto_pipeline (ctypes binding), and `dice_cpu` (command line).
3. **Report-only pilot.** The checks run in
   `.github/workflows/seclists-security.yml` with `SECLISTS_MODE=report-only`:
   outcomes (`pass`, `violation`, `indeterminate`) go to the job summary and an
   annotation, and no job fails on a finding (Catylist ADR-0007 §2.5). Scope
   fuzz files are named `seclists_*.py`, outside the scopes' required
   `test_*.py` results. Promotion to `enforce` needs AES adoption of the rules
   and the owner's approval of a repository-specific transition (ADR-0009
   decision 8). A missing corpus is `indeterminate`, never `pass`.
4. **Trust boundary.** The workflow runs on `pull_request` and pushes with
   `contents: read`, no secrets and `persist-credentials: false`; it never uses
   `pull_request_target` or `workflow_run` (ADR-0004 rule 4, ADR-0009
   decision 9). These checks are regression signals, not a trust boundary: a
   pull request can edit them (ADR-0007 §2.3).
5. **Waivers.** A finding that is accepted is recorded in
   `scripts/ci/seclists-allowlist.toml` with rule, path, owner, reason and
   expiry; an expired or incomplete entry is itself a violation (Code Law 2).
   A waiver never covers another scope (ADR-0004 rule 6).

## Alternatives considered

| Alternative | Reason not selected |
|---|---|
| Vendor SecLists (or a subset) into the repository | Adds about 1 MB of third-party text needing REUSE annotation and review on every update; a pinned, digest-verified download gives the same reproducibility |
| Clone all of SecLists in CI | Over 1 GB; slow, and pulls web shells and malware samples the checks never use |
| Hand-written payload lists only | Small, unreviewed and drift from what testers actually use; kept only as an offline seed set |
| A third-party secret scanner (gitleaks, trufflehog) | Worth adding later as a pinned AEMS tool; it does not cover the fuzzing and CI-infrastructure checks, and adopting a scanner binary belongs to AEMS (ADR-0007 §2.2) |
| Enforce immediately | Violates ADR-0007 §2.5; the first runs already report real defects that need owner-prioritized fixes |

## Consequences

- Every pull request gets a commit scan, a workflow lint and scope fuzz results
  in its checks, without blocking merges.
- The first run reports defects (see
  [`docs/engineering/SECLISTS-SECURITY-CHECKS.md`](../engineering/SECLISTS-SECURITY-CHECKS.md)).
  Each fix is its own topic change.
- CI depends on `raw.githubusercontent.com` being reachable; when it is not,
  the result is `indeterminate`.
- Payload samples are deterministic (seeded by list path), so a failure
  reproduces with the same inputs.
- Recovery: the checks are self-contained, and no ruleset requires them while
  they are report-only. A rollback removes:
  - the workflow `.github/workflows/seclists-security.yml`;
  - the shared tools `scripts/ci/seclists.py`, `scripts/ci/seclists.toml`,
    `scripts/ci/seclists-allowlist.toml`, `scripts/ci/seclists_run.sh`,
    `scripts/ci/seclists_commit_scan.sh`, `scripts/ci/commit_secret_scan.py`
    and `scripts/ci/workflow_security_lint.py`;
  - their tests `tests/ci/seclists_support.py`,
    `tests/ci/test_seclists_corpus.py`, `tests/ci/test_commit_secret_scan.py`,
    `tests/ci/test_workflow_security_lint.py` and
    `tests/ci/test_ci_hostile_inputs.py`;
  - the scope entry points and fuzz files `election-analysis/ci/seclists.sh`,
    `election-analysis/tests/seclists_fuzz_inputs.py`,
    `crypto_pipeline/ci/seclists.sh`,
    `crypto_pipeline/tests/seclists_fuzz_binding.py` and
    `prime-number-suite/tests/seclists_fuzz_dice.py`;
  - [`docs/engineering/SECLISTS-SECURITY-CHECKS.md`](../engineering/SECLISTS-SECURITY-CHECKS.md);
  - the SecLists row of the workflow table in `README.md` and the `/.cache/`
    corpus-cache entry in `.gitignore`.

  This ADR stays as the record, with its status set to Superseded or
  Rejected here and in `docs/adr/README.md`.

  The SL-1 to SL-6 fixes are independent changes and stay in place: SL-1 and
  SL-2 in `prime-number-suite/dice/src/dice_cpu.cpp` with
  `prime-number-suite/dice/tests/limits.sh` and `spec_parsing.sh`; SL-3 to
  SL-6 in `election-analysis/election_reporting/areas.py`, `ingest.py` and
  `watch/http.py` with `election-analysis/tests/test_input_hardening.py`.
  Their regression tests run without SecLists; only the docstring of
  `test_input_hardening.py` points at the findings document.
