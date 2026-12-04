# fix(security): open files before checking them in four check-then-use paths

- Fork branch: `dlworrell/rea:upstream/file-system-races` (4 commits on `morluto/rea` `main` @ f33f0e1c)
- Compare / open PR: https://github.com/morluto/rea/compare/main...dlworrell:rea:upstream/file-system-races
- Title check: matches `.github/workflows/pr-title.yml`

---

## Summary

A CodeQL scan of REA flagged check-then-use file reads (`js/file-system-race`).
In each one, a file is checked by name with `stat`/`lstat` and then opened or
read by name again. This PR moves the checks to the descriptor that is actually
read, in four places that are still affected on `main`. Found while maintaining
a vendored copy of REA.

A fifth finding, `scripts/build-windows-native.mjs` downloading before
verifying, is already fixed on `main` by a19b3db (#14259) and is not included.

## Problem and expected behavior

Each path admits a file under one check, then reads whatever the name points to
later. A file replaced between the two calls can exceed the size limit it was
admitted under. A FIFO substituted in that window makes a blocking open or read
hang.

| Path | Before | After |
| --- | --- | --- |
| `src/application/desktop/DesktopBuildBundle.ts` `readAptKey` | `stat` (regular file, ≤ 1 MiB), then `readFile(path)` | `readHostFile(path, MAX_KEY_BYTES)`: one descriptor, type and size checked on it, bounded read |
| `src/application/decompileDirectory/exportTree.ts` `readJournal` | `lstat` (regular file), then `open(O_NOFOLLOW)` without `O_NONBLOCK` | `open(O_NOFOLLOW \| O_NONBLOCK)` first. The existing `readOpenedJournal` fstat check refuses non-regular files. On Windows (no `O_NOFOLLOW`), `lstat` after the open refuses a symlink |
| `src/javascript/analysis/JavaScriptAnalysisWorker.ts` `#readCheckpoint` | `stat` size against the budget and heap, then `readFile(path)` | new `readStaticCheckpointFile` (`JavaScriptStaticCheckpointFile.ts`): `open(O_NOFOLLOW \| O_NONBLOCK)`, fstat type and size, heap admission callback, `readStableFileBytes`, close via `withOwnedFileHandle` |
| `scripts/electron-active-hook-boundaries.cjs` dlopen digest | `statSync` (≤ 16 MiB), then `readFileSync(filename)` whole | `openSync(O_NONBLOCK)`, `fstatSync`, hash in 64 KiB chunks and stop once past 16 MiB (no digest). No `??`, so older Electron runtimes still parse the hook |

Messages and error types are unchanged, with one exception: the apt-key refusal
now reads "is not a *readable* regular file …", because the same outcome now
covers a permission refusal.

## Change and scope

- Likelihood and cost, as the template asks for race fixes:
  - The windows are narrow. They need someone who can replace files the REA user is reading: an apt key path the operator named, the export's output directory, REA's private runtime root, or, for the hook, the analyzed Electron app itself.
  - The effects are a read past a size limit or a hang, not code execution.
  - The cost is small: two changes reuse existing primitives (`readHostFile`, `readStableFileBytes`, `withOwnedFileHandle`). The hook gains a 20-line bounded loop. The worker read moves to one small module.
- **The owner should confirm buy-in before requesting review**, per the PR template.
- Not included: `build-windows-native.mjs` (already fixed by a19b3db).

## Contract and boundary impact

- Semantic owner: each file's own reader. No new shared fact.
- Contribution scope fit: security fix within existing boundaries; no maintainer scope decision needed.
- CLI and MCP/tool-catalog contract: none.
- Provider, bridge, target-format, or platform compatibility:
  - The Electron hook keeps ES5-compatible syntax.
  - On Windows, the journal check uses `lstat` after the open.
- Evidence, artifact, provenance, or reconstruction contract: none.
- Generated metadata, package, or installation impact: none.

Expected effects: [x] Read existing files or captured data.

## Evidence and regression coverage

Tests added (all new files or `describe` blocks):

- `src/application/desktop/DesktopBuildBundle.test.ts` "apt key file admission": regular key, key at exactly 1 MiB, missing, directory, 1 MiB + 1, FIFO (POSIX, 10 s timeout).
- `src/application/decompileDirectory/exportTreeJournal.test.ts`: resume with a regular, missing, directory, symlinked (POSIX) and FIFO (POSIX, 10 s timeout) journal.
- `src/javascript/analysis/JavaScriptStaticCheckpointFile.test.ts`: admitted read and size reported first, over budget or unexpected size, admission refusal before any read, directory, symlink, FIFO, no descriptor left open (Linux `/proc/self/fd`).
- `src/electron/electronActiveHookDigest.test.ts`: the real hook patch with `process.dlopen` stubbed. Covers a small add-on, exactly 16 MiB, 16 MiB + 1 (no digest), a directory and a missing path.

Base reproduction:

- The races themselves cannot be reproduced deterministically in a unit test.
- The new tests pin the outcome for every file shape and show it is preserved. Against `main`, the journal, checkpoint and hook tests also pass (static shapes were already refused).
- The apt-key tests fail on `main` only on the message wording for directory, oversized and FIFO.
- These tests are regression guards, not reproductions.

Remaining proof gaps: no Windows run; no real Electron runtime run of the hook beyond the existing boundary suite.

## Validation performed

Run on the branch head with Node.js 22.23.5 / npm 10.9.9, after `npm ci`, on Linux as root.

- `npm run typecheck`: exit 0.
- `npm run lint`: exit 0 (0 errors; warnings unchanged at 5138). Includes module boundaries, numeric limits and fixed ceilings. The first run flagged `rea(no-raw-file-handle-close)` in the new checkpoint module; it now closes through `withOwnedFileHandle`.
- `npx oxfmt --check <changed files>`: clean.
- `npm run verify:test-discovery`: "Discovered all 4178 test and spec files … exactly once".
- `npm run test:run -- src/application/desktop/DesktopBuildBundle.test.ts src/application/decompileDirectory/ src/javascript/analysis/ src/electron/electronActiveHookDigest.test.ts tests/boundary/browser/electronActiveHook.test.ts`: 15 files, 243 passed, 1 skipped. The skip is the existing `seededLockFiles` test, skipped as root.

## Compatibility, safety, and release

- Breaking changes or migration steps: none.
- Real Hopper/Ghidra, browser, or OS coverage: Linux only.
- Package or release metadata impact: none.
- Security, privacy, process, or containment review: narrows four file-system races; no new authority.

## Author readiness

Human owner: @dlworrell <!-- confirm -->

- [ ] I reviewed the final diff and relevant existing code, understand the change and its edge cases, and take responsibility for the complete PR, including AI-assisted work.
- [ ] I checked the evidence above, confirmed it supports the current change, and recorded meaningful validation gaps.
- [ ] I declare this PR ready for initial maintainer review.

<!-- Copy the Author checklist from .github/pull_request_template.md and complete it before requesting review. -->

Prepared with the help of Claude Code
