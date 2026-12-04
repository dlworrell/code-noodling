# Upstream contributions prepared from `rea/LOCAL-CHANGES.md`

These are branches and PR descriptions the owner can submit upstream. Nothing
here has been opened as a PR, issue or comment. The owner opens every PR.

How the rows were classified:

- REA: checked against `rea-agents-7.0.0` (fc6867c) and `morluto/rea` `main` @ f33f0e1c.
- wakaru: checked against `pionxzh/wakaru` `main` @ 28e5b77.
- unblob: checked against `onekey-sec/unblob` `main` @ 4c5e574.
- binwalk: no local change touches it.

Each branch sits on the upstream default branch. Each folder holds a `PR.md` with
the title, a compare URL and the description. The wakaru folders also hold a
`git format-patch` series.

## Branches

| Project | Branch on fork | Commits | Compare URL (opens the PR form) |
| --- | --- | --- | --- |
| REA | `dlworrell/rea:upstream/file-system-races` | 4 | https://github.com/morluto/rea/compare/main...dlworrell:rea:upstream/file-system-races |
| REA | `dlworrell/rea:upstream/agentenv-usage-error` | 1 | https://github.com/morluto/rea/compare/main...dlworrell:rea:upstream/agentenv-usage-error |
| REA | `dlworrell/rea:upstream/lldb-identity-ack-timeout` | 1 | https://github.com/morluto/rea/compare/main...dlworrell:rea:upstream/lldb-identity-ack-timeout |
| REA | `dlworrell/rea:upstream/ghidra-seed-kind` | 1 | https://github.com/morluto/rea/compare/main...dlworrell:rea:upstream/ghidra-seed-kind |
| REA | `dlworrell/rea:upstream/nativeaot-inspect-before-analyze` | 1 | https://github.com/morluto/rea/compare/main...dlworrell:rea:upstream/nativeaot-inspect-before-analyze |
| REA | `dlworrell/rea:upstream/mitmproxy-capture-tests` | 1 | https://github.com/morluto/rea/compare/main...dlworrell:rea:upstream/mitmproxy-capture-tests |
| REA | `dlworrell/rea:upstream/hopper-bootstrap-globals` | 1 | https://github.com/morluto/rea/compare/main...dlworrell:rea:upstream/hopper-bootstrap-globals |
| wakaru | `dlworrell/wakaru:upstream/fixture-generator-advisories` | 3 | https://github.com/pionxzh/wakaru/compare/main...dlworrell:wakaru:upstream/fixture-generator-advisories |
| wakaru | `dlworrell/wakaru:upstream/docs-site-advisories` | 1 | https://github.com/pionxzh/wakaru/compare/main...dlworrell:wakaru:upstream/docs-site-advisories |
| wakaru | `dlworrell/wakaru:upstream/testcase-advisories` | 1 | https://github.com/pionxzh/wakaru/compare/main...dlworrell:wakaru:upstream/testcase-advisories |

The hopper branch only changes a docstring. REA's CONTRIBUTING discourages
standalone cosmetic PRs, so consider opening an issue first or bundling it with
another change.

## Index of `LOCAL-CHANGES.md` rows

"Suggested status" is a proposed value for the "Upstream status" column.
`LOCAL-CHANGES.md` was not edited. Once a PR is open, replace "Prepared" with
its link.

| # | Commit | Paths (short) | Classification | Branch / patch | Upstream PR | Suggested status |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 27f6294 | DesktopBuildBundle.ts | Still needed | REA `upstream/file-system-races` (ae168578); `rea/file-system-races/` | | Prepared |
| 2 | 27f6294, b6f0095 | exportTree.ts | Still needed | REA `upstream/file-system-races` (60aa2078); `rea/file-system-races/` | | Prepared |
| 3 | 27f6294 | JavaScriptAnalysisWorker.ts | Still needed | REA `upstream/file-system-races` (31b5b70f); `rea/file-system-races/` | | Prepared |
| 4 | 27f6294 | electron-active-hook-boundaries.cjs | Still needed | REA `upstream/file-system-races` (6508fe4c); `rea/file-system-races/` | | Prepared |
| 5 | 27f6294 | build-windows-native.mjs | Fixed upstream | none | | Fixed upstream in a19b3db (#14259) |
| 6 | bc712dd | exportTreeJournal.test.ts | Still needed | REA `upstream/file-system-races` (60aa2078) | | Prepared |
| 7 | b989e54 | hopper_bridge.py | Still needed (docs only) | REA `upstream/hopper-bootstrap-globals`; `rea/hopper-bootstrap-globals/` | | Prepared |
| 8 | 2342e53 | agentenv/computer.py + test | Still needed | REA `upstream/agentenv-usage-error`; `rea/agentenv-usage-error/` | | Prepared |
| 9 | de29ba2 | ReaGhidraApplySeeds.java | Still needed | REA `upstream/ghidra-seed-kind`; `rea/ghidra-seed-kind/` | | Prepared |
| 10 | a2210ed | mitmproxy/capture.py + test | Fixed upstream | none | | Fixed upstream in 919fbfb (in 7.0.0) |
| 11 | 03e6ee0 | rea_lldb_tracer.py + test | Still needed | REA `upstream/lldb-identity-ack-timeout`; `rea/lldb-identity-ack-timeout/` | | Prepared |
| 12 | cca59a5 | NativeAotExtension.java | Still needed | REA `upstream/nativeaot-inspect-before-analyze`; `rea/nativeaot-inspect-before-analyze/` | | Prepared |
| 13 | 3df3c31 | mitmproxy/test_capture.py | Still needed (tests only) | REA `upstream/mitmproxy-capture-tests`; `rea/mitmproxy-capture-tests/` | | Prepared |
| 14 | d39f746 | DesktopBuildBundle.ts + test | Still needed | REA `upstream/file-system-races` (ae168578) | | Prepared |
| 15 | 9d6517c | JavaScriptAnalysisWorker.ts, JavaScriptStaticCheckpointFile.test.ts | Still needed | REA `upstream/file-system-races` (31b5b70f) | | Prepared |
| 16 | 129afdd | electronActiveHookDigest.test.ts | Still needed | REA `upstream/file-system-races` (6508fe4c) | | Prepared |
| 17 | 9429d61 | ProcessRunTokenReaderTests.swift | Not applicable | none | | Covered upstream by 63cf28f (#1011) |
| 18 | a722ff6 | package-lock.json (cross-spawn) | Fixed upstream (main only) | none | | Fixed upstream in df38a7b (#15464), after 7.0.0 |
| 19 | 7caadfe | package-lock.json (isomorphic-git) | Fixed upstream | none | | Fixed upstream in 029ad60 (#14231) |
| 20 | 229f5d9 | package-lock.json (ws) | Fixed upstream | none | | Fixed upstream in 029ad60 (#14231) |
| 21 | 046070c | verify-tools/skills (tar) | Fixed upstream (main only) | none | | Fixed upstream in 62a620b (#16168), after 7.0.0 |
| 22 | ad52bca | wakaru metro-gen | Still needed | wakaru `upstream/fixture-generator-advisories` (e39bc2a); `wakaru/fixture-generator-advisories/0001-*.patch` | | Prepared |
| 23 | d984c6c | wakaru rollup-gen | Still needed | wakaru `upstream/fixture-generator-advisories` (da49aa1); `wakaru/fixture-generator-advisories/0002-*.patch` | | Prepared |
| 24 | 4a777f3 | wakaru vite-gen | Still needed | wakaru `upstream/fixture-generator-advisories` (65ccf10); `wakaru/fixture-generator-advisories/0003-*.patch` | | Prepared |
| 25 | a4d8063 | wakaru docs-site shop-demo | Still needed | wakaru `upstream/docs-site-advisories` (a35563c); `wakaru/docs-site-advisories/` | | Prepared |
| 26 | b0533a1 | wakaru docs-site | Partly fixed upstream: `next` is already 16.4.3 with no high or critical advisories; cross-spawn and zod still needed | wakaru `upstream/docs-site-advisories` (a35563c) | | Prepared (next part not needed) |
| 27 | 85293d2 | wakaru playground | Fixed upstream | none | | Fixed upstream in e5eca1a |
| 28 | 4a3e483 | wakaru testcases/browserify | Still needed | wakaru `upstream/testcase-advisories` (8d154e0); `wakaru/testcase-advisories/` | | Prepared |
| 29 | 21a6a53 | wakaru testcases/webpack5 | Still needed | wakaru `upstream/testcase-advisories` (8d154e0) | | Prepared |
| 30 | 72e8e11 | wakaru Cargo.lock (url) | Fixed upstream | none | | Fixed upstream in 136f025 |
| 31 | 23eaf30 | unblob pyo3, crossbeam-epoch | Fixed upstream | none | | In upstream (d668ff8, 05a411d), unchanged |
| 32 | 6aaed5f | unblob uv.lock | Fixed upstream | none | | Fixed upstream in 7ffeda6/058d92d (cryptography), 99734d4 (pillow), c23733d (certifi), c0b0c5b (urllib3), 060ea68, 268ba86 |
| D1 | b77906e | wakaru testcases/webpack4 removed (divergence table) | EVO-specific | none | | EVO-specific (not proposed) |

Notes:

- **Rows 18 and 21**: the fixes are on REA `main` but not in `rea-agents-7.0.0`. 7.0.0 still ships cross-spawn 7.0.6 and tar 7.5.22. The local patches stay necessary after a re-ingest to 7.0.0, until a later release.
- **Rows 19 and 20**: both 7.0.0 (isomorphic-git 1.44.17) and `main` (1.44.19, ws 8.23.0) are patched.
- **Row 17**: upstream covers the same parser in `tests/fixtures/processRunTokenParserProbe.swift` and `processRunTokenSnapshotProbe.swift`. These run from `tests/boundary/process/darwinProcessRunTokenReader.test.ts` in the macOS CI lane, so there is nothing to offer.
- **Rows 22 to 29**: versions were re-derived against upstream's current lockfiles, so they differ from the local commits. For example, browserslist is 4.29.6 rather than 4.28.7. The vite-gen, browserify and webpack5 changes are lockfile-only, with no overrides. The `dist/` outputs were reproduced byte for byte.
- **Row 32**: the virtualenv and filelock bumps came in through upstream's routine lock maintenance; `main` has virtualenv 21.15.6 and filelock 4.2.10. Upstream also dropped Python 3.10 (706ec75).
- **D1**: upstream `testcases/webpack4` still has 10 critical and 46 high advisories. Removing the fixture is a local decision and is not proposed upstream.
