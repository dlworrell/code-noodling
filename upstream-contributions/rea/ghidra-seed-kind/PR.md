# fix(ghidra): refuse unknown seed kinds in seed snapshots

- Fork branch: `dlworrell/rea:upstream/ghidra-seed-kind` (1 commit on `morluto/rea` `main` @ f33f0e1c)
- Compare / open PR: https://github.com/morluto/rea/compare/main...dlworrell:rea:upstream/ghidra-seed-kind

---

## Summary

`bridge/ghidra/ReaGhidraApplySeeds.java` parses the seed snapshot REA writes
(`src/ghidra/GhidraAnalysisSeeds.ts`) and applies it in three passes:
`function`, `code`, `label`. The parser checked field count and the `0x`
address prefix, but not the kind. A line with any other kind was accepted,
counted in the entry total, and then applied by no pass. The reported counts
no longer added up, and nothing said why. This PR refuses unknown kinds with the
existing "REA seed snapshot is malformed" error. Found while maintaining a
vendored copy of REA.

## Problem and expected behavior

- Before: an unknown kind is silently dropped while still counted.
- After: the snapshot is refused as malformed, like any other invalid line.
- REA itself only writes the three known kinds, so this matters for corrupted or hand-edited snapshots and for future drift between writer and reader.

## Change and scope

One condition added to the existing malformed-line check, plus a comment pointing at the writer.

## Contract and boundary impact

- Semantic owner: the seed snapshot format, owned by `GhidraAnalysisSeeds.ts`; the reader now enforces the writer's vocabulary.
- CLI/MCP contract: none. Snapshots REA produces are unaffected.

## Evidence and regression coverage

- No Java test harness exists for Ghidra scripts in the repository, and Ghidra was not available here, so there is no new automated test.
- `javac` against the file without Ghidra on the classpath gives the same diagnostics before and after (only the missing Ghidra classes), i.e. the change adds no syntax or type errors outside the Ghidra API.

## Validation performed

- `javac` diagnostic comparison as above (JDK on Linux).
- Not run: a real Ghidra headless import with seeds.

## Compatibility, safety, and release

- Breaking changes: only for snapshots containing kinds REA never writes.
- Real Ghidra coverage: none; please run the Ghidra lane.

## Author readiness

Human owner: @dlworrell <!-- confirm -->

- [ ] I reviewed the final diff and relevant existing code, understand the change and its edge cases, and take responsibility for the complete PR, including AI-assisted work.
- [ ] I checked the evidence above, confirmed it supports the current change, and recorded meaningful validation gaps.
- [ ] I declare this PR ready for initial maintainer review.

<!-- Copy the Author checklist from .github/pull_request_template.md and complete it before requesting review. -->

Prepared with the help of Claude Code
