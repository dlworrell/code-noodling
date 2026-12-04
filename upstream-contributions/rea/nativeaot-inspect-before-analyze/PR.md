# fix(nativeaot): refuse inspectImage() before analyze()

- Fork branch: `dlworrell/rea:upstream/nativeaot-inspect-before-analyze` (1 commit on `morluto/rea` `main` @ f33f0e1c)
- Compare / open PR: https://github.com/morluto/rea/compare/main...dlworrell:rea:upstream/nativeaot-inspect-before-analyze

---

## Summary

`NativeAotExtension.inspectImage()` summarises the report built by `analyze()`.
Called first, it dereferenced the null `report` field and threw a bare
`NullPointerException`. This PR checks for that case and throws an
`IllegalStateException` that names the required call order, and documents the
order in the Javadoc. Found while maintaining a vendored copy of REA.

## Problem and expected behavior

- Before: `NullPointerException` with no context.
- After: `IllegalStateException("NativeAOT inspectImage() called before analyze(); there is no report yet.")`.
- Current callers call `analyze()` first, so this is a misuse guard, not a behavior change on the normal path.

## Change and scope

A null check and a Javadoc paragraph in `bridge/nativeaot/NativeAotExtension.java`.

## Contract and boundary impact

None for CLI/MCP or evidence. The exception type for this misuse changes from NPE to `IllegalStateException`.

## Evidence and regression coverage

- No Java test harness for this extension exists in the repository, and Ghidra was not available here; no new automated test.
- `javac` without the Ghidra classpath gives the same diagnostics before and after (only missing Ghidra classes).

## Validation performed

- `javac` diagnostic comparison as above.
- Not run: the NativeAOT lane against a real Ghidra install.

## Compatibility, safety, and release

- Breaking changes: none on the supported call order.

## Author readiness

Human owner: @dlworrell <!-- confirm -->

- [ ] I reviewed the final diff and relevant existing code, understand the change and its edge cases, and take responsibility for the complete PR, including AI-assisted work.
- [ ] I checked the evidence above, confirmed it supports the current change, and recorded meaningful validation gaps.
- [ ] I declare this PR ready for initial maintainer review.

<!-- Copy the Author checklist from .github/pull_request_template.md and complete it before requesting review. -->

Prepared with the help of Claude Code
