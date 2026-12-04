# fix(agentenv): keep the JSON-line protocol on a computer.py usage error

- Fork branch: `dlworrell/rea:upstream/agentenv-usage-error` (1 commit on `morluto/rea` `main` @ f33f0e1c)
- Compare / open PR: https://github.com/morluto/rea/compare/main...dlworrell:rea:upstream/agentenv-usage-error

---

## Summary

`bridge/agentenv/computer.py` speaks a JSON-line protocol on stdout, and its
other failures exit 2 with one `{"error": …}` line. Run without a bundle folder
argument, it instead raised `IndexError` on `argv[1]`: Python traceback on
stderr, nothing on the protocol, exit 1. This PR makes the missing-argument case
follow the protocol: one `{"error": "usage: computer.py <bundle folder> [task]"}`
line and exit 2. Found while maintaining a vendored copy of REA.

## Problem and expected behavior

- Before: `python3 computer.py` → traceback, empty stdout, exit 1.
- After: one JSON error line, exit 2, no traceback (same contract as `test_no_computer_keeps_exit_two`).

## Change and scope

Four lines in `main()`, before `argv[1]` is read. No other behavior changes.

## Contract and boundary impact

- Semantic owner: the agentenv helper's own protocol. CLI/MCP contract: none.
- Provider, bridge, target-format, or platform compatibility: none; the TypeScript host always passes a bundle path, so this only affects direct or misconfigured invocations.

## Evidence and regression coverage

- New `ComputerHelperTests.test_missing_bundle_keeps_protocol_and_exit_two` runs the helper with no arguments and checks exit 2, exactly one JSON line with the usage error, and no traceback.
- On `main` the new test fails (exit 1, `Traceback` on stderr); on the branch it passes.

## Validation performed

Python 3.13, Linux.

- `python3 -m unittest bridge/agentenv/test_computer.py`: 6 tests OK.
- `npm run test:prepare && npm run test:python`: OK (all Python suites pass on the branch).

## Compatibility, safety, and release

- Breaking changes: none. Exit code for this one misuse changes from 1 to 2, matching the helper's other refusals.
- Package or release metadata impact: none.

## Author readiness

Human owner: @dlworrell <!-- confirm -->

- [ ] I reviewed the final diff and relevant existing code, understand the change and its edge cases, and take responsibility for the complete PR, including AI-assisted work.
- [ ] I checked the evidence above, confirmed it supports the current change, and recorded meaningful validation gaps.
- [ ] I declare this PR ready for initial maintainer review.

<!-- Copy the Author checklist from .github/pull_request_template.md and complete it before requesting review. -->

Prepared with the help of Claude Code
