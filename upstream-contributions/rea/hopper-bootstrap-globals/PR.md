# docs(hopper): list every global the bridge bootstrap injects

- Fork branch: `dlworrell/rea:upstream/hopper-bootstrap-globals` (1 commit on `morluto/rea` `main` @ f33f0e1c)
- Compare / open PR: https://github.com/morluto/rea/compare/main...dlworrell:rea:upstream/hopper-bootstrap-globals

> Note for the owner: CONTRIBUTING discourages standalone cosmetic PRs. Consider
> opening an issue first, or bundling this with a related Hopper change, instead
> of submitting it alone.

---

## Summary

The module docstring of `bridge/hopper_bridge.py` says the bootstrap injects
`REA_SOCKET` and `REA_TOKEN`. `bridgeBootstrapSource()` in
`src/hopper/BridgeLauncher.ts` defines five more names that the adapter reads
at module level: `REA_RUN_ID`, `REA_TARGET_PATH`, `REA_OWNS_PROCESS_LIFETIME`,
`REA_RECONNECT_TIMEOUT_SECONDS`, and, optionally, `REA_BRIDGE_MAX_REQUEST_BYTES`.
A bootstrap missing one fails with `NameError`. This PR lists all of them with
their types and meaning. Docstring only. Found while maintaining a vendored copy
of REA.

## Problem and expected behavior

Anyone writing or changing a bootstrap (or reading the adapter alone) could not
tell from the adapter which globals are required.

## Change and scope

Docstring of `bridge/hopper_bridge.py` only; no code change.

## Contract and boundary impact

None. The list was checked against `bridgeBootstrapSource()` on `main`.

## Evidence and regression coverage

Not applicable (documentation). `python3 -c "import ast; ast.parse(open('bridge/hopper_bridge.py').read())"` succeeds.

## Validation performed

- `npm run test:prepare && npm run test:python`: OK on the branch.

## Compatibility, safety, and release

None.

## Author readiness

Human owner: @dlworrell <!-- confirm -->

- [ ] I reviewed the final diff and relevant existing code, understand the change and its edge cases, and take responsibility for the complete PR, including AI-assisted work.
- [ ] I checked the evidence above, confirmed it supports the current change, and recorded meaningful validation gaps.
- [ ] I declare this PR ready for initial maintainer review.

<!-- Copy the Author checklist from .github/pull_request_template.md and complete it before requesting review. -->

Prepared with the help of Claude Code
