# fix(lldb): bound the tracer's identity-acknowledgement wait

- Fork branch: `dlworrell/rea:upstream/lldb-identity-ack-timeout` (1 commit on `morluto/rea` `main` @ f33f0e1c)
- Compare / open PR: https://github.com/morluto/rea/compare/main...dlworrell:rea:upstream/lldb-identity-ack-timeout

---

## Summary

`bridge/native/rea_lldb_tracer.py` holds the target at entry in
`_wait_for_identity_ack` until the host writes the identity acknowledgement
file. The loop had no deadline, and it runs before the trace deadline applies.
If the host never writes the file (host crashed, killed, or failed between
launch and acknowledgement), LLDB and the stopped target stay alive until
something outside kills them. This PR bounds the wait at 30 seconds. On timeout
it returns `"timeout"`, which the existing caller already treats like any
non-`"readable"` answer: it kills the target and reports
`target-identity-unavailable`. Found while maintaining a vendored copy of REA.

## Problem and expected behavior

- Failure mode: an orphaned LLDB process plus a target stopped at entry, held indefinitely.
- Likelihood: low; it needs the host to die or fail in the short window between launch and acknowledgement.
- After: the tracer gives up after `IDENTITY_ACK_TIMEOUT_SECONDS` (30 s) and exits through the existing refusal path.

## Change and scope

- New module constant `IDENTITY_ACK_TIMEOUT_SECONDS = 30.0` and a `time.monotonic()` deadline in the poll loop; docstring documents the return values.
- Why a fixed ceiling rather than a `REA_*` setting: the acknowledgement is written by REA's own host adapter right after it reads the start identity, normally within milliseconds, so the bound is only a backstop against a dead host. 30 s is far above any legitimate delay. Happy to make it configurable if maintainers prefer.
- Complexity cost: about 5 lines.

## Contract and boundary impact

- Semantic owner: the LLDB tracer. CLI/MCP contract: none; the outcome reuses the existing `target-identity-unavailable` refusal.
- Platform compatibility: unchanged (pure Python, `time.monotonic`).

## Evidence and regression coverage

New `IdentityAckWaitTests` in `bridge/native/test_rea_lldb_tracer.py`:

- returns the acknowledgement once written;
- no acknowledgement path means no wait;
- a missing acknowledgement returns `"timeout"` (with `time.monotonic` and `time.sleep` patched to a fake clock, so the test takes no real time).

On `main` the timeout test hangs (it was killed by the test-runner timeout); on the branch all pass.

## Validation performed

Python 3.13, Linux; no real LLDB run.

- `python3 -m unittest bridge/native/test_rea_lldb_tracer.py`: 22 tests OK.
- `npm run test:prepare && npm run test:python`: OK.

## Compatibility, safety, and release

- Breaking changes: none.
- Real LLDB / macOS coverage: not run; the change is confined to the file-poll loop.
- Security, process, or containment: reduces the lifetime of orphaned debugger and target processes.

## Author readiness

Human owner: @dlworrell <!-- confirm -->

- [ ] I reviewed the final diff and relevant existing code, understand the change and its edge cases, and take responsibility for the complete PR, including AI-assisted work.
- [ ] I checked the evidence above, confirmed it supports the current change, and recorded meaningful validation gaps.
- [ ] I declare this PR ready for initial maintainer review.

<!-- Copy the Author checklist from .github/pull_request_template.md and complete it before requesting review. -->

Prepared with the help of Claude Code
