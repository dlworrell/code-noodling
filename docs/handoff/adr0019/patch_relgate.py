#!/usr/bin/env python3
"""Patch a repo's Release workflow so the gate ignores every run of itself.

Usage: patch_relgate.py <repo checkout>
"""
import sys, pathlib

root = pathlib.Path(sys.argv[1])
wf = root / ".github/workflows/release.yml"
s = wf.read_text()

old_perm = """    permissions:
      checks: read
      contents: read
    outputs:
      sha: ${{ steps.target.outputs.sha }}"""
new_perm = """    permissions:
      actions: read
      checks: read
      contents: read
    outputs:
      sha: ${{ steps.target.outputs.sha }}"""
assert s.count(old_perm) == 1, "verify permissions block not found"
s = s.replace(old_perm, new_perm)

old_gate = """          sha=$(git rev-parse HEAD)
          # Check runs. This workflow's own jobs are left out by run id (their
          # details_url is .../actions/runs/<run_id>/job/<id>), not by job name,
          # so renaming a job cannot make the gate count its own unfinished run.
          runs=$(gh api --paginate "repos/$REPO/commits/$sha/check-runs?per_page=100" \\
            --jq '.check_runs[] | select((.details_url // "") | contains("/actions/runs/" + env.RUN_ID + "/") | not)
                  | [.name, .status, (.conclusion // "")] | @tsv')"""
new_gate = """          sha=$(git rev-parse HEAD)
          # Check runs. Every run of this Release workflow on this commit is
          # left out, not only the current one. A dispatched run's jobs report
          # check runs on main's head, so an earlier run that was refused (tag
          # exists, ls-remote failed), rejected at the release environment or
          # is still parked would otherwise make every later release of the
          # same commit fail here. Runs are matched by run id (details_url is
          # .../actions/runs/<run_id>/job/<id>), not by job name, so renaming a
          # job cannot make the gate count its own runs. The current run is
          # added explicitly in case the runs list lags.
          workflow_id=$(gh api "repos/$REPO/actions/runs/$RUN_ID" --jq '.workflow_id')
          own=$( { echo "$RUN_ID"
                   gh api --paginate "repos/$REPO/actions/workflows/$workflow_id/runs?head_sha=$sha&per_page=100" \\
                     --jq '.workflow_runs[].id'; } | sort -u | tr '\\n' ' ')
          export RELEASE_RUNS=" $own"
          runs=$(gh api --paginate "repos/$REPO/commits/$sha/check-runs?per_page=100" \\
            --jq '.check_runs[]
                  | select(((((.details_url // "") | capture("/actions/runs/(?<id>[0-9]+)/") | .id) // "") as $id
                            | $id != "" and (env.RELEASE_RUNS | contains(" " + $id + " "))) | not)
                  | [.name, .status, (.conclusion // "")] | @tsv')"""
assert s.count(old_gate) == 1, "gate block not found"
s = s.replace(old_gate, new_gate)
wf.write_text(s)

doc = root / "docs/RELEASING.md"
if doc.exists():
    d = doc.read_text()
    old_doc = "  all. The workflow's own jobs are left out by run id.\n"
    new_doc = ("  all. Every run of the Release workflow on that commit is left out by\n"
               "  run id, so an earlier refused, rejected or parked run cannot block a\n"
               "  later one.\n")
    if old_doc in d:
        doc.write_text(d.replace(old_doc, new_doc))
        print(f"{root.name}: docs/RELEASING.md updated")
print(f"{root.name}: release.yml patched")
