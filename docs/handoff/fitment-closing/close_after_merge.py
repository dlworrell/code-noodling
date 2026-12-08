#!/usr/bin/env python3
"""Close the fitment issues whose fix PRs the owner has merged.

Each issue in PLAN has a drafted comment in drafts/<repo>-<issue>.md. For every
PR that has merged, this puts the PR's merge commit in place of the draft's
<MERGE...> placeholder, posts the comment and closes the issue as completed.
An issue that is already closed, or whose PR has not merged, is left alone, so
the script can be run again at any time.

It never merges anything: under Catylist Code of Conduct Law 4 the owner
merges agents' PRs.

Usage, from this directory, with `gh` signed in:
    python3 close_after_merge.py            # dry run: say what would happen
    python3 close_after_merge.py --apply    # post the comments and close
"""

import json
import re
import subprocess
import sys
from pathlib import Path

OWNER = "dlworrell"
DRAFTS = Path(__file__).resolve().parent / "drafts"
PLACEHOLDER = re.compile(r"<MERGE[A-Z0-9_]*>")

# repository -> {fix PR: [fitment issues it fixes]}
PLAN = {
    "Catylist": {82: [61, 62, 67, 68, 69, 70], 83: [57, 58], 86: [73, 74],
                 87: [77, 78, 79], 88: [54]},
    "code-noodling": {334: [286, 288, 291, 292, 316, 317],
                      335: [325, 326, 327, 328, 329], 336: [318], 337: [287, 290]},
    "atarix": {177: [106, 110], 178: [100, 130], 179: [145]},
    "AES": {37: [29, 30, 31]},
    "engineering-docs-toolkit": {25: [18, 22]},
    "repo_templates": {34: [22]},
    "openCUDA": {63: [59]},
}


def gh(*args, body=None):
    result = subprocess.run(["gh", "api", *args], input=body, capture_output=True,
                            text=True, check=True)
    return json.loads(result.stdout) if result.stdout.strip() else None


def main(apply):
    pending = closed = 0
    for repo, prs in PLAN.items():
        for number, issues in prs.items():
            pr = gh(f"repos/{OWNER}/{repo}/pulls/{number}")
            if not pr["merged"]:
                print(f"{repo} #{number}: not merged, so issues {issues} stay open")
                pending += len(issues)
                continue
            merge = pr["merge_commit_sha"][:7]
            for issue in issues:
                state = gh(f"repos/{OWNER}/{repo}/issues/{issue}")["state"]
                if state == "closed":
                    print(f"{repo} #{issue}: already closed")
                    continue
                text = (DRAFTS / f"{repo}-{issue}.md").read_text()
                if f"#{number}" not in text:
                    sys.exit(f"{repo} #{issue}: the draft does not name PR #{number}")
                text = PLACEHOLDER.sub(merge, text)
                if not apply:
                    print(f"{repo} #{issue}: would comment (merge {merge}) and close")
                    continue
                gh("-X", "POST", f"repos/{OWNER}/{repo}/issues/{issue}/comments",
                   "--input", "-", body=json.dumps({"body": text}))
                gh("-X", "PATCH", f"repos/{OWNER}/{repo}/issues/{issue}",
                   "-f", "state=closed", "-f", "state_reason=completed")
                print(f"{repo} #{issue}: commented (merge {merge}) and closed")
                closed += 1
    print(f"closed {closed}; {pending} issues wait for their PR to merge")


if __name__ == "__main__":
    main("--apply" in sys.argv[1:])
