# SPDX-FileCopyrightText: 2026 Donovan Worrell
#
# SPDX-License-Identifier: Apache-2.0
# Catalyst-File-ID: urn:uuid:36965492-6fe1-4558-a200-4c29467ca581

"""Publish regenerated election reports as a GitHub-verified commit on a pull request.

ADR-0006 (AES-DEV-001-R003/R005) forbids automation from pushing to the default
branch and requires automation-produced commits to be GitHub-verified. A plain
``git push`` from a runner yields an unsigned commit, so this script instead:

1. Detects which files under the report directory differ from the analyzed commit
   (``git add -A`` + ``git diff --cached --name-status``, staged in the local
   index only; nothing is committed or pushed locally).
2. Builds the new commits on a workflow-owned staging branch
   (``<branch>-staging``) created at the analyzed commit, then moves the
   automation branch onto the last of them in one leased update. The
   automation branch never passes through the base commit, so an open pull
   request is updated in place: GitHub closes a pull request whose head
   equals its base, and resetting the branch to the base first closed and
   reopened the pull request on every run. Only workflow-owned branches are
   ever force-updated, never the base. The staging branch is deleted after.
3. Commits the changes through GraphQL ``createCommitOnBranch`` using the
   workflow's ``GITHUB_TOKEN``. GitHub signs such commits, so they show Verified.
   GitHub refuses a request over 45 MB, so a larger change is split into a chain
   of commits, each under ``MAX_BATCH_BYTES`` of encoded content; every commit in
   the chain must be verified, and the last one must carry the complete tree.
   A create request can report HTTP 504 after GitHub wrote its commit. Recover
   only from a stable staging tip with the expected parent, signature status,
   and exact intermediate tree. If the staging tip is still the expected
   parent, the write did not land (yet): retry it a bounded number of times
   (``GATEWAY_RETRIES``, with backoff). Each retry carries the same
   ``expectedHeadOid``, so a late-landing original makes the retry fail
   instead of creating a second commit, and the landed commit is then
   verified like any other recovery. A write is never repeated against a
   moved or unknown tip.
4. Opens a pull request from the automation branch to the base branch, or updates
   the existing one.

Route (Catylist ADR-0013). Automation publishes into ``dev-daily`` only; work
reaches ``fitment`` and ``main`` through promotion, never directly. Before any
write the script refuses any other base and checks that ``--base-sha`` (the
commit the files were generated from) is on the base branch. An open pull
request from the automation branch to another base, left by the earlier
default-branch route, is migrated to ``dev-daily`` instead of being duplicated.

If nothing changed, it does nothing. If the automation branch already carries
exactly this content on top of the analyzed commit, it only ensures the PR exists.

All GitHub calls go through ``gh api`` (preinstalled on hosted runners) with the
token in ``GH_TOKEN``. Standard library only.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

DEFAULT_BRANCH = "automation/election-reports"
DEFAULT_PATH = "election-analysis/reports"
DEFAULT_TITLE = "reports: update election result analysis"
ALLOWED_BASES = frozenset({"dev-daily"})  # ADR-0013: automation -> dev-daily -> fitment -> main
# GitHub rejects a GraphQL request larger than 45 MB. Contents travel base64
# encoded (4/3 of the raw size) inside JSON, so each commit carries at most this
# many encoded bytes. 24 MiB requests were accepted but timed out (HTTP 504)
# twice on 2026-11-06 (runs 42245759214, 42278148003); smaller commits keep
# each request well inside the gateway's time limit. A file larger than this
# still goes alone in its own commit (up to MAX_FILE_BYTES).
MAX_BATCH_BYTES = 8 * 1024 * 1024
MAX_FILE_BYTES = 40 * 1024 * 1024  # one file's encoded size; above this no request can carry it
MAX_CHAIN = 50  # commits walked back when checking an existing branch
# Retries of a create request whose HTTP 504 left the staging tip unchanged.
# Run 47060819296 (2026-12-03) stopped after 7 of 12 commits on such a 504.
GATEWAY_RETRIES = 3
GATEWAY_BACKOFF_SECONDS = (15.0, 30.0, 60.0)

CREATE_COMMIT_MUTATION = """
mutation($input: CreateCommitOnBranchInput!) {
  createCommitOnBranch(input: $input) {
    commit { oid url }
  }
}
""".strip()


class PublishError(RuntimeError):
    """Raised when publishing cannot complete."""


class GatewayTimeout(PublishError):
    """gh reported an HTTP 504; a dispatched write may already have landed."""


@dataclass(frozen=True)
class ReportChanges:
    """Repository-relative paths to add/replace and to delete."""

    additions: tuple[str, ...] = ()
    deletions: tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        return not self.additions and not self.deletions


# --------------------------------------------------------------------------- pure


def parse_name_status(output: bytes) -> ReportChanges:
    """Parse ``git diff --name-status -z --no-renames`` output.

    Entries are NUL-separated ``STATUS\\0PATH\\0`` pairs. With ``--no-renames``
    (and no copy detection) every entry has exactly one path. ``D`` is a deletion;
    ``A``, ``M`` and ``T`` (type change) are additions in ``createCommitOnBranch``
    terms because a ``FileAddition`` replaces whatever is at that path.
    """
    parts = output.split(b"\0")
    if parts and parts[-1] == b"":
        parts.pop()
    if len(parts) % 2:
        raise PublishError(f"unexpected git name-status output: {output!r}")
    additions: list[str] = []
    deletions: list[str] = []
    for status_raw, path_raw in zip(parts[0::2], parts[1::2]):
        status = status_raw.decode("ascii")
        path = path_raw.decode("utf-8")
        code = status[:1]
        if code == "D":
            deletions.append(path)
        elif code in {"A", "M", "T"}:
            additions.append(path)
        else:
            raise PublishError(f"unsupported change status {status!r} for {path}")
    return ReportChanges(tuple(sorted(additions)), tuple(sorted(deletions)))


def restrict_to(changes: ReportChanges, prefix: str) -> ReportChanges:
    """Fail closed if a change escapes the report directory."""
    root = prefix.rstrip("/") + "/"
    for path in (*changes.additions, *changes.deletions):
        if not path.startswith(root) or ".." in Path(path).parts:
            raise PublishError(f"refusing to publish path outside {root}: {path}")
    return changes


def encoded_size(raw_size: int) -> int:
    """Length of the base64 encoding of ``raw_size`` bytes."""
    return 4 * ((raw_size + 2) // 3)


def batch_changes(changes: ReportChanges, size_of: Callable[[str], int],
                  limit: int | None = None) -> list[ReportChanges]:
    """Split ``changes`` into commit-sized batches, in path order.

    Deletions go in the first batch. Additions are packed greedily so that each
    batch's encoded contents stay within ``limit``; a file larger than ``limit``
    gets a batch of its own, and one too large for any request is refused.
    A change that fits in one request stays one batch (one commit).
    """
    limit = MAX_BATCH_BYTES if limit is None else limit
    batches: list[list[str]] = [[]]
    used = 0
    for path in changes.additions:
        size = encoded_size(size_of(path))
        if size > MAX_FILE_BYTES:
            raise PublishError(f"{path} is too large to publish through the API ({size} encoded bytes)")
        if batches[-1] and used + size > limit:
            batches.append([])
            used = 0
        batches[-1].append(path)
        used += size
    result = [ReportChanges(tuple(paths), ()) for paths in batches]
    result[0] = ReportChanges(result[0].additions, changes.deletions)
    return [batch for batch in result if not batch.empty]


def build_commit_input(
    *,
    repository: str,
    branch: str,
    expected_head_oid: str,
    headline: str,
    body: str,
    changes: ReportChanges,
    read_bytes: Callable[[str], bytes],
) -> dict:
    """Build the ``CreateCommitOnBranchInput`` value.

    File contents are read as bytes and base64-encoded, so binary files are safe.
    """
    file_changes: dict = {}
    if changes.additions:
        file_changes["additions"] = [
            {"path": path, "contents": base64.b64encode(read_bytes(path)).decode("ascii")}
            for path in changes.additions
        ]
    if changes.deletions:
        file_changes["deletions"] = [{"path": path} for path in changes.deletions]
    message: dict = {"headline": headline}
    if body:
        message["body"] = body
    return {
        "branch": {"repositoryNameWithOwner": repository, "branchName": branch},
        "expectedHeadOid": expected_head_oid,
        "message": message,
        "fileChanges": file_changes,
    }


def build_graphql_request(commit_input: dict) -> dict:
    return {"query": CREATE_COMMIT_MUTATION, "variables": {"input": commit_input}}


DEFAULT_SUMMARY = (
    "Automated regeneration of `election-analysis/reports` by the "
    "**Election Result Reports** workflow."
)


def pull_request_body(
    changes: ReportChanges, base_sha: str, run_url: str, summary: str = DEFAULT_SUMMARY
) -> str:
    lines = [
        summary,
        "",
        f"- Generated from commit `{base_sha}`.",
    ]
    if run_url:
        lines.append(f"- Workflow run: {run_url}")
    lines += [
        f"- Files added or updated: {len(changes.additions)}",
        f"- Files deleted: {len(changes.deletions)}",
        "",
        "The commit was created through the GitHub GraphQL API "
        "(`createCommitOnBranch`) and is signed by GitHub; a change too large for "
        "one request is split into a chain of such commits. This branch is owned by "
        "the workflow and is force-reset on each run; do not push to it by hand.",
        "",
        "Per ADR-0006, automation never pushes to the default branch; review and "
        "merge this pull request to publish the changes.",
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- I/O


Runner = Callable[..., subprocess.CompletedProcess]


@dataclass
class GitHub:
    """Thin wrapper around ``gh api``. ``runner`` is injectable for tests."""

    repository: str
    runner: Runner = field(default=subprocess.run)

    def api(self, method: str, endpoint: str, payload: dict | None = None) -> object:
        args = ["gh", "api", "--method", method, endpoint]
        stdin = None
        if payload is not None:
            args += ["--input", "-"]
            stdin = json.dumps(payload).encode("utf-8")
        result = self.runner(args, input=stdin, capture_output=True, check=False)
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", "replace").strip()
            error_type = GatewayTimeout if re.search(
                r"(?m)^gh: (?:[^\n]*\()?(?:HTTP 504)(?:\)|\b)", stderr
            ) else PublishError
            raise error_type(f"gh api {method} {endpoint} failed: {stderr}")
        text = result.stdout.decode("utf-8").strip()
        return json.loads(text) if text else None

    def branch_head(self, branch: str) -> str | None:
        refs = self.api("GET", f"repos/{self.repository}/git/matching-refs/heads/{branch}")
        for ref in refs or []:
            if ref.get("ref") == f"refs/heads/{branch}":
                return ref["object"]["sha"]
        return None

    def commit(self, sha: str) -> dict:
        return self.api("GET", f"repos/{self.repository}/git/commits/{sha}")

    def point_branch(self, branch: str, sha: str, exists: bool, expected_head: str | None = None) -> None:
        metadata = self.api("GET", f"repos/{self.repository}")
        if branch == metadata["default_branch"]:
            raise PublishError("refusing to update the default branch")
        if exists:
            if not expected_head:
                raise PublishError("an observed head is required for a branch reset")
            request = {
                "query": "mutation($input:UpdateRefsInput!){updateRefs(input:$input){clientMutationId}}",
                "variables": {"input": {
                    "repositoryId": metadata["node_id"],
                    "refUpdates": [{"name": f"refs/heads/{branch}", "beforeOid": expected_head,
                                    "afterOid": sha, "force": True}],
                }},
            }
            result = self.api("POST", "graphql", request)
            if not isinstance(result, dict) or result.get("errors"):
                raise PublishError("leased automation-branch reset failed")
        else:
            self.api(
                "POST",
                f"repos/{self.repository}/git/refs",
                {"ref": f"refs/heads/{branch}", "sha": sha},
            )

    def delete_branch(self, branch: str) -> None:
        metadata = self.api("GET", f"repos/{self.repository}")
        if branch == metadata["default_branch"]:
            raise PublishError("refusing to delete the default branch")
        self.api("DELETE", f"repos/{self.repository}/git/refs/heads/{branch}")

    def require_verified_commit(self, sha: str, parent: str, tree: str | None) -> None:
        """Require ``sha`` to be GitHub-verified with exactly ``parent`` as parent.

        ``tree`` is checked when given; intermediate commits of a split change
        pass ``None`` because only the last commit carries the complete tree.
        """
        observed = self.commit(sha)
        verification = observed.get("verification", {})
        if (observed.get("sha") != sha or verification.get("verified") is not True
                or verification.get("reason") != "valid"
                or (tree is not None and observed.get("tree", {}).get("sha") != tree)
                or [item.get("sha") for item in observed.get("parents", [])] != [parent]):
            raise PublishError(f"GitHub did not verify the exact report commit {sha}")

    def holds(self, head: str, base_sha: str, tree: str) -> bool:
        """Whether ``head`` already carries ``tree`` as verified commits on ``base_sha``.

        Walks back from ``head`` through single-parent, verified commits (one
        commit, or the chain a split change produced) until ``base_sha``.
        """
        sha = head
        for depth in range(MAX_CHAIN):
            current = self.commit(sha)
            verification = current.get("verification", {})
            parents = [p.get("sha") for p in current.get("parents", [])]
            if (current.get("sha") != sha or verification.get("verified") is not True
                    or verification.get("reason") != "valid" or len(parents) != 1
                    or (depth == 0 and current.get("tree", {}).get("sha") != tree)):
                return False
            if parents[0] == base_sha:
                return True
            sha = parents[0]
        return False

    def create_commit(self, request: dict) -> dict:
        data = self.api("POST", "graphql", request)
        if not isinstance(data, dict) or data.get("errors"):
            raise PublishError(f"createCommitOnBranch failed: {data!r}")
        return data["data"]["createCommitOnBranch"]["commit"]

    def require_on_base(self, base: str, base_sha: str) -> None:
        """Fail unless ``base_sha`` is the head of ``base`` or one of its ancestors.

        Purpose: files are proposed against the exact commit they were
        generated from (ADR-0013 consistency). If ``base_sha`` were not on the
        base, for example generated from ``main`` or a stale fork point, the
        PR would mix that commit's history into ``dev-daily``.

        How: GitHub's compare API, ``base_sha...base``. ``identical`` means the
        base has not moved; ``ahead`` means the base gained commits after
        generation, which is safe because the PR merges on top. Any other
        status (``behind``, ``diverged``) or an unreadable comparison raises
        ``PublishError``. No write happens before this check.
        """
        comparison = self.api("GET", f"repos/{self.repository}/compare/{base_sha}...{base}")
        status = comparison.get("status") if isinstance(comparison, dict) else None
        if status not in ("identical", "ahead"):
            raise PublishError(
                f"the generating commit {base_sha} is not on {base} (compare status: {status}); "
                "files must be generated from the base they are proposed to"
            )

    def open_pull_request(self, branch: str, base: str) -> dict | None:
        """The one open pull request from ``branch``, whatever its base; refuse if several.

        The base is deliberately not used as a filter: a pull request left on
        another base by the earlier default-branch route (code-noodling #91,
        on ``main``) must be found so that it can be retargeted rather than
        duplicated. Several open pull requests from the same automation branch
        raise ``PublishError``, because which one to update would be ambiguous.
        ``publish`` calls this before any write, and again when upserting.
        """
        owner = self.repository.split("/", 1)[0]
        pulls = self.api("GET", f"repos/{self.repository}/pulls?state=open&head={owner}:{branch}") or []
        if len(pulls) > 1:
            numbers = ", ".join(f"#{p.get('number')}" for p in pulls)
            raise PublishError(f"several open pull requests from {branch} ({numbers}); close all but one")
        return pulls[0] if pulls else None

    def upsert_pull_request(self, branch: str, base: str, title: str, body: str,
                            log: Callable[[str], None] = print) -> str:
        """Update the automation branch's open pull request, or open one.

        An existing pull request gets the new title and body. If its base
        differs from ``base`` (the earlier route's ``main``), it is retargeted
        to ``base`` in the same PATCH and the migration is logged. Otherwise a
        new pull request from ``branch`` to ``base`` is opened. Returns its URL.
        """
        existing = self.open_pull_request(branch, base)
        if existing:
            update = {"title": title, "body": body}
            current = (existing.get("base") or {}).get("ref")
            if current != base:
                # Left by the earlier default-branch route: retarget it rather than open a duplicate.
                update["base"] = base
                log(f"Migrating pull request #{existing['number']} from base {current} to {base}.")
            self.api("PATCH", f"repos/{self.repository}/pulls/{existing['number']}", update)
            return existing["html_url"]
        try:
            created = self.api(
                "POST",
                f"repos/{self.repository}/pulls",
                {"title": title, "head": branch, "base": base, "body": body},
            )
        except PublishError as error:
            raise PublishError(
                f"{error} -- the verified commit is on {branch}, but the pull request "
                "could not be opened. A maintainer must enable Settings > Actions > "
                "General > 'Allow GitHub Actions to create and approve pull requests', "
                f"or open the pull request from {branch} manually."
            ) from error
        return created["html_url"]


def git(args: Sequence[str], cwd: Path, env: dict | None = None, *,
        stdin: bytes | None = None) -> bytes:
    result = subprocess.run(
        ["git", *args], cwd=cwd, env=env, input=stdin, capture_output=True, check=False
    )
    if result.returncode != 0:
        raise PublishError(
            f"git {' '.join(args)} failed: {result.stderr.decode('utf-8', 'replace')}"
        )
    return result.stdout


def detect_changes(repo_root: Path, report_path: str) -> tuple[ReportChanges, str]:
    """Return report changes relative to HEAD and the resulting tree id.

    Uses a throwaway index file so the checkout's real index is not touched.
    """
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"))
        git(["read-tree", "HEAD"], repo_root, env)
        git(["add", "-A", "--", report_path], repo_root, env)
        raw = git(
            ["diff", "--cached", "--name-status", "-z", "--no-renames", "HEAD", "--", report_path],
            repo_root,
            env,
        )
        tree = git(["write-tree"], repo_root, env).decode("ascii").strip()
    return restrict_to(parse_name_status(raw), report_path), tree


def batch_trees(repo_root: Path, base_sha: str, final_tree: str,
                batches: Sequence[ReportChanges]) -> list[str]:
    """Calculate the full repository tree expected after each cumulative batch.

    Use exact index entries from the already-detected final tree, not directory
    pathspecs or later reads of the checkout. Untouched paths stay as in the
    analyzed commit. The temporary index does not change the checked-out index.
    """
    entries = {}
    for record in git(["ls-tree", "-rz", final_tree], repo_root).split(b"\0"):
        if record:
            meta, path = record.split(b"\t", 1)
            mode, _, oid = meta.split(b" ")
            entries[path] = mode + b" " + oid + b"\t" + path + b"\0"

    expected = []
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"))
        git(["read-tree", base_sha], repo_root, env)
        for batch in batches:
            deletions = [b"0 " + b"0" * len(final_tree) + b"\t" + os.fsencode(path) + b"\0"
                         for path in batch.deletions]
            try:
                additions = [entries[os.fsencode(path)] for path in batch.additions]
            except KeyError as error:
                raise PublishError(f"batch path absent from the expected report tree: {error}") from error
            git(["update-index", "-z", "--index-info"], repo_root, env,
                stdin=b"".join(deletions + additions))
            expected.append(git(["write-tree"], repo_root, env).decode("ascii").strip())
    return expected


def publish(
    *,
    github: GitHub,
    repo_root: Path,
    report_path: str,
    branch: str,
    base: str,
    base_sha: str,
    title: str,
    run_url: str,
    summary: str = DEFAULT_SUMMARY,
    log: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
) -> str | None:
    if os.environ.get("GITHUB_EVENT_NAME") == "pull_request_target":
        raise PublishError("refusing publishing from pull_request_target")
    if branch == base:
        raise PublishError("the automation branch must differ from the base branch")
    if base not in ALLOWED_BASES:
        raise PublishError(
            f"refusing to publish into {base}: automation publishes into "
            f"{', '.join(sorted(ALLOWED_BASES))} only (ADR-0013)"
        )
    changes, tree = detect_changes(repo_root, report_path)
    if changes.empty:
        log("Reports are already current; nothing to publish.")
        return None
    # Route checks, all before any write (branch reset, commit or PR):
    # the generating commit must be on the base, and the automation branch
    # must not have several open pull requests (which one to update would
    # be ambiguous). open_pull_request raises on ambiguity.
    github.require_on_base(base, base_sha)
    github.open_pull_request(branch, base)
    log(f"{len(changes.additions)} file(s) to add/update, {len(changes.deletions)} to delete.")
    body = pull_request_body(changes, base_sha, run_url, summary)

    batches = batch_changes(changes, lambda path: (repo_root / path).stat().st_size)

    head = github.branch_head(branch)
    if head is not None and github.holds(head, base_sha, tree):
        log(f"{branch} already holds these reports on top of {base_sha}.")
        return github.upsert_pull_request(branch, base, title, body, log)

    # Build on a staging branch so the automation branch moves straight from
    # its old head to the new commits and its open pull request stays open.
    staging = f"{branch}-staging"
    if staging in (base, branch):
        raise PublishError(f"staging branch {staging} collides with {base} or {branch}")
    expected_trees = batch_trees(repo_root, base_sha, tree, batches)
    if expected_trees[-1] != tree:
        raise PublishError("the batch trees do not reproduce the full expected report tree")
    staging_head = github.branch_head(staging)
    github.point_branch(staging, base_sha, exists=staging_head is not None,
                        expected_head=staging_head)
    parent = base_sha
    for number, batch in enumerate(batches, start=1):
        last = number == len(batches)
        part = f" ({number}/{len(batches)})" if len(batches) > 1 else ""
        commit_input = build_commit_input(
            repository=github.repository,
            branch=staging,
            expected_head_oid=parent,
            headline=title + part,
            body=f"Regenerated from {base_sha}.",
            changes=batch,
            read_bytes=lambda path: (repo_root / path).read_bytes(),
        )
        request = build_graphql_request(commit_input)
        timeouts = 0
        while True:
            try:
                oid = github.create_commit(request)["oid"]
            except PublishError as error:
                timed_out = isinstance(error, GatewayTimeout)
                if not timed_out and timeouts == 0:
                    raise
                # After a 504 the request might have completed on GitHub. Never
                # replay or move the public ref if staging is unreadable,
                # ambiguous, or holds anything but the exact expected commit.
                observed = github.branch_head(staging)
                if observed is not None and observed != parent:
                    github.require_verified_commit(observed, parent, expected_trees[number - 1])
                    if github.branch_head(staging) != observed:
                        raise PublishError(f"{staging} moved while verifying the timed-out report commit")
                    oid = observed
                    log(f"Recovered verified commit {oid} on {staging}{part} after HTTP 504.")
                    break
                if not timed_out or observed is None or timeouts >= GATEWAY_RETRIES:
                    raise
                delay = GATEWAY_BACKOFF_SECONDS[min(timeouts, len(GATEWAY_BACKOFF_SECONDS) - 1)]
                timeouts += 1
                log(f"::warning::HTTP 504 left {staging} at {parent}{part}; "
                    f"retry {timeouts}/{GATEWAY_RETRIES} in {delay:g}s with the same expected head.")
                sleep(delay)
            else:
                github.require_verified_commit(oid, parent, tree if last else None)
                log(f"Created verified commit {oid} on {staging}{part}.")
                break
        parent = oid
    github.point_branch(branch, parent, exists=head is not None, expected_head=head)
    log(f"Moved {branch} to {parent}.")
    try:
        github.delete_branch(staging)
    except PublishError as error:
        log(f"::warning::could not delete {staging}: {error}")
    url = github.upsert_pull_request(branch, base, title, body, log)
    log(f"Pull request: {url}")
    return url


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repository", default=os.environ.get("GITHUB_REPOSITORY"))
    parser.add_argument("--base", required=True, help="pull request base branch (dev-daily only)")
    parser.add_argument("--base-sha", required=True, help="commit the reports were generated from")
    parser.add_argument("--branch", default=DEFAULT_BRANCH)
    parser.add_argument("--path", default=DEFAULT_PATH)
    parser.add_argument("--title", default=DEFAULT_TITLE)
    parser.add_argument("--run-url", default="")
    parser.add_argument("--summary", default=DEFAULT_SUMMARY, help="first line of the PR body")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    if not args.repository:
        parser.error("--repository or GITHUB_REPOSITORY is required")
    if args.branch == args.base:
        parser.error("the automation branch must differ from the base branch")
    try:
        url = publish(
            github=GitHub(args.repository),
            repo_root=args.repo_root,
            report_path=args.path,
            branch=args.branch,
            base=args.base,
            base_sha=args.base_sha,
            title=args.title,
            run_url=args.run_url,
            summary=args.summary,
        )
    except PublishError as error:
        print(f"::error::{error}", file=sys.stderr)
        return 1
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as handle:
            handle.write(f"pull_request_url={url or ''}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
