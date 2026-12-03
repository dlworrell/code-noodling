#!/usr/bin/env python3

# SPDX-FileCopyrightText: 2026 Donovan Worrell
#
# SPDX-License-Identifier: Apache-2.0
# Catalyst-File-ID: urn:uuid:c104692a-29b4-45d5-9ffe-9dd32355b9cc

"""Static security checks for the repository's GitHub Actions workflows.

ADR: docs/adr/ADR-0001-seclists-security-assessment-corpus.md
Authorities: Catylist ADR-0004 rule 4 (no ``pull_request_target`` for scope
logic), ADR-0007 §2.3 (trusted CI is the gate), ADR-0009 decision 9 (untrusted
pull-request code gets minimal permissions and no secrets), Code Law 5.

Each finding is a ``violation`` or ``advisory``. Advisories are reported and
never change the outcome. Rules:

    privileged-trigger      pull_request_target or workflow_run          violation
    unpinned-action         remote ``uses:`` not pinned to a 40-hex SHA  violation
    expression-injection    untrusted ``${{ }}`` context inside ``run:`` violation
    missing-permissions     no top-level ``permissions`` / write-all     violation
    pipe-to-shell           ``curl|sh`` style remote execution           violation
    persisted-credentials   checkout keeps the token in .git/config      advisory
    pr-secrets              a job reachable from pull_request reads a
                            repository secret                            advisory

This is a source regression check, not a trust boundary: a pull request can
edit both a workflow and this script (ADR-0007 §2.3).
Exit codes: 0 pass, 1 violation, 2 indeterminate.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
PINNED = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")
UNTRUSTED = re.compile(
    r"\$\{\{[^}]*\b(?:github\.event\.(?!repository\.name\b|pull_request\.(?:base|head)\.sha\b|before\b|after\b|number\b)"
    r"[A-Za-z0-9_.\[\]'\"*-]+|github\.head_ref|inputs\.[A-Za-z0-9_-]+|github\.event_path)[^}]*\}\}"
)
PIPE_TO_SHELL = re.compile(r"\b(?:curl|wget)\b[^\n|]*\|\s*(?:sudo\s+)?(?:ba|z|da)?sh\b")
SECRET_REF = re.compile(r"\$\{\{[^}]*\bsecrets\.(?!GITHUB_TOKEN\b)[A-Za-z0-9_]+")


@dataclass(frozen=True)
class Finding:
    severity: str
    rule: str
    where: str
    detail: str


def _triggers(document: dict) -> set[str]:
    # PyYAML (YAML 1.1) reads the bare key ``on`` as boolean True.
    on = document.get("on", document.get(True, {}))
    if isinstance(on, str):
        return {on}
    if isinstance(on, list):
        return {str(item) for item in on}
    if isinstance(on, dict):
        return {str(key) for key in on}
    return set()


def _steps(job: dict) -> list[dict]:
    steps = job.get("steps", [])
    return [step for step in steps if isinstance(step, dict)] if isinstance(steps, list) else []


def _pr_reachable(job: dict, triggers: set[str]) -> bool:
    if "pull_request" not in triggers:
        return False
    condition = str(job.get("if", ""))
    return not re.search(r"github\.event_name\s*(?:!=\s*'pull_request'|==\s*'(?:push|schedule|workflow_dispatch)')", condition)


def lint(path: Path) -> list[Finding]:
    name = path.relative_to(REPO).as_posix() if path.is_relative_to(REPO) else path.name
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        return [Finding("indeterminate", "parse", name, f"cannot parse workflow: {exc}")]
    if not isinstance(document, dict) or not isinstance(document.get("jobs"), dict):
        return [Finding("indeterminate", "parse", name, "workflow has no jobs mapping")]
    findings: list[Finding] = []
    triggers = _triggers(document)
    for trigger in sorted(triggers & {"pull_request_target", "workflow_run"}):
        findings.append(Finding("violation", "privileged-trigger", name,
                                f"`{trigger}` runs with secrets and a write token next to untrusted input (Catylist ADR-0004 rule 4)"))
    permissions = document.get("permissions")
    if permissions is None:
        findings.append(Finding("violation", "missing-permissions", name, "no top-level `permissions`; the token defaults to the repository setting"))
    elif permissions in ("write-all", "read-all|write-all"):
        findings.append(Finding("violation", "missing-permissions", name, "`permissions: write-all` grants every scope"))
    for job_name, job in document["jobs"].items():
        if not isinstance(job, dict):
            continue
        where = f"{name}:{job_name}"
        if job.get("permissions") == "write-all":
            findings.append(Finding("violation", "missing-permissions", where, "`permissions: write-all` grants every scope"))
        uses = job.get("uses")
        if isinstance(uses, str) and not uses.startswith("./") and not PINNED.match(uses):
            findings.append(Finding("violation", "unpinned-action", where, f"reusable workflow `{uses}` is not pinned to a commit SHA"))
        job_text = yaml.safe_dump(job, sort_keys=False)
        if _pr_reachable(job, triggers) and SECRET_REF.search(job_text):
            findings.append(Finding("advisory", "pr-secrets", where, "job reachable from `pull_request` references a repository secret"))
        for index, step in enumerate(_steps(job), start=1):
            label = f"{where} step {index}" + (f" ({step['name']})" if step.get("name") else "")
            action = step.get("uses")
            if isinstance(action, str):
                if not action.startswith(("./", "docker://")) and not PINNED.match(action):
                    findings.append(Finding("violation", "unpinned-action", label, f"`{action}` is not pinned to a 40-hex commit SHA"))
                if action.startswith("actions/checkout@"):
                    persist = (step.get("with") or {}).get("persist-credentials")
                    if persist is not False and str(persist).lower() != "false":
                        findings.append(Finding("advisory", "persisted-credentials", label,
                                                "checkout leaves the job token in .git/config; set `persist-credentials: false` unless the job pushes"))
            script = step.get("run")
            if isinstance(script, str):
                for match in UNTRUSTED.finditer(script):
                    findings.append(Finding("violation", "expression-injection", label,
                                            f"`{match.group(0)}` is expanded into the shell script; pass it through `env:` instead"))
                if PIPE_TO_SHELL.search(script):
                    findings.append(Finding("violation", "pipe-to-shell", label, "downloads and executes a remote script without a digest check"))
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--report-only", action="store_true", help="always exit 0 (ADR-0007 §2.5 pilot)")
    args = parser.parse_args(argv)
    paths = args.paths or sorted((REPO / ".github" / "workflows").glob("*.y*ml"))
    findings = [finding for path in paths for finding in lint(path)]
    violations = [f for f in findings if f.severity == "violation"]
    unknown = [f for f in findings if f.severity == "indeterminate"]
    outcome = "indeterminate" if unknown else "violation" if violations else "pass"
    lines = [f"### Workflow security lint: {outcome}", "", f"{len(paths)} workflow(s) checked.", ""]
    if findings:
        lines += ["| Severity | Rule | Where | Detail |", "|---|---|---|---|"]
        lines += [f"| {f.severity} | {f.rule} | `{f.where}` | {f.detail} |" for f in findings]
    text = "\n".join(lines) + "\n"
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as handle:
            handle.write(text)
    if args.report_only:
        return 0
    return {"pass": 0, "violation": 1}.get(outcome, 2)


if __name__ == "__main__":
    sys.exit(main())
