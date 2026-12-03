#!/usr/bin/env python3

# SPDX-FileCopyrightText: 2026 Donovan Worrell
#
# SPDX-License-Identifier: Apache-2.0
# Catalyst-File-ID: urn:uuid:841cc3fc-9832-44eb-9242-725048604dd0

"""Scan commits for secrets, weak credentials and sensitive files.

ADR: docs/adr/ADR-0001-seclists-security-assessment-corpus.md
Code of Conduct Law 5: never commit, print or log a secret, private key or token.

Modes:

    commit_secret_scan.py --base REV [--head REV]   lines and paths a change adds,
                                                    plus the commit messages in base..head
    commit_secret_scan.py --tree                    every tracked file at HEAD (baseline)

Rules (every finding names its rule and its SecLists source):

    token              high-confidence credential formats (private keys, cloud and
                       forge tokens); built in, because SecLists ships names, not formats
    secret-assignment  an identifier containing a SecLists secret keyword
                       (Discovery/Variables/secret-keywords.txt) assigned a
                       high-entropy quoted literal
    weak-credential    a password-like identifier assigned a value from the SecLists
                       common-password list (Passwords/Common-Credentials/10k-most-common.txt)
    sensitive-file     an added path whose name is on the SecLists dotfile,
                       version-control metadata or database-backup lists, or a key store
    expired-waiver     an allowlist entry past its expiry date (Code Law 2)

Matched values are never printed: reports show a redacted prefix and length.
Exit codes: 0 pass, 1 violation, 2 indeterminate (ADR-0007 §2.3). With
``--report-only`` the exit code is 0 and the outcome is only reported (ADR-0007 §2.5).
"""

from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import json
import math
import os
import re
import subprocess
import sys
import tomllib
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seclists  # noqa: E402

REPO = seclists.REPO
WORKTREE = REPO  # the git work tree scanned; tests point it at a scratch repository
ALLOWLIST = Path(__file__).with_name("seclists-allowlist.toml")
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_LINE_CHARS = 4096

TOKEN_PATTERNS = {
    "private-key": re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----"),
    "aws-access-key-id": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "github-token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{60,})\b"),
    "slack-token": re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
    "anthropic-key": re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}"),
    "openai-key": re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9]{40,}\b"),
    "google-api-key": re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    "dropbox-token": re.compile(r"\bsl\.[A-Za-z0-9_-]{100,}"),
    "jwt": re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
}

# SecLists keywords too generic to signal a secret on their own in this
# repository (cryptographic "key" variables, report "email" fields, ...).
GENERIC_KEYWORDS = {"key", "email", "username", "admin", "bucket", "client_id", "db_username",
                    "sf_username", "authorization", "pass", "token"}
PASSWORD_WORDS = ("password", "passwd", "passphrase", "pwd", "secret", "token", "api_key", "apikey")
ASSIGNMENT = re.compile(
    r"""(?P<name>[A-Za-z_][A-Za-z0-9_.\-]{1,80})["']?\s*(?:=|:|=>|:=)\s*(?:[rbuf]{0,2})(?P<q>["'`])(?P<value>[^"'`\s]{4,200})(?P=q)"""
)
PLACEHOLDER = re.compile(r"^(?:\$\{\{.*|\$\{?[A-Za-z_]+\}?|<[^>]*>|\*+|x+|X+|\.\.\.|%\(?\w*\)?s|\{\w*\})$")
EXTRA_SENSITIVE_NAMES = {
    "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", ".env", ".netrc", "_netrc", ".git-credentials",
    ".pypirc", ".npmrc", ".dockercfg", "credentials.json", "service-account.json", ".htpasswd",
}
SENSITIVE_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".jks", ".keystore", ".kdbx", ".ovpn")
# Names on the SecLists lists that are ordinary in a git repository.
BENIGN_NAMES = {".gitignore", ".gitattributes", ".gitmodules", ".gitkeep", "config", ".git", "cvs", ".svn"}


@dataclass(frozen=True)
class Finding:
    rule: str
    path: str
    line: int
    detail: str
    source: str
    evidence: str = ""

    def key(self) -> tuple:
        return (self.rule, self.path, self.line, self.detail)


def redact(value: str) -> str:
    return f"{value[:4]}…({len(value)} chars)" if len(value) > 4 else "…"


def entropy(value: str) -> float:
    counts = Counter(value)
    return -sum(n / len(value) * math.log2(n / len(value)) for n in counts.values())


def looks_random(value: str) -> bool:
    """Mixed character classes, as in a key, rather than a word or identifier."""
    classes = sum((any(c.islower() for c in value), any(c.isupper() for c in value),
                   any(c.isdigit() for c in value), any(not c.isalnum() for c in value)))
    return classes >= 3 and any(c.isdigit() for c in value)


class Rules:
    """Rule data built from the pinned SecLists corpus."""

    def __init__(self, dest: Path | None = None, manifest: seclists.Manifest | None = None) -> None:
        read = lambda use: seclists.read_list(use, dest=dest, manifest=manifest)  # noqa: E731
        keywords = {k.strip().lower().replace("-", "_") for k in read("secret-keywords")}
        self.keywords = sorted(k for k in keywords if k and k not in GENERIC_KEYWORDS)
        self.passwords = {p.strip().lower() for p in read("common-passwords") if len(p.strip()) >= 4}
        names, suffix_paths = set(EXTRA_SENSITIVE_NAMES), set()
        for use in ("unix-dotfiles", "versioning-metafiles", "db-backups"):
            for raw in read(use):
                entry = raw.strip().lstrip("/")
                if not entry or any(c in entry for c in "?<>*% ") or entry.endswith("/"):
                    continue
                if "/" in entry:
                    if ".." not in entry:
                        suffix_paths.add(entry.lower())
                elif use == "versioning-metafiles":
                    # Bare names on this list (HEAD, index, README.md) are only
                    # sensitive inside a VCS directory; the path entries cover that.
                    continue
                elif entry.lower() not in BENIGN_NAMES:
                    names.add(entry.lower())
        self.sensitive_names = names
        self.sensitive_paths = suffix_paths

    def secret_keyword(self, name: str) -> str | None:
        normal = name.lower().replace("-", "_").replace(".", "_")
        for keyword in self.keywords:
            if keyword in normal:
                return keyword
        return None


def scan_line(rules: Rules, path: str, number: int, text: str) -> list[Finding]:
    text = text[:MAX_LINE_CHARS]
    found = []
    for name, pattern in TOKEN_PATTERNS.items():
        for match in pattern.finditer(text):
            found.append(Finding("token", path, number, name, "built-in credential formats", redact(match.group(0))))
    for match in ASSIGNMENT.finditer(text):
        name, value = match.group("name"), match.group("value")
        if PLACEHOLDER.match(value) or value.startswith(("http://", "https://", "file:", "./", "../")):
            continue
        lowered = name.lower().replace("-", "_")
        if any(word in lowered for word in PASSWORD_WORDS) and value.lower() in rules.passwords:
            found.append(Finding("weak-credential", path, number, f"{name} is a common password",
                                 "Passwords/Common-Credentials/10k-most-common.txt", redact(value)))
            continue
        keyword = rules.secret_keyword(name)
        if keyword and len(value) >= 12 and entropy(value) >= 3.5 and looks_random(value):
            found.append(Finding("secret-assignment", path, number, f"{name} (keyword {keyword!r}) holds a high-entropy literal",
                                 "Discovery/Variables/secret-keywords.txt", redact(value)))
    return found


def scan_path(rules: Rules, path: str) -> list[Finding]:
    lower = path.lower()
    base = lower.rsplit("/", 1)[-1]
    if base in rules.sensitive_names or any(lower == p or lower.endswith("/" + p) for p in rules.sensitive_paths):
        return [Finding("sensitive-file", path, 0, f"{base} is a sensitive file name",
                        "SecLists Discovery/Web-Content dotfile, VCS-metadata and DB-backup lists")]
    if base.endswith(SENSITIVE_SUFFIXES):
        return [Finding("sensitive-file", path, 0, f"{base} has a key-store extension", "built-in key-store extensions")]
    return []


# ---- git input --------------------------------------------------------------------------


def _git(*args: str) -> str:
    result = subprocess.run(["git", "-c", "core.quotePath=false", *args], cwd=WORKTREE,
                            capture_output=True, text=True, errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:2])} failed: {result.stderr.strip()[:300]}")
    return result.stdout


def _unquote(path: str) -> str:
    if len(path) >= 2 and path[0] == path[-1] == '"':
        return path[1:-1].encode("latin-1", "backslashreplace").decode("unicode_escape").encode("latin-1").decode("utf-8", "replace")
    return path


def added_lines(base: str, head: str):
    """Yield (path, line number, text) for every line base..head adds."""
    path, number = "", 0
    for raw in _git("diff", "--no-color", "--no-ext-diff", "-U0", "--diff-filter=AMR", base, head).splitlines():
        if raw.startswith("+++ "):
            target = _unquote(raw[4:])
            path = target[2:] if target.startswith("b/") else target
        elif raw.startswith("@@"):
            match = re.search(r"\+(\d+)", raw)
            number = int(match.group(1)) if match else 0
        elif raw.startswith("+") and path:
            yield path, number, raw[1:]
            number += 1


def added_paths(base: str, head: str) -> list[str]:
    out = _git("diff", "--name-only", "-z", "--diff-filter=AR", base, head)
    return [p for p in out.split("\0") if p]


def commit_messages(base: str, head: str):
    out = _git("log", "--format=%H%x00%B%x1e", f"{base}..{head}")
    for record in out.split("\x1e"):
        if "\0" in record:
            sha, body = record.strip("\n").split("\0", 1)
            for number, line in enumerate(body.splitlines(), start=1):
                yield f"commit {sha[:12]} message", number, line


def tree_lines():
    for path in (p for p in _git("ls-files", "-z").split("\0") if p):
        file = WORKTREE / path
        try:
            if not file.is_file() or file.stat().st_size > MAX_FILE_BYTES:
                continue
            data = file.read_bytes()
        except OSError:
            continue
        if b"\0" in data[:8192]:
            continue
        for number, line in enumerate(data.decode("utf-8", "replace").splitlines(), start=1):
            yield path, number, line


# ---- waivers --------------------------------------------------------------------------------


def load_allowlist(path: Path = ALLOWLIST, today: dt.date | None = None):
    """Return (entries, problems). Entries need owner, reason and a future expiry."""
    today = today or dt.date.today()
    if not path.exists():
        return [], []
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    entries, problems = [], []
    for index, entry in enumerate(data.get("waivers", []), start=1):
        missing = [k for k in ("rule", "path", "owner", "reason", "expires") if not entry.get(k)]
        if missing:
            problems.append(Finding("expired-waiver", str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path),
                                    index, f"waiver {index} lacks {', '.join(missing)}", "Code of Conduct Law 2"))
            continue
        expires = entry["expires"] if isinstance(entry["expires"], dt.date) else dt.date.fromisoformat(str(entry["expires"]))
        if expires < today:
            problems.append(Finding("expired-waiver", str(path.name), index,
                                    f"waiver {index} for {entry['rule']} {entry['path']} expired {expires}", "Code of Conduct Law 2"))
            continue
        entries.append(entry)
    return entries, problems


def waived(finding: Finding, entries) -> bool:
    return any(entry["rule"] == finding.rule and fnmatch.fnmatchcase(finding.path, entry["path"])
               and str(entry.get("detail", "")) in finding.detail for entry in entries)


# ---- driver ---------------------------------------------------------------------------------


def run(base: str | None, head: str, tree: bool, rules: Rules, allowlist: Path = ALLOWLIST) -> tuple[str, list[Finding], list[Finding]]:
    findings: list[Finding] = []
    if tree:
        paths = [p for p in _git("ls-files", "-z").split("\0") if p]
        lines = tree_lines()
    else:
        paths = added_paths(base, head)
        lines = (*added_lines(base, head), *commit_messages(base, head))
    for path in paths:
        findings += scan_path(rules, path)
    for path, number, text in lines:
        findings += scan_line(rules, path, number, text)
    entries, problems = load_allowlist(allowlist)
    unique = {f.key(): f for f in findings}
    open_findings = [f for f in unique.values() if not waived(f, entries)] + problems
    waived_findings = [f for f in unique.values() if waived(f, entries)]
    return ("violation" if open_findings else "pass"), open_findings, waived_findings


def summarize(outcome: str, findings: list[Finding], waived_findings: list[Finding], scope: str) -> str:
    lines = [f"### SecLists commit scan: {outcome}", "", f"Scope: {scope}", ""]
    if findings:
        lines += ["| Rule | Location | Detail | Evidence (redacted) | Source |", "|---|---|---|---|---|"]
        lines += [f"| {f.rule} | `{f.path}:{f.line}` | {f.detail} | `{f.evidence}` | {f.source} |" for f in findings]
    else:
        lines.append("No open findings.")
    if waived_findings:
        lines += ["", f"{len(waived_findings)} finding(s) covered by unexpired waivers in `scripts/ci/seclists-allowlist.toml`."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--base")
    group.add_argument("--tree", action="store_true")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--report", type=Path, help="write findings as JSON")
    parser.add_argument("--report-only", action="store_true", help="always exit 0 (ADR-0007 §2.5 pilot)")
    args = parser.parse_args(argv)
    scope = "tracked files at HEAD" if args.tree else f"{args.base[:12]}..{args.head}"
    try:
        if args.base and (not args.base.strip("0") or subprocess.run(
                ["git", "cat-file", "-e", f"{args.base}^{{commit}}"], cwd=WORKTREE, capture_output=True).returncode):
            raise RuntimeError(f"diff base {args.base!r} is unknown; scan with --tree instead")
        rules = Rules()
        outcome, findings, waived_findings = run(args.base, args.head, args.tree, rules)
    except (seclists.CorpusError, RuntimeError, tomllib.TOMLDecodeError, ValueError) as exc:
        outcome, findings, waived_findings = "indeterminate", [], []
        print(f"indeterminate: {exc}", file=sys.stderr)
    text = summarize(outcome, findings, waived_findings, scope)
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as handle:
            handle.write(text)
    if args.report:
        args.report.write_text(json.dumps({"outcome": outcome, "scope": scope,
                                           "findings": [asdict(f) for f in findings],
                                           "waived": [asdict(f) for f in waived_findings]}, indent=2) + "\n",
                               encoding="utf-8")
    if args.report_only:
        return 0
    return {"pass": 0, "violation": 1}.get(outcome, 2)


if __name__ == "__main__":
    sys.exit(main())
