# SPDX-FileCopyrightText: 2026 Donovan Worrell
#
# SPDX-License-Identifier: Apache-2.0
# Catalyst-File-ID: urn:uuid:9220b5d1-a0d1-43b3-a7b3-7f4ae9981801

"""Shared helpers for the SecLists check tests.

``fake_corpus`` builds a small, hermetic corpus with matching digests, so the
rule logic is tested without the network. ``real_corpus`` returns the pinned,
fetched corpus. When it is missing the test is skipped locally and fails in CI,
where ``SECLISTS_REQUIRED=1`` (a missing corpus is indeterminate, never a pass).
"""

from __future__ import annotations

import hashlib
import os
import random
import unittest
from pathlib import Path

from scripts.ci import seclists

# Lists are joined at run time so the commit scan does not read this file's
# fixture passwords as committed credentials.
FAKE_LISTS = {use: "\n".join(lines) + "\n" for use, lines in {
    "secret-keywords": ["api_key", "api_token", "client_secret", "password", "secret", "key", "email"],
    "common-passwords": ["123456", "password", "qwerty", "letmein", "changeme", "hunter2"],
    "unix-dotfiles": [".bash_history", ".htpasswd", ".ssh/authorized_keys", ".cobalt/alert/service.cgi?service=<x>"],
    "versioning-metafiles": ["HEAD", "README.md", ".git/config", ".svn/entries", "CVS/Root"],
    "db-backups": ["## comment", "dump.sql", "backup.sql.gz"],
}.items()}


def fake_corpus(directory: Path, lists: dict[str, str] | None = None) -> seclists.Manifest:
    entries = []
    for use, text in (lists or FAKE_LISTS).items():
        path = f"fake/{use}.txt"
        target = directory / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        entries.append(seclists.ListEntry(use, path, hashlib.sha256(text.encode()).hexdigest(), ("test",)))
    return seclists.Manifest(commit="0" * 40, raw_base=seclists._ALLOWED_RAW_BASE, lists=tuple(entries))


def real_corpus(test: unittest.TestCase) -> Path:
    manifest = seclists.load_manifest()
    directory = seclists.corpus_dir(manifest)
    missing, mismatched = seclists.verify(manifest, directory)
    if mismatched:
        test.fail(f"SecLists corpus does not match its pins: {mismatched}")
    if missing:
        message = f"SecLists corpus not fetched ({len(missing)} files); run scripts/ci/seclists.py fetch"
        if os.environ.get("SECLISTS_REQUIRED") == "1":
            test.fail(message)
        test.skipTest(message)
    return directory


def sample(items: list[str], limit: int, seed: str) -> list[str]:
    """A deterministic sample, so a failure reproduces with the same payloads."""
    if len(items) <= limit:
        return list(items)
    return random.Random(seed).sample(items, limit)
