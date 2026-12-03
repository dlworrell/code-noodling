#!/usr/bin/env python3

# SPDX-FileCopyrightText: 2026 Donovan Worrell
#
# SPDX-License-Identifier: Apache-2.0
# Catalyst-File-ID: urn:uuid:72049f70-3b28-4cd7-88dc-4c5b0a29fecf

"""Fetch, verify and read the pinned SecLists corpus.

ADR: docs/adr/ADR-0001-seclists-security-assessment-corpus.md

The corpus is the subset of SecLists named in ``scripts/ci/seclists.toml``,
taken from one pinned commit. Nothing is vendored: ``fetch`` downloads each
listed file into a cache directory and refuses any file whose SHA-256 differs
from the manifest. Every check reads the corpus through ``SECLISTS_DIR``.

Commands (exit codes follow the program's three outcomes, ADR-0007 §2.3):

    seclists.py fetch  [--dest DIR]   0 pass; 2 indeterminate (download or digest failure)
    seclists.py verify [--dest DIR]   0 pass; 1 violation (digest mismatch); 2 indeterminate (missing)
    seclists.py path   [--dest DIR]   print the corpus directory for SECLISTS_DIR
    seclists.py pin    --from DIR     print digests of a local SecLists checkout (maintainer use)

The default cache is ``.cache/seclists/<commit>`` at the repository root.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import posixpath
import re
import sys
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).with_name("seclists.toml")
PASS, VIOLATION, INDETERMINATE = 0, 1, 2
MAX_FILE_BYTES = 8 * 1024 * 1024
TIMEOUT_SECONDS = 60
_COMMIT = re.compile(r"[0-9a-f]{40}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_ALLOWED_RAW_BASE = "https://raw.githubusercontent.com/danielmiessler/SecLists"


class CorpusError(Exception):
    """The manifest or the corpus cannot be trusted; report indeterminate."""


@dataclass(frozen=True)
class ListEntry:
    use: str
    path: str
    sha256: str
    checks: tuple[str, ...]


@dataclass(frozen=True)
class Manifest:
    commit: str
    raw_base: str
    lists: tuple[ListEntry, ...]

    def entry(self, use: str) -> ListEntry:
        for item in self.lists:
            if item.use == use:
                return item
        raise CorpusError(f"no SecLists list is pinned for {use!r}")


def _safe_relative(path: str) -> str:
    """Reject manifest paths that could escape the cache directory."""
    if not path or path.startswith("/") or "\\" in path or "\x00" in path:
        raise CorpusError(f"unsafe SecLists path in manifest: {path!r}")
    normal = posixpath.normpath(path)
    if normal != path or normal.startswith("..") or "/../" in f"/{normal}/":
        raise CorpusError(f"unsafe SecLists path in manifest: {path!r}")
    return path


def load_manifest(path: Path = MANIFEST) -> Manifest:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise CorpusError(f"cannot read {path}: {exc}") from exc
    source = data.get("source", {})
    commit = str(source.get("commit", ""))
    raw_base = str(source.get("raw_base", ""))
    if not _COMMIT.fullmatch(commit):
        raise CorpusError("source.commit must be a full 40-hex commit, never a branch or tag")
    if raw_base != _ALLOWED_RAW_BASE:
        raise CorpusError(f"source.raw_base must be {_ALLOWED_RAW_BASE}")
    entries, uses, paths = [], set(), set()
    for raw in data.get("lists", []):
        entry = ListEntry(
            use=str(raw.get("use", "")),
            path=_safe_relative(str(raw.get("path", ""))),
            sha256=str(raw.get("sha256", "")),
            checks=tuple(str(c) for c in raw.get("checks", [])),
        )
        if not entry.use or entry.use in uses or entry.path in paths:
            raise CorpusError(f"duplicate or empty list entry: {entry.use!r} {entry.path!r}")
        if not _DIGEST.fullmatch(entry.sha256):
            raise CorpusError(f"{entry.path}: sha256 must be 64 lowercase hex digits")
        uses.add(entry.use)
        paths.add(entry.path)
        entries.append(entry)
    if not entries:
        raise CorpusError("the manifest pins no lists")
    return Manifest(commit=commit, raw_base=raw_base, lists=tuple(entries))


def default_dest(manifest: Manifest) -> Path:
    return REPO / ".cache" / "seclists" / manifest.commit


def corpus_dir(manifest: Manifest | None = None) -> Path:
    """Directory the checks read: ``SECLISTS_DIR`` or the default cache."""
    configured = os.environ.get("SECLISTS_DIR")
    if configured:
        return Path(configured)
    return default_dest(manifest or load_manifest())


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "code-noodling-seclists/1"})
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as reply:  # noqa: S310 (fixed https base)
        body = reply.read(MAX_FILE_BYTES + 1)
    if len(body) > MAX_FILE_BYTES:
        raise CorpusError(f"{url} exceeds {MAX_FILE_BYTES} bytes")
    return body


def fetch(manifest: Manifest, dest: Path, download=_download) -> list[str]:
    """Download and verify every pinned list; return the paths written."""
    written = []
    for entry in manifest.lists:
        target = dest / entry.path
        if target.is_file() and _digest(target.read_bytes()) == entry.sha256:
            written.append(entry.path)
            continue
        url = f"{manifest.raw_base}/{manifest.commit}/{urllib.parse.quote(entry.path)}"
        try:
            body = download(url)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise CorpusError(f"could not download {entry.path}: {exc}") from exc
        actual = _digest(body)
        if actual != entry.sha256:
            raise CorpusError(f"{entry.path}: SHA-256 {actual} does not match the pinned {entry.sha256}")
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        partial.write_bytes(body)
        partial.replace(target)
        written.append(entry.path)
    return written


def verify(manifest: Manifest, dest: Path) -> tuple[list[str], list[str]]:
    """Return (missing, mismatched) list paths."""
    missing, mismatched = [], []
    for entry in manifest.lists:
        target = dest / entry.path
        if not target.is_file():
            missing.append(entry.path)
        elif _digest(target.read_bytes()) != entry.sha256:
            mismatched.append(entry.path)
    return missing, mismatched


def read_list(use: str, *, keep_comments: bool = False, dest: Path | None = None,
              manifest: Manifest | None = None) -> list[str]:
    """Lines of a pinned list, verified against its digest before use.

    Blank lines are dropped. Lines starting with ``#`` are dropped unless
    ``keep_comments`` is set (fuzzing lists use ``#`` as payload text).
    """
    manifest = manifest or load_manifest()
    entry = manifest.entry(use)
    target = (dest or corpus_dir(manifest)) / entry.path
    try:
        data = target.read_bytes()
    except OSError as exc:
        raise CorpusError(f"{entry.path} is not fetched; run scripts/ci/seclists.py fetch") from exc
    if _digest(data) != entry.sha256:
        raise CorpusError(f"{entry.path} does not match its pinned SHA-256")
    lines = data.decode("utf-8", errors="replace").splitlines()
    return [line for line in lines if line.strip() and (keep_comments or not line.lstrip().startswith("#"))]


def _pin(source: Path, manifest: Manifest) -> int:
    for entry in manifest.lists:
        data = (source / entry.path).read_bytes()
        print(f'{entry.use:24} sha256 = "{_digest(data)}"  # {entry.path}')
    return PASS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("fetch", "verify", "path", "pin"))
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--from", dest="source", type=Path)
    args = parser.parse_args(argv)
    try:
        manifest = load_manifest()
        dest = args.dest or corpus_dir(manifest)
        if args.command == "path":
            print(dest)
            return PASS
        if args.command == "pin":
            if args.source is None:
                parser.error("pin needs --from <SecLists checkout at the pinned commit>")
            return _pin(args.source, manifest)
        if args.command == "fetch":
            written = fetch(manifest, dest)
            print(f"pass: {len(written)} SecLists files at {manifest.commit[:12]} verified in {dest}")
            return PASS
        missing, mismatched = verify(manifest, dest)
    except CorpusError as exc:
        print(f"indeterminate: {exc}", file=sys.stderr)
        return INDETERMINATE
    for path in mismatched:
        print(f"violation: {path} does not match its pinned SHA-256", file=sys.stderr)
    for path in missing:
        print(f"indeterminate: {path} is not fetched", file=sys.stderr)
    if mismatched:
        return VIOLATION
    if missing:
        return INDETERMINATE
    print(f"pass: all {len(manifest.lists)} pinned SecLists files verified in {dest}")
    return PASS


if __name__ == "__main__":
    sys.exit(main())
