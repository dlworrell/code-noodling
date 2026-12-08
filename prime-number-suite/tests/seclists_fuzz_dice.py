#!/usr/bin/env python3

# SPDX-FileCopyrightText: 2026 Donovan Worrell
#
# SPDX-License-Identifier: Apache-2.0
# Catalyst-File-ID: urn:uuid:9d7371f6-62f3-49e4-b8e2-1b55bb2d6913

"""SecLists payloads against the dice_cpu command line (report-only pilot).

ADR: docs/adr/ADR-0001-seclists-security-assessment-corpus.md

``dice_cpu`` parses ``--spec``, ``--faces`` and ``--count`` from its caller.
Each payload runs under a 10-second timeout and a 1 GiB address-space limit:

D1 every ``--spec`` that is not ``[N]dM[+K|-K]`` with N >= 1 and 2 <= M is
   refused with exit status 2; SecLists command-injection, format-string,
   metacharacter and naughty strings included. N, M and K are ASCII digits:
   a spec written with other Unicode digits (``１d６``) is malformed;
D2 SecLists numeric edge cases and naughty strings given to ``--faces``,
   ``--count`` and spec counts end with status 0 or 2: never a signal
   (uncaught exception, failed allocation), never a timeout.

Usage: DICE_CPU=/path/to/dice_cpu python3 seclists_fuzz_dice.py
The corpus is read from ``SECLISTS_DIR``; without it a seed set runs unless
``SECLISTS_REQUIRED=1`` (set in CI). Not ``test_*.py``: it runs in its own
report-only job until AES adopts the checks (Catylist ADR-0007 §2.5).
"""

from __future__ import annotations

import os
import random
import re
import resource
import subprocess
import tempfile
import unittest
from pathlib import Path

DICE = os.environ.get("DICE_CPU", "")
# re.ASCII: without it \d matches every Unicode decimal digit ("１d６", "d٦"),
# which int() also accepts, so such specs were classed valid and skipped in
# D1. dice_cpu's parse_spec takes ASCII digits only (std::isdigit).
GRAMMAR = re.compile(r"(\d*)[dD](\d+)(?:[+-](\d+))?", re.ASCII)
INT_MAX = 2**31 - 1
SEEDS = {
    "Fuzzing/command-injection-commix.txt": [";id", "|id", "`id`", "$(id)", "&& id", "3d6;id", "d6|id", "1d6$(id)"],
    "Fuzzing/FormatString-Jhaddix.txt": ["%s%s%s%s", "%n%n%n", "%x" * 8, "%99999999999s", "3d6%n"],
    "Fuzzing/Metacharacters.fuzzdb.txt": [";", "|", "&", "`", "$", "\n", "\\", "'", '"', "%0a"],
    "Fuzzing/big-list-of-naughty-strings.txt": ["", " ", "undefined", "NaN", "-1", "0", "1e3", "１d６", "d٦"],
    "Fuzzing/numeric-fields-only.txt": ["9223372036854775807", "9223372036854775808", "-9223372036854775809",
                                        "2147483648", "4294967296", "1000000000", "1.79769313486e+308", "inf", "NaN"],
}


def corpus(path: str, limit: int | None = None) -> list[str]:
    root = os.environ.get("SECLISTS_DIR")
    if root and (Path(root) / path).is_file():
        lines = [line for line in (Path(root) / path).read_text(encoding="utf-8", errors="replace").splitlines()
                 if line.strip()]
    elif os.environ.get("SECLISTS_REQUIRED") == "1":
        raise AssertionError(f"SecLists list {path} is missing from SECLISTS_DIR={root!r}")
    else:
        lines = SEEDS[path]
    if limit is not None and len(lines) > limit:
        lines = random.Random(path).sample(lines, limit)
    return lines


def _limit():
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))


def valid_spec(spec: str) -> bool:
    match = GRAMMAR.fullmatch(spec)
    if not match:
        return False
    n = int(match.group(1) or 1)
    return 1 <= n <= INT_MAX and 2 <= int(match.group(2)) <= INT_MAX and int(match.group(3) or 0) <= INT_MAX


@unittest.skipUnless(DICE and Path(DICE).is_file(), "set DICE_CPU to a built dice_cpu")
class DiceCommandLineTests(unittest.TestCase):
    def run_dice(self, *args: str) -> str | int:
        with tempfile.TemporaryDirectory() as cwd:
            try:
                done = subprocess.run([DICE, *args], cwd=cwd, capture_output=True, timeout=10, preexec_fn=_limit)
            except subprocess.TimeoutExpired:
                return "timeout"
        return done.returncode

    def outcome(self, code: str | int) -> str | None:
        if code == "timeout":
            return "did not finish within 10 s"
        if isinstance(code, int) and code < 0:
            return f"killed by signal {-code}"
        if code not in (0, 2):
            return f"exit status {code}"
        return None

    def test_d1_malformed_specs_are_refused(self):
        payloads = (corpus("Fuzzing/command-injection-commix.txt", 250) + corpus("Fuzzing/FormatString-Jhaddix.txt")
                    + corpus("Fuzzing/Metacharacters.fuzzdb.txt") + corpus("Fuzzing/big-list-of-naughty-strings.txt", 250))
        payloads += [f"3d6{p}" for p in corpus("Fuzzing/Metacharacters.fuzzdb.txt")]  # junk after a valid spec
        problems = []
        for spec in sorted(set(payloads)):
            if "\x00" in spec or valid_spec(spec):
                continue
            code = self.run_dice("--spec", spec, "--count", "1")
            problem = self.outcome(code) or (None if code == 2 else f"accepted (status {code})")
            if problem:
                problems.append(f"--spec {spec!r}: {problem}")
        self.assertEqual(problems, [], f"{len(problems)} problem(s):\n" + "\n".join(problems[:40]))

    def test_d2_numeric_edges_never_crash_or_hang(self):
        values = corpus("Fuzzing/numeric-fields-only.txt") + corpus("Fuzzing/big-list-of-naughty-strings.txt", 120)
        problems = []
        for value in sorted(set(values)):
            if "\x00" in value:
                continue
            for args in (("--faces", value, "--count", "1"), ("--count", value), ("--spec", f"{value}d6", "--count", "1"),
                         ("--spec", f"1d{value}", "--count", "1")):
                problem = self.outcome(self.run_dice(*args))
                if problem:
                    problems.append(f"{' '.join(args)!r}: {problem}")
        self.assertEqual(problems, [], f"{len(problems)} problem(s):\n" + "\n".join(problems[:40]))


if __name__ == "__main__":
    unittest.main()
