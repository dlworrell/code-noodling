# SPDX-FileCopyrightText: 2026 Donovan Worrell
#
# SPDX-License-Identifier: Apache-2.0
# Catalyst-File-ID: urn:uuid:86685157-ba2f-4621-87a0-eeeda32b696c

"""SecLists payloads against the ctypes boundary (report-only pilot).

ADR: docs/adr/ADR-0001-seclists-security-assessment-corpus.md (repository root).

``linking_ctypes.secure_multiply_wrapper`` is the Python-to-C trust boundary
(AES-SEC-002 ABI boundary): it turns caller values into limb arrays and a
length for ``crypto_mod_multiply``. For SecLists numeric edge cases (64-bit
wraparound, 2^63, 2^64, signed minima, huge magnitudes) and naughty strings:

B1 integers are reduced exactly like Python's ``(a * b) % m``, including
   operands and moduli at and around the 64-bit limb edges;
B2 every non-integer is refused with ``TypeError`` and every out-of-range
   modulus with ``ValueError``; no other exception and no crash escapes.

Needs ``make shared``. The corpus is read from ``SECLISTS_DIR``; without it a
seed set runs unless ``SECLISTS_REQUIRED=1`` (set in CI). Not ``test_*.py``:
it runs in ``ci/seclists.sh``, outside the required results, until AES adopts
the checks (Catylist ADR-0007 §2.5). This is a robustness check of the
binding, not evidence of constant-time or side-channel resistance.
"""

from __future__ import annotations

import os
import random
import sys
import unittest
from pathlib import Path

SCOPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCOPE))

SEEDS = {
    "Fuzzing/numeric-fields-only.txt": ["9223372036854775807", "9223372036854775808", "-9223372036854775809",
                                        "18446744073709551615", "18446744073709551616", "0x481b49d0f8d5a3e7f821066157c37c",
                                        "-1", "0", "1", "2", "1.79769313486e+308", "inf", "NaN"],
    "Fuzzing/big-list-of-naughty-strings.txt": ["", "null", "None", "True", "-0", "0x0", "1e2", "١٢٣", "%d%n"],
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


def as_int(text: str) -> int | None:
    for base in (10, 0):
        try:
            return int(text.strip().rstrip("lLB"), base)
        except ValueError:
            continue
    return None


class BindingBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from linking_ctypes import secure_multiply_wrapper
        except OSError as exc:
            raise unittest.SkipTest(f"libcryptomult.so is not built (make shared): {exc}") from exc
        cls.multiply = staticmethod(secure_multiply_wrapper)

    def integers(self) -> list[int]:
        edges = {2**k + d for k in (63, 64, 127, 128, 4095) for d in (-1, 0, 1)}
        parsed = {as_int(t) for t in corpus("Fuzzing/numeric-fields-only.txt")}
        return sorted({v for v in parsed | edges if v is not None})

    def test_b1_integer_edges_match_python(self):
        values = self.integers()
        moduli = [v for v in values if 1 < v < 1 << (64 * 1024)]
        mismatches = []
        for m in moduli:
            for a in values:
                for b in (values[0], values[-1], 3):
                    expected = (a * b) % m
                    actual = self.multiply(a, b, m)
                    if actual != expected:
                        mismatches.append((a, b, m, actual))
        self.assertEqual(mismatches, [], f"{len(mismatches)} mismatch(es), first {mismatches[:3]}")

    def test_b2_non_integers_and_bad_moduli_are_refused(self):
        escaped = []
        cases = [(t, 3, 7) for t in corpus("Fuzzing/big-list-of-naughty-strings.txt", 250)]
        cases += [(3, 5, m) for m in (1, 0, -1, -(2**64), 1 << (64 * 1024))]
        cases += [(1.5, 2, 7), (2, None, 7), (2, 3, 7.0), (b"\x01", 2, 7)]
        for a, b, m in cases:
            try:
                self.multiply(a, b, m)
            except (TypeError, ValueError):
                continue
            except Exception as exc:  # noqa: BLE001 - any other escape is the finding
                escaped.append(f"({a!r}, {b!r}, {m!r}) -> {type(exc).__name__}: {exc}")
                continue
            if not all(isinstance(x, int) for x in (a, b, m)) or m <= 1:
                escaped.append(f"({a!r}, {b!r}, {m!r}) was accepted")
        self.assertEqual(escaped, [], "\n".join(escaped[:20]))


if __name__ == "__main__":
    unittest.main()
