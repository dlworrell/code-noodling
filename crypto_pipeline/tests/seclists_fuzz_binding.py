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
   modulus (at most 1, or wider than the 1024-limb buffer) with
   ``ValueError``; no other exception and no crash escapes. Each B2 case
   names the exception it expects, so a case that is accepted, or refused
   with the other exception, is a violation. ``bool`` is an ``int``
   subclass, so the binding treats ``True`` and ``False`` as 1 and 0, as
   Python's ``(a * b) % m`` does; B2 does not list them.

Needs ``make shared``. The corpus is read from ``SECLISTS_DIR``; without it a
seed set runs unless ``SECLISTS_REQUIRED=1`` (set in CI). Without a loadable
library the tests skip, or fail under ``SECLISTS_REQUIRED=1``;
``ci/seclists.sh`` first checks that the library loads and reports
indeterminate (exit 2) if it does not. Not ``test_*.py``: it runs in
``ci/seclists.sh``, outside the required results, until AES adopts the checks
(Catylist ADR-0007 §2.5). This is a robustness check of the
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


def show(value: object) -> str:
    """repr() for a report line; a wide int (repr fails past 4300 digits) shows its width."""
    if isinstance(value, int) and value.bit_length() > 256:
        return f"<{'-' if value < 0 else ''}int of {value.bit_length()} bits>"
    return repr(value)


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
            message = f"libcryptomult.so is not built or does not load (make shared): {exc}"
            if os.environ.get("SECLISTS_REQUIRED") == "1":
                raise AssertionError(message) from exc  # a required run never passes by skipping
            raise unittest.SkipTest(message) from exc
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
        # Every case must be refused with the exception it names; acceptance
        # is always a violation (the widest modulus has 1025 limbs).
        escaped = []
        cases = [(t, 3, 7, TypeError) for t in corpus("Fuzzing/big-list-of-naughty-strings.txt", 250)]
        cases += [(3, 5, m, ValueError) for m in (1, 0, -1, -(2**64), 1 << (64 * 1024))]
        cases += [(1.5, 2, 7, TypeError), (2, None, 7, TypeError), (2, 3, 7.0, TypeError), (b"\x01", 2, 7, TypeError)]
        for a, b, m, expected in cases:
            try:
                self.multiply(a, b, m)
            except expected:
                continue
            except Exception as exc:  # noqa: BLE001 - any other escape is the finding
                escaped.append(f"({show(a)}, {show(b)}, {show(m)}) -> {type(exc).__name__}: {exc},"
                               f" expected {expected.__name__}")
                continue
            escaped.append(f"({show(a)}, {show(b)}, {show(m)}) was accepted, expected {expected.__name__}")
        self.assertEqual(escaped, [], "\n".join(escaped[:20]))


if __name__ == "__main__":
    unittest.main()
