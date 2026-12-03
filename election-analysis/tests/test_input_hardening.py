# SPDX-FileCopyrightText: 2026 Donovan Worrell
#
# SPDX-License-Identifier: Apache-2.0
# Catalyst-File-ID: urn:uuid:d3653da0-ff28-4bba-8c49-f723945ac456

"""Regression tests for SecLists findings in election-analysis input handling.

Findings and their reproductions are in the repository's
docs/engineering/SECLISTS-SECURITY-CHECKS.md. Each case here is a value the
SecLists fuzz suite (tests/seclists_fuzz_inputs.py) reported; malformed input
must be refused with ElectionReportError, never another exception.

SL-3 areas._votes refuses non-finite and fractional counts, and reads large
     integers exactly.
SL-4 ingest._parse_float refuses non-finite numbers.
"""

from __future__ import annotations

import unittest

from election_reporting import areas, ingest
from election_reporting.model import ElectionReportError


class AreaVoteCountTests(unittest.TestCase):
    """SL-3."""

    def test_non_finite_and_fractional_counts_are_refused(self):
        for value in ("inf", "Infinity", "-Infinity", "NaN", "nan", "1e309", "1.5", "-1", "-1.0", "abc", "0x10"):
            with self.subTest(value=value), self.assertRaises(ElectionReportError):
                areas._votes(value, "row 2")

    def test_whole_counts_are_read_exactly(self):
        self.assertEqual(areas._votes("", "row 2"), 0)
        self.assertEqual(areas._votes("1,234", "row 2"), 1234)
        self.assertEqual(areas._votes("1234.0", "row 2"), 1234)
        self.assertEqual(areas._votes("12345678901234567891", "row 2"), 12345678901234567891)


class FiniteFloatTests(unittest.TestCase):
    """SL-4."""

    def test_non_finite_numbers_are_refused(self):
        for value in ("inf", "-inf", "Infinity", "-Infinity", "NaN", "nan", "1e309"):
            with self.subTest(value=value), self.assertRaises(ElectionReportError):
                ingest._parse_float(value, "Contest Order")

    def test_finite_numbers_are_read(self):
        self.assertEqual(ingest._parse_float(" 2.5 ", "Contest Order"), 2.5)
        self.assertEqual(ingest._parse_float("-3", "Contest Order"), -3.0)


if __name__ == "__main__":
    unittest.main()
