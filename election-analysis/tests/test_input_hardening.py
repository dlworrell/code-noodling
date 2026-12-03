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
SL-5 a malformed or entity-bearing xl/sharedStrings.xml refuses the workbook
     in both XLSX readers.
"""

from __future__ import annotations

import io
import unittest
import zipfile
from pathlib import Path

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


MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def workbook_with_shared_strings(shared: str) -> bytes:
    parts = {
        "xl/workbook.xml": (f'<workbook xmlns="{MAIN}" xmlns:r="{REL}"><sheets>'
                            '<sheet name="Summary Results" sheetId="1" r:id="rId1"/></sheets></workbook>'),
        "xl/_rels/workbook.xml.rels": ('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                                       f'<Relationship Id="rId1" Type="{REL}/worksheet" Target="worksheets/sheet1.xml"/>'
                                       '</Relationships>'),
        "xl/sharedStrings.xml": shared,
        "xl/worksheets/sheet1.xml": (f'<worksheet xmlns="{MAIN}"><sheetData><row r="1">'
                                     '<c r="A1" t="s"><v>0</v></c></row></sheetData></worksheet>'),
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in parts.items():
            archive.writestr(name, text)
    return buffer.getvalue()


class SharedStringsTests(unittest.TestCase):
    """SL-5."""

    BAD = (
        "<sst",                                                     # truncated
        '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><sst>&xxe;</sst>',
        "<sst></sst><junk/>",                                       # junk after the document
    )

    def test_malformed_shared_strings_refuse_the_workbook(self):
        for shared in self.BAD:
            raw = workbook_with_shared_strings(shared)
            with self.subTest(shared=shared, reader="xlsx_worksheets"), self.assertRaises(ElectionReportError):
                ingest.xlsx_worksheets(Path("bad.xlsx"), raw)
            with self.subTest(shared=shared, reader="iter_xlsx_sheet_rows"), self.assertRaises(ElectionReportError):
                list(ingest.iter_xlsx_sheet_rows(Path("bad.xlsx"), raw, "Summary Results"))

    def test_well_formed_shared_strings_still_read(self):
        raw = workbook_with_shared_strings(f'<sst xmlns="{MAIN}"><si><t>Candidate</t></si></sst>')
        self.assertEqual(list(ingest.iter_xlsx_sheet_rows(Path("ok.xlsx"), raw, "Summary Results")), [["Candidate"]])


if __name__ == "__main__":
    unittest.main()
