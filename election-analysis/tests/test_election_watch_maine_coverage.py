# SPDX-FileCopyrightText: 2026 Donovan Worrell
#
# SPDX-License-Identifier: Apache-2.0
# Catalyst-File-ID: urn:uuid:dfef8f9a-d227-4125-be70-350284b21142

"""Maine's minimal expected-office coverage inventory (offline)."""

from __future__ import annotations

import csv
import unittest
from datetime import date
from pathlib import Path

from election_reporting.watch import maine


class MaineCoverageTests(unittest.TestCase):
    def test_pinned_2026_capture_only_lacks_senate_office_family(self) -> None:
        path = (Path(__file__).resolve().parents[1] / "data/elections/maine/2026-11-03"
                / "input/maine/2026-11-24-1621.csv")
        with path.open(newline="", encoding="utf-8") as captured:
            names = {row["Contest"] for row in csv.DictReader(captured)}
        day = date(2026, 11, 3)
        self.assertCountEqual(maine.expected_offices(day), [
            "United States Representative", "State Senator", "State Representative", "United States Senator", "Governor",
        ])
        self.assertEqual(maine.missing_expected_offices(day, names), ["United States Senator"])
        self.assertEqual(maine.missing_expected_offices(day, names | {"U.S. Senate"}), [])

    def test_anchored_office_families_do_not_infer_district_or_other_office_coverage(self) -> None:
        day = date(2026, 11, 3)
        self.assertEqual(maine.missing_expected_offices(day, {
            "Representative to Congress, District 1", "State Senate District 2",
            "Representative to the Legislature District 4", "Lieutenant Governor",
            "United States Senatorial Advisory Question",
        }), ["United States Senator", "Governor"])
        self.assertEqual(maine.missing_expected_offices(day, {
            "Rep. to Congress District 1", "State Senator District 2",
            "State Representative District 4", "United States Senate", "Governor",
        }), [])

    def test_president_and_question_retain_legacy_title_matching(self) -> None:
        self.assertEqual(maine.missing_expected_offices(
            date(2027, 11, 2), ["Question 1 - Citizens' Initiative"]
        ), [])
        common = ["Representative to Congress, District 1", "State Senate District 1",
                  "Representative to the Legislature District 1"]
        self.assertEqual(maine.missing_expected_offices(
            date(2028, 11, 7), [*common, "Electors of President and Vice President"]
        ), [])

    def test_regular_november_cycles_do_not_create_false_office_gaps(self) -> None:
        cases = {
            date(2022, 11, 8): {"Governor"},
            date(2024, 11, 5): {"United States Senator", "President"},
            date(2026, 11, 3): {"United States Senator", "Governor"},
            date(2028, 11, 7): {"President"},
            date(2030, 11, 5): {"United States Senator", "Governor"},
            date(2032, 11, 2): {"United States Senator", "President"},
            date(2026, 6, 9): set(),
        }
        special = {"Governor", "United States Senator", "President"}
        for day, expected in cases.items():
            with self.subTest(day=day):
                self.assertEqual(set(maine.expected_offices(day)) & special, expected)
        self.assertEqual(maine.expected_offices(date(2027, 11, 2)), ["Question"])
