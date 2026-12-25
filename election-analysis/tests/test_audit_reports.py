# SPDX-FileCopyrightText: 2026 Donovan Worrell
#
# SPDX-License-Identifier: Apache-2.0
# Catalyst-File-ID: urn:uuid:72fa17b5-ba52-4dc8-b9cf-b731ce08307e

"""The report audit passes a true report and catches each kind of damage."""

from __future__ import annotations

import gzip
import importlib.util
import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

from election_reporting.analysis import analyze_election
from election_reporting.config import load_config
from election_reporting.model import ElectionReportError
from election_reporting.publish import build_edom, facebook_summary, publish

SCOPE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("audit_reports", SCOPE / "ci" / "audit_reports.py")
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)

CONFIG = """schema_version = 2
[election]
title = "Test election"
{notices}
[election.status]
lifecycle = "{lifecycle}"
authority_url = "https://example.gov/results"
evidence_as_of = 2026-11-24T00:00:00Z
[analysis]
default_rule = "winner"
[[sources]]
id = "test-county"
path = "input/test-county"
jurisdiction = "Test County"
scope = "county"
certification_date = 2026-11-24
"""
ROWS = """ContestOrder,Contest,Contest ID,Choice Order,Choice,BallotsWith Contest,Votes,Contest Overvotes,Contest Undervotes
1.00,Mayor,c1,1,Ann | Lee,100,60,0,0
1.00,Mayor,c1,2,Bo & Co,100,40,0,0
"""


class AuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.data, self.report = self.root / "data", self.root / "report"
        for kind in ("input", "raw"):
            (self.data / kind / "test-county").mkdir(parents=True)
        (self.data / "input/test-county/2026-11-24-1200.csv").write_text(ROWS, encoding="utf-8")
        options = [{"name": [{"languageId": "en", "text": n}], "voteCount": v} for n, v in (("Ann | Lee", 60), ("Bo & Co", 40))]
        self.raw = {"election": {"isOfficialResults": True},
                    "ballotItems": [{"id": "c1", "summaryResults": {"ballotOptions": options}}]}
        self.save_raw()

    def save_raw(self) -> None:
        (self.data / "raw/test-county/2026-11-24-1200.json.gz").write_bytes(gzip.compress(json.dumps(self.raw).encode()))

    def build(self, lifecycle: str = "certified", notices: str = "") -> None:
        (self.data / "election.toml").write_text(CONFIG.format(lifecycle=lifecycle, notices=notices), encoding="utf-8")
        publish(analyze_election(load_config(self.data / "election.toml")), self.report)

    def run_audit(self, today: date = date(2026, 12, 24)):
        return AUDIT.audit(self.data, self.report, today)

    def damage(self, name: str, old: str, new: str) -> str:
        path = self.report / name
        text = path.read_text(encoding="utf-8")
        self.assertIn(old, text)
        path.write_text(text.replace(old, new), encoding="utf-8")
        return " ".join(self.run_audit()[0])

    def test_true_report_passes(self) -> None:
        self.build()
        errors, warnings, summary = self.run_audit()
        self.assertEqual((errors, warnings), ([], []))
        self.assertIn("2 vote totals checked against inputs, 2 against original downloads", summary)

    def test_changed_vote_in_each_report_is_found(self) -> None:
        for name, old, new in (("election-analysis.html", ">60<", ">61<"),
                               ("election-analysis.md", "| 60 |", "| 61 |")):
            with self.subTest(name=name):
                self.build()
                self.assertIn("1 races missing or wrong", self.damage(name, old, new))

    def test_wrong_analysis_vote_and_original_are_found(self) -> None:
        self.build()
        self.assertIn("votes differ from 2026-11-24-1200.csv", self.damage("analysis.json", '"votes": 60', '"votes": 61'))
        self.build()
        self.raw["ballotItems"][0]["summaryResults"]["ballotOptions"][0]["voteCount"] = 59
        self.save_raw()
        self.assertIn("original download", " ".join(self.run_audit()[0]))

    def test_unnamed_table_and_false_file_mention_are_found(self) -> None:
        self.build()
        self.assertIn("no name for a screen reader", self.damage("election-analysis.html", "aria-labelledby", "data-x"))
        self.build()
        self.assertIn("county-breakdown.csv", self.damage("election-analysis.html", "</main>", "<p>Votes are in county-breakdown.csv</p></main>"))

    def test_stale_status_is_a_warning_only(self) -> None:
        self.build(lifecycle="counting")
        errors, warnings, _ = self.run_audit()
        self.assertEqual(errors, [])
        self.assertEqual(len(warnings), 2)
        self.assertEqual(len(self.run_audit(date(2026, 11, 24))[1]), 1)

    def test_notices_come_first_and_follow_the_status_evidence(self) -> None:
        self.build(notices='notices = ["A recount changed <one> vote."]')
        self.assertEqual(self.run_audit()[0], [])
        page = (self.report / "election-analysis.html").read_text(encoding="utf-8")
        self.assertLess(page.index("A recount changed &lt;one&gt; vote."), page.index("Closest races"))
        config = load_config(self.data / "election.toml")
        self.assertIn("A recount changed", facebook_summary(analyze_election(config)))
        early = replace(config, report_mode="historical",
                        information_time=config.election_status.evidence_as_of - timedelta(seconds=1))
        self.assertNotIn("A recount changed", json.dumps(build_edom(analyze_election(early))))

    def test_bad_notices_are_refused(self) -> None:
        for notices in ('notices = "text"', "notices = [1]", 'notices = [" "]'):
            with self.subTest(notices=notices), self.assertRaises(ElectionReportError):
                self.build(notices=notices)


if __name__ == "__main__":
    unittest.main()
