# SPDX-FileCopyrightText: 2026 Donovan Worrell
#
# SPDX-License-Identifier: Apache-2.0
# Catalyst-File-ID: urn:uuid:72fa17b5-ba52-4dc8-b9cf-b731ce08307e

"""The report audit passes a true report and catches each kind of damage."""

from __future__ import annotations

import gzip
import importlib.util
import json
import re
import shutil
import tempfile
import unittest
import zipfile
from dataclasses import replace
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from election_reporting.analysis import analyze_election
from election_reporting.config import load_config
from election_reporting.model import ElectionReportError
from election_reporting.publish import build_edom, facebook_summary, publish
from election_reporting.watch.csvformat import from_votewa_data

from test_election_reporting import counting_config, result_rows, write_summary_xlsx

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
                    "ballotItems": [{"id": "c1", "name": [{"languageId": "en", "text": "Mayor"}],
                                     "summaryResults": {"ballotOptions": options}}]}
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

    def add_second_race(self) -> None:
        text = ROWS + "2.00,Clerk,c2,1,Cy,90,50,0,0\n2.00,Clerk,c2,2,Di,90,30,0,0\n"
        (self.data / "input/test-county/2026-11-24-1200.csv").write_text(text, encoding="utf-8")
        shutil.rmtree(self.data / "raw/test-county")

    def test_a_race_missing_from_every_output_is_found(self) -> None:
        # The report is built from one race; the saved file really has two.
        self.build()
        self.add_second_race()
        self.assertEqual(self.run_audit()[0],
                         ["test-county: contest c2 (clerk) from 2026-11-24T12:00 is not in the analysis"])

    def test_a_missing_race_cannot_hide_behind_a_shared_id_or_name(self) -> None:
        for contest_id, name in (("c1", "Clerk"), ("c2", "Mayor")):
            with self.subTest(contest_id=contest_id, name=name):
                path = self.data / "input/test-county/2026-11-24-1200.csv"
                path.write_text(ROWS, encoding="utf-8")
                self.build()
                path.write_text(ROWS + f"2.00,{name},{contest_id},1,Cy,90,50,0,0\n", encoding="utf-8")
                self.assertIn(f"contest {contest_id} ({name.casefold()}) from 2026-11-24T12:00 is not in the analysis",
                              " ".join(self.run_audit()[0]))

    def test_a_renamed_contest_is_not_called_missing(self) -> None:
        older = self.data / "input/test-county/2026-11-23-1200.csv"
        older.write_text(ROWS.replace("Mayor", "City Mayor"), encoding="utf-8")
        self.build()
        path = self.report / "analysis.json"
        analysis = json.loads(path.read_text(encoding="utf-8"))
        analysis["races"] = [r for r in analysis["races"] if r["contest"] == "Mayor"]
        path.write_text(json.dumps(analysis), encoding="utf-8")
        self.assertNotIn("not in the analysis\n", "\n".join(e for e in self.run_audit()[0] if "contest c1" in e) + "\n")

    def test_an_empty_report_is_found(self) -> None:
        self.build()
        path = self.report / "analysis.json"
        analysis = json.loads(path.read_text(encoding="utf-8"))
        analysis["races"] = []
        path.write_text(json.dumps(analysis), encoding="utf-8")
        self.assertIn("contest c1 (mayor)", " ".join(self.run_audit()[0]))

    def test_older_or_unread_files_are_found(self) -> None:
        self.build()
        newer = self.data / "input/test-county/2026-11-25-1200.csv"
        newer.write_text(ROWS, encoding="utf-8")
        self.assertIn("2026-11-25-1200.csv was not read", " ".join(self.run_audit()[0]))
        path = self.report / "analysis.json"
        analysis = json.loads(path.read_text(encoding="utf-8"))
        analysis["inputs"].append({**analysis["inputs"][0], "path": newer.name, "timestamp": "2026-11-25T12:00"})
        path.write_text(json.dumps(analysis), encoding="utf-8")
        self.assertIn("reported from the older 2026-11-24T12:00", " ".join(self.run_audit()[0]))

    def test_tables_swapped_between_races_are_found(self) -> None:
        self.add_second_race()
        self.build()
        self.assertEqual(self.run_audit()[0], [])
        for name, form in (("election-analysis.html", "HTML"), ("election-analysis.md", "Markdown")):
            with self.subTest(form=form):
                path = self.report / name
                original = path.read_text(encoding="utf-8")
                pattern = (r"<thead><tr><th[^>]*>Choice</th>.*?</tbody>" if form == "HTML"
                           else r"\| Choice \| Votes \| Share \|\n(?:\|.*\n)+")
                first, second = re.findall(pattern, original)
                swapped = original.replace(first, "@@").replace(second, first).replace("@@", second)
                path.write_text(swapped, encoding="utf-8")
                self.assertEqual(self.run_audit()[0],
                                 [f"{form} report: 2 races missing or wrong, 2 not in the analysis"])
                path.write_text(original, encoding="utf-8")

    def test_workbook_input_is_read(self) -> None:
        (self.data / "input/test-county/2026-11-24-1200.csv").unlink()
        shutil.rmtree(self.data / "raw/test-county")
        workbook = self.data / "input/test-county/2026-11-24-1200.xlsx"
        write_summary_xlsx(workbook)
        self.build()
        errors, _, summary = self.run_audit()
        self.assertEqual(errors, [])
        self.assertIn("1 contests in the saved files, 3 vote totals", summary)
        self.assertIn("votes differ from 2026-11-24-1200.xlsx",
                      self.damage("analysis.json", '"votes": 50', '"votes": 51'))

    def test_workbook_is_compared_with_its_original_download(self) -> None:
        shutil.rmtree(self.data / "raw/test-county")
        (self.data / "input/test-county/2026-11-24-1200.csv").unlink()
        workbook = self.data / "input/test-county/2026-11-24-1200.xlsx"
        write_summary_xlsx(workbook)
        original = self.data / "raw/test-county/2026-11-24-1200.xlsx"
        original.parent.mkdir()
        shutil.copy(workbook, original)
        self.build()
        errors, _, summary = self.run_audit()
        self.assertEqual(errors, [])
        self.assertIn("3 vote totals checked against inputs, 3 against original downloads", summary)
        with zipfile.ZipFile(original) as book:
            members = {name: book.read(name) for name in book.namelist()}
        sheet = "xl/worksheets/sheet1.xml"
        self.assertEqual(members[sheet].count(b"<v>50</v>"), 1)
        members[sheet] = members[sheet].replace(b"<v>50</v>", b"<v>51</v>")
        with zipfile.ZipFile(original, "w") as book:
            for name, content in members.items():
                book.writestr(name, content)
        errors, _, _ = self.run_audit()
        self.assertEqual(len(errors), 1)
        self.assertIn("votes differ from the original download 2026-11-24-1200.xlsx", errors[0])

    def test_originals_keep_contests_that_share_an_id_apart(self) -> None:
        (self.data / "input/test-county/2026-11-24-1200.csv").write_text(
            ROWS + "2.00,Clerk,c1,1,Cy,90,50,0,0\n2.00,Clerk,c1,2,Di,90,30,0,0\n", encoding="utf-8")
        options = [{"name": [{"languageId": "en", "text": n}], "voteCount": v} for n, v in (("Cy", 50), ("Di", 30))]
        self.raw["ballotItems"].append({"id": "c1", "name": [{"languageId": "en", "text": "Clerk"}],
                                        "summaryResults": {"ballotOptions": options}})
        raw_json = self.data / "raw/test-county/2026-11-24-1200.json.gz"
        raw_csv = raw_json.with_name("2026-11-24-1200.csv.gz")
        table = ("Contest_Id,Contest_title,candidate_name,total_votes\n"
                 "c1,Mayor,Ann | Lee,60\nc1,Mayor,Bo & Co,40\nc1,Clerk,Cy,50\nc1,Clerk,Di,30\n")
        for form, wrong in (("json", None), ("csv", table.replace("Di,30", "Di,31"))):
            with self.subTest(form=form):
                raw_json.unlink(missing_ok=True)
                if form == "json":
                    self.save_raw()
                else:
                    raw_csv.write_bytes(gzip.compress(table.encode()))
                self.build()
                errors, _, summary = self.run_audit()
                self.assertEqual(errors, [])
                self.assertIn("4 vote totals checked against inputs, 4 against original downloads", summary)
                if form == "json":
                    options[1]["voteCount"] = 31
                    self.save_raw()
                else:
                    raw_csv.write_bytes(gzip.compress(wrong.encode()))
                errors, _, _ = self.run_audit()
                self.assertEqual(len(errors), 1)
                self.assertIn("Clerk: votes differ from the original download", errors[0])

    def test_original_with_repeated_names_and_an_empty_entry_matches_its_input(self) -> None:
        options = [{"name": [{"languageId": "en", "text": n}], "voteCount": v} for n, v in (("Cy", 50), ("Di", 30))]
        self.raw["ballotItems"] += [
            {"id": "c2", "name": [{"languageId": "en", "text": "Mayor"}], "summaryResults": {"ballotOptions": options}},
            {"id": "c3", "name": [], "summaryResults": None}]
        self.save_raw()
        (self.data / "input/test-county/2026-11-24-1200.csv").write_text(
            from_votewa_data(self.raw, jurisdiction="Test County"), encoding="utf-8")
        self.build()
        errors, _, summary = self.run_audit()
        self.assertEqual(errors, [])
        self.assertIn("4 vote totals checked against inputs, 4 against original downloads", summary)
        options[1]["voteCount"] = 31
        self.save_raw()
        errors, _, _ = self.run_audit()
        self.assertEqual(len(errors), 1)
        self.assertIn("Mayor [c2]: votes differ from the original download", errors[0])

    def test_workbook_shared_strings_are_read(self) -> None:
        path = self.root / "shared.xlsx"
        write_summary_xlsx(path, shared_strings=True)
        with zipfile.ZipFile(path) as book:
            self.assertIn(b't="s"', book.read("xl/worksheets/sheet1.xml"))
        self.assertEqual(AUDIT.workbook_votes(path),
                         {("180108", "usrepresentativecongressionaldistrict8"): Counter(first=50, second=25, third=24)})

    def test_paragraphs_and_headings_inside_a_table_stay_in_it(self) -> None:
        page = AUDIT.Page()
        page.feed("<h2>Mayor</h2><table><caption><p>Votes</p></caption><tr><th><h3>Choice</h3></th><th>Votes</th></tr>"
                  "<tr><td><p>Ann</p></td><td>60</td></tr></table><p>After</p>")
        self.assertEqual(page.parts, [("heading", "Mayor"), ("table", [["Choice", "Votes"], ["Ann", "60"]]),
                                      ("text", "After")])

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

    def test_certified_lead_with_and_without_notices(self) -> None:
        plain = "Certified results. "
        noted = "The election is certified; the notes that follow say what these counts do not show. "
        for notices, shown, hidden in (("", plain, noted), ('notices = ["First choices only."]', noted, plain)):
            with self.subTest(notices=notices):
                self.build(notices=notices)
                for name in ("election-analysis.md", "facebook-summary.txt"):
                    text = (self.report / name).read_text(encoding="utf-8")
                    self.assertIn(shown, text)
                    self.assertNotIn(hidden, text)

    def test_current_mode_social_summary_keeps_the_notices(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "inputs").mkdir()
            (root / "inputs/2026-08-06.csv").write_text(
                result_rows("Local Proposition 1 (Vote for 1)", "9", 100, [("Yes", 51), ("No", 48)]), encoding="utf-8")
            path = root / "election.toml"
            path.write_text("""schema_version = 1
[election]
title = "Synthetic"
[[sources]]
id = "s"
path = "inputs"
jurisdiction = "Synthetic County"
scope = "state"
expected_final_ballots = 200
forecast_reliability = 75
forecast_basis = "Synthetic"
""", encoding="utf-8")
            analysis = analyze_election(replace(counting_config(path), notices=("Read me.",)))
        text = facebook_summary(analysis)
        self.assertIn("WHAT COULD STILL CHANGE", text)
        self.assertLess(text.index("• Read me."), text.index("HIGHEST-PROBABILITY"))

    def test_bad_notices_are_refused(self) -> None:
        for notices in ('notices = "text"', "notices = [1]", 'notices = [" "]'):
            with self.subTest(notices=notices), self.assertRaises(ElectionReportError):
                self.build(notices=notices)

    def test_notices_without_an_election_status_are_refused(self) -> None:
        text = CONFIG.format(lifecycle="certified", notices='notices = ["A recount."]')
        status = text[text.index("[election.status]"):text.index("[analysis]")]
        path = self.data / "election.toml"
        path.write_text(text.replace(status, ""), encoding="utf-8")
        with self.assertRaisesRegex(ElectionReportError, "needs \\[election.status\\]"):
            load_config(path)


if __name__ == "__main__":
    unittest.main()
