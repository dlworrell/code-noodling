# SPDX-FileCopyrightText: 2026 Donovan Worrell
#
# SPDX-License-Identifier: Apache-2.0
# Catalyst-File-ID: urn:uuid:6c20e94a-0b43-41ee-82d3-01a2e62282d9

"""Publication precision and staleness (Em's publication findings), offline."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from shutil import copyfile
from unittest import mock
from zipfile import ZipFile

from election_reporting.analysis import analyze_election, _scope_maine_sheriff_findings
from election_reporting.config import load_config
from election_reporting.ingest import read_snapshot
from election_reporting.publish import publish
from election_reporting.watch.maine import parse_workbook

from test_election_reporting import counting_config, result_rows


class MaineSheriffCoverageTests(unittest.TestCase):
    def test_archived_sheriff_warning_is_scoped_and_missing_contest_is_visible(self) -> None:
        directory = (Path(__file__).resolve().parents[1]
                     / "data/elections/maine/2026-11-03")
        config = load_config(directory / "election.toml")
        workbook_path = directory / "raw/maine/2026-11-24-1621.zip"
        workbook_name = "10-Sheriff_-_FINAL.xlsx"
        with ZipFile(workbook_path) as archive:
            workbook = archive.read(workbook_name)
            url = archive.read("SOURCES.txt").decode().splitlines()[10].split("\t")[0]
        parsed, errors = parse_workbook(workbook, label="Sheriff", rcv=False, url=url)
        self.assertFalse(any(c.name == "Sheriff - Androscoggin" for c in parsed))
        self.assertEqual(len(errors), 1)
        observation = {"url": url, "sha256": hashlib.sha256(workbook).hexdigest(), "findings": errors}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = []
            for source in config.sources:
                if source.source_id not in {
                    "maine", "androscoggin-county", "oxford-county",
                    "penobscot-county", "piscataquis-county",
                }:
                    continue
                target = root / source.source_id
                target.mkdir()
                filename = "2026-11-24-1621.csv"
                copyfile(source.path / filename, target / filename)
                sources.append(replace(source, path=target))
            def replay(observation):
                ledger = {"coverage": {"maine": {"workbook_observations": [observation]}}}
                (root / "SOURCES.json").write_text(json.dumps(ledger))
                return analyze_election(replace(config, directory=root, sources=tuple(sources)))

            analysis = replay(observation)
            text = "Androscoggin County Sheriff results were withheld"
            output = root / "report"
            publish(analysis, output)
            for name in ("analysis.json", "election-analysis.md", "election-analysis.html"):
                self.assertIn(text, (output / name).read_text(), name)
            corrected = replay({**observation, "sha256": "a" * 64, "findings": []})
            self.assertNotIn("withheld_contests", corrected.coverage_summary)
            newer_output = root / "report-replacement"
            publish(corrected, newer_output)
            for name in ("analysis.json", "election-analysis.md", "election-analysis.html"):
                self.assertNotIn(text, (newer_output / name).read_text(), name)
        problems = analysis.coverage_summary["withheld_contests"]
        self.assertEqual(len(problems), 1)
        self.assertEqual(problems[0]["source_ids"], ["maine", "androscoggin-county"])
        self.assertIn("30,928", problems[0]["finding"])
        self.assertIn("39,406", problems[0]["finding"])
        self.assertIn("8,478", problems[0]["finding"])
        self.assertNotIn("Auburn", problems[0]["finding"])
        self.assertFalse(any(r.contest == "Sheriff - Androscoggin" for r in analysis.races))
        for county in ("Oxford", "Penobscot", "Piscataquis"):
            race = next(r for r in analysis.races if r.source_id == f"{county.lower()}-county"
                        and r.contest == f"Sheriff - {county}")
            if county == "Oxford":
                self.assertEqual(race.ballots, 29656)
            self.assertFalse(any("30,928" in f for f in race.evidence["source"]["coverage_findings"]))
            self.assertFalse(race.evidence["source"]["coverage_complete"])

        archived = read_snapshot(directory / "input/oxford-county/2026-11-24-1621.csv", "oxford-county")
        contest = next(c for c in archived.contests.values() if c.name == "Sheriff - Oxford")
        unrelated = "Independently reported Oxford locality uncertainty."
        facts = {"workbook_sha256": observation["sha256"], "coverage_findings": [*errors, unrelated]}
        _scope_maine_sheriff_findings(contest, facts)
        self.assertEqual(facts["coverage_findings"], [unrelated])
        facts = {**facts, "workbook_sha256": "a" * 64, "coverage_findings": [*errors, unrelated]}
        _scope_maine_sheriff_findings(contest, facts)
        self.assertEqual(facts["coverage_findings"], [*errors, unrelated])


class PublicationPrecisionAndStalenessTests(unittest.TestCase):
    """Em's publication findings.

    Acceptance cases:
    P1 a probability above 99.9% but below 1 never shows as "100.0%";
    P2 exactly 1 still shows as "100.0%", and ordinary values keep one decimal;
    P3 the lower bound is unchanged ("<0.1%");
    P4 a second generation with no county breakdown removes the earlier
       county-breakdown.csv rather than leaving a stale one;
    P5 a generation with a breakdown still writes it.
    """

    def test_p1_near_certainty_is_not_certainty(self) -> None:
        from election_reporting.publish import _probability_label

        for value in (0.9991, 0.9995, 0.9996, 0.99999999):
            with self.subTest(value=value):
                self.assertEqual(_probability_label(value), ">99.9%")

    def test_p2_exact_one_and_ordinary_values(self) -> None:
        from election_reporting.publish import _probability_label

        self.assertEqual(_probability_label(1.0), "100.0%")
        self.assertEqual(_probability_label(0.999), "99.9%")
        self.assertEqual(_probability_label(0.5), "50.0%")
        self.assertEqual(_probability_label(None), "Not estimable")

    def test_p3_lower_bound_unchanged(self) -> None:
        from election_reporting.publish import _probability_label

        self.assertEqual(_probability_label(0.0004), "<0.1%")
        self.assertEqual(_probability_label(0.001), "0.1%")

    def test_p6_full_report_never_shows_100_for_0_9996(self) -> None:
        """Em's review of 560564a: the analysis rationale had its own ':.1%' formatter.

        The whole pipeline (analysis rationale, report paragraph, at-a-glance
        table, Markdown, HTML and social text) is run with the probability
        model pinned to 0.9996, and no output may contain "100.0%".
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / "inputs"
            inputs.mkdir()
            (inputs / "2026-08-06.csv").write_text(
                result_rows("Local Proposition 1 (Vote for 1)", "9", 100, [("Yes", 51), ("No", 48)]),
                encoding="utf-8",
            )
            config_path = root / "election.toml"
            config_path.write_text(
                'schema_version = 1\n[election]\ntitle = "Test"\n[[sources]]\nid = "local"\n'
                'path = "inputs"\njurisdiction = "Local"\nscope = "local"\npriority = 1\n'
                "expected_final_ballots = 120\n",
                encoding="utf-8",
            )
            with mock.patch("election_reporting.analysis._tempered_beta_binomial_probability",
                            return_value=(0.9996, 0.5)):
                analysis = analyze_election(counting_config(config_path))
            risk = analysis.races[0].decisions[0].risk
            self.assertEqual(risk.change_probability, 0.9996)
            self.assertIn("conditional scenario: >99.9%", risk.rationale)
            output = root / "reports"
            publish(analysis, output)
            for path in output.rglob("*"):
                if path.is_file() and path.suffix in (".md", ".html", ".txt", ".json"):
                    with self.subTest(file=path.name):
                        self.assertNotIn("100.0%", path.read_text(encoding="utf-8"))
            markdown = (output / "election-analysis.md").read_text(encoding="utf-8")
            self.assertIn(">99.9%", markdown)

    def two_generations(self, first: str | None, second: str | None) -> Path:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / "inputs"
            inputs.mkdir()
            (inputs / "2026-08-06.csv").write_text(
                result_rows("Local Proposition 1 (Vote for 1)", "9", 100, [("Yes", 51), ("No", 48)]),
                encoding="utf-8",
            )
            config_path = root / "election.toml"
            config_path.write_text(
                'schema_version = 1\n[election]\ntitle = "Test"\n[[sources]]\nid = "local"\n'
                'path = "inputs"\njurisdiction = "Local"\nscope = "local"\npriority = 1\n'
                "expected_final_ballots = 120\n",
                encoding="utf-8",
            )
            output = root / "reports"
            analysis = analyze_election(counting_config(config_path))
            output.mkdir()
            unrelated = output / "notes-kept-by-hand.txt"
            unrelated.write_text("keep me\n", encoding="utf-8")
            for breakdown in (first, second):
                with mock.patch("election_reporting.publish.county_breakdown_csv", return_value=breakdown):
                    publish(analysis, output)
            # Only the stale breakdown may be removed; an unrelated file is untouched.
            self.assertEqual(unrelated.read_text(encoding="utf-8"), "keep me\n")
            path = output / "county-breakdown.csv"
            return path.read_text(encoding="utf-8") if path.exists() else None

    def test_p4_second_generation_without_areas_removes_stale_breakdown(self) -> None:
        self.assertIsNone(self.two_generations("Contest,County\nold,King\n", None))

    def test_p5_generation_with_areas_writes_breakdown(self) -> None:
        self.assertEqual(self.two_generations(None, "Contest,County\nnew,King\n"), "Contest,County\nnew,King\n")


if __name__ == "__main__":
    unittest.main()
