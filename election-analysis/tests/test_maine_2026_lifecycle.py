# SPDX-FileCopyrightText: 2026 Donovan Worrell
#
# SPDX-License-Identifier: Apache-2.0
# Catalyst-File-ID: urn:uuid:300dc2d5-977e-4c5a-9f62-0641afd684eb

"""Maine's 2026 election-level notice does not upgrade contest versions."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

from election_reporting.analysis import analyze_election
from election_reporting.config import load_config
from election_reporting.publish import publish


class MaineLifecycleTests(unittest.TestCase):
    def test_final_tabulation_is_election_metadata_only(self) -> None:
        directory = (Path(__file__).resolve().parents[1]
                     / "data/elections/maine/2026-11-03")
        config = load_config(directory / "election.toml")
        analysis = analyze_election(config)
        self.assertEqual(analysis.election_status.lifecycle, "final_tabulation")
        self.assertEqual(analysis.election_status.tabulation_stage, "unknown")
        self.assertEqual(analysis.report_mode, "descriptive")
        self.assertIsNone(analysis.information_time)
        self.assertTrue(analysis.races)
        self.assertTrue(all(race.result_status.lifecycle == "unknown" for race in analysis.races))
        self.assertTrue(all(race.result_status.tabulation_stage == "unknown" for race in analysis.races))
        self.assertTrue(all(race.evidence["source"]["coverage_complete"] is False for race in analysis.races))
        self.assertTrue(all(decision.risk.change_probability is None
                            for race in analysis.races for decision in race.decisions))
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            publish(analysis, output)
            payload = json.loads((output / "analysis.json").read_text())
            status = payload["election_status"]
            self.assertEqual(status["lifecycle"], "final_tabulation")
            self.assertEqual(status["tabulation_stage"], "unknown")
            self.assertIn("official-results-november-2026-general-election", status["authority_url"])
            for name in ("election-analysis.md", "election-analysis.html"):
                report = (output / name).read_text()
                self.assertIn("Election lifecycle: final_tabulation.", report)
                self.assertIn("No forecasts are published for this report", report)
                self.assertIn("incomplete/unverified", report)

        # The observation clock governs replay visibility, not the event date.
        observed = config.election_status.evidence_as_of
        self.assertIsNotNone(observed)
        before = analyze_election(replace(
            config, report_mode="historical", information_time=observed - timedelta(seconds=1),
        ))
        at = analyze_election(replace(config, report_mode="historical", information_time=observed))
        self.assertEqual(before.election_status.lifecycle, "unknown")
        self.assertIsNone(before.election_status.evidence_as_of)
        self.assertFalse(before.election_status.authority_url)
        self.assertEqual(at.election_status.lifecycle, "final_tabulation")
        self.assertEqual([race.choices for race in before.races], [race.choices for race in at.races])
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            publish(before, output)
            payload = json.loads((output / "analysis.json").read_text())
            self.assertEqual(payload["election_status"]["lifecycle"], "unknown")
            for name in ("election-analysis.md", "election-analysis.html"):
                self.assertNotIn("Election lifecycle: final_tabulation.", (output / name).read_text())
