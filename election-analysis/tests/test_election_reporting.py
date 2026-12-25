# SPDX-FileCopyrightText: 2026 Donovan Worrell
#
# SPDX-License-Identifier: Apache-2.0
# Catalyst-File-ID: urn:uuid:43fed3b6-0de8-4b6e-a106-b1b52d4e5ae1

from __future__ import annotations

import json
import plistlib
import tempfile
import unittest
import zipfile
from dataclasses import replace
from datetime import datetime
from unittest import mock
from pathlib import Path
from shutil import copyfile
from xml.sax.saxutils import escape

from election_reporting.analysis import analyze_election
from election_reporting.config import load_config
from election_reporting.evidence import source_facts
from election_reporting.ingest import normalize_contest_key, read_snapshot
from election_reporting.model import ElectionReportError, ResultStatus, ResultStatusRecord
from election_reporting.publish import analysis_payload, facebook_summary, publish


HEADER = (
    '"ContestOrder","Contest","Contest ID","Choice Order","Choice",'
    '"BallotsWith Contest","Votes"\n'
)


def result_rows(contest: str, contest_id: str, ballots: int, choices: list[tuple[str, int]]) -> str:
    lines = []
    for order, (choice, votes) in enumerate(choices, start=1):
        lines.append(
            f'"1.00","{contest}","{contest_id}","{order}",'
            f'"{choice}","{ballots:,}","{votes:,}"'
        )
    return HEADER + "\n".join(lines) + "\n"


class YorkSourceAdvisoryTests(unittest.TestCase):
    def test_archived_york_referendum_retains_counts_and_flags_pinned_source(self) -> None:
        directory = (Path(__file__).resolve().parents[1]
                     / "data/elections/maine/2026-11-03")
        config = load_config(directory / "election.toml")
        with tempfile.TemporaryDirectory() as tmp:
            pinned = Path(tmp) / "pinned"
            sources = []
            for source in config.sources:
                if source.source_id not in {"maine", "york-county"}:
                    continue
                target = pinned / source.source_id
                target.mkdir(parents=True)
                filename = "2026-11-24-1621.csv"
                copyfile(source.path / filename, target / filename)
                sources.append(replace(source, path=target))
            analysis = analyze_election(replace(config, sources=tuple(sources)))
            rendered = Path(tmp) / "report"
            publish(analysis, rendered)
            for filename in ("analysis.json", "election-analysis.md", "election-analysis.html"):
                self.assertEqual((rendered / filename).read_text().count(
                    "Source discrepancy unresolved: the York County Referendum"
                ), 2, filename)
        york_races = [race for race in analysis.races
                      if race.contest == "York County Referendum - York"]
        self.assertEqual({race.source_id: race.ballots for race in york_races},
                         {"maine": 126824, "york-county": 126156})
        for race in york_races:
            source = race.evidence["source"]
            self.assertFalse(source["coverage_complete"])
            finding = source["coverage_findings"][0]
            for phrase in ("Saco", "22,538", "11,269", "126,156", "114,887",
                           "preserved", "unresolved"):
                self.assertIn(phrase, finding)

        county_csv = directory / "input/york-county/2026-11-24-1621.csv"
        snapshot = read_snapshot(county_csv, "york-county")
        contest = next(c for c in snapshot.contests.values()
                       if c.contest_id == "york-county-referendum-york")
        evidence = contest.metadata["source_evidence"]
        replacement = replace(contest, metadata={"source_evidence": {
            **evidence, "workbook_sha256": "a" * 64,
        }})
        unrelated = replace(contest, contest_id="unrelated-contest")
        for snap, result in ((snapshot, replacement), (snapshot, unrelated),
                             (replace(snapshot, source_id="oxford-county"), contest)):
            self.assertEqual(source_facts(snap, result, None)["coverage_findings"],
                             evidence["coverage_findings"])
        for malformed in (None, "not a list", [None]):
            irregular = replace(contest, metadata={"source_evidence": {
                **evidence, "coverage_findings": malformed,
            }})
            findings = source_facts(snapshot, irregular, None)["coverage_findings"]
            self.assertEqual(len(findings), 1)
            self.assertIn("Source discrepancy unresolved", findings[0])


def counting_config(path: Path):
    """Explicit synthetic counting evidence for the pre-existing arithmetic cases.

    This is test data, not an inference from filenames or a certification date.
    Lifecycle migration is tested separately against the actual schema-1 loader.
    """
    config = load_config(path)
    snapshots = {s.source_id: [read_snapshot(f, s.source_id) for f in sorted(s.path.glob('*.csv'))]
                 for s in config.sources}
    stamp = max(s.timestamp for rows in snapshots.values() for s in rows).replace(hour=23, minute=0, tzinfo=__import__('datetime').timezone.utc)
    status = ResultStatus("counting", "plurality_count", "https://example.test/counting",
                          stamp, "synthetic-original-count-v1")
    records = tuple(
        ResultStatusRecord(source.source_id, read_snapshot(file, source.source_id).sha256, "*", status)
        for source in config.sources for file in sorted(source.path.glob("*.csv"))
    )
    contract = {"schema_version": 1, "election_id": "synthetic:regression", "election_type": "primary",
                "max_source_age_hours": 48, "identities": [], "source_versions": [], "rules": [], "remaining_pools": []}
    for source in config.sources:
        rows = snapshots[source.source_id]
        for snap in {s.sha256:s for s in rows}.values():
            contract['source_versions'].append(dict(source_id=source.source_id,snapshot_sha256=snap.sha256,
                source_published_at=snap.timestamp.replace(tzinfo=stamp.tzinfo).isoformat(),
                source_url="https://example.test/source",retrieved_at=stamp.isoformat(),coverage_complete=True,coverage_findings=[],delta_kind="new_ballots",publication_id=snap.path.name))
        latest = rows[-1]
        maximum = max(c.ballots for c in latest.contests.values())
        for contest in latest.contests.values():
            canonical = 'synthetic:'+source.source_id+':'+contest.contest_id
            partial = source.scope == 'county' and contest.contest_id in {'83','117'}
            contract['identities'].append(dict(source_id=source.source_id,contest_id=contest.contest_id,
                canonical_id=canonical,jurisdiction_id=source.jurisdiction,office=contest.name,source_contest_name=contest.name,
                jurisdictions=[source.jurisdiction],role='partial' if partial else 'controlling',
                coverage_complete=not partial,authority_url='https://example.test/synthetic-crosswalk'))
            declared = config.rule_overrides.get(source.source_id+':'+contest.contest_id,
                'winner' if contest.contest_id=='9' else 'wa_judicial' if contest.contest_id=='117' else 'top_two')
            contract['rules'].append(dict(canonical_id=canonical,rule=declared,office=contest.name,election_type="primary",positions=2 if declared=="top_two" else 4 if declared=="top_four" else 1,
                authority_url='https://example.test/synthetic-rule',tie_policy='unresolved'))
            if source.expected_final_ballots:
                ballots = round(contest.ballots*(source.expected_final_ballots/maximum-1)) if maximum else 0
                ranked = sorted((c for c in contest.choices if c.name.lower() not in config.write_in_labels),key=lambda c:-c.votes)
                selected = ranked[:2] if declared=='winner' else ranked[1:3]
                pair_fraction = sum(c.votes for c in selected)/contest.ballots if contest.ballots else 0
                contract['remaining_pools'].append(dict(canonical_id=canonical,kind='scenario',
                    low=max(0,ballots),base=max(0,ballots),high=max(0,ballots),
                    as_of=stamp.isoformat(),jurisdictions=[source.jurisdiction],coverage_complete=True,
                    basis='Explicit synthetic fixed pool preserving the arithmetic regression oracle.',
                    category_basis='Synthetic pool assumes all potentially countable ballot categories; no real acceptance or cure evidence is implied.',
                    contest_fraction=1,pair_fraction=pair_fraction,participation_basis="Explicit synthetic participation for the regression oracle, not an inferred future-ballot mix."))
    return replace(config, report_mode="current", forecast_target="outstanding_ballots",
                   information_time=stamp, election_status=status, result_statuses=records,audit_contract=contract)


def fixed_zip_entry(name: str) -> zipfile.ZipInfo:
    """A zip entry with a fixed timestamp, so a fixture built twice is byte-identical.

    ``ZipFile.writestr(name, ...)`` stamps each entry with the current time
    (2-second resolution); two builds straddling a boundary then differ, and a
    test that expects "unchanged source, no new snapshot" fails at random.
    """
    entry = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
    entry.compress_type = zipfile.ZIP_DEFLATED
    return entry


def write_summary_xlsx(
    path: Path,
    reported_ballots: int = 100,
    extra_members: dict[str, str] | None = None,
    shared_strings: bool = False,
) -> None:
    rows = [
        ["Office Name", "Contest ID", "Ballot Name", "Choice ID", "Party", "Total"],
        [
            "U.S. Representative - Congressional District 8",
            "180108",
            "Ballots Cast",
            "",
            "",
            reported_ballots,
        ],
        ["U.S. Representative - Congressional District 8", "180108", "First", "first", "", 50],
        ["U.S. Representative - Congressional District 8", "180108", "Second", "second", "", 25],
        ["U.S. Representative - Congressional District 8", "180108", "Third", "third", "", 24],
        ["U.S. Representative - Congressional District 8", "180108", "Over Votes", "", "", 1],
        ["U.S. Representative - Congressional District 8", "180108", "Under Votes", "", "", 0],
    ]

    shared: list[str] = []

    def cell(reference: str, value: object) -> str:
        if isinstance(value, int):
            return f'<c r="{reference}"><v>{value}</v></c>'
        if shared_strings:
            if value not in shared:
                shared.append(str(value))
            return f'<c r="{reference}" t="s"><v>{shared.index(str(value))}</v></c>'
        return (
            f'<c r="{reference}" t="inlineStr"><is><t>{escape(str(value))}'
            "</t></is></c>"
        )

    row_xml = []
    for row_number, values in enumerate(rows, start=1):
        cells = "".join(
            cell(f"{chr(ord('A') + column)}{row_number}", value)
            for column, value in enumerate(values)
        )
        row_xml.append(f'<row r="{row_number}">{cells}</row>')
    worksheet = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<sheetData>{''.join(row_xml)}</sheetData></worksheet>"
    )
    workbook = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Summary Results" sheetId="1" r:id="rId1"/></sheets>'
        "</workbook>"
    )
    relationships = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/></Relationships>'
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(fixed_zip_entry("xl/workbook.xml"), workbook)
        archive.writestr(fixed_zip_entry("xl/_rels/workbook.xml.rels"), relationships)
        archive.writestr(fixed_zip_entry("xl/worksheets/sheet1.xml"), worksheet)
        if shared_strings:
            items = "".join(f"<si><t>{escape(text)}</t></si>" for text in shared)
            archive.writestr(
                fixed_zip_entry("xl/sharedStrings.xml"),
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                f"{items}</sst>",
            )
        for name, payload in (extra_members or {}).items():
            archive.writestr(fixed_zip_entry(name), payload)


class ElectionReportingTests(unittest.TestCase):
    def test_xlsx_fixture_is_byte_identical_across_clock_ticks(self) -> None:
        # Regression: the Election Source Watch offline test step failed on
        # 2026-11-05 at 12:08 UTC (run 42024670240) because two builds of this
        # fixture straddled a zip-timestamp boundary.
        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory) / "a.xlsx", Path(directory) / "b.xlsx"
            with mock.patch("zipfile.time.time", return_value=1_800_000_000.0):
                write_summary_xlsx(first)
            with mock.patch("zipfile.time.time", return_value=1_800_000_010.0):
                write_summary_xlsx(second)
            self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_csv_text_with_xls_name_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "2026-08-06-results.csv.xls"
            path.write_text(
                result_rows(
                    "County Assessor (Vote for 1)",
                    "45",
                    1000,
                    [("Alpha", 400), ("Beta", 300), ("Gamma", 290)],
                ),
                encoding="utf-8",
            )
            snapshot = read_snapshot(path, "county")
            contest = next(iter(snapshot.contests.values()))
            self.assertEqual(contest.ballots, 1000)
            self.assertEqual(contest.choices[2].votes, 290)

    def test_apple_binary_plist_is_rejected_with_clear_message(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "2026-08-06-1600.csv.xls"
            path.write_bytes(
                plistlib.dumps(
                    {"$archiver": "NSKeyedArchiver", "$version": 100000},
                    fmt=plistlib.FMT_BINARY,
                )
            )
            with self.assertRaisesRegex(
                ElectionReportError,
                r"Apple binary property list.*not election results.*Re-export",
            ):
                read_snapshot(path, "county")

    def test_statewide_summary_xlsx_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "2026-08-07-statewide.xlsx"
            write_summary_xlsx(path)
            snapshot = read_snapshot(path, "washington")
            contest = snapshot.contests["us-house:8"]
            self.assertEqual(contest.ballots, 100)
            self.assertEqual(contest.reported_ballots, 100)
            self.assertEqual(contest.overvotes, 1)
            self.assertEqual(contest.undervotes, 0)
            self.assertEqual(
                [(choice.name, choice.votes) for choice in contest.choices],
                [("First", 50), ("Second", 25), ("Third", 24)],
            )

    def test_unread_precinct_sheet_does_not_count_toward_size_limit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "2026-08-07-statewide.xlsx"
            write_summary_xlsx(
                path,
                extra_members={"xl/worksheets/sheet2.xml": "<x/>" * 20_000},
            )
            with mock.patch(
                "election_reporting.ingest.MAX_XLSX_UNCOMPRESSED_BYTES", 16_384
            ):
                snapshot = read_snapshot(path, "washington")
            self.assertEqual(snapshot.contests["us-house:8"].ballots, 100)

    def test_oversized_summary_sheet_is_still_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "2026-08-07-statewide.xlsx"
            write_summary_xlsx(path)
            with mock.patch(
                "election_reporting.ingest.MAX_XLSX_UNCOMPRESSED_BYTES", 512
            ):
                with self.assertRaisesRegex(
                    ElectionReportError, "uncompressed XLSX safety limit"
                ):
                    read_snapshot(path, "washington")

    def test_statewide_xlsx_reconciles_underreported_ballots(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "2026-08-07-statewide.xlsx"
            write_summary_xlsx(path, reported_ballots=90)
            contest = read_snapshot(path, "washington").contests["us-house:8"]
            self.assertEqual(contest.reported_ballots, 90)
            self.assertEqual(contest.ballots, 100)
            self.assertLessEqual(
                sum(choice.votes for choice in contest.choices),
                contest.ballots,
            )

    def test_county_and_statewide_names_share_canonical_keys(self) -> None:
        pairs = [
            (
                "U.S. Representative Congressional District No. 8 (Vote for 1)",
                "U.S. Representative - Congressional District 8",
            ),
            (
                "Legislative District No. 1 Representative Position No. 2 (Vote for 1)",
                "State Representative Pos. 2 - Legislative District 1",
            ),
            (
                "Justice Position No. 3 (Vote for 1)",
                "Justice Position #03 - Supreme Court",
            ),
        ]
        for county_name, statewide_name in pairs:
            with self.subTest(county_name=county_name):
                self.assertEqual(
                    normalize_contest_key(county_name),
                    normalize_contest_key(statewide_name),
                )

    def test_top_two_cutoff_uses_second_and_third(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / "inputs"
            inputs.mkdir()
            (inputs / "2026-08-06.csv").write_text(
                result_rows(
                    "County Assessor (Vote for 1)",
                    "45",
                    1000,
                    [("First", 450), ("Second", 275), ("Third", 265)],
                ),
                encoding="utf-8",
            )
            config_path = root / "election.toml"
            config_path.write_text(
                "schema_version = 1\n"
                "[election]\n"
                'title = "Test"\n'
                "[[sources]]\n"
                'id = "county"\n'
                'path = "inputs"\n'
                'jurisdiction = "Test County"\n'
                'scope = "county"\n'
                "priority = 10\n"
                "expected_final_ballots = 2000\n",
                encoding="utf-8",
            )
            analysis = analyze_election(counting_config(config_path))
            decision = analysis.races[0].decisions[0]
            self.assertEqual(decision.kind, "top_two_cutoff")
            self.assertEqual(decision.current_side, "Second")
            self.assertEqual(decision.change_side, "Third")
            self.assertEqual(decision.margin, 10)
            self.assertAlmostEqual(
                decision.risk.required_share or 0.0,
                0.51111,
                places=4,
            )
            self.assertGreater(decision.risk.change_probability or 0.0, 0.25)
            self.assertLess(decision.risk.change_probability or 0.0, 0.35)
            self.assertEqual(decision.risk.level, "high")

    def test_history_records_a_lead_change(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / "inputs"
            inputs.mkdir()
            (inputs / "2026-08-05.csv").write_text(
                result_rows(
                    "Local Proposition 1 (Vote for 1)",
                    "9",
                    100,
                    [("Yes", 45), ("No", 47)],
                ),
                encoding="utf-8",
            )
            (inputs / "2026-08-06.csv").write_text(
                result_rows(
                    "Local Proposition 1 (Vote for 1)",
                    "9",
                    120,
                    [("Yes", 58), ("No", 57)],
                ),
                encoding="utf-8",
            )
            config_path = root / "election.toml"
            config_path.write_text(
                "schema_version = 1\n"
                "[election]\n"
                'title = "Test"\n'
                "[[sources]]\n"
                'id = "local"\n'
                'path = "inputs"\n'
                'jurisdiction = "Local"\n'
                'scope = "local"\n'
                "priority = 1\n"
                "expected_final_ballots = 150\n",
                encoding="utf-8",
            )
            config = counting_config(config_path)
            # Valid votes increase by 23 while ballots increase by 20. This
            # lead-history case does not assert a correction-free new batch.
            config.audit_contract["source_versions"][-1]["delta_kind"] = "unknown"
            decision = analyze_election(config).races[0].decisions[0]
            self.assertTrue(decision.risk.lead_changed)
            self.assertEqual(decision.risk.level, "high")
            self.assertGreater(decision.risk.change_probability or 0.0, 0.25)
            self.assertEqual(decision.risk.reliability_grade, "Insufficient")

    def test_county_slice_is_not_marked_controlling(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / "inputs"
            inputs.mkdir()
            (inputs / "2026-08-06.csv").write_text(
                result_rows(
                    "U.S. Representative Congressional District No. 8 (Vote for 1)",
                    "83",
                    100,
                    [("First", 50), ("Second", 25), ("Third", 24)],
                ),
                encoding="utf-8",
            )
            config_path = root / "election.toml"
            config_path.write_text(
                "schema_version = 1\n"
                "[election]\n"
                'title = "Test"\n'
                "[[sources]]\n"
                'id = "county"\n'
                'path = "inputs"\n'
                'jurisdiction = "Test County"\n'
                'scope = "county"\n'
                "priority = 10\n",
                encoding="utf-8",
            )
            race = analyze_election(counting_config(config_path)).races[0]
            self.assertFalse(race.controlling)
            self.assertIn("county-only slice", race.scope_note)
            self.assertIsNone(race.decisions[0].risk.change_probability)
            self.assertEqual(race.decisions[0].risk.reliability_score, 0)

    def test_abbreviated_justice_contest_uses_judicial_rule(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / "inputs"
            inputs.mkdir()
            (inputs / "2026-08-06.csv").write_text(
                result_rows(
                    "Justice Position No. 1 (Vote for 1)",
                    "117",
                    100,
                    [("First", 55), ("Second", 25), ("Third", 19)],
                ),
                encoding="utf-8",
            )
            config_path = root / "election.toml"
            config_path.write_text(
                "schema_version = 1\n"
                "[election]\n"
                'title = "Test"\n'
                "[[sources]]\n"
                'id = "county"\n'
                'path = "inputs"\n'
                'jurisdiction = "Test County"\n'
                'scope = "county"\n'
                "priority = 10\n"
                "expected_final_ballots = 150\n",
                encoding="utf-8",
            )
            race = analyze_election(counting_config(config_path)).races[0]
            self.assertEqual(race.rule, "wa_judicial")
            self.assertFalse(race.controlling)
            self.assertEqual(
                [decision.kind for decision in race.decisions],
                ["top_two_cutoff", "majority_status"],
            )

    def test_three_vote_margin_has_statistical_probability(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / "inputs"
            inputs.mkdir()
            (inputs / "2026-08-06.csv").write_text(
                result_rows(
                    "Local Proposition 1 (Vote for 1)",
                    "9",
                    85,
                    [("Yes", 43), ("No", 40)],
                ),
                encoding="utf-8",
            )
            config_path = root / "election.toml"
            config_path.write_text(
                "schema_version = 1\n"
                "[election]\n"
                'title = "Test"\n'
                "[[sources]]\n"
                'id = "local"\n'
                'path = "inputs"\n'
                'jurisdiction = "Local"\n'
                'scope = "local"\n'
                "priority = 1\n"
                "expected_final_ballots = 136\n",
                encoding="utf-8",
            )
            decision = analyze_election(counting_config(config_path)).races[0].decisions[0]
            self.assertEqual(decision.risk.level, "high")
            self.assertGreater(decision.risk.change_probability or 0.0, 0.25)
            self.assertLess(decision.risk.change_probability or 0.0, 0.40)

    def test_unchanged_tie_is_symmetric_without_false_lead_change(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / "inputs"
            inputs.mkdir()
            for snapshot_date in ("2026-08-05", "2026-08-06"):
                (inputs / f"{snapshot_date}.csv").write_text(
                    result_rows(
                        "Local Proposition 1 (Vote for 1)",
                        "9",
                        100,
                        [("Yes", 50), ("No", 50)],
                    ),
                    encoding="utf-8",
                )
            config_path = root / "election.toml"
            config_path.write_text(
                "schema_version = 1\n"
                "[election]\n"
                'title = "Test"\n'
                "[[sources]]\n"
                'id = "local"\n'
                'path = "inputs"\n'
                'jurisdiction = "Local"\n'
                'scope = "local"\n'
                "priority = 1\n"
                "expected_final_ballots = 150\n",
                encoding="utf-8",
            )
            analysis = analyze_election(counting_config(config_path))
            risk = analysis.races[0].decisions[0].risk
            self.assertIsNone(risk.change_probability)  # an unresolved tie is not adjudicated by sort order
            self.assertEqual(analysis.races[0].data_status, "unresolved_tie")
            self.assertFalse(risk.lead_changed)
            self.assertEqual(analysis.races[0].decisions[0].current_state, "Yes and No are tied; the outcome is unresolved.")
            social_report = facebook_summary(analysis)
            self.assertIn("FORECASTS WITHHELD", social_report)
            self.assertNotIn("leads No by 0 votes", social_report)

    def test_edt_publication_writes_human_and_quality_reports(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / "inputs"
            inputs.mkdir()
            (inputs / "2026-08-06.csv").write_text(
                result_rows(
                    "Local Proposition 1 (Vote for 1)",
                    "9",
                    100,
                    [("Yes", 51), ("No", 48)],
                ),
                encoding="utf-8",
            )
            config_path = root / "election.toml"
            config_path.write_text(
                "schema_version = 1\n"
                "[election]\n"
                'title = "Test"\n'
                "[[sources]]\n"
                'id = "local"\n'
                'path = "inputs"\n'
                'jurisdiction = "Local"\n'
                'scope = "local"\n'
                "priority = 1\n"
                "expected_final_ballots = 120\n",
                encoding="utf-8",
            )
            output = root / "reports"
            publish(analyze_election(counting_config(config_path)), output)
            self.assertTrue((output / "election-analysis.md").exists())
            self.assertTrue((output / "election-analysis.html").exists())
            self.assertTrue((output / "facebook-summary.txt").exists())
            payload = json.loads((output / "analysis.json").read_text(encoding="utf-8"))
            risk = payload["races"][0]["decisions"][0]["risk"]
            self.assertIsInstance(risk["change_probability"], float)
            self.assertGreater(risk["reliability_score"], 0)
            markdown = (output / "election-analysis.md").read_text(encoding="utf-8")
            self.assertIn("## At-a-glance decisions", markdown)
            self.assertIn("| Experimental conditional probability (uncalibrated) | Unvalidated rubric |", markdown)
            facebook = (output / "facebook-summary.txt").read_text(encoding="utf-8")
            self.assertIn("ELECTION RESULTS: WHAT COULD STILL CHANGE", facebook)
            self.assertIn("Local Proposition 1", facebook)
            self.assertIn("Experimental, uncalibrated conditional probability:", facebook)
            self.assertIn("Unvalidated evidence rubric:", facebook)
            self.assertIn("not an official result, a race call", facebook)
            self.assertIn("Full race-by-race report and methodology:", facebook)
            self.assertNotIn("| Change probability |", facebook)
            quality_path = output / "edt" / "document" / "quality.json"
            quality = json.loads(quality_path.read_text(encoding="utf-8"))
            self.assertTrue(quality["publication_ready"])


class ResultStageTests(unittest.TestCase):
    """EA-01 acceptance cases use independently stated lifecycle expectations."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        inputs = self.root / "inputs"
        inputs.mkdir()
        for day, yes, no in (("05", 45, 47), ("06", 58, 57)):
            (inputs / f"2026-08-{day}.csv").write_text(
                result_rows("Local Proposition 1", "9", yes + no, [("Yes", yes), ("No", no)]),
                encoding="utf-8",
            )
        self.path = self.root / "election.toml"
        self.path.write_text(
            'schema_version = 1\n[election]\ntitle = "Stage fixture"\n'
            '[[sources]]\nid = "local"\npath = "inputs"\njurisdiction = "Local"\n'
            'scope = "local"\npriority = 1\ncertification_date = 2026-08-01\n'
            'expected_final_ballots = 150\n', encoding="utf-8",
        )
        self.active = counting_config(self.path)

    def with_latest_status(self, **changes):
        records = self.active.result_statuses
        return replace(self.active, result_statuses=(
            records[0], replace(records[1], status=replace(records[1].status, **changes)),
        ))

    def assert_withheld(self, config):
        with mock.patch("election_reporting.analysis._tempered_beta_binomial_probability",
                        side_effect=AssertionError("withheld forecasts must not execute the model")):
            analysis = analyze_election(config)
        race = analysis.races[0]
        risk = race.decisions[0].risk
        self.assertFalse(race.forecast_eligible)
        self.assertIsNone(risk.change_probability)
        self.assertIsNone(risk.estimated_remaining_votes)
        self.assertEqual(risk.reliability_score, 0)
        self.assertEqual(risk.level, "unknown")
        return analysis

    def test_legacy_and_elapsed_deadline_remain_unknown(self) -> None:
        legacy = load_config(self.path)
        analysis = self.assert_withheld(legacy)
        self.assertEqual(analysis.election_status.lifecycle, "unknown")
        self.assertEqual(analysis.races[0].result_status.lifecycle, "unknown")
        self.assertEqual(analysis.report_mode, "descriptive")
        # Adding a target/time cannot turn the passed August 1 deadline into evidence.
        current = replace(legacy, report_mode="current", forecast_target="outstanding_ballots",
                          information_time=self.active.information_time)
        self.assertIn("unknown", self.assert_withheld(current).races[0].forecast_reason)

    def test_lifecycle_matrix_only_counting_runs_count_model(self) -> None:
        for lifecycle in ("awaiting_results", "unknown", "final_tabulation", "certified",
                          "recount_pending", "recount_completed"):
            with self.subTest(lifecycle=lifecycle):
                analysis = self.assert_withheld(self.with_latest_status(lifecycle=lifecycle))
                self.assertIn(lifecycle, analysis.races[0].forecast_reason)
        active = analyze_election(self.active)
        self.assertTrue(active.races[0].forecast_eligible)
        self.assertIsInstance(active.races[0].decisions[0].risk.change_probability, float)

    def test_completed_election_blocks_counting_contest(self) -> None:
        config = replace(self.active, election_status=replace(self.active.election_status, lifecycle="certified"))
        self.assertIn("Election lifecycle is certified", self.assert_withheld(config).races[0].forecast_reason)

    def test_information_time_and_target_are_required(self) -> None:
        for target in ("none", "recount", "litigation"):
            with self.subTest(target=target):
                self.assert_withheld(replace(self.active, forecast_target=target))
        self.assert_withheld(replace(self.active, information_time=None))
        future = datetime.fromisoformat("2026-08-07T00:00:00+00:00")
        self.assertIn("postdates", self.assert_withheld(
            self.with_latest_status(evidence_as_of=future)
        ).races[0].forecast_reason)

    def test_distinct_stages_rounds_and_versions_are_not_batches(self) -> None:
        cases = [
            {"tabulation_stage": "raw_first_rankings"},
            {"tabulation_stage": "rcv_round", "round_id": "2"},
            {"tabulation_stage": "final_round", "lifecycle": "final_tabulation"},
            {"tabulation_stage": "recount", "lifecycle": "recount_completed"},
            {"result_version": "a-corrected-publication"},
        ]
        for changes in cases:
            with self.subTest(changes=changes):
                analysis = analyze_election(self.with_latest_status(**changes))
                race = analysis.races[0]
                self.assertEqual(len(race.decisions[0].margin_history), 1)
                self.assertIsNone(race.decisions[0].risk.latest_batch_votes)
                self.assertEqual(len(race.excluded_history), 1)
                self.assertEqual(len(analysis_payload(analysis)["inputs"]), 2)
        # Same RCV stage/version with different round identifiers is incompatible too.
        records = self.active.result_statuses
        statuses = tuple(replace(record, status=replace(record.status,
            tabulation_stage="rcv_round", round_id=str(index))) for index, record in enumerate(records, 1))
        race = analyze_election(replace(self.active, result_statuses=statuses)).races[0]
        self.assertEqual(len(race.decisions[0].margin_history), 1)

    def test_raw_rcv_majority_is_descriptive_and_never_a_final_winner(self) -> None:
        latest = self.root / "inputs" / "2026-08-06.csv"
        latest.write_text(result_rows("Maine CD2", "9", 402936,
            [("Golden", 196388), ("Theriault", 194130), ("Write-in", 421)]), encoding="utf-8")
        config = counting_config(self.path)
        config.audit_contract["rules"] = [dict(r, rule="rcv") for r in config.audit_contract["rules"]]
        (self.root / "inputs" / "2026-08-05.csv").unlink()
        config = replace(config, default_rule="rcv", result_statuses=tuple(
            replace(record, status=replace(record.status, tabulation_stage="raw_first_rankings"))
            for record in config.result_statuses if record.snapshot_sha256 == __import__("hashlib").sha256(latest.read_bytes()).hexdigest()
        ))
        analysis = self.assert_withheld(config)
        race = analysis.races[0]
        self.assertIn("50.23%", race.decisions[0].current_state)
        self.assertIn("not a final winner", race.scope_note)
        self.assertIn("raw_first_rankings", str(analysis_payload(analysis)))

    def test_metadata_cannot_silently_follow_changed_bytes(self) -> None:
        latest = self.root / "inputs" / "2026-08-06.csv"
        latest.write_text(latest.read_text() + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ElectionReportError, "matches no input"):
            analyze_election(self.active)

    def test_schema_two_parses_dated_hash_bound_metadata(self) -> None:
        digest = self.active.result_statuses[-1].snapshot_sha256
        text = self.path.read_text().replace("schema_version = 1", "schema_version = 2")
        text += (
            '\n[[result_status]]\nsource_id = "local"\ncontest_id = "9"\n'
            f'snapshot_sha256 = "{digest}"\n'
            'lifecycle = "recount_completed"\ntabulation_stage = "recount"\n'
            'result_version = "official-recount"\nauthority_url = "https://example.test/recount"\n'
            'evidence_as_of = 2026-08-06T23:00:00Z\n'
        )
        self.path.write_text(text)
        config = load_config(self.path)
        self.assertEqual(config.result_statuses[0].status.lifecycle, "recount_completed")
        for invalid, message in (
            (text.replace('lifecycle = "recount_completed"', 'lifecycle = "finished"'), "lifecycle"),
            (text.replace('tabulation_stage = "recount"', 'tabulation_stage = "rcv_round"'), "round_id"),
            (text.replace('evidence_as_of = 2026-08-06T23:00:00Z', 'evidence_as_of = 2026-08-06T23:00:00'), "time zone"),
            (text.replace('https://example.test/recount', 'http://example.test/recount'), "HTTPS"),
            (text + text[text.index('[[result_status]]'):], "duplicates"),
        ):
            with self.subTest(message=message):
                self.path.write_text(invalid)
                with self.assertRaisesRegex(ElectionReportError, message):
                    load_config(self.path)

    def test_historical_publication_agrees_in_all_formats(self) -> None:
        config = replace(self.with_latest_status(lifecycle="recount_completed", tabulation_stage="recount"),
                         report_mode="historical", forecast_target="none")
        analysis = self.assert_withheld(config)
        output = self.root / "reports"
        publish(analysis, output)
        payload = json.loads((output / "analysis.json").read_text())
        self.assertEqual(payload["schema_version"], 4)
        self.assertEqual(payload["report_mode"], "historical")
        self.assertIsNone(payload["races"][0]["decisions"][0]["risk"]["change_probability"])
        for filename in ("election-analysis.md", "election-analysis.html", "facebook-summary.txt"):
            text = (output / filename).read_text()
            self.assertIn("Report mode: historical", text)
            self.assertIn("recount_completed", text)
            self.assertIn("Forecast target: none", text)
            self.assertNotIn("WHAT COULD STILL CHANGE", text)
        social = (output / "facebook-summary.txt").read_text()
        self.assertIn("Unestimated probabilities are not numerical zero", social)
        self.assertNotIn("Modeled change probability: 0", social)
        self.assertNotIn("Very low", social)

    def test_actual_ld42_completed_recount_keeps_four_vote_margin(self) -> None:
        path = Path(__file__).resolve().parents[1] / "data/elections/washington/2026-08-04/election.toml"
        analysis = self.assert_withheld(load_config(path))
        self.assertEqual(len(analysis.races), 298)  # 147 state + 151 county representations; no name-based collapse
        race = next(race for race in analysis.races if race.contest_id == "169896")
        self.assertEqual(race.result_status.lifecycle, "recount_completed")
        self.assertEqual(race.decisions[0].margin, 4)
        self.assertIsNone(race.decisions[0].risk.change_probability)
        self.assertIn("leads Eamonn Collins by 4 votes", facebook_summary(analysis))
        self.assertTrue(all(decision.risk.change_probability is None
                            for item in analysis.races for decision in item.decisions))


def one_cell_xlsx(reference: str, sheet: str = "Sheet1") -> bytes:
    """A minimal workbook whose only cell carries ``reference``."""
    import io

    worksheet = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData><row r="1"><c r="{escape(reference)}"><v>7</v></c></row></sheetData></worksheet>'
    )
    workbook = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets><sheet name="{sheet}" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    relationships = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/></Relationships>'
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("xl/workbook.xml", workbook)
        archive.writestr("xl/_rels/workbook.xml.rels", relationships)
        archive.writestr("xl/worksheets/sheet1.xml", worksheet)
    return buffer.getvalue()


class XlsxCoordinateBoundTests(unittest.TestCase):
    """ING-01: column letters bound the row list allocated, so they are checked first.

    Acceptance cases:
    C1 XFD1, the last column XLSX allows, still reads;
    C2 XFE1 (one past XFD) is refused;
    C3 ZZZZZZ1 (about 321 million columns) is refused before any allocation;
    C4 a reference that is not a cell reference (for example "1A" or "A0") is refused;
    C5 a cell without a reference is ignored, as before.
    Each case runs through both readers: the whole-workbook reader and the streamed one.
    """

    PATH = Path("test.xlsx")

    def readers(self, reference: str):
        from election_reporting.ingest import iter_xlsx_sheet_rows, xlsx_worksheets

        raw = one_cell_xlsx(reference)
        return (
            lambda: xlsx_worksheets(self.PATH, raw)[0][1],
            lambda: list(iter_xlsx_sheet_rows(self.PATH, raw, "Sheet1")),
        )

    BUDGET = 8 * 1024 * 1024  # declared peak-allocation budget per read, in bytes

    def peak(self, read):
        """Run ``read`` under tracemalloc; return (result or exception, peak bytes)."""
        import tracemalloc

        tracemalloc.start()
        try:
            try:
                outcome = read()
            except ElectionReportError as error:
                outcome = error
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return outcome, peak

    def test_c1_last_allowed_column_reads(self) -> None:
        for read in self.readers("XFD1"):
            rows, peak = self.peak(read)
            self.assertEqual(len(rows[0]), 16_384)
            self.assertEqual(rows[0][-1], "7")
            self.assertLess(peak, self.BUDGET)

    def test_c1b_normal_reference_reads_within_budget(self) -> None:
        for read in self.readers("C2"):
            rows, peak = self.peak(read)
            self.assertEqual(rows[0], ["", "", "7"])
            self.assertLess(peak, self.BUDGET)

    def test_c4b_invalid_and_out_of_range_refusals_stay_within_budget(self) -> None:
        for reference in ("XFE1", "ZZZZZZ1", "1A"):
            for read in self.readers(reference):
                outcome, peak = self.peak(read)
                with self.subTest(reference=reference):
                    self.assertIsInstance(outcome, ElectionReportError)
                    self.assertLess(peak, self.BUDGET)

    def test_c2_one_past_the_last_column_is_refused(self) -> None:
        for read in self.readers("XFE1"):
            with self.assertRaisesRegex(ElectionReportError, "beyond column XFD"):
                read()

    def test_c3_huge_column_is_refused_before_allocation(self) -> None:
        import tracemalloc

        for read in self.readers("ZZZZZZ1"):
            tracemalloc.start()
            try:
                with self.assertRaisesRegex(ElectionReportError, "not supported|beyond column XFD"):
                    read()
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertLess(peak, 50 * 1024 * 1024)

    def test_c4_invalid_references_are_refused(self) -> None:
        for reference in ("1A", "A0", "A-1", "AB", "A1:B2"):
            for read in self.readers(reference):
                with self.subTest(reference=reference), self.assertRaisesRegex(
                        ElectionReportError, "not supported"):
                    read()

    def test_c5_cell_without_reference_is_ignored(self) -> None:
        for read in self.readers(""):
            self.assertEqual(read(), [[]])


if __name__ == "__main__":
    unittest.main()
