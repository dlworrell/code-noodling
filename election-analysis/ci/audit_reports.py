# SPDX-FileCopyrightText: 2026 Donovan Worrell
#
# SPDX-License-Identifier: Apache-2.0
# Catalyst-File-ID: urn:uuid:a2f23e9c-1339-4706-8efd-39b4192f6cfc

"""Check generated election reports against the files they were made from.

It shares no code with the report generator, so a mistake there is not repeated
here. For each election it checks that:

- every vote in analysis.json equals the saved input file, and the original
  download where that is JSON or Alaska's CSV;
- the HTML and Markdown reports print every one of those votes, and no others;
- the HTML has every heading and table of the canonical document, and each table
  has a name;
- a report mentions county-breakdown.csv as present only when it is.

Any difference is an error (exit 1). An election still marked as counting after
its certification date, or after every source says its results are official, is
a warning, because a person has to confirm the status.
"""

from __future__ import annotations

import csv
import gzip
import html
import io
import json
import re
import sys
import tomllib
from collections import Counter, defaultdict
from datetime import date
from html.parser import HTMLParser
from pathlib import Path


def key(name: object) -> str:
    """Letters and digits only, so spacing and punctuation cannot hide a match."""
    return "".join(c for c in str(name).casefold() if c.isalnum())


def input_votes(path: Path) -> dict[str, Counter]:
    votes: dict[str, Counter] = defaultdict(Counter)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            votes[row["Contest ID"]][key(row["Choice"])] += int(row["Votes"].replace(",", "") or 0)
    return votes


def original_votes(path: Path) -> dict[str, Counter] | None:
    votes: dict[str, Counter] = defaultdict(Counter)
    if path.name.endswith(".json.gz"):
        for item in json.loads(gzip.decompress(path.read_bytes()))["ballotItems"]:
            for option in (item.get("summaryResults") or {}).get("ballotOptions") or []:
                names = option["name"]
                name = next((n["text"] for n in names if n.get("languageId") == "en"), names[0]["text"])
                votes[item["id"]][key(name)] += option.get("voteCount") or 0
        return votes
    if path.name.endswith(".csv.gz"):
        text = gzip.decompress(path.read_bytes()).decode("utf-8-sig")
        for row in csv.DictReader(io.StringIO(text)):
            votes[row["Contest_Id"]][key(row["candidate_name"])] += int(row["total_votes"])
        return votes
    return None


class Page(HTMLParser):
    """Headings, tables (rows of cell text) and unnamed tables."""

    def __init__(self) -> None:
        super().__init__()
        self.headings = 0
        self.tables: list[list[list[str]]] = []
        self.unnamed = 0
        self.ids: set[str] = set()
        self.labels: list[str] = []
        self.cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if values.get("id"):
            self.ids.add(values["id"])
        if re.fullmatch("h[1-6]", tag):
            self.headings += 1
        elif tag == "table":
            self.tables.append([])
            self.labels.append(values.get("aria-labelledby") or "")
        elif tag == "tr":
            self.tables[-1].append([])
        elif tag in ("td", "th"):
            self.cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.tables[-1][-1].append("".join(self.cell))
            self.cell = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)


def markdown_tables(text: str) -> list[list[list[str]]]:
    tables, previous = [], ""
    for line in text.splitlines():
        if line.startswith("|"):
            if not previous.startswith("|"):
                tables.append([])
            cells = [html.unescape(c.strip().replace("\\|", "|")) for c in re.split(r"(?<!\\)\|", line)[1:-1]]
            if not all(re.fullmatch(":?-+:?", c) for c in cells):
                tables[-1].append(cells)
        previous = line
    return tables


def vote_tables(tables: list[list[list[str]]]) -> Counter:
    """Each printed race as a set of (choice, votes)."""
    found: Counter = Counter()
    for table in tables:
        if table and table[0][:2] == ["Choice", "Votes"]:
            found[frozenset(Counter((key(r[0]), int(r[1].replace(",", ""))) for r in table[1:]).items())] += 1
    return found


def walk(node: dict):
    yield node
    for child in node.get("children", []):
        yield from walk(child)


def audit(data: Path, report: Path, today: date) -> tuple[list[str], list[str], str]:
    errors: list[str] = []
    warnings: list[str] = []
    analysis = json.loads((report / "analysis.json").read_text(encoding="utf-8"))
    files = {(i["source_id"], i["timestamp"]): Path(i["path"]).name for i in analysis["inputs"]}
    cache: dict[Path, dict[str, Counter] | None] = {}
    checked = originals = 0
    for race in analysis["races"]:
        label = f"{race['source_id']}: {race['contest']}"
        shown = Counter()
        for choice in race["choices"]:
            shown[key(choice["name"])] += choice["votes"]
        name = files.get((race["source_id"], race["snapshot"]))
        path = data / "input" / race["source_id"] / (name or "missing")
        if not path.is_file():
            errors.append(f"{label}: the input file for {race['snapshot']} is missing")
            continue
        if path not in cache:
            cache[path] = input_votes(path)
        if cache[path].get(race["contest_id"]) != shown:
            errors.append(f"{label}: votes differ from {path.name}")
        checked += len(shown)
        for suffix in (".json.gz", ".csv.gz"):
            raw = data / "raw" / race["source_id"] / (path.stem + suffix)
            if not raw.is_file():
                continue
            if raw not in cache:
                cache[raw] = original_votes(raw)
            if cache[raw].get(race["contest_id"]) != shown:
                errors.append(f"{label}: votes differ from the original download {raw.name}")
            originals += len(shown)

    expected = Counter(
        frozenset(Counter((key(c["name"]), c["votes"]) for c in race["choices"]).items())
        for race in analysis["races"] if race["choices"])
    page_text = (report / "election-analysis.html").read_text(encoding="utf-8")
    page = Page()
    page.feed(page_text)
    markdown = (report / "election-analysis.md").read_text(encoding="utf-8")
    for form, tables in (("HTML", page.tables), ("Markdown", markdown_tables(markdown))):
        printed = vote_tables(tables)
        if printed != expected:
            errors.append(f"{form} report: {sum((expected - printed).values())} races missing or wrong, "
                          f"{sum((printed - expected).values())} not in the analysis")

    document = json.loads((report / "canonical-document.edom.json").read_text(encoding="utf-8"))
    nodes = list(walk(document.get("root", document)))
    headings = sum(str(n.get("kind", "")).startswith(("title", "heading")) for n in nodes)
    tables = sum(str(n.get("text", "")).startswith("|") for n in nodes)
    if (page.headings, len(page.tables)) != (headings, tables):
        errors.append(f"HTML report has {page.headings} headings and {len(page.tables)} tables; "
                      f"the document has {headings} and {tables}")
    unnamed = sum(label not in page.ids for label in page.labels)
    if unnamed:
        errors.append(f"HTML report: {unnamed} tables have no name for a screen reader")

    present = (report / "county-breakdown.csv").is_file()
    if ("are in county-breakdown.csv" in page_text) != present:
        errors.append("the report and its folder disagree about county-breakdown.csv")

    lifecycle = analysis["election_status"]["lifecycle"]
    if lifecycle in ("counting", "awaiting_results", "unknown"):
        with (data / "election.toml").open("rb") as stream:
            sources = tomllib.load(stream).get("sources", [])
        dates = [s["certification_date"] for s in sources if s.get("certification_date")]
        if dates and today > max(dates):
            warnings.append(f"status is '{lifecycle}', but certification was due by {max(dates)}")
        official = []
        for folder in sorted((data / "raw").glob("*")):
            saved = sorted(folder.glob("*.json.gz"))
            if saved:
                election = json.loads(gzip.decompress(saved[-1].read_bytes())).get("election") or {}
                official.append(election.get("isOfficialResults") is True)
        if official and all(official):
            warnings.append(f"status is '{lifecycle}', but all {len(official)} saved county files say the results are official")
    summary = (f"{len(analysis['races'])} races, {checked} vote totals checked against inputs, "
               f"{originals} against original downloads, {len(page.tables)} tables")
    return errors, warnings, summary


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: audit_reports.py DATA_ELECTIONS_DIR REPORTS_DIR", file=sys.stderr)
        return 2
    data, reports = Path(argv[0]), Path(argv[1])
    failed = False
    found = sorted(reports.glob("*/*/analysis.json"))
    if not found:
        print("::error::No reports to audit.")
        return 1
    for path in found:
        election = path.parent.relative_to(reports)
        errors, warnings, summary = audit(data / election, path.parent, date.today())
        print(f"{election}: {'FAILED' if errors else 'passed'}; {summary}.")
        for text in errors[:20]:
            print(f"::error::{election}: {text}")
        if len(errors) > 20:
            print(f"::error::{election}: and {len(errors) - 20} more")
        for text in warnings:
            print(f"::warning::{election}: {text}")
        failed = failed or bool(errors)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
