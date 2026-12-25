# SPDX-FileCopyrightText: 2026 Donovan Worrell
#
# SPDX-License-Identifier: Apache-2.0
# Catalyst-File-ID: urn:uuid:a2f23e9c-1339-4706-8efd-39b4192f6cfc

"""Check generated election reports against the files they were made from.

It shares no code with the report generator, so a mistake there is not repeated
here. For each election it checks that:

- every saved input file was read, and every contest in those files is in
  analysis.json from the newest file that has it;
- every vote in analysis.json equals the saved input file, and the original
  download where that is JSON, Alaska's CSV or Washington's workbook;
- the HTML and Markdown reports print each race's votes under that race's own
  heading and source, and nothing else;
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
import zipfile
from collections import Counter, defaultdict
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree


def key(name: object) -> str:
    """Letters and digits only, so spacing and punctuation cannot hide a match."""
    return "".join(c for c in str(name).casefold() if c.isalnum())


INPUT_SUFFIXES = (".csv", ".csv.xls", ".xls", ".txt", ".xlsx")
SHEET = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
LINK = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def workbook_votes(path: Path) -> dict[tuple[str, str], Counter]:
    """Votes in the Summary Results sheet of a Washington workbook.

    The generator reads the same input first and enforces its size limits, so an
    oversized or malformed input stops the build before this runs.
    """
    with zipfile.ZipFile(path) as book:
        shared = []
        if "xl/sharedStrings.xml" in book.namelist():
            for item in ElementTree.fromstring(book.read("xl/sharedStrings.xml")).iter(SHEET + "si"):
                shared.append("".join(node.text or "" for node in item.iter(SHEET + "t")))
        sheets = ElementTree.fromstring(book.read("xl/workbook.xml")).iter(SHEET + "sheet")
        link = next(sheet.get(LINK) for sheet in sheets if sheet.get("name") == "Summary Results")
        links = ElementTree.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        target = next(item.get("Target") for item in links if item.get("Id") == link)
        member = target.lstrip("/") if target.startswith("/") else "xl/" + target
        rows = []
        for row in ElementTree.fromstring(book.read(member)).iter(SHEET + "row"):
            cells = {}
            for cell in row.iter(SHEET + "c"):
                column = re.match("[A-Z]+", cell.get("r", ""))
                value = cell.findtext(SHEET + "v") or ""
                if cell.get("t") == "s":
                    value = shared[int(value)]
                elif cell.get("t") == "inlineStr":
                    value = "".join(node.text or "" for node in cell.iter(SHEET + "t"))
                cells[column.group() if column else ""] = value.strip()
            rows.append(cells)
    columns = {key(name): column for column, name in rows[0].items()}
    votes: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for cells in rows[1:]:
        value = {name: cells.get(column, "") for name, column in columns.items()}
        # Only choices have a choice ID; ballot, overvote and undervote rows do not.
        if value["officename"] and value["choiceid"]:
            contest = (value["contestid"], key(value["officename"]))
            votes[contest][key(value["ballotname"])] += int(float(value["total"].replace(",", "") or 0))
    return votes


def input_votes(path: Path) -> dict[tuple[str, str], Counter]:
    """Votes by (contest ID, contest name); local contest IDs can repeat."""
    raw = path.read_bytes()
    if raw.startswith(b"PK"):
        return workbook_votes(path)
    votes: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")):
        value = {key(name): text or "" for name, text in row.items() if name}
        contest = (" ".join(value["contestid"].split()), key(value["contest"]))
        votes[contest][key(value["choice"])] += int(value["votes"].replace(",", "").strip() or 0)
    return votes


def english(texts: list[dict] | None) -> str:
    return next((t.get("text") or "" for t in texts or [] if t.get("languageId") in ("en", None)), "")


def original_votes(path: Path) -> dict[tuple[str, str], Counter]:
    """Votes in an original download, by the contest ID and name it gives itself.

    Where a download repeats a name, the saved input adds the contest ID to it.
    """
    if path.name.endswith(".xlsx"):
        return workbook_votes(path)
    votes: dict[tuple[str, str], Counter] = defaultdict(Counter)
    if path.name.endswith(".json.gz"):
        items = json.loads(gzip.decompress(path.read_bytes()))["ballotItems"]
        names = [key(english(item.get("name"))) for item in items]
        repeats = Counter(names)
        for item, name in zip(items, names):
            options = (item.get("summaryResults") or {}).get("ballotOptions") or []
            if not name or not options:
                continue
            contest = (item["id"], name + key(item["id"]) if repeats[name] > 1 else name)
            for option in options:
                votes[contest][key(english(option["name"]))] += option.get("voteCount") or 0
        return votes
    text = gzip.decompress(path.read_bytes()).decode("utf-8-sig")
    for row in csv.DictReader(io.StringIO(text)):
        votes[row["Contest_Id"], key(row["Contest_title"])][key(row["candidate_name"])] += int(row["total_votes"])
    return votes


class Page(HTMLParser):
    """The page in reading order: ("heading" or "text", words) and ("table", rows).

    Inside a table only its cells are read; a paragraph in a cell is part of it.
    """

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[tuple[str, object]] = []
        self.ids: set[str] = set()
        self.labels: list[str] = []
        self.words: list[str] | None = None
        self.table: list[list[str]] | None = None

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if values.get("id"):
            self.ids.add(values["id"])
        if tag == "table":
            self.table = []
            self.parts.append(("table", self.table))
            self.labels.append(values.get("aria-labelledby") or "")
        elif self.table is not None:
            if tag == "tr":
                self.table.append([])
            elif tag in ("td", "th"):
                self.words = []
        elif tag == "p" or re.fullmatch("h[1-6]", tag):
            self.words = []

    def handle_endtag(self, tag):
        if tag == "table":
            self.table = self.words = None
        if self.words is None:
            return
        text = "".join(self.words)
        if self.table is not None:
            if tag not in ("td", "th"):
                return
            self.table[-1].append(text)
        elif re.fullmatch("h[1-6]", tag):
            self.parts.append(("heading", text))
        elif tag == "p":
            self.parts.append(("text", text))
        else:
            return
        self.words = None

    def handle_data(self, data):
        if self.words is not None:
            self.words.append(data)


def markdown_parts(text: str) -> list[tuple[str, object]]:
    parts: list[tuple[str, object]] = []
    previous = ""
    for line in text.splitlines():
        if line.startswith("|"):
            if not previous.startswith("|"):
                parts.append(("table", []))
            cells = [html.unescape(c.strip().replace("\\|", "|")) for c in re.split(r"(?<!\\)\|", line)[1:-1]]
            if not all(re.fullmatch(":?-+:?", c) for c in cells):
                parts[-1][1].append(cells)
        elif re.match("#{1,6} ", line):
            parts.append(("heading", html.unescape(line.lstrip("#"))))
        elif line:
            parts.append(("text", html.unescape(line)))
        previous = line
    return parts


def standings(votes: Counter) -> frozenset:
    return frozenset(votes.items())


SOURCE = re.compile(r"Source: .*? \(([^()]+)\), snapshot (\S+?)\. Ballots with contest")


def printed_races(parts: list[tuple[str, object]]) -> Counter:
    """Each printed race as (heading, source, snapshot, votes).

    A votes table belongs to the heading before it and the source line after it.
    A table without that source line is kept, so it cannot go unnoticed.
    """
    found: Counter = Counter()
    heading, table = "", None
    for kind, value in [*parts, ("heading", "")]:
        if kind == "heading":
            if table is not None:
                found[heading, "", "", standings(table)] += 1
            heading, table = key(value), None
        elif kind == "table" and value and value[0][:2] == ["Choice", "Votes"]:
            if table is not None:
                found[heading, "", "", standings(table)] += 1
            table = Counter()
            for row in value[1:]:
                table[key(row[0])] += int(row[1].replace(",", ""))
        elif kind == "text" and (match := SOURCE.match(value)):
            found[heading, match[1], match[2], standings(table or Counter())] += 1
            table = None
    return found


def walk(node: dict):
    yield node
    for child in node.get("children", []):
        yield from walk(child)


def audit(data: Path, report: Path, today: date) -> tuple[list[str], list[str], str]:
    errors: list[str] = []
    warnings: list[str] = []
    analysis = json.loads((report / "analysis.json").read_text(encoding="utf-8"))
    with (data / "election.toml").open("rb") as stream:
        sources = tomllib.load(stream).get("sources", [])
    folders = {source["id"]: data / source["path"] for source in sources}
    files = {(i["source_id"], i["timestamp"]): folders[i["source_id"]] / Path(i["path"]).name
             for i in analysis["inputs"] if i["source_id"] in folders}
    stamps = {path: stamp for (_, stamp), path in files.items()}
    races_by_source = defaultdict(list)
    for race in analysis["races"]:
        races_by_source[race["source_id"]].append(race)

    # What should be there comes from the folders, not from the analysis.
    inputs: dict[Path, dict[tuple[str, str], Counter]] = {}
    contests = 0
    for source_id, folder in folders.items():
        reported: dict[tuple[str, str], str] = {}
        for race in races_by_source[source_id]:
            pair = (race["contest_id"], key(race["contest"]))
            reported[pair] = max(reported.get(pair, ""), race["snapshot"])
        together: list[set[tuple[str, str]]] = []
        wanted: dict[tuple[str, str], str] = {}
        for path in sorted(folder.glob("*")):
            if path.name.startswith(".") or not path.name.casefold().endswith(INPUT_SUFFIXES):
                continue
            if path not in stamps:
                errors.append(f"{source_id}: the saved file {path.name} was not read")
                continue
            inputs[path] = input_votes(path)
            together.append(set(inputs[path]))
            for contest in inputs[path]:
                wanted[contest] = max(wanted.get(contest, ""), stamps[path])
        contests += len(wanted)
        for contest, stamp in wanted.items():
            newest = reported.get(contest, "")
            if newest < stamp:
                # A source may rename a contest or change its ID, but two contests in
                # one file are different ones, even when they share an ID or a name.
                newest = max([newest, *(
                    other_stamp for other, other_stamp in reported.items()
                    if (other[0] == contest[0]) != (other[1] == contest[1])
                    and not any(contest in file and other in file for file in together))])
            if newest < stamp:
                errors.append(f"{source_id}: contest {contest[0]} ({contest[1]}) from {stamp} is "
                              + (f"reported from the older {newest}" if newest else "not in the analysis"))

    checked = originals = 0
    cache: dict[Path, dict[tuple[str, str], Counter]] = {}
    expected: Counter = Counter()
    for race in analysis["races"]:
        label = f"{race['source_id']}: {race['contest']}"
        shown = Counter()
        for choice in race["choices"]:
            shown[key(choice["name"])] += choice["votes"]
        title = race["contest"] if race["controlling"] else f"{race['contest']} ({race['jurisdiction']} portion)"
        expected[key(title), race["source_id"], race["snapshot"], standings(shown)] += 1
        path = files.get((race["source_id"], race["snapshot"]))
        if path not in inputs:
            errors.append(f"{label}: the input file for {race['snapshot']} is missing")
            continue
        contest = (race["contest_id"], key(race["contest"]))
        if inputs[path].get(contest) != shown:
            errors.append(f"{label}: votes differ from {path.name}")
        checked += len(shown)
        for suffix in (".json.gz", ".csv.gz", ".xlsx"):
            raw = data / "raw" / race["source_id"] / (path.stem + suffix)
            if not raw.is_file():
                continue
            if raw not in cache:
                cache[raw] = original_votes(raw)
            if cache[raw].get(contest) != shown:
                errors.append(f"{label}: votes differ from the original download {raw.name}")
            originals += len(shown)

    page_text = (report / "election-analysis.html").read_text(encoding="utf-8")
    page = Page()
    page.feed(page_text)
    markdown = (report / "election-analysis.md").read_text(encoding="utf-8")
    for form, parts in (("HTML", page.parts), ("Markdown", markdown_parts(markdown))):
        printed = printed_races(parts)
        if printed != expected:
            errors.append(f"{form} report: {sum((expected - printed).values())} races missing or wrong, "
                          f"{sum((printed - expected).values())} not in the analysis")
    page_headings = sum(kind == "heading" for kind, _ in page.parts)
    page_tables = sum(kind == "table" for kind, _ in page.parts)

    document = json.loads((report / "canonical-document.edom.json").read_text(encoding="utf-8"))
    nodes = list(walk(document.get("root", document)))
    headings = sum(str(n.get("kind", "")).startswith(("title", "heading")) for n in nodes)
    tables = sum(str(n.get("text", "")).startswith("|") for n in nodes)
    if (page_headings, page_tables) != (headings, tables):
        errors.append(f"HTML report has {page_headings} headings and {page_tables} tables; "
                      f"the document has {headings} and {tables}")
    unnamed = sum(label not in page.ids for label in page.labels)
    if unnamed:
        errors.append(f"HTML report: {unnamed} tables have no name for a screen reader")

    present = (report / "county-breakdown.csv").is_file()
    if ("are in county-breakdown.csv" in page_text) != present:
        errors.append("the report and its folder disagree about county-breakdown.csv")

    lifecycle = analysis["election_status"]["lifecycle"]
    if lifecycle in ("counting", "awaiting_results", "unknown"):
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
    summary = (f"{len(analysis['races'])} races for {contests} contests in the saved files, {checked} vote totals checked against inputs, "
               f"{originals} against original downloads, {page_tables} tables")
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
