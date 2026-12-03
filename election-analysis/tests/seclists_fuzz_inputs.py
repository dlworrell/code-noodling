# SPDX-FileCopyrightText: 2026 Donovan Worrell
#
# SPDX-License-Identifier: Apache-2.0
# Catalyst-File-ID: urn:uuid:f633c6af-fbe8-4c25-bf4d-ad5a108ffd91

"""SecLists payloads against election-analysis trust boundaries (report-only pilot).

ADR: docs/adr/ADR-0001-seclists-security-assessment-corpus.md (repository root).

Every input below arrives from an official results site or a committed
snapshot, and is therefore outside this scope's control:

S1 HTML report: XSS payloads and naughty strings in titles, headings,
   paragraphs, bullets, table cells and node ids never produce markup beyond
   the renderer's fixed element and attribute set.
S2 URL allowlist: LFI, URL-scheme and naughty-string payloads never make
   ``watch.http.check_url`` accept a URL outside the official hosts, a
   non-HTTPS scheme, or a capture-prefix URL whose decoded path climbs out of
   its prefix.
S3 Numeric fields: SecLists numeric edge cases and naughty strings given to the
   vote-count parsers either yield a finite, non-negative number or raise
   ``ElectionReportError``; nothing else escapes.
S4 XLSX XML: XXE and entity-expansion payloads placed in workbook parts either
   parse to rows or raise ``ElectionReportError``; no local file content is
   ever read.

The corpus is read from ``SECLISTS_DIR`` (fetched and digest-verified by
``scripts/ci/seclists.py fetch``). Without it a small seed set runs instead,
unless ``SECLISTS_REQUIRED=1``, which CI sets. The file name does not match
``test_*.py`` on purpose: it runs in its own report-only job
(``ci/seclists.sh``), not in the scope's required test results, until AES
adopts the checks (Catylist ADR-0007 §2.5).
"""

from __future__ import annotations

import io
import math
import os
import random
import tempfile
import unittest
import urllib.parse
import zipfile
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath

from election_reporting import areas, ingest
from election_reporting.html_report import edom_to_html
from election_reporting.model import ElectionReportError
from election_reporting.watch import http

SEEDS = {
    "Fuzzing/XSS/robot-friendly/XSS-Jhaddix.txt": [
        "<script>alert(1)</script>", "\"><img src=x onerror=alert(1)>", "'><svg/onload=alert(1)>",
        "javascript:alert(1)", "</title><script>alert(1)</script>", "<iframe src=javascript:alert(1)>",
    ],
    "Fuzzing/XSS/Polyglots/XSS-Polyglots.txt": [
        "jaVasCript:/*-/*`/*\\`/*'/*\"/**/(/* */oNcliCk=alert() )//%0D%0A%0d%0a//</stYle/</titLe/"
        "</teXtarEa/</scRipt/--!>\\x3csVg/<sVg/oNloAd=alert()//>\\x3e",
    ],
    "Fuzzing/LFI/LFI-Jhaddix.txt": ["../../../../etc/passwd", "..%2f..%2f..%2fetc%2fpasswd",
                                    "%2e%2e/%2e%2e/etc/passwd", "....//....//etc/passwd", "..\\..\\windows\\win.ini"],
    "Fuzzing/curl-protocols.txt": ["http", "file", "ftp", "gopher", "dict", "ldap", "data", "javascript"],
    "Fuzzing/big-list-of-naughty-strings.txt": ["", "undefined", "NaN", "-1", "1e309", "０１２", "١٢٣",
                                                "‮", "%00", "${7*7}", "{{7*7}}", "' OR 1=1 --"],
    "Fuzzing/numeric-fields-only.txt": ["inf", "Infinity", "-Infinity", "NaN", "9223372036854775808",
                                        "1.79769313486e+308", "-9223372036854775809", "0x481b49d0f8d5a3e7f8"],
    "Fuzzing/XXE-Fuzzing.txt": [
        '<?xml version="1.0"?><!DOCTYPE foo [<!ELEMENT foo ANY ><!ENTITY xxe SYSTEM "file:///etc/passwd" >]><foo>&xxe;</foo>',
        '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">'
        '<!ENTITY lol3 "&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;">]><lolz>&lol3;</lolz>',
    ],
}
ALLOWED_TAGS = {"html", "head", "meta", "title", "style", "body", "main", "h1", "h2", "h3", "h4", "h5", "h6",
                "p", "br", "ul", "li", "section", "div", "table", "thead", "tbody", "tr", "th", "td"}
ALLOWED_ATTRS = {"lang", "charset", "name", "content", "role", "id", "class", "scope"}


def corpus(path: str, limit: int | None = None) -> list[str]:
    root = os.environ.get("SECLISTS_DIR")
    if root and (Path(root) / path).is_file():
        lines = [line for line in (Path(root) / path).read_text(encoding="utf-8", errors="replace").splitlines()
                 if line.strip()]
    elif os.environ.get("SECLISTS_REQUIRED") == "1":
        raise AssertionError(f"SecLists list {path} is missing from SECLISTS_DIR={root!r}")
    else:
        lines = SEEDS[path]
    if limit is not None and len(lines) > limit:
        lines = random.Random(path).sample(lines, limit)
    return lines


class _Markup(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: list[tuple[str, list[tuple[str, str | None]]]] = []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, attrs))

    handle_startendtag = handle_starttag


class HtmlReportInjectionTests(unittest.TestCase):
    """S1."""

    def payloads(self) -> list[str]:
        return (corpus("Fuzzing/XSS/robot-friendly/XSS-Jhaddix.txt") + corpus("Fuzzing/XSS/Polyglots/XSS-Polyglots.txt")
                + corpus("Fuzzing/big-list-of-naughty-strings.txt", 300))

    def assert_inert(self, html: str, payload: str) -> None:
        parser = _Markup()
        parser.feed(html)
        for tag, attrs in parser.tags:
            self.assertIn(tag, ALLOWED_TAGS, f"payload {payload!r} produced <{tag}>")
            for name, value in attrs:
                self.assertIn(name, ALLOWED_ATTRS, f"payload {payload!r} produced attribute {name}={value!r}")

    def test_payloads_in_every_text_slot_stay_text(self):
        for payload in self.payloads():
            cell = payload.replace("|", "\\|")
            edom = {"root": {"kind": "document", "children": [
                {"kind": "title", "id": payload, "text": payload},
                {"kind": "heading2", "id": payload, "text": payload, "metadata": {"level": 2}},
                {"kind": "paragraph", "id": payload, "text": f"{payload}\nsecond {payload}"},
                {"kind": "paragraph", "id": "list", "text": f"- {payload}\n- {payload}"},
                {"kind": "paragraph", "id": "table", "text": f"| Candidate | Votes |\n|---|---:|\n| {cell} | 12 |"},
            ]}}
            with self.subTest(payload=payload):
                self.assert_inert(edom_to_html(edom, title=payload), payload)


class UrlAllowlistTests(unittest.TestCase):
    """S2."""

    def candidates(self) -> list[str]:
        hosts = sorted(http.ALLOWED_HOSTS)
        lfi = corpus("Fuzzing/LFI/LFI-Jhaddix.txt", 400)
        naughty = corpus("Fuzzing/big-list-of-naughty-strings.txt", 200)
        urls = []
        for scheme in corpus("Fuzzing/curl-protocols.txt"):
            urls.append(f"{scheme.strip()}://{hosts[0]}/results")
        for payload in lfi + naughty:
            urls += [f"https://{hosts[0]}/{payload}", f"https://{payload}", f"https://{hosts[0]}@{payload}/",
                     f"https://{payload}.{hosts[0]}.example/", f"https://{hosts[0]}{payload}/"]
            urls += [f"{prefix}{payload}" for prefix in http.CAPTURE_PREFIXES[:2]]
        return urls

    def test_only_official_https_urls_are_accepted(self):
        escaped = []
        for url in self.candidates():
            try:
                http.check_url(url)
            except (ElectionReportError, ValueError):
                continue  # refused: the safe outcome
            parts = urllib.parse.urlsplit(url)
            if parts.scheme != "https":
                escaped.append((url, "non-https scheme accepted"))
            elif url.startswith(http.CAPTURE_PREFIXES):
                prefix = next(p for p in http.CAPTURE_PREFIXES if url.startswith(p))
                base = PurePosixPath(urllib.parse.urlsplit(prefix).path)
                decoded = urllib.parse.unquote(urllib.parse.unquote(parts.path)).replace("\\", "/")
                resolved = PurePosixPath(os.path.normpath(decoded))
                if parts.hostname != urllib.parse.urlsplit(prefix).hostname or not resolved.is_relative_to(base):
                    escaped.append((url, "capture-prefix URL resolves outside its prefix"))
            elif parts.hostname not in http.ALLOWED_HOSTS:
                escaped.append((url, f"host {parts.hostname!r} accepted"))
        self.assertEqual(escaped, [], f"{len(escaped)} URL(s) escaped the allowlist; first: {escaped[:5]}")


class NumericFieldTests(unittest.TestCase):
    """S3."""

    def values(self) -> list[str]:
        return corpus("Fuzzing/numeric-fields-only.txt") + corpus("Fuzzing/big-list-of-naughty-strings.txt", 300)

    def check(self, parse, value: str, *, integral: bool) -> str | None:
        try:
            result = parse(value)
        except ElectionReportError:
            return None
        except Exception as exc:  # noqa: BLE001 - any other escape is the finding
            return f"{type(exc).__name__}: {exc}"
        if integral and (not isinstance(result, int) or result < 0):
            return f"returned {result!r}"
        if not integral and (not isinstance(result, float) or not math.isfinite(result)):
            return f"returned non-finite {result!r}"
        return None

    def test_vote_count_parsers_fail_closed(self):
        parsers = {
            "ingest._parse_int": (lambda v: ingest._parse_int(v, "fuzz"), True),
            "ingest._parse_float": (lambda v: ingest._parse_float(v, "fuzz"), False),
            "areas._votes": (lambda v: areas._votes(v, "fuzz"), True),
        }
        problems = []
        for name, (parse, integral) in parsers.items():
            for value in self.values():
                problem = self.check(parse, value, integral=integral)
                if problem:
                    problems.append(f"{name}({value!r}) {problem}")
        self.assertEqual(problems, [], "\n".join(problems[:40]))


def _workbook(shared: str | None = None, workbook: str | None = None, sheet: str | None = None) -> bytes:
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    parts = {
        "[Content_Types].xml": '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>',
        "xl/workbook.xml": workbook or (f'<workbook xmlns="{main}" xmlns:r="{rel}"><sheets>'
                                        '<sheet name="Summary Results" sheetId="1" r:id="rId1"/></sheets></workbook>'),
        "xl/_rels/workbook.xml.rels": ('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                                       f'<Relationship Id="rId1" Type="{rel}/worksheet" Target="worksheets/sheet1.xml"/>'
                                       '</Relationships>'),
        "xl/sharedStrings.xml": shared or f'<sst xmlns="{main}"><si><t>Candidate</t></si></sst>',
        "xl/worksheets/sheet1.xml": sheet or (f'<worksheet xmlns="{main}"><sheetData><row r="1">'
                                              '<c r="A1" t="s"><v>0</v></c></row></sheetData></worksheet>'),
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in parts.items():
            archive.writestr(name, text)
    return buffer.getvalue()


class XlsxXmlTests(unittest.TestCase):
    """S4."""

    def test_xxe_payloads_never_read_local_files(self):
        with tempfile.TemporaryDirectory() as directory:
            canary = Path(directory) / "canary.txt"
            marker = "SECLISTS-CANARY-7f3a"
            canary.write_text(marker, encoding="utf-8")
            problems = []
            for payload in corpus("Fuzzing/XXE-Fuzzing.txt"):
                local = payload.replace("file:///etc/passwd", canary.as_uri()).replace("/etc/passwd", str(canary))
                for slot in ("shared", "workbook", "sheet"):
                    raw = _workbook(**{slot: local})
                    for reader in ("xlsx_worksheets", "iter_xlsx_sheet_rows"):
                        try:
                            if reader == "xlsx_worksheets":
                                text = repr(ingest.xlsx_worksheets(Path("fuzz.xlsx"), raw))
                            else:
                                text = repr(list(ingest.iter_xlsx_sheet_rows(Path("fuzz.xlsx"), raw, "Summary Results")))
                        except ElectionReportError:
                            continue
                        except Exception as exc:  # noqa: BLE001
                            problems.append(f"{reader} [{slot}] {type(exc).__name__}: {str(exc)[:80]} <- {payload[:60]!r}")
                            continue
                        if marker in text:
                            problems.append(f"{reader} [{slot}] read a local file <- {payload[:60]!r}")
            self.assertEqual(problems, [], f"{len(problems)} problem(s):\n" + "\n".join(sorted(set(problems))[:30]))


if __name__ == "__main__":
    unittest.main()
