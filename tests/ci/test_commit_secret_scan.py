# SPDX-FileCopyrightText: 2026 Donovan Worrell
#
# SPDX-License-Identifier: Apache-2.0
# Catalyst-File-ID: urn:uuid:8cf360b3-2a89-4d0d-9097-67c8fd32db5c

"""Positive and negative cases for the SecLists commit scan.

Credential-shaped strings are assembled at run time from fragments, so this
file never contains a complete token for any scanner (including this one and
GitHub push protection) to find.
"""

import datetime as dt
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.ci import commit_secret_scan as scan
from tests.ci.seclists_support import fake_corpus, real_corpus

AWS = "AKIA" + "IOSFODNN7" + "EXAMPLE"                    # AWS's documented example key id
GITHUB = "gh" + "p_" + "A1b2C3d4E5f6G7h8I9j0" * 2          # 40 random-looking characters
KEY_HEADER = "-----BEGIN " + "OPENSSH PRIVATE KEY" + "-----"
HIGH_ENTROPY = "q8Zr" + "T2vLx9" + "Pw4mKd7Ns1Yb"


class RuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._dir = tempfile.TemporaryDirectory()
        root = Path(cls._dir.name)
        cls.rules = scan.Rules(dest=root, manifest=fake_corpus(root))

    @classmethod
    def tearDownClass(cls):
        cls._dir.cleanup()

    def rules_hit(self, line):
        return {f.rule for f in scan.scan_line(self.rules, "f.py", 1, line)}

    def test_tokens_are_found_and_never_echoed(self):
        for line in (f'aws = "{AWS}"', f"export GH={GITHUB}", KEY_HEADER):
            with self.subTest(line=line[:12]):
                findings = scan.scan_line(self.rules, "f.py", 1, line)
                self.assertIn("token", {f.rule for f in findings})
                for finding in findings:
                    self.assertNotIn(line.split("=")[-1].strip('" '), finding.evidence)
                    self.assertNotIn(line.split("=")[-1].strip('" '), scan.summarize("violation", findings, [], "t"))

    def test_weak_credentials_from_the_password_list(self):
        weak = "let" + "me" + "in"
        self.assertIn("weak-credential", self.rules_hit('DB_PASSWORD = "' + weak + '"'))
        self.assertIn("weak-credential", self.rules_hit('{"password": "' + "change" + "me" + '"}'))
        self.assertNotIn("weak-credential", self.rules_hit('label = "' + weak + '"'))

    def test_high_entropy_secret_assignments(self):
        self.assertIn("secret-assignment", self.rules_hit(f'client_secret = "{HIGH_ENTROPY}"'))
        self.assertIn("secret-assignment", self.rules_hit(f"API_TOKEN: '{HIGH_ENTROPY}'"))

    def test_references_and_placeholders_are_not_secrets(self):
        for line in ('client_secret = "${{ secrets.CLIENT_SECRET }}"', 'api_key = os.environ["API_KEY"]',
                     'api_key = "<your key here>"', 'secret = "xxxxxxxxxxxxxxxx"', 'password = "${PASSWORD}"',
                     f'key = "{HIGH_ENTROPY}"', 'secret_use = "variable_time_reference"'):
            with self.subTest(line=line):
                self.assertEqual(self.rules_hit(line), set())

    def test_sensitive_file_names(self):
        for path in (".env", "deploy/id_rsa", "server/.htpasswd", "home/.bash_history", "a/.git/config",
                     "x/.ssh/authorized_keys", "backup/dump.sql", "certs/tls.pem", "keys/release.p12"):
            with self.subTest(path=path):
                self.assertTrue(scan.scan_path(self.rules, path))
        for path in ("README.md", "HEAD", "docs/index.md", ".gitignore", "src/config.py", "crypto_pipeline/crypto_cert.c"):
            with self.subTest(path=path):
                self.assertFalse(scan.scan_path(self.rules, path))


class WaiverTests(unittest.TestCase):
    def write(self, directory, body):
        path = Path(directory) / "allow.toml"
        path.write_text(body, encoding="utf-8")
        return path

    def test_waivers_need_owner_reason_and_future_expiry(self):
        today = dt.date(2026, 12, 3)
        with tempfile.TemporaryDirectory() as directory:
            good = self.write(directory, '[[waivers]]\nrule = "sensitive-file"\npath = "fixtures/*"\n'
                                         'owner = "dlworrell"\nreason = "test fixture"\nexpires = 2027-01-01\n')
            entries, problems = scan.load_allowlist(good, today)
            self.assertEqual((len(entries), problems), (1, []))
            finding = scan.Finding("sensitive-file", "fixtures/.env", 0, ".env", "s")
            self.assertTrue(scan.waived(finding, entries))
            self.assertFalse(scan.waived(scan.Finding("token", "fixtures/.env", 1, "jwt", "s"), entries))
            expired = self.write(directory, '[[waivers]]\nrule = "token"\npath = "*"\nowner = "o"\n'
                                            'reason = "r"\nexpires = 2026-01-01\n')
            entries, problems = scan.load_allowlist(expired, today)
            self.assertEqual(entries, [])
            self.assertEqual([p.rule for p in problems], ["expired-waiver"])
            incomplete = self.write(directory, '[[waivers]]\nrule = "token"\npath = "*"\n')
            self.assertEqual(scan.load_allowlist(incomplete, today)[1][0].rule, "expired-waiver")


class GitRangeTests(unittest.TestCase):
    def git(self, *args):
        subprocess.run(["git", *args], cwd=self.repo, check=True, capture_output=True)

    def test_only_what_the_range_adds_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            self.repo = Path(directory) / "repo"
            self.repo.mkdir()
            corpus = Path(directory) / "corpus"
            rules = scan.Rules(dest=corpus, manifest=fake_corpus(corpus))
            self.git("init", "-q", "-b", "main")
            self.git("config", "user.email", "t@example.invalid")
            self.git("config", "user.name", "t")
            (self.repo / "old.py").write_text(f'aws = "{AWS}"\n', encoding="utf-8")  # pre-existing: not in range
            self.git("add", ".")
            self.git("commit", "-q", "-m", "base")
            base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.repo, capture_output=True, text=True).stdout.strip()
            (self.repo / "old.py").write_text("aws = None\n", encoding="utf-8")           # removal: not reported
            (self.repo / "new.py").write_text('DB_PASSWORD = "' + "hun" + "ter2" + f'"\ntoken = "{GITHUB}"\n', encoding="utf-8")
            (self.repo / ".env").write_text("A=1\n", encoding="utf-8")
            self.git("add", ".")
            self.git("commit", "-q", "-m", f"add config\n\ndebug key {KEY_HEADER}")
            with mock.patch.object(scan, "WORKTREE", self.repo):
                outcome, findings, _ = scan.run(base, "HEAD", False, rules, allowlist=Path(directory) / "none.toml")
            located = {(f.rule, f.path) for f in findings}
            self.assertEqual(outcome, "violation")
            self.assertIn(("weak-credential", "new.py"), located)
            self.assertIn(("token", "new.py"), located)
            self.assertIn(("sensitive-file", ".env"), located)
            self.assertTrue(any(f.rule == "token" and f.path.startswith("commit ") for f in findings))
            self.assertNotIn("old.py", {f.path for f in findings})


class RepositoryBaselineTests(unittest.TestCase):
    def test_tracked_tree_has_no_open_findings(self):
        directory = real_corpus(self)
        outcome, findings, _ = scan.run(None, "HEAD", True, scan.Rules(dest=directory))
        self.assertEqual(outcome, "pass", "\n".join(f"{f.rule} {f.path}:{f.line} {f.detail}" for f in findings))


if __name__ == "__main__":
    unittest.main()
