# SPDX-FileCopyrightText: 2026 Donovan Worrell
#
# SPDX-License-Identifier: Apache-2.0
# Catalyst-File-ID: urn:uuid:2c173bf6-28a5-48f0-a99d-085a921988d6

"""The pinned SecLists corpus is fetched only at its pins and refused when altered."""

import hashlib
import tempfile
import unittest
from pathlib import Path

from scripts.ci import seclists
from tests.ci.seclists_support import fake_corpus, real_corpus


class ManifestTests(unittest.TestCase):
    def test_repository_manifest_is_pinned(self):
        manifest = seclists.load_manifest()
        self.assertRegex(manifest.commit, r"^[0-9a-f]{40}$")
        self.assertEqual(manifest.raw_base, "https://raw.githubusercontent.com/danielmiessler/SecLists")
        for entry in manifest.lists:
            self.assertRegex(entry.sha256, r"^[0-9a-f]{64}$")
            self.assertTrue(entry.checks, f"{entry.path} names no check")

    def test_unsafe_paths_are_refused(self):
        for path in ("../etc/passwd", "/etc/passwd", "Fuzzing/../../x", "a\\b", "a/./b", "", "x\x00y"):
            with self.subTest(path=path), self.assertRaises(seclists.CorpusError):
                seclists._safe_relative(path)

    def test_branch_or_foreign_host_is_refused(self):
        body = ('[source]\ncommit = "{c}"\nraw_base = "{b}"\n[[lists]]\nuse = "x"\npath = "a.txt"\n'
                'sha256 = "' + "0" * 64 + '"\nchecks = ["t"]\n')
        for commit, base in (("master", seclists._ALLOWED_RAW_BASE), ("a" * 40, "https://example.com/SecLists")):
            with self.subTest(commit=commit, base=base), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "m.toml"
                path.write_text(body.format(c=commit, b=base), encoding="utf-8")
                with self.assertRaises(seclists.CorpusError):
                    seclists.load_manifest(path)


class FetchTests(unittest.TestCase):
    def test_digest_mismatch_is_indeterminate_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = fake_corpus(Path(directory) / "src")
            dest = Path(directory) / "dest"
            with self.assertRaises(seclists.CorpusError):
                seclists.fetch(manifest, dest, download=lambda url: b"tampered\n")
            self.assertFalse(any(dest.rglob("*.txt")))

    def test_fetch_requests_only_the_pinned_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "src"
            manifest = fake_corpus(source)
            urls = []

            def download(url):
                urls.append(url)
                return (source / url.split(f"/{manifest.commit}/", 1)[1]).read_bytes()

            seclists.fetch(manifest, Path(directory) / "dest", download=download)
            self.assertEqual(len(urls), len(manifest.lists))
            self.assertTrue(all(u.startswith(f"{seclists._ALLOWED_RAW_BASE}/{manifest.commit}/") for u in urls))

    def test_tampered_cache_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = fake_corpus(root)
            self.assertEqual(seclists.verify(manifest, root), ([], []))
            (root / manifest.lists[0].path).write_text("swapped\n", encoding="utf-8")
            self.assertEqual(seclists.verify(manifest, root)[1], [manifest.lists[0].path])
            with self.assertRaises(seclists.CorpusError):
                seclists.read_list(manifest.lists[0].use, dest=root, manifest=manifest)

    def test_comment_lines_are_kept_only_on_request(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = fake_corpus(Path(directory))
            plain = seclists.read_list("db-backups", dest=Path(directory), manifest=manifest)
            raw = seclists.read_list("db-backups", dest=Path(directory), manifest=manifest, keep_comments=True)
            self.assertNotIn("## comment", plain)
            self.assertIn("## comment", raw)


class RealCorpusTests(unittest.TestCase):
    def test_fetched_corpus_matches_every_pin(self):
        directory = real_corpus(self)
        manifest = seclists.load_manifest()
        for entry in manifest.lists:
            data = (directory / entry.path).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), entry.sha256, entry.path)


if __name__ == "__main__":
    unittest.main()
