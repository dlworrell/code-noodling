# SPDX-FileCopyrightText: 2026 Donovan Worrell
#
# SPDX-License-Identifier: Apache-2.0
# Catalyst-File-ID: urn:uuid:5d2dfafe-7491-4d16-8b8f-c5cd039dfe3c

"""Feed SecLists payloads to the repository's CI helpers.

- ``scripts/ci/scope_changed.sh`` receives changed paths from git. Paths are
  attacker-chosen in a pull request, so every SecLists command-injection,
  metacharacter and naughty-string payload that is a legal file name is
  committed and passed to it. The helper must decide correctly and never run
  a payload (a canary file must not appear).
- ``scripts/ci/check_public_runners.py`` must reject every non-hosted
  ``runs-on`` label, including SecLists naughty strings, without crashing.
"""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

from scripts.ci import seclists
from scripts.ci.check_public_runners import validate
from tests.ci.seclists_support import real_corpus, sample

REPO = Path(__file__).resolve().parents[2]
SCOPE_CHANGED = REPO / "scripts" / "ci" / "scope_changed.sh"


def legal_name(payload: str) -> bool:
    return (0 < len(payload.encode()) < 200 and "/" not in payload and "\x00" not in payload
            and payload not in (".", "..") and not payload.startswith("-") and payload.strip() == payload
            and "\n" not in payload and "\r" not in payload)


class ScopeChangedHostilePathTests(unittest.TestCase):
    def setUp(self):
        directory = real_corpus(self)
        self.metachars = seclists.read_list("metacharacters", dest=directory, keep_comments=True)
        injections = seclists.read_list("command-injection", dest=directory, keep_comments=True)
        naughty = seclists.read_list("naughty-strings", dest=directory)
        self.names = sorted({p for p in sample(injections, 150, "scope-changed") + sample(naughty, 150, "naughty")
                             if legal_name(p)})
        # Canary payloads in every metacharacter shape SecLists lists.
        self.canaries = sorted({f"{m}touch CANARY{m}" for m in self.metachars if legal_name(f"{m}touch CANARY{m}")}
                               | {"$(touch CANARY)", "`touch CANARY`", ";touch CANARY;", "|touch CANARY"})

    def git(self, repo, *args):
        return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout

    def test_hostile_file_names_are_data_not_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory) / "repo"
            (repo / "scope").mkdir(parents=True)
            (repo / "other").mkdir()
            self.git(repo, "init", "-q", "-b", "main")
            self.git(repo, "config", "user.email", "t@example.invalid")
            self.git(repo, "config", "user.name", "t")
            (repo / "scope" / "keep").write_text("x\n")
            (repo / "other" / "keep").write_text("x\n")
            self.git(repo, "add", ".")
            self.git(repo, "commit", "-q", "-m", "base")
            base = self.git(repo, "rev-parse", "HEAD").strip()
            written = []
            for name in self.names + self.canaries:
                try:
                    (repo / "scope" / name).write_text("payload\n", encoding="utf-8")
                    written.append(name)
                except OSError:
                    continue  # not representable on this file system
            self.git(repo, "add", "-A")
            self.git(repo, "commit", "-q", "-m", "hostile names")
            self.assertGreater(len(written), 50, "too few SecLists payloads were legal file names")
            env = {**os.environ, "EVENT": "push", "BEFORE": base, "GITHUB_OUTPUT": str(Path(directory) / "out")}

            def decide(*paths):
                Path(env["GITHUB_OUTPUT"]).write_text("")
                subprocess.run(["bash", str(SCOPE_CHANGED), *paths], cwd=repo, env=env, check=True,
                               capture_output=True, text=True, timeout=60)
                return Path(env["GITHUB_OUTPUT"]).read_text().strip()

            self.assertEqual(decide("scope/"), "changed=true")
            self.assertEqual(decide("other/"), "changed=false")
            for name in written[:120]:
                with self.subTest(name=name):
                    self.assertEqual(decide(f"scope/{name}"), "changed=true")
            for root, _dirs, files in os.walk(Path(directory)):
                self.assertNotIn("CANARY", files, f"a payload executed in {root}")


class PublicRunnerHostileLabelTests(unittest.TestCase):
    def test_naughty_runner_labels_are_rejected(self):
        directory = real_corpus(self)
        labels = sample(seclists.read_list("naughty-strings", dest=directory), 250, "runner-labels")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "w.yml"
            for label in labels:
                body = yaml.safe_dump({"on": "push", "jobs": {"j": {"runs-on": label, "steps": [{"run": "true"}]}}})
                path.write_text(body, encoding="utf-8")
                with self.subTest(label=label):
                    errors = validate(path)
                    self.assertTrue(errors, f"{label!r} was accepted as a hosted runner")


if __name__ == "__main__":
    unittest.main()
