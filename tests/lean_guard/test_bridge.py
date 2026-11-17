#!/usr/bin/env python3
"""Fast unit tests for the host bridge — no Lean, no subprocess.

These do NOT prove anything about the guard (the guard is Lean, and its proof is
`aion/scripts/check-lean-guard.sh`). They pin the things around it that would
otherwise fail silently: the fixture corpus satisfies the brief's counts, every
fixture is a unit of the documented grammar, and the client refuses a missing
binary instead of returning a made-up verdict.

Run: python3 -m unittest discover -s aion/tests/lean_guard -t aion
"""

import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
AION_DIR = os.path.normpath(os.path.join(HERE, "..", ".."))
FIXTURES = os.path.join(AION_DIR, "fixtures", "klambda")

sys.path.insert(0, AION_DIR)

from aion.shenhost.bridge import (  # noqa: E402
    GuardBinaryMissing,
    GuardBridge,
    compress_unit,
)

MIN_CLEAN = 10
MIN_MUTATING = 15


def fixture_paths(subdir):
    directory = os.path.join(FIXTURES, subdir)
    return sorted(
        os.path.join(directory, name)
        for name in os.listdir(directory)
        if name.endswith(".kl")
    )


class FixtureCorpusTest(unittest.TestCase):
    def test_clean_corpus_meets_the_floor(self):
        self.assertGreaterEqual(len(fixture_paths("clean")), MIN_CLEAN)

    def test_mutating_corpus_meets_the_floor(self):
        self.assertGreaterEqual(len(fixture_paths("mutating")), MIN_MUTATING)

    def test_every_fixture_is_a_unit_of_the_grammar(self):
        for subdir in ("clean", "mutating"):
            for path in fixture_paths(subdir):
                with self.subTest(path=os.path.relpath(path, FIXTURES)):
                    with open(path, "r", encoding="utf-8") as handle:
                        unit = json.load(handle)
                    self.assertIn(unit.get("k"), ("defun", "expr"))
                    self.assertIn("fn", unit)
                    if unit["k"] == "defun":
                        self.assertIsInstance(unit.get("name"), str)

    def test_mutating_fixtures_are_one_class_each(self):
        """The file names are the class list; duplicates mean a class is untested."""
        names = [
            os.path.basename(path)[3:-3]
            for path in fixture_paths("mutating")
        ]
        self.assertEqual(len(names), len(set(names)), "two fixtures share a class name")


class CompressUnitTest(unittest.TestCase):
    def test_pretty_json_becomes_one_line_and_round_trips(self):
        unit = {"k": "expr", "fn": {"k": "prim", "p": "+", "args": [
            {"k": "lit", "lit": {"t": "int", "v": 1}},
            {"k": "lit", "lit": {"t": "int", "v": 2}},
        ]}}
        line = compress_unit(json.dumps(unit, indent=2))
        self.assertNotIn("\n", line)
        self.assertEqual(json.loads(line), unit)

    def test_dict_input_is_accepted(self):
        unit = {"k": "expr", "fn": {"k": "nil"}}
        self.assertEqual(json.loads(compress_unit(unit)), unit)


class FailClosedTest(unittest.TestCase):
    def test_missing_binary_raises_instead_of_answering(self):
        guard = GuardBridge(binary=os.path.join(HERE, "no-such-guard-check"))
        with self.assertRaises(GuardBinaryMissing):
            guard.check_unit({"k": "expr", "fn": {"k": "nil"}})


if __name__ == "__main__":
    unittest.main()
