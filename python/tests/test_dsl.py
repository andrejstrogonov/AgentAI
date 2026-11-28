import re
import unittest

from dsl import DslError, QualityDsl, parse
from dsl import DEFAULT_DSL
from QualityEngine import QualityEngine


def legacy_candidates(project_data: str, results):
    """The pre-DSL hardcoded rules, kept as a behavioral reference."""
    text = "\n".join(str(item.get("response") or "") for item in results)
    candidates = [
        line.strip(" -*") for line in text.splitlines()
        if len(line.strip(" -*")) >= 25
        and re.search(r"test|fix|error|exception|bug|recommend", line, re.I)
    ]
    if "try:" in project_data or "except" in project_data:
        candidates.append("Add tests for exception paths and verify error messages remain actionable.")
    if "async def" in project_data or "asyncio" in project_data:
        candidates.append("Test async cancellation, timeout, and failure propagation explicitly.")
    if "if " in project_data:
        candidates.append("Cover both branches of each conditional with boundary-value tests.")
    return candidates


def legacy_fitness(candidate: str) -> float:
    score = 0.0
    score += min(len(candidate), 140) / 140
    score += 0.35 if re.search(r"test|tests", candidate, re.I) else 0
    score += 0.25 if re.search(r"error|exception|boundary|async", candidate, re.I) else 0
    return round(score, 4)


class DslParseTests(unittest.TestCase):
    def test_default_parses(self):
        dsl = QualityDsl.from_text(DEFAULT_DSL)
        self.assertEqual([r.rule_id for r in dsl.rules],
                         ["exception_paths", "async_paths", "conditionals"])
        self.assertEqual(dsl.mine.min_length, 25)
        self.assertEqual(dsl.mine.strip_chars, " -*")
        self.assertEqual(dsl.fitness_spec.base_cap, 140)
        self.assertEqual(len(dsl.fitness_spec.bonuses), 2)
        self.assertEqual(dsl.thresholds["cyclomatic"], {"warn": 10.0, "crit": 20.0})
        self.assertEqual(dsl.thresholds["mi"],
                         {"warn_below": 60.0, "crit_below": 30.0})

    def test_load_from_file(self):
        dsl = QualityDsl.load()
        self.assertTrue(dsl.rules)
        self.assertIn("mi", dsl.thresholds)
        self.assertEqual(dsl.source.split("/")[-1].split("\\")[-1], "rules.dsl")

    def test_malformed_input(self):
        with self.assertRaises(DslError):
            parse("frobnicate\n    when regex 'x'", source="t")
        with self.assertRaises(DslError):
            parse("rule broken\n    when regex 'x'", source="t")
        with self.assertRaises(DslError):
            parse("rule ok\n    when contains_all\n    then recommend 'x'", source="t")
        with self.assertRaises(DslError):
            parse("rule ok\n    when regex '['\n    then recommend 'x'", source="t")


class DslBehaviorTests(unittest.TestCase):
    def setUp(self):
        self.dsl = QualityDsl.from_text(DEFAULT_DSL)
        self.project = (
            "import asyncio\n"
            "def handler(value):\n"
            "    try:\n"
            "        return value / 2\n"
            "    except ZeroDivisionError:\n"
            "        return 0\n"
            "    if value > 0:\n"
            "        return 1\n"
        )
        self.results = [
            {"response": (
                "Issues found:\n"
                "- Fix the error handling in the async path with proper tests\n"
                "short\n"
                "  * Add boundary tests for exception branches and edge cases"
            )},
        ]

    def test_candidates_match_legacy_rules(self):
        expected = legacy_candidates(self.project, self.results)
        actual = self.dsl.recommendation_candidates(self.project, self.results)
        self.assertEqual(actual, expected)
        self.assertEqual(len(actual), 5)
        self.assertEqual(actual[0], "Fix the error handling in the async path with proper tests")
        self.assertEqual(actual[1], "Add boundary tests for exception branches and edge cases")
        self.assertEqual(actual[2], "Add tests for exception paths and verify error messages remain actionable.")
        self.assertEqual(actual[3], "Test async cancellation, timeout, and failure propagation explicitly.")
        self.assertEqual(actual[4], "Cover both branches of each conditional with boundary-value tests.")

    def test_candidates_without_llm_output(self):
        expected = legacy_candidates(self.project, [])
        self.assertEqual(self.dsl.recommendation_candidates(self.project, []), expected)

    def test_fitness_matches_legacy(self):
        samples = [
            "Add focused tests around error handling and boundary conditions.",
            "Short",
            "Use asyncio cancellation with timeout and failure tests everywhere.",
        ]
        for sample in samples:
            self.assertEqual(self.dsl.fitness(sample), legacy_fitness(sample))

    def test_qualityEngine_uses_dsl(self):
        engine = QualityEngine()
        self.assertIsInstance(engine.dsl, QualityDsl)
        result = engine.genetic_improvement(self.project, self.results)
        self.assertEqual(result["status"], "success")
        self.assertTrue(result["recommendations"])
        self.assertEqual(len(result["generations"]), 3)
        self.assertEqual(result["fitness"], engine.dsl.fitness(result["best_solution"]))


if __name__ == "__main__":
    unittest.main()
