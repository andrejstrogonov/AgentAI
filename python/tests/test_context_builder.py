import tempfile
import unittest
from pathlib import Path

from ContextBuilder import ContextBuilder


class ContextBuilderBudgetTests(unittest.TestCase):
    def test_default_budget_is_5000(self):
        self.assertEqual(ContextBuilder().max_file_chars, 5000)

    def test_custom_budget_truncates_file_contents(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "sample.py"
            source.write_text("x=1\n" * 200, encoding="utf-8")
            context = ContextBuilder(max_file_chars=100).build_prompt_context(tmp)
            self.assertEqual(context.count("x=1"), 25)

    def test_zero_budget_removes_file_contents(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "sample.py"
            source.write_text("x=1\n", encoding="utf-8")
            context = ContextBuilder(max_file_chars=0).build_prompt_context(tmp)
            self.assertNotIn("x=1", context)


if __name__ == "__main__":
    unittest.main()
