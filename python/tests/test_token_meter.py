import unittest
from types import SimpleNamespace

from TokenMeter import TokenMeter, usage_number


class TokenMeterTests(unittest.TestCase):
    def test_record_from_dict_usage(self):
        meter = TokenMeter()
        with meter.scenario("sequential"):
            call = meter.record("model_analysis", "m1",
                                {"prompt_tokens": 100, "completion_tokens": 50},
                                duration=1.25)
        self.assertEqual(call.scenario, "sequential")
        self.assertEqual(call.step, "model_analysis")
        self.assertEqual(call.total_tokens, 150)
        self.assertAlmostEqual(call.duration_seconds, 1.25)

    def test_record_from_object_usage(self):
        meter = TokenMeter()
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=20, total_tokens=30)
        meter.record("step", "m", usage)
        self.assertEqual(meter.calls[0].total_tokens, 30)

    def test_record_none_usage_with_explicit_counts(self):
        meter = TokenMeter()
        meter.record("step", "m", None, prompt_tokens=5, completion_tokens=7)
        self.assertEqual(meter.calls[0].total_tokens, 12)

    def test_error_status_recorded(self):
        meter = TokenMeter()
        meter.record("step", "m", None, status="error:Timeout")
        self.assertEqual(meter.calls[0].status, "error:Timeout")
        self.assertEqual(meter.calls[0].total_tokens, 0)

    def test_by_scenario_and_model(self):
        meter = TokenMeter()
        with meter.scenario("sequential"):
            meter.record("step", "m1", {"prompt_tokens": 100, "completion_tokens": 100})
            meter.record("step", "m2", {"prompt_tokens": 50, "completion_tokens": 50})
        with meter.scenario("parallel"):
            meter.record("step", "m1", {"prompt_tokens": 1, "completion_tokens": 1})
        by = meter.by_scenario()
        self.assertEqual(by["sequential"]["calls"], 2)
        self.assertEqual(by["sequential"]["total_tokens"], 300)
        self.assertEqual(by["sequential"]["by_model"]["m1"]["total_tokens"], 200)
        self.assertEqual(by["parallel"]["total_tokens"], 2)
        report = meter.report()
        self.assertEqual(report["total_tokens"], 302)
        self.assertEqual(len(report["calls"]), 3)

    def test_nested_scenarios_innermost_wins(self):
        meter = TokenMeter()
        with meter.scenario("outer"):
            with meter.scenario("inner"):
                meter.record("s", "m", {"prompt_tokens": 1, "completion_tokens": 1})
        self.assertEqual(meter.calls[0].scenario, "inner")
        self.assertEqual(meter.active_scenario, "unspecified")

    def test_to_text_lists_scenarios(self):
        meter = TokenMeter()
        with meter.scenario("sequential"):
            meter.record("s", "m", {"prompt_tokens": 1, "completion_tokens": 1})
        text = meter.to_text()
        self.assertIn("sequential", text)
        self.assertIn("TOTAL", text)
        self.assertIn("m", text)

    def test_empty_meter(self):
        meter = TokenMeter()
        self.assertIn("(no LLM calls recorded)", meter.to_text())
        self.assertEqual(meter.report()["scenarios"], {})

    def test_usage_number_is_defensive(self):
        self.assertEqual(usage_number(None, "prompt_tokens"), 0)
        self.assertEqual(usage_number(SimpleNamespace(prompt_tokens="x"), "prompt_tokens"), 0)
        self.assertEqual(usage_number({"prompt_tokens": True}, "prompt_tokens"), 0)
        self.assertEqual(usage_number({"prompt_tokens": 3}, "prompt_tokens"), 3)
        self.assertEqual(usage_number(SimpleNamespace(completion_tokens=4.9), "completion_tokens"), 4)


if __name__ == "__main__":
    unittest.main()
