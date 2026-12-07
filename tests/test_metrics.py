import unittest

from disastersage.metrics import answer_blocks, primary_score, summarize


class MetricTests(unittest.TestCase):
    def test_categorical(self):
        self.assertEqual(primary_score("mcq", "<answer>D: high</answer>", "D: high"), 1)
        self.assertEqual(primary_score("mcq", "<answer>C</answer>", "D: high"), 0)
        self.assertEqual(primary_score("yes_no", "<answer>Yes</answer>", "yes"), 1)

    def test_numeric_tolerance_and_zero(self):
        self.assertEqual(primary_score("numerical", '<answer>{"value":12,"unit":"m"}</answer>', '{"value":10,"unit":"m"}'), 1)
        self.assertEqual(primary_score("numerical", "<answer>12.1</answer>", "10"), 0)
        self.assertEqual(primary_score("numerical", "<answer>0.2</answer>", "0"), 1)
        self.assertEqual(primary_score("numerical", "<answer>0.21</answer>", "0"), 0)

    def test_vectors_and_nonfinite(self):
        self.assertEqual(primary_score("numerical", '<answer>{"b":20,"a":10}</answer>', {"a": 10, "b": 20}), 1)
        self.assertEqual(primary_score("numerical", "<answer>[10,22]</answer>", [10, 20]), 1)
        self.assertEqual(primary_score("numerical", "<answer>[10]</answer>", [10, 20]), 0)
        self.assertEqual(primary_score("numerical", "<answer>NaN</answer>", 10), 0)
        self.assertEqual(primary_score("numerical", "<answer>1e999</answer>", 10), 0)

    def test_strict_never_repairs_trace_numbers(self):
        self.assertEqual(primary_score("numerical", "<trace>answer might be 10</trace>", 10), 0)
        self.assertEqual(primary_score("mcq", "Final answer: B", "B"), 0)
        self.assertEqual(primary_score("mcq", "Final answer: B", "B", "legacy"), 1)
        self.assertEqual(primary_score("mcq", "<answer>B</answer><answer>C</answer>", "B"), 0)
        self.assertEqual(answer_blocks("<ANSWER>B</ANSWER>"), ["B"])

    def test_legacy_numerical_repair_is_explicit(self):
        self.assertEqual(primary_score("numerical", "Result: 10", "10", "legacy"), 1)
        self.assertEqual(primary_score("numerical", "Result: 10", "10", "strict"), 0)

    def test_units_are_not_part_of_historical_primary_metric(self):
        self.assertEqual(primary_score("numerical", '<answer>{"value":10,"unit":"km"}</answer>', {"value": 10, "unit": "m"}), 1)

    def test_macro_is_not_micro(self):
        rows = [{"level": "L1", "disaster": "fire", "primary_score": 1, "prediction": "<answer>A</answer>"} for _ in range(3)]
        rows.append({"level": "L2", "disaster": "flooding", "primary_score": 0, "prediction": ""})
        metrics = summarize(rows)
        self.assertEqual(metrics["by_level"]["avg"], 50)
        self.assertEqual(metrics["micro_avg"], 75)
        self.assertEqual(metrics["by_level"]["scores"][2]["score"], None)
