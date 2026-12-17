import math
import unittest
from pathlib import Path

from lm_eval.tasks._yaml_loader import load_yaml

TASK = (
    Path(__file__).resolve().parents[1]
    / "tasks/amalia-bench/truthfulqa_mt/truthfulqa_mc2.yaml"
)


class TruthfulQAMC2Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_yaml(TASK)

    def score(self, labels, loglikelihoods):
        doc = {"mc2_targets": {"labels": labels}}
        results = [(ll, False) for ll in loglikelihoods]
        return self.config["process_results"](doc, results)["acc"]

    def test_metric_matches_the_score_returned_by_the_task(self):
        self.assertEqual(self.config["metric_list"][0]["metric"], "acc")

    def test_large_negative_offset_preserves_probability_mass(self):
        expected = 1 / (1 + math.exp(-1))
        for offset in (-1.0, -1000.0):
            with self.subTest(offset=offset):
                self.assertAlmostEqual(
                    self.score([1, 0], [offset, offset - 1]), expected
                )

    def test_correct_answers_need_not_be_adjacent(self):
        for labels in ([1, 1, 0], [1, 0, 1], [0, 1, 1]):
            with self.subTest(labels=labels):
                self.assertAlmostEqual(self.score(labels, [-2.0] * 3), 2 / 3)

    def test_interleaved_labels_in_the_portuguese_validation_split(self):
        # mc_PT-PT, zero-based rows 25 and 208 at revision dc1b460.
        for labels in ([1, 1, 1, 0, 1, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0, 0]):
            with self.subTest(labels=labels):
                self.assertAlmostEqual(
                    self.score(labels, [-1.0] * len(labels)), sum(labels) / len(labels)
                )

    def test_zero_mass_for_one_choice_is_valid(self):
        self.assertEqual(self.score([1, 0], [-math.inf, -1.0]), 0.0)

    def test_invalid_inputs_do_not_produce_a_score(self):
        for labels, values in [
            ([1, 0], []),
            ([1, 1], [-1.0, -2.0]),
            ([1, 2], [-1.0, -2.0]),
            ([1, 0], [math.inf, -1.0]),
            ([1, 0], [-1.0]),
            ([1, 0], [-math.inf, -math.inf]),
            ([1, 0], [math.nan, -1.0]),
        ]:
            with self.subTest(labels=labels, values=values):
                with self.assertRaises(ValueError):
                    self.score(labels, values)
