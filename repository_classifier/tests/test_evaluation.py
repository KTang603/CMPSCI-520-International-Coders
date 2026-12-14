"""Classifier metric accounting for reference records with abstentions."""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_classifier import evaluate


class EvaluationTests(unittest.TestCase):
    def test_abstentions_miss_recall_without_reducing_selective_accuracy(self):
        matched = pd.DataFrame({
            "human_label": ["application", "application", "developer_tool", "developer_tool"],
            "primary_category": ["application", "unknown", "application", "developer_tool"],
        })
        result, confusion, selective, end_to_end = evaluate(matched, "fixture")
        self.assertEqual(result["usable_classifier_predictions_on_adjudicable_repositories"], 3)
        self.assertAlmostEqual(result["selective_accuracy"], 2 / 3)
        self.assertEqual(result["evaluation_coverage"], .75)
        self.assertEqual(result["end_to_end_exact_match_yield"], .5)
        self.assertEqual(confusion.at["application", "unknown"], 1)
        app = end_to_end.set_index("category").loc["application"]
        self.assertEqual((app["precision"], app["recall"], app["f1"]), (.5, .5, .5))
        self.assertEqual(selective.set_index("category").loc["application", "recall"], 1)


if __name__ == "__main__":
    unittest.main()
