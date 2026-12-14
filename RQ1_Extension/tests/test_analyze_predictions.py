"""Regression tests for the all-repository reference and paired deletions."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_predictions import CATEGORIES, metrics, wilson


class CategoryReuseTests(unittest.TestCase):
    def test_cross_category_partner_and_unknown_are_kept(self):
        placements = pd.DataFrame(
            [("shared", "a", 3), ("private", "a", 1), ("shared", "b", 1),
             ("shared", "c", 1), ("unique", "d", 1)],
            columns=["file_sha", "repo_full_name", "files_in_repository"],
        )
        labels = {"a": "application", "b": "unknown", "c": "developer_tool", "d": "application"}
        table, replicates = metrics(placements, labels)
        stats = table.set_index("category")
        self.assertEqual(stats.loc["ALL", ["files", "unique_hashes", "shared_hashes"]].tolist(), [7, 3, 1])
        self.assertEqual(stats.loc["application", "within_category_shared_hashes"], 0)
        self.assertAlmostEqual(stats.loc["application", "reuse_rate"], 1 / 3)
        self.assertEqual(stats.loc["unknown", "reuse_rate"], 1)
        self.assertTrue(np.isnan(stats.loc["unknown", "reuse_ci_low"]))
        for i, repo in enumerate(labels):
            reduced, _ = metrics(placements[placements.repo_full_name.ne(repo)],
                                 {r: label for r, label in labels.items() if r != repo})
            np.testing.assert_allclose(replicates[i], reduced.reuse_rate.to_numpy(), equal_nan=True)
        self.assertEqual(stats.index.tolist(), CATEGORIES + ["ALL"])

    def test_wilson_for_zero_count_has_positive_upper_bound(self):
        low, high = wilson(0, 1100)
        self.assertEqual(low, 0)
        self.assertAlmostEqual(high, 0.0034800820262705177)


if __name__ == "__main__":
    unittest.main()
