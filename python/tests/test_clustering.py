"""Tests for the multi-criteria fuzzy clustering engine (algorithm 2)."""

import unittest
from pathlib import Path

from ClusteringEngine import METRIC_NAMES, ClusteringEngine, fcm, minmax_normalize

HERE = Path(__file__).resolve().parent
PYTHON_DIR = HERE.parent


class TestFcm(unittest.TestCase):
    def setUp(self):
        # three loose 2D groups
        self.X = [
            [0.0, 0.0], [0.1, 0.2], [0.2, 0.0],
            [5.0, 5.0], [5.2, 4.9], [4.8, 5.3],
            [9.0, 0.5], [9.4, 0.2], [8.9, 0.8],
        ]

    def test_shape_and_row_sums(self):
        mu, centers, iters = fcm(self.X, c=3, m=2.0, seed=7)
        self.assertEqual(len(mu), 9)
        self.assertTrue(all(len(row) == 3 for row in mu))
        self.assertEqual(len(centers), 3)
        self.assertGreater(iters, 0)
        for row in mu:
            self.assertAlmostEqual(sum(row), 1.0, places=9)

    def test_memberships_in_unit_interval(self):
        mu, _, _ = fcm(self.X, c=3, m=2.0, seed=7)
        for row in mu:
            for value in row:
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)

    def test_soft_membership_multi_cluster(self):
        # distinct points and m > 1: every membership is strictly positive,
        # i.e. every point belongs to all clusters with different degrees
        mu, _, _ = fcm(self.X, c=3, m=2.0, seed=7)
        for row in mu:
            self.assertTrue(all(v > 0.0 for v in row))

    def test_determinism_same_seed(self):
        mu1, c1, _ = fcm(self.X, c=3, m=2.0, seed=7)
        mu2, c2, _ = fcm(self.X, c=3, m=2.0, seed=7)
        self.assertEqual(mu1, mu2)
        self.assertEqual(c1, c2)

    def test_different_seed_changes_assignment(self):
        mu1, _, _ = fcm(self.X, c=3, m=2.0, seed=7)
        mu2, _, _ = fcm(self.X, c=3, m=2.0, seed=42)
        self.assertNotEqual(mu1, mu2)

    def test_fuzziness_must_exceed_one(self):
        with self.assertRaises(ValueError):
            fcm(self.X, c=3, m=1.0, seed=7)

    def test_each_point_has_significant_membership(self):
        mu, _, _ = fcm(self.X, c=3, m=2.0, seed=7)
        for row in mu:
            self.assertTrue(any(v >= 1 / 3 for v in row))


class TestNormalization(unittest.TestCase):
    def test_bounds_and_constant_metric(self):
        norm = minmax_normalize([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
        for row in norm:
            for value in row:
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)
        self.assertAlmostEqual(norm[0][0], 0.0)
        self.assertAlmostEqual(norm[2][0], 1.0)
        self.assertAlmostEqual(norm[1][1], 0.5)  # constant metric -> 0.5


class TestClusteringEngineRun(unittest.TestCase):
    def test_project_run_deterministic_and_multi_cluster(self):
        # LLM-free run on the project itself: metrics -> FCM, twice, same seed.
        engine = ClusteringEngine(c=3, m=2.0, seed=7)
        result1 = engine.run(str(PYTHON_DIR))
        result2 = engine.run(str(PYTHON_DIR))
        self.assertFalse(result1["llm_used"])
        self.assertGreater(result1["n_units"], 100)
        self.assertEqual(result1["units"], result2["units"])
        self.assertEqual(result1["centers"], result2["centers"])
        self.assertEqual(result1["params"]["iters"], result2["params"]["iters"])

        for unit in result1["units"]:
            for name in METRIC_NAMES:
                self.assertGreaterEqual(unit["metrics"][name], 0)
            self.assertGreaterEqual(unit["metrics"]["complexity"], 1)
            self.assertGreater(unit["metrics"]["loc"], 0)
            self.assertAlmostEqual(sum(unit["membership"]), 1.0, places=2)
            self.assertTrue(any(v >= 1 / 3 for v in unit["membership"]))

        # soft partition: some unit carries several significant memberships
        self.assertGreater(result1["multi_cluster_units"], 0)


if __name__ == "__main__":
    unittest.main()
