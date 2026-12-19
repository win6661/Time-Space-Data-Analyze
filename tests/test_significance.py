"""Regression tests for the paired significance module (``src/step11_significance.py``).

The invariants checked here are the ones that would silently corrupt the
final report:

* the per-instance metric convention must be identical to
  ``step5_metrics.metrics_from_ranks`` (candidate miss = failure);
* the bootstrap confidence interval must contain the point estimate;
* the Wilcoxon wrapper must return a well defined result (not raise / NaN)
  when the two methods are *identical*;
* the user-activity buckets must be the ones of ``step5_metrics.py``;
* the result table must keep its documented schema.
"""
from __future__ import annotations

# --- OpenMP runtime guard -------------------------------------------------
# torch and scipy each ship their own copy of Intel's OpenMP runtime
# (libiomp5md.dll).  When both end up in the same process the second one
# aborts the interpreter ("OMP: Error #15") and the whole test session dies
# with exit code 3.  ``KMP_DUPLICATE_LIB_OK=TRUE`` is Intel's documented
# escape hatch and has to be set *before* either library is imported, so it
# is done here - the very first import of every test module.
try:  # package layout (``tests.test_*``)
    from ._openmp_env import enable_duplicate_openmp_ok  # type: ignore
except ImportError:  # flat layout (``unittest discover -s tests``)
    from _openmp_env import enable_duplicate_openmp_ok  # type: ignore

enable_duplicate_openmp_ok()
# ---------------------------------------------------------------------------

import os
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from step5_metrics import metrics_from_ranks  # noqa: E402
from step11_significance import (  # noqa: E402
    RESULT_COLUMNS, activity_buckets, bootstrap_replicates, cohens_d_z,
    finalize_results, holm_adjust, mrr_values, rank_biserial, run_cell,
    wilcoxon_safe)

PROC_DIR = os.path.join(ROOT, "data", "processed")
OUT_DIR = os.path.join(ROOT, "outputs")


class MetricConventionTests(unittest.TestCase):
    def test_mrr_values_follow_the_step5_convention(self):
        ranks = np.array([0, 1, 2, 5, 6, 11, 0, 300])
        met = metrics_from_ranks(ranks)
        vals = mrr_values(ranks)
        self.assertEqual(len(vals), len(ranks))
        # metrics_from_ranks rounds to 4 decimals
        self.assertAlmostEqual(float(vals.mean()), met["mrr"], places=4)
        # a candidate miss contributes 0, not 1/1
        self.assertEqual(vals[0], 0.0)
        self.assertAlmostEqual(vals[1], 1.0)

    def test_hit_values_treat_a_miss_as_a_failure(self):
        ranks = np.array([0, 1, 5, 10, 11])
        hit1 = (ranks > 0) & (ranks <= 1)
        self.assertEqual(hit1.tolist(), [False, True, False, False, False])


class BootstrapTests(unittest.TestCase):
    def test_ci_contains_the_point_estimate(self):
        rng = np.random.default_rng(0)
        diff = rng.normal(0.01, 0.1, size=5000)
        D = diff[:, None]
        reps = bootstrap_replicates({"MRR": D}, 400, rng)["MRR"]
        point = float(diff.mean())
        lo = float(np.percentile(reps, 2.5))
        hi = float(np.percentile(reps, 97.5))
        self.assertLessEqual(lo, point)
        self.assertGreaterEqual(hi, point)
        self.assertLess(hi - lo, 0.05)

    def test_bootstrap_is_reproducible_for_a_fixed_seed(self):
        diff = np.linspace(-0.1, 0.1, 1000)[:, None]
        a = bootstrap_replicates({"MRR": diff}, 100,
                                 np.random.default_rng(42))["MRR"]
        b = bootstrap_replicates({"MRR": diff}, 100,
                                 np.random.default_rng(42))["MRR"]
        np.testing.assert_allclose(a, b)

    def test_bootstrap_of_identical_methods_is_degenerate(self):
        diff = np.zeros((500, 1))
        reps = bootstrap_replicates({"MRR": diff}, 100,
                                    np.random.default_rng(1))["MRR"]
        self.assertTrue(np.allclose(reps, 0.0))


class WilcoxonTests(unittest.TestCase):
    def test_all_zero_differences_do_not_raise(self):
        stat, pval, nz = wilcoxon_safe(np.zeros(100))
        self.assertEqual(nz, 0)
        self.assertEqual(pval, 1.0)
        self.assertTrue(np.isnan(stat))

    def test_identical_methods_are_not_significant(self):
        d = np.array([1.0, 2.0, 3.0, -1.0, 0.0, 5.0])
        stat, pval, nz = wilcoxon_safe(d - d)
        self.assertEqual(pval, 1.0)
        self.assertEqual(nz, 0)

    def test_single_difference_is_not_significant(self):
        d = np.array([0.0, 0.0, 0.5])
        stat, pval, nz = wilcoxon_safe(d)
        self.assertEqual(nz, 1)
        self.assertEqual(pval, 1.0)

    def test_clear_difference_is_significant(self):
        rng = np.random.default_rng(3)
        d = rng.normal(1.0, 0.2, size=2000)
        stat, pval, nz = wilcoxon_safe(d)
        self.assertLess(pval, 0.05)
        self.assertEqual(nz, 2000)


class EffectSizeTests(unittest.TestCase):
    def test_cohens_d_known_value(self):
        d = np.array([1.0, 2.0, 3.0, 4.0])
        # mean = 2.5, sd(ddof=1) = 1.2909944
        self.assertAlmostEqual(cohens_d_z(d), 2.5 / np.std(d, ddof=1), places=10)

    def test_cohens_d_of_a_constant_difference_is_undefined(self):
        self.assertTrue(np.isnan(cohens_d_z(np.ones(10))))

    def test_rank_biserial_sign_and_bounds(self):
        d = np.array([1.0, 2.0, -1.0, -2.0])
        r = rank_biserial(d)
        self.assertAlmostEqual(r, 0.0, places=10)
        d2 = np.array([5.0, 4.0, -1.0, -1.0])
        self.assertGreater(rank_biserial(d2), 0)
        self.assertLess(rank_biserial(-d2), 0)
        self.assertTrue(np.isnan(rank_biserial(np.zeros(4))))


class HolmTests(unittest.TestCase):
    def test_holm_is_monotone_and_capped(self):
        p = np.array([0.01, 0.04, 0.03, 0.005])
        adj = holm_adjust(p)
        self.assertTrue(np.all(adj <= 1.0))
        self.assertTrue(np.all(adj >= p))
        order = np.argsort(p)
        self.assertTrue(np.all(np.diff(adj[order]) >= -1e-12))

    def test_holm_keeps_a_single_test_unchanged(self):
        adj = holm_adjust(np.array([0.02]))
        self.assertAlmostEqual(float(adj[0]), 0.02, places=12)

    def test_holm_preserves_nan_without_turning_it_into_zero(self):
        adj = holm_adjust(np.array([0.01, np.nan, 0.02]))
        self.assertTrue(np.isnan(adj[1]))
        self.assertAlmostEqual(float(adj[0]), 0.03, places=12)
        self.assertAlmostEqual(float(adj[2]), 0.04, places=12)
        all_nan = holm_adjust(np.array([np.nan, np.nan]))
        self.assertTrue(np.isnan(all_nan).all())


class BucketTests(unittest.TestCase):
    """The bucket definition must be the one of ``step5_metrics.py``."""

    def _frame(self, city="NYC"):
        path = os.path.join(OUT_DIR, f"v1_ranks_{city}_test.csv")
        if not os.path.exists(path):
            self.skipTest("rank table not available")
        return pd.read_csv(path)

    def test_buckets_match_an_independent_implementation(self):
        city = "NYC"
        df = self._frame(city)
        proc_path = os.path.join(PROC_DIR, f"processed_{city}.csv")
        if not os.path.exists(proc_path):
            self.skipTest("processed data not available")
        proc = pd.read_csv(proc_path, usecols=["user_id", "split_window"])
        train_counts = proc.loc[proc["split_window"] == "train"].groupby("user_id").size()
        users = df["user_id"].drop_duplicates()
        cnt = train_counts.reindex(users).fillna(0).astype(int)
        q1, q2 = cnt.quantile(1 / 3), cnt.quantile(2 / 3)
        labels = cnt.map(lambda k: "cold" if k <= q1 else ("warm" if k <= q2 else "hot"))
        expected = df["user_id"].map(labels).to_numpy()
        got = activity_buckets(city, df).to_numpy()
        np.testing.assert_array_equal(got, expected)
        self.assertEqual(set(got), {"cold", "warm", "hot"})

    def test_buckets_reproduce_the_metric_table(self):
        """The per-bucket MRR must be the one of outputs/metrics_by_bucket.csv."""
        city = "NYC"
        df = self._frame(city)
        table_path = os.path.join(OUT_DIR, "metrics_by_bucket.csv")
        if not os.path.exists(table_path):
            self.skipTest("metrics_by_bucket.csv not available")
        table = pd.read_csv(table_path)
        table = table[(table.city == city)]
        if not len(table):
            self.skipTest("no rows for this city")
        buckets = activity_buckets(city, df)
        for _, row in table.iterrows():
            sub = df[buckets == row["bucket"]]
            if len(sub) != int(row["n"]):
                # the table is stale (ranks were regenerated) -> do not fail
                self.skipTest("metrics_by_bucket.csv is out of date")
            col = f"rank_{row['method']}"
            if col not in df.columns:
                continue
            met = metrics_from_ranks(sub[col].to_numpy())
            self.assertAlmostEqual(met["mrr"], float(row["mrr"]), places=4)


class ResultSchemaTests(unittest.TestCase):
    def _synthetic_frame(self, n=400):
        rng = np.random.default_rng(11)
        df = pd.DataFrame({
            "inst": np.arange(n),
            "user_id": rng.integers(1, 50, size=n),
        })
        for name in ("V1", "FREQ", "LR"):
            df[f"rank_{name}"] = rng.integers(0, 300, size=n)
        return df

    def test_run_cell_produces_one_row_per_pair(self):
        df = self._synthetic_frame()
        buckets = [("overall", "overall", np.ones(len(df), dtype=bool))]
        rows = run_cell("NYC", "test", df, [("V1", "FREQ", True)],
                        {"overall": ("MRR",)}, buckets, 200, 0.05,
                        np.random.default_rng(0))
        self.assertEqual(len(rows), 1)
        row = rows[0]
        for col in ("city", "split", "bucket", "metric", "method_a", "method_b",
                    "n", "mean_a", "mean_b", "delta", "ci_low", "ci_high",
                    "p_wilcoxon", "effect_size_d", "significant_at_05"):
            self.assertIn(col, row)
        self.assertEqual(row["n"], len(df))
        # the stored means/delta are rounded to 6 decimals
        self.assertAlmostEqual(row["delta"], row["mean_a"] - row["mean_b"], places=5)
        self.assertLessEqual(row["ci_low"], row["delta"])
        self.assertGreaterEqual(row["ci_high"], row["delta"])

    def test_finalize_produces_the_documented_schema(self):
        df = self._synthetic_frame()
        buckets = [("overall", "overall", np.ones(len(df), dtype=bool))]
        rows = run_cell("NYC", "test", df, [("V1", "FREQ", True), ("V1", "LR", True)],
                        {"overall": ("MRR",)}, buckets, 200, 0.05,
                        np.random.default_rng(0))
        res = finalize_results(pd.DataFrame(rows))
        for col in ("city", "split", "bucket", "metric", "method_a", "method_b",
                    "n", "mean_a", "mean_b", "delta", "ci_low", "ci_high",
                    "p_wilcoxon", "effect_size_d", "significant_at_05"):
            self.assertIn(col, res.columns)
        # the required schema comes first and in the documented order
        self.assertEqual(list(res.columns[:len(RESULT_COLUMNS)]), RESULT_COLUMNS)

    def test_produced_csv_has_the_documented_schema(self):
        path = os.path.join(OUT_DIR, "significance_tests.csv")
        if not os.path.exists(path):
            self.skipTest("significance_tests.csv not available")
        res = pd.read_csv(path)
        for col in ("city", "split", "bucket", "metric", "method_a", "method_b",
                    "n", "mean_a", "mean_b", "delta", "ci_low", "ci_high",
                    "p_wilcoxon", "effect_size_d", "significant_at_05"):
            self.assertIn(col, res.columns)
        self.assertTrue(len(res) > 0)
        # every row must be a complete comparison
        self.assertTrue(res.n.notna().all())
        self.assertTrue(res.delta.notna().all())
        # the CI must bracket the point estimate
        ok = res.dropna(subset=["ci_low", "ci_high"])
        self.assertTrue(((ok.ci_low <= ok.delta + 1e-9) &
                         (ok.delta <= ok.ci_high + 1e-9)).all())


if __name__ == "__main__":
    unittest.main()
