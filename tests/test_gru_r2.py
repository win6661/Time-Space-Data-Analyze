"""Unit tests for the R2 sequence route 2 (GRU + cold-venue fallback fusion).

Everything here is lightweight: no model is trained, no real split is scored
and no file inside ``outputs/`` is touched.  The fixtures are synthetic.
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

import ast
import inspect
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import step8_seq2 as S8  # noqa: E402
import step7_gru as S7  # noqa: E402
import method_registry as MR  # noqa: E402
from poi_common import epoch_s, haversine_km  # noqa: E402


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _synthetic_prior(mu_pop: float = 0.0, sd_pop: float = 1.0) -> "S8.FallbackPrior":
    """A tiny city: 5 venues, 4 cumulative days, 2 cold venues."""
    lat = np.array([40.00, 40.01, 40.02, 40.03, 40.05])
    lon = np.array([-74.00, -74.01, -74.02, -74.03, -74.05])
    cat = np.array([0, 1, 0, 2, 1])
    # cum_day[d] holds the check-ins that happened *strictly before* day d
    cum_day = np.array([[0, 0, 0, 0, 0],
                        [1, 2, 0, 3, 0],
                        [5, 2, 4, 3, 1],
                        [9, 6, 4, 7, 2]], dtype=np.int32)
    cold = np.array([False, True, False, True, False])
    return S8.FallbackPrior(lat, lon, cat, cum_day, day0=1_000_000, n_days=3,
                            cold_mask=cold, mu_pop=mu_pop, sd_pop=sd_pop,
                            city="SYN")


def _code_without_docstrings(obj) -> str:
    """The source of ``obj`` with every docstring removed.

    The docstrings of this module *mention* ``tbin`` (to state that it is not
    used), so the "the code never mentions tbin" assertions have to look at
    the code only.
    """
    tree = ast.parse(inspect.getsource(obj))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            body = getattr(node, "body", [])
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                body.pop(0)
    return ast.unparse(tree)


def _split_csv(tmp: str, rows: list) -> str:
    path = os.path.join(tmp, "fake.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _row(prediction_time: str, hist: str = "1 2 3") -> dict:
    return dict(user_id=1, hist_sequence=hist, hist_times="100 200 300",
                query_time="2012-11-01T00:00:00Z",
                prediction_time=prediction_time, true_location=4)


# --------------------------------------------------------------------------- #
# 1. the fallback signals
# --------------------------------------------------------------------------- #
class FallbackSignalTests(unittest.TestCase):
    def test_the_fallback_is_the_sum_of_pop_spatial_and_cat(self):
        prior = _synthetic_prior(mu_pop=1.0, sd_pop=2.0)
        day = prior.day_index(np.array([prior.day0 + 2 * 86400]))
        cand = np.array([[0, 1, 2, 3, 4]])
        last = np.array([2])
        fb = prior.scores(day, cand, last, np.array([True]))

        pop = prior.cum_day[2][cand[0]].astype(float)
        z_pop = (np.log1p(pop) - 1.0) / 2.0
        dist = haversine_km(prior.lat[2], prior.lon[2],
                            prior.lat[cand[0]], prior.lon[cand[0]])
        spatial = np.exp(-dist / 1.5)
        cat = (prior.cat[cand[0]] == prior.cat[2]).astype(float)
        expected = z_pop + 1.0 * spatial + 1.0 * cat
        self.assertTrue(np.allclose(fb[0], expected))

    def test_the_popularity_is_read_at_the_query_day(self):
        prior = _synthetic_prior()
        day1 = prior.day_index(np.array([prior.day0 + 1 * 86400]))
        day2 = prior.day_index(np.array([prior.day0 + 2 * 86400]))
        cand = np.arange(5)[None, :]
        pop1 = prior.pop(day1, cand)[0]
        pop2 = prior.pop(day2, cand)[0]
        # cum_day[d] counts the check-ins of the days *before* d
        self.assertTrue(np.array_equal(pop1, prior.cum_day[1].astype(float)))
        self.assertTrue(np.array_equal(pop2, prior.cum_day[2].astype(float)))
        # a later query day never sees fewer check-ins
        self.assertTrue(bool((pop2 >= pop1).all()))

    def test_the_day_index_is_clipped_to_the_observation_window(self):
        prior = _synthetic_prior()
        self.assertEqual(int(prior.day_index(np.array([prior.day0 - 10 * 86400]))[0]), 0)
        self.assertEqual(int(prior.day_index(np.array([prior.day0 + 99 * 86400]))[0]), 3)

    def test_the_category_signal_ignores_the_unknown_category(self):
        prior = _synthetic_prior()
        prior.cat = np.array([-1, 1, -1, 2, 1])
        day = prior.day_index(np.array([prior.day0 + 1 * 86400]))
        cand = np.array([[0, 1, 2, 3, 4]])
        fb = prior.scores(day, cand, np.array([0]), np.array([True]))
        # venue 0 has the unknown category (-1): the category term stays 0
        pop = prior.cum_day[1][cand[0]].astype(float)
        z_pop = (np.log1p(pop) - prior.mu_pop) / prior.sd_pop
        dist = haversine_km(prior.lat[0], prior.lon[0],
                            prior.lat[cand[0]], prior.lon[cand[0]])
        expected = z_pop + np.exp(-dist / 1.5)
        self.assertTrue(np.allclose(fb[0], expected))


# --------------------------------------------------------------------------- #
# 2. causality: prediction_time never enters the fallback
# --------------------------------------------------------------------------- #
class CausalityTests(unittest.TestCase):
    def test_the_fallback_is_identical_when_only_prediction_time_changes(self):
        prior = _synthetic_prior()
        with tempfile.TemporaryDirectory() as tmp:
            path = _split_csv(tmp, [_row("2012-12-01T00:00:00Z"),
                                    _row("2013-06-01T00:00:00Z")])
            data = S7.load_city_split("SYN", "fake", 20, path=path)
        self.assertEqual(len(data["lengths"]), 2)
        q = epoch_s(pd.to_datetime(data["small"]["query_time"], utc=True))
        day = prior.day_index(q)
        cand = np.tile(np.arange(5), (2, 1))
        rows = np.arange(len(data["lengths"]))
        last = data["venues"][rows, np.maximum(data["lengths"] - 1, 0)]
        fb = prior.scores(day, cand, last, data["lengths"] > 0)
        self.assertTrue(np.array_equal(fb[0], fb[1]))

    def test_the_comparison_above_has_teeth(self):
        """Negative control: a different history must change the fallback."""
        prior = _synthetic_prior()
        with tempfile.TemporaryDirectory() as tmp:
            path = _split_csv(tmp, [_row("2012-12-01T00:00:00Z", hist="1 2 3"),
                                    _row("2012-12-01T00:00:00Z", hist="0 1 2")])
            data = S7.load_city_split("SYN", "fake", 20, path=path)
        q = epoch_s(pd.to_datetime(data["small"]["query_time"], utc=True))
        day = prior.day_index(q)
        cand = np.tile(np.arange(5), (2, 1))
        rows = np.arange(len(data["lengths"]))
        last = data["venues"][rows, np.maximum(data["lengths"] - 1, 0)]
        fb = prior.scores(day, cand, last, data["lengths"] > 0)
        self.assertFalse(np.array_equal(fb[0], fb[1]))

    def test_the_fallback_code_never_mentions_the_target_time(self):
        code = _code_without_docstrings(S8.FallbackPrior)
        self.assertNotIn("prediction_time", code)

    def test_the_fallback_code_never_uses_tbin_or_the_feature_vector(self):
        code = _code_without_docstrings(S8.FallbackPrior)
        self.assertNotIn("tbin", code)
        self.assertNotIn("features(", code)
        module = _code_without_docstrings(S8)
        # the 11-dimensional feature vector of V1 (which contains the
        # time-of-day prior) is never built by this route
        self.assertNotIn(".features(", module)
        self.assertNotIn("FEATS", module)


# --------------------------------------------------------------------------- #
# 3. the fusion arithmetic
# --------------------------------------------------------------------------- #
class FusionTests(unittest.TestCase):
    def test_lambda_zero_keeps_the_gru_ranking(self):
        gru = np.array([[0.9, 0.1, 0.2], [0.3, 0.8, 0.1]])
        fb = np.array([[2.0, -1.0, 0.5], [0.0, 3.0, -2.0]])
        fused = S8.fuse_scores(gru, fb, 0.0, "all")
        self.assertTrue(np.allclose(fused, gru))
        tp = np.array([0, 1])
        self.assertTrue(np.array_equal(S7.ranks_from_scores(fused, tp),
                                       S7.ranks_from_scores(gru, tp)))

    def test_the_all_scope_moves_every_candidate(self):
        gru = np.array([[0.9, 0.1, 0.2]])
        fb = np.array([[1.0, 2.0, 3.0]])
        cold = np.array([[True, False, True]])
        fused = S8.fuse_scores(gru, fb, 0.5, "all")
        self.assertTrue(np.allclose(fused, gru + 0.5 * fb))

    def test_the_cold_only_scope_moves_only_the_cold_candidates(self):
        gru = np.array([[0.9, 0.1, 0.2]])
        fb = np.array([[1.0, 2.0, 3.0]])
        cold = np.array([[True, False, True]])
        fused = S8.fuse_scores(gru, fb, 0.5, "cold_only", cold=cold)
        self.assertAlmostEqual(float(fused[0, 0]), 0.9 + 0.5 * 1.0)
        self.assertAlmostEqual(float(fused[0, 1]), 0.1)          # untouched
        self.assertAlmostEqual(float(fused[0, 2]), 0.2 + 0.5 * 3.0)

    def test_the_cold_only_scope_needs_the_cold_mask(self):
        with self.assertRaises(ValueError):
            S8.fuse_scores(np.zeros((1, 2)), np.zeros((1, 2)), 1.0, "cold_only")

    def test_an_unknown_scope_is_rejected(self):
        with self.assertRaises(ValueError):
            S8.fuse_scores(np.zeros((1, 2)), np.zeros((1, 2)), 1.0, "warm")

    def test_the_padded_candidates_keep_the_sentinel(self):
        gru = np.array([[0.9, 0.1, 0.2]])
        fb = np.array([[1.0, 2.0, 3.0]])
        valid = np.array([[True, True, False]])
        fused = S8.fuse_scores(gru, fb, 4.0, "all", valid=valid)
        self.assertEqual(float(fused[0, 2]), -1e9)


# --------------------------------------------------------------------------- #
# 4. ranking conventions
# --------------------------------------------------------------------------- #
class RankTests(unittest.TestCase):
    def test_a_missing_ground_truth_stays_rank_zero_after_the_fusion(self):
        gru = np.array([[0.9, 0.1, 0.2]])
        fb = np.array([[5.0, -5.0, 0.0]])
        fused = S8.fuse_scores(gru, fb, 4.0, "all")
        self.assertEqual(int(S7.ranks_from_scores(fused, np.array([-1]))[0]), 0)

    def test_the_tie_rule_is_the_one_of_the_gru_scorer(self):
        gru = np.array([[0.5, 0.5, 0.1]])
        fb = np.zeros((1, 3))
        fused = S8.fuse_scores(gru, fb, 1.0, "all")
        tp = np.array([0])
        self.assertEqual(int(S7.ranks_from_scores(fused, tp)[0]),
                         int(S7.ranks_from_scores(gru, tp)[0]))
        self.assertEqual(int(S7.ranks_from_scores(fused, tp)[0]), 1)

    def test_the_rank_stays_inside_the_candidate_size(self):
        rng = np.random.default_rng(0)
        gru = rng.random((20, 30))
        fb = rng.random((20, 30))
        tp = rng.integers(0, 30, 20)
        fused = S8.fuse_scores(gru, fb, 1.0, "all")
        ranks = S7.ranks_from_scores(fused, tp)
        self.assertTrue(bool(((ranks >= 1) & (ranks <= 30)).all()))


# --------------------------------------------------------------------------- #
# 5. lambda / scope are selected on val only
# --------------------------------------------------------------------------- #
class SelectionTests(unittest.TestCase):
    def _row(self, lam, scope, mrr, split="val"):
        return dict(lam=lam, scope=scope, val_mrr=mrr, split=split)

    def test_the_selection_maximises_the_val_mrr(self):
        best = S8.select_best([self._row(0.0, "all", 0.17),
                               self._row(0.5, "all", 0.18),
                               self._row(1.0, "all", 0.16)])
        self.assertEqual(float(best["lam"]), 0.5)

    def test_a_tie_prefers_the_smaller_lambda(self):
        best = S8.select_best([self._row(0.25, "all", 0.18),
                               self._row(2.0, "all", 0.18)])
        self.assertEqual(float(best["lam"]), 0.25)

    def test_a_tie_inside_one_lambda_prefers_the_all_scope(self):
        best = S8.select_best([self._row(0.5, "all", 0.18),
                               self._row(0.5, "cold_only", 0.18)])
        self.assertEqual(str(best["scope"]), "all")

    def test_a_test_row_is_rejected(self):
        with self.assertRaises(ValueError):
            S8.select_best([self._row(0.5, "all", 0.18, split="test")])

    def test_a_row_without_a_split_marker_is_rejected(self):
        with self.assertRaises(ValueError):
            S8.select_best([dict(lam=0.5, scope="all", val_mrr=0.18)])

    def test_the_grid_contains_lambda_zero_and_both_scopes(self):
        combos = S8.combo_list()
        self.assertIn((0.0, "all"), combos)
        self.assertIn((0.0, "cold_only"), combos)
        self.assertEqual(len(combos), len(S8.LAMBDAS) * len(S8.SCOPES))
        # ordered by ascending lambda
        self.assertEqual([c[0] for c in combos], sorted(c[0] for c in combos))


# --------------------------------------------------------------------------- #
# 6. the method registry
# --------------------------------------------------------------------------- #
class RegistryTests(unittest.TestCase):
    def test_seq2_is_registered(self):
        self.assertIn("SEQ2", MR.METHODS)
        self.assertEqual(MR.METHODS[:len(MR.BASE_METHODS)], MR.BASE_METHODS)

    def test_the_side_file_name_of_the_new_method_is_accepted(self):
        m = MR._SIDE_FILE_RE.match("v1_ranks_seq2_NYC_val.csv")
        self.assertIsNotNone(m)
        self.assertEqual(m.group("method"), "seq2")
        self.assertEqual(m.group("city"), "NYC")
        self.assertEqual(m.group("split"), "val")

    def test_a_method_name_with_an_underscore_is_rejected(self):
        self.assertIsNone(MR._SIDE_FILE_RE.match("v1_ranks_seq_2_NYC_val.csv"))
        self.assertIsNone(MR._SIDE_FILE_RE.match("v1_ranks_seq2_NYC_val_extra.csv"))


# --------------------------------------------------------------------------- #
# 7. the merge into the main rank table
# --------------------------------------------------------------------------- #
class MergeTests(unittest.TestCase):
    def _main(self, tmp, n=4):
        df = pd.DataFrame(dict(city="NYC", inst=list(range(n)),
                               user_id=list(range(100, 100 + n)),
                               rank_V1=list(range(1, n + 1)),
                               top10=["a"] * n))
        df.to_csv(os.path.join(tmp, "v1_ranks_NYC_val.csv"), index=False)
        return df

    def test_the_merge_appends_one_column_and_keeps_the_others(self):
        with tempfile.TemporaryDirectory() as tmp:
            before = self._main(tmp)
            ranks = np.array([4, 3, 2, 1])
            S8.merge_rank_into_main("NYC", "val", ranks, method="SEQ2",
                                    out_dir=tmp)
            after = pd.read_csv(os.path.join(tmp, "v1_ranks_NYC_val.csv"))
            self.assertEqual(list(after.columns),
                             list(before.columns) + ["rank_SEQ2"])
            for c in before.columns:
                self.assertTrue(np.array_equal(after[c].to_numpy(),
                                               before[c].to_numpy()))
            self.assertTrue(np.array_equal(after["rank_SEQ2"].to_numpy(), ranks))

    def test_the_merge_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._main(tmp)
            ranks = np.array([4, 3, 2, 1])
            S8.merge_rank_into_main("NYC", "val", ranks, method="SEQ2",
                                    out_dir=tmp)
            S8.merge_rank_into_main("NYC", "val", ranks, method="SEQ2",
                                    out_dir=tmp)
            after = pd.read_csv(os.path.join(tmp, "v1_ranks_NYC_val.csv"))
            self.assertEqual(list(after.columns).count("rank_SEQ2"), 1)
            self.assertTrue(np.array_equal(after["rank_SEQ2"].to_numpy(), ranks))

    def test_the_merge_rejects_a_wrong_number_of_ranks(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._main(tmp)
            with self.assertRaises(ValueError):
                S8.merge_rank_into_main("NYC", "val", np.zeros(3), method="SEQ2",
                                        out_dir=tmp)


# --------------------------------------------------------------------------- #
# 8. the cold / warm breakdown
# --------------------------------------------------------------------------- #
class BreakdownTests(unittest.TestCase):
    def _fixture(self):
        frame = pd.DataFrame(dict(inst=[0, 1, 2, 3],
                                  rank_V1=[1, 0, 2, 3],
                                  rank_SEQ2=[2, 0, 1, 3]))
        cand = np.array([7, 8, 9, 10], dtype=np.int64)
        ptr = np.arange(0, 5, dtype=np.int64)
        pack = dict(cand=cand, ptr=ptr, true=np.array([7, 8, 9, 10]),
                    lens=np.diff(ptr), inst=np.arange(4))
        return frame, pack

    def test_the_breakdown_has_the_split_column_and_both_venue_groups(self):
        frame, pack = self._fixture()
        rows = S8.breakdown_rows_for("NYC", "val", frame, pack, {7, 9},
                                     ["V1", "SEQ2"])
        df = pd.DataFrame(rows)
        self.assertIn("split", df.columns)
        self.assertEqual(set(df["split"]), {"val"})
        self.assertEqual(set(df["venue_group"]), {"venue_cold", "venue_warm"})
        self.assertEqual(set(df["bucket_kind"]), {"venue_freshness"})
        self.assertEqual(set(df["method"]), {"V1", "SEQ2"})

    def test_the_cold_bucket_holds_the_untrained_venues(self):
        frame, pack = self._fixture()
        rows = S8.breakdown_rows_for("NYC", "test", frame, pack, {7, 9},
                                     ["V1", "SEQ2"])
        df = pd.DataFrame(rows)
        cold = df[(df["venue_group"] == "venue_cold") & (df["method"] == "V1")]
        warm = df[(df["venue_group"] == "venue_warm") & (df["method"] == "V1")]
        self.assertEqual(int(cold.iloc[0]["n"]), 2)          # venues 8 and 10
        self.assertEqual(int(cold.iloc[0]["n_candidate_hit"]), 2)
        self.assertEqual(int(warm.iloc[0]["n"]), 2)          # venues 7 and 9
        # the ground truth of instance 1 is not in the candidate set -> rank 0
        # counts as a failure (all-instance denominator)
        self.assertAlmostEqual(float(cold.iloc[0]["recall@5"]), 0.5)
        self.assertAlmostEqual(float(cold.iloc[0]["mrr"]), 0.1667, places=4)


# --------------------------------------------------------------------------- #
# 9. the real cumulative day table (skipped when the data is absent)
# --------------------------------------------------------------------------- #
class RealDataTests(unittest.TestCase):
    def test_the_real_cum_day_excludes_the_query_day(self):
        path = os.path.join(ROOT, "data", "processed", "processed_NYC.csv")
        if not os.path.exists(path):
            self.skipTest("processed data missing")
        from step4_methods import CityData
        cd = CityData("NYC")
        proc = pd.read_csv(path, usecols=["timestamp", "venue_index"])
        ts = epoch_s(pd.to_datetime(proc["timestamp"], utc=True))
        venues = proc["venue_index"].to_numpy(np.int64)
        day = ((ts - cd.day0) // 86400).astype(np.int64)
        for d in (5, 40, 120):
            if d >= cd.n_days:
                continue
            before = np.zeros(cd.V, dtype=np.int64)
            sel = day < d
            np.add.at(before, venues[sel], 1)
            self.assertTrue(np.array_equal(before, cd.cum_day[d].astype(np.int64)),
                            f"cum_day[{d}] does not match the check-ins "
                            "strictly before that day")


if __name__ == "__main__":
    unittest.main()
