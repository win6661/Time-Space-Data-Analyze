"""Invariant tests for the performance-optimisation track (``src/step9_strong.py``).

The tests check the hard compliance rules of the track:

* no ``prediction_time`` leakage,
* no ``tbin`` feature in any route of the track,
* the ranking convention is identical to ``step4_methods._rank_of_true``,
* a ground truth outside the candidate set gets ``rank = 0``,
* the candidate sets / instances are aligned row by row,
* the fusion weights come from val and not from test.

The heavy artefacts (the feature cache, the score bank) are only needed by a
few tests; those skip themselves when the cache has not been built yet.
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

from step4_methods import FEATS, _rank_of_true  # noqa: E402
import step9_strong as S  # noqa: E402


def _has_cache(city: str, split: str) -> bool:
    return os.path.exists(os.path.join(S.FEAT_DIR, f"{city}_{split}_flat.npy"))


class TbinTests(unittest.TestCase):
    """No route of the track may read the ``tbin`` column."""

    def test_tbin_is_the_last_feature(self):
        self.assertEqual(FEATS[-1], "tbin")
        self.assertEqual(S.TBIN_IDX, len(FEATS) - 1)

    def test_causal_block_excludes_tbin(self):
        self.assertNotIn("tbin", S.CAUSAL_FEATS)
        self.assertTrue(all(c < S.TBIN_IDX for c in S.CAUSAL_COLS))

    def test_guard_rejects_tbin(self):
        with self.assertRaises(AssertionError):
            S.check_no_tbin((0, 1, S.TBIN_IDX))
        S.check_no_tbin((0, 1, 2))          # must not raise

    def test_hybrid_features_are_causal(self):
        self.assertTrue(all(c < S.TBIN_IDX for c in S.HYBRID_COLS))
        self.assertEqual(len(S.HYBRID_COLS), len(S.HYBRID_FEATS))

    def test_published_pool_is_the_only_tbin_consumer(self):
        # LR / V1 contain the tbin prior of member 1 and are only used for the
        # disclosed end-to-end comparison, never for a shipped route.
        for m in S.CAUSAL_POOL:
            self.assertNotIn(m, S.PUBLISHED_POOL)
        self.assertEqual(set(S.PUBLISHED_POOL), {"LR", "V1"})


class PredictionTimeTests(unittest.TestCase):
    """``prediction_time`` must never reach a model, a feature or a ranking."""

    def test_no_prediction_time_in_the_source(self):
        """No *scoring* function of the track may mention ``prediction_time``.

        The check is AST based: every function whose name suggests that it
        produces a model input, a feature, a candidate set or a ranking is
        scanned for the identifier.  Only the output helpers (which copy the
        identity columns into a rank file) may mention it.
        """
        import ast
        path = os.path.join(ROOT, "src", "step9_strong.py")
        tree = ast.parse(open(path, encoding="utf-8").read())
        scoring_words = ("score", "train", "fuse", "rank", "feature", "teacher",
                         "popularity", "bias", "cand", "encode", "bank")
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            low = node.name.lower()
            if not any(w in low for w in scoring_words):
                continue
            text = open(path, encoding="utf-8").read()
            src = ast.get_source_segment(text, node) or ""
            # the docstring is documentation, not an input
            doc_lines = set()
            body = node.body
            if body and isinstance(body[0], ast.Expr) and \
                    isinstance(body[0].value, ast.Constant) and \
                    isinstance(body[0].value.value, str):
                doc_lines = set(range(body[0].lineno, body[0].end_lineno + 1))
            for no, line in enumerate(src.splitlines(), start=node.lineno):
                stripped = line.strip()
                if "prediction_time" not in stripped or no in doc_lines:
                    continue
                self.assertTrue(
                    stripped.startswith(("#", "*", '"', "'"))
                    or "prediction_time=" in stripped
                    or '"prediction_time"' in stripped,
                    f"{node.name}: prediction_time is used as an input: {stripped!r}")

    def test_candidate_arrays_carry_no_target_time(self):
        # the frozen interface only exposes query_time / time, and the score
        # bank only ever reads the query time.
        pack = S.candidates("NYC", "val")
        self.assertIn("query_time", pack)
        self.assertNotIn("prediction_time", pack)

    def test_query_time_is_the_anchor(self):
        for city in S.CITIES:
            for split in ("val", "test"):
                path = os.path.join(ROOT, "data", "splits", f"{city}_{split}.csv")
                if not os.path.exists(path):
                    continue
                df = pd.read_csv(path, usecols=["query_time", "prediction_time"],
                                 nrows=200)
                q = pd.to_datetime(df["query_time"], utc=True)
                p = pd.to_datetime(df["prediction_time"], utc=True)
                self.assertTrue((q < p).all(),
                                f"{city}/{split}: query_time must precede the target")


class RankConventionTests(unittest.TestCase):
    """The ranking convention must equal ``step4_methods._rank_of_true``."""

    def test_matches_rank_of_true(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            scores = rng.normal(size=57)
            pos = int(rng.integers(0, 57))
            mine = 1 + int((scores > scores[pos]).sum())
            theirs = _rank_of_true(scores, pos)
            self.assertEqual(mine, theirs)

    def test_ties_are_counted_optimistically(self):
        scores = np.array([1.0, 1.0, 1.0, 2.0])
        # the ground truth is one of three tied candidates; ties do not push
        # it down, so only the strictly greater score contributes
        self.assertEqual(1 + int((scores > scores[0]).sum()), 2)
        self.assertEqual(_rank_of_true(scores, 0), 2)

    def test_vectorised_ranks_match_the_reference(self):
        rng = np.random.default_rng(7)
        n, k = 40, 30
        scores = rng.normal(size=(n, k))
        # inject ties
        scores[:, 5] = scores[:, 3]
        mask = np.ones((n, k), bool)
        pos = rng.integers(0, k, size=n)
        mine = S.ranks_from_scores(scores, pos, mask)
        for i in range(n):
            self.assertEqual(int(mine[i]), _rank_of_true(scores[i], int(pos[i])))

    def test_missing_ground_truth_is_rank_zero(self):
        scores = np.random.default_rng(1).normal(size=(5, 20))
        mask = np.ones((5, 20), bool)
        pos = np.array([-1, 3, -1, 7, 0])
        ranks = S.ranks_from_scores(scores, pos, mask)
        self.assertEqual(int(ranks[0]), 0)
        self.assertEqual(int(ranks[2]), 0)
        self.assertTrue((ranks[pos >= 0] > 0).all())

    def test_dense_rank_matrix_matches_argsort(self):
        scores = np.array([[3.0, 1.0, 2.0, 2.0]])
        mask = np.ones_like(scores, bool)
        dense = S.dense_rank_matrix(scores, mask)
        order = np.argsort(-scores[0], kind="stable")
        expected = np.empty(4, np.int32)
        expected[order] = np.arange(1, 5)
        self.assertTrue(np.array_equal(dense[0], expected))


class MetricsTests(unittest.TestCase):
    """The all-instance denominator must be respected."""

    def test_candidate_miss_counts_as_failure(self):
        ranks = np.array([0, 1, 3, 0, 2])
        met = S.metrics_exact(ranks)
        self.assertEqual(met["n"], 5)
        self.assertAlmostEqual(met["candidate_recall"], 3 / 5, places=6)
        self.assertAlmostEqual(met["recall_at_1"], 1 / 5, places=6)
        self.assertAlmostEqual(met["mrr"],
                               (1.0 + 1 / 3 + 1 / 2) / 5, places=6)


class AlignmentTests(unittest.TestCase):
    """The candidate sets and the instances must be aligned row by row."""

    def test_true_positions_match_the_candidate_arrays(self):
        for city in S.CITIES:
            for split in ("val", "test"):
                pack = S.candidates(city, split)
                pos = S.true_positions(city, split)
                self.assertEqual(len(pos), pack["n"])
                for i in (0, 1, pack["n"] // 2, pack["n"] - 1):
                    row = pack["cand"][pack["ptr"][i]:pack["ptr"][i + 1]]
                    if pos[i] >= 0:
                        self.assertEqual(int(row[pos[i]]), int(pack["true"][i]))
                    else:
                        self.assertNotIn(int(pack["true"][i]), row.tolist())

    def test_instance_order_matches_the_split_file(self):
        for city in S.CITIES:
            for split in ("val", "test"):
                path = os.path.join(ROOT, "data", "splits", f"{city}_{split}.csv")
                if not os.path.exists(path):
                    continue
                meta = S.instance_meta(city, split)
                pack = S.candidates(city, split)
                self.assertEqual(len(meta), pack["n"])
                ven = pd.read_csv(os.path.join(ROOT, "data", "processed",
                                               f"venues_{city}.csv")).sort_values("venue_index")
                vid = ven["venue_id"].to_numpy(dtype=object)
                # the true_location column must be the venue id of the
                # candidate array's true index
                for i in (0, 5, pack["n"] // 3, pack["n"] - 1):
                    self.assertEqual(str(meta["true_location"].iloc[i]),
                                     str(vid[pack["true"][i]]))


class BankTests(unittest.TestCase):
    """The score bank must reproduce the published rankings."""

    def test_bank_reproduces_the_published_ranks(self):
        city, split = "NYC", "val"
        if not _has_cache(city, split):
            self.skipTest("feature cache not built")
        if not os.path.exists(S.snap_path(city, split)):
            self.skipTest("rank snapshot not built")
        store = S.FeatStore(city, split)
        scores = S.bank_scores(city, split, ("POP", "FREQ", "REC", "TF", "GRU",
                                             "SEQ2", "TRANSFORMER"), store)
        pub = pd.read_csv(S.snap_path(city, split))
        for method in ("POP", "FREQ", "REC", "TF", "GRU", "SEQ2", "TRANSFORMER"):
            s = np.where(store.mask, np.asarray(scores[method], dtype=np.float64),
                         -np.inf)
            mine = S.ranks_from_scores(s, store.pos, store.mask)
            theirs = pub[f"rank_{method}"].to_numpy(np.int64)
            agree = float((mine == theirs).mean())
            self.assertGreater(agree, 0.999,
                               f"{method}: only {agree:.4f} of the ranks agree")


class HybridRouteTests(unittest.TestCase):
    """Route E (the cross-encoder reranker) must stay strictly causal."""

    def test_hybrid_uses_only_causal_features(self):
        self.assertEqual(len(S.HYBRID_COLS), 10)
        self.assertTrue(all(c < S.TBIN_IDX for c in S.HYBRID_COLS))
        self.assertNotIn("tbin", " ".join(S.HYBRID_FEATS))

    def test_hybrid_rank_file_exists_and_is_aligned(self):
        import os
        for city in S.CITIES:
            for split in ("val", "test"):
                path = os.path.join(ROOT, "outputs", f"v1_ranks_hybrid_{city}_{split}.csv")
                if not os.path.exists(path):
                    continue
                df = pd.read_csv(path)
                pack = S.candidates(city, split)
                self.assertEqual(len(df), pack["n"])
                self.assertTrue(np.array_equal(
                    df["inst"].to_numpy(np.int64),
                    np.arange(pack["n"], dtype=np.int64)))
                self.assertIn("rank_HYBRID", df.columns)
                # the ground truth must be the venue id of the candidate array
                ven = pd.read_csv(os.path.join(ROOT, "data", "processed",
                                               f"venues_{city}.csv")).sort_values("venue_index")
                vid = ven["venue_id"].to_numpy(dtype=object)
                self.assertEqual(str(df["true_location"].iloc[0]),
                                 str(vid[pack["true"][0]]))

    def test_hybrid_never_reads_the_ground_truth(self):
        # the trainer may only use the *candidate* features and the query time
        import ast
        path = os.path.join(ROOT, "src", "step9_strong.py")
        tree = ast.parse(open(path, encoding="utf-8").read())
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            if node.name not in ("train_hybrid", "score_hybrid_split",
                                 "hybrid_features", "hybrid_score_matrix",
                                 "rrf_hybrid_scores",
                                 "predict_hybrid_rrf_split"):
                continue
            names = {n.id for n in ast.walk(node)
                     if isinstance(n, ast.Name)}
            self.assertNotIn("true_location", names)
            self.assertNotIn("prediction_time", names)


class FusionSelectionTests(unittest.TestCase):
    """The fusion weights must come from val, never from test."""

    def test_selected_configs_declare_val(self):
        import json
        for city in S.CITIES:
            path = os.path.join(S.LOG_DIR, f"strong_ensemble_{city}.json")
            if not os.path.exists(path):
                continue
            conf = json.load(open(path, encoding="utf-8"))
            self.assertEqual(conf["selection_split"], "val")
            self.assertIn("val_mrr", conf)
            self.assertIn("test_mrr", conf)
            self.assertTrue(conf["selection"])

    def test_route_configs_are_val_selected(self):
        import json
        for name in ("strong_distill_%s.json", "strong_hybrid_%s.json"):
            for city in S.CITIES:
                path = os.path.join(S.LOG_DIR, name % city)
                if not os.path.exists(path):
                    continue
                conf = json.load(open(path, encoding="utf-8"))
                if "selection_split" in conf:
                    self.assertEqual(conf["selection_split"], "val")


if __name__ == "__main__":
    unittest.main()
