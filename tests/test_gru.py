"""Unit tests for the GRU sequence model and the shared method registry (R1).

Everything here is lightweight: no model is trained, no real split is scored,
and no file inside ``outputs/`` is touched.  The fixtures live in a temporary
directory.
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

import contextlib
import io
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

import step7_gru as S  # noqa: E402
import method_registry as MR  # noqa: E402
import step5_metrics as M5  # noqa: E402
import check_interface as CI  # noqa: E402
from poi_common import epoch_s  # noqa: E402


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _write_main_rank(path_dir, city, split, methods, n=6, extra=None):
    """Write a minimal main rank table with the given rank columns."""
    rows = []
    for i in range(n):
        row = dict(city=city, inst=i, user_id=100 + i,
                   prediction_time=f"2012-12-0{(i % 9) + 1}T00:00:00Z",
                   query_time="2012-11-01T00:00:00Z",
                   true_location=f"venue{i}", cand_size=5)
        for m in methods:
            row[f"rank_{m}"] = (i % 5) + 1
        if extra:
            row.update(extra)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(path_dir, f"v1_ranks_{city}_{split}.csv"), index=False)
    return df


def _write_side_rank(path_dir, city, split, method, n=6, inst=None):
    inst = list(range(n)) if inst is None else inst
    df = pd.DataFrame(dict(
        city=city, inst=inst, user_id=[100 + i for i in range(n)],
        prediction_time=["2012-12-01T00:00:00Z"] * n,
        query_time=["2012-11-01T00:00:00Z"] * n,
        true_location=[f"venue{i}" for i in range(n)], cand_size=[5] * n,
        **{f"rank_{method}": [(i % 3) + 1 for i in range(n)],
           f"top10_{method.lower()}": ["1 2 3"] * n}))
    df.to_csv(os.path.join(path_dir, f"v1_ranks_{method.lower()}_{city}_{split}.csv"),
              index=False)
    return df


# --------------------------------------------------------------------------- #
# 1. the sequence input only sees the history
# --------------------------------------------------------------------------- #
class HistoryInputTests(unittest.TestCase):
    def test_align_histories_uses_history_only(self):
        raw_v = np.array([[5, 6, 7]], dtype=np.int64)
        raw_t = np.array([[100, 200, 300]], dtype=np.int64)
        v, g, m = S.align_histories(raw_v, np.array([3]), raw_t, hist_len=20)
        self.assertEqual(m[0], 3)
        self.assertEqual(list(v[0, :3]), [5, 6, 7])
        self.assertEqual(int(v[0, 3:].sum()), 0)          # right padding
        self.assertEqual(int(g[0, 0]), 0)                 # first item: no gap
        self.assertEqual(int(g[0, 1]), int(g[0, 2]))     # both gaps are 100 s
        self.assertTrue(1 <= int(g[0, 1]) <= S.N_GAP_BUCKETS - 1)

    def test_align_histories_keeps_the_most_recent_items(self):
        raw_v = np.array([[1, 2, 3, 4, 5]], dtype=np.int64)
        raw_t = np.array([[10, 20, 30, 40, 50]], dtype=np.int64)
        v, g, m = S.align_histories(raw_v, np.array([5]), raw_t, hist_len=3)
        self.assertEqual(m[0], 3)
        self.assertEqual(list(v[0]), [3, 4, 5])           # oldest of the last 3 first
        self.assertEqual(int(g[0, 0]), 0)
        self.assertEqual(int(g[0, 1]), int(g[0, 2]))

    def test_gap_bucket_is_monotone_in_the_gap(self):
        dt = np.array([0, 60, 3600, 86400, 30 * 86400], dtype=np.int64)
        b = S.gap_bucket(dt)
        self.assertEqual(int(b[0]), 0)                    # unknown / first item
        self.assertTrue(bool((np.diff(b[1:]) >= 0).all()))
        self.assertTrue(bool((b[1:] >= 1).all()))
        self.assertTrue(bool((b <= S.N_GAP_BUCKETS - 1).all()))

    def test_hist_times_end_at_query_time(self):
        """The real interface files must satisfy hist_times[-1] == query_time."""
        path = os.path.join(ROOT, "data", "final", "val.csv.gz")
        if not os.path.exists(path):
            self.skipTest("distributed data missing")
        df = pd.read_csv(path, usecols=["query_time", "prediction_time", "hist_times"],
                         nrows=500)
        query = epoch_s(pd.to_datetime(df["query_time"], utc=True))
        last = df["hist_times"].astype(str).str.rsplit(n=1).str[-1].astype("int64")
        self.assertTrue(bool((last.to_numpy() == query).all()))
        target = epoch_s(pd.to_datetime(df["prediction_time"], utc=True))
        rows = [np.fromstring(s, dtype=np.int64, sep=" ")
                for s in df["hist_times"].astype(str)]
        width = max(len(r) for r in rows)
        arr = np.zeros((len(rows), width), dtype=np.int64)
        for i, r in enumerate(rows):
            arr[i, :len(r)] = r
        self.assertTrue(bool((arr <= query[:, None]).all()))
        self.assertTrue(bool((arr < target[:, None]).all()))


# --------------------------------------------------------------------------- #
# 2. padding / mask
# --------------------------------------------------------------------------- #
class PaddingTests(unittest.TestCase):
    def test_padding_does_not_leak_between_samples(self):
        torch = S.torch
        torch.manual_seed(0)
        model = S.GRURanker(50, 8, 8, 1, True)
        venues = torch.tensor([[1, 2, 3, 0, 0],
                               [4, 5, 6, 7, 8]])
        gaps = torch.zeros(2, 5, dtype=torch.long)
        lengths = torch.tensor([3, 5])
        h1 = model.encode(venues, gaps, lengths)
        # overwrite the padded tail of the first sample with different venues
        venues2 = venues.clone()
        venues2[0, 3:] = torch.tensor([40, 41])
        h2 = model.encode(venues2, gaps, lengths)
        self.assertTrue(torch.allclose(h1, h2, atol=1e-6))
        # a sample must not be influenced by its neighbour in the batch
        venues3 = venues.clone()
        venues3[1] = torch.tensor([9, 9, 9, 9, 9])
        h3 = model.encode(venues3, gaps, lengths)
        self.assertTrue(torch.allclose(h1[0], h3[0], atol=1e-6))
        self.assertFalse(torch.allclose(h1[1], h3[1], atol=1e-6))

    def test_length_one_history_is_encoded(self):
        torch = S.torch
        model = S.GRURanker(50, 8, 8, 1, False)
        venues = torch.tensor([[7, 0, 0]])
        gaps = torch.zeros(1, 3, dtype=torch.long)
        h = model.encode(venues, gaps, torch.tensor([1]))
        self.assertEqual(tuple(h.shape), (1, 8))
        self.assertTrue(bool(torch.isfinite(h).all()))


# --------------------------------------------------------------------------- #
# 3. listwise loss
# --------------------------------------------------------------------------- #
class ListwiseLossTests(unittest.TestCase):
    def test_softmax_over_candidates_sums_to_one(self):
        torch = S.torch
        model = S.GRURanker(30, 8, 8, 1, True)
        venues = torch.tensor([[1, 2, 3, 0]])
        gaps = torch.zeros(1, 4, dtype=torch.long)
        h = model.encode(venues, gaps, torch.tensor([3]))
        cand = torch.tensor([[5, 6, 7, 0]])
        mask = torch.tensor([[True, True, True, False]])
        logits = model.score(h, cand).masked_fill(~mask, -1e9)
        prob = torch.softmax(logits, dim=1)
        self.assertAlmostEqual(float(prob.sum()), 1.0, places=5)
        self.assertAlmostEqual(float(prob[0, 3]), 0.0, places=6)

    def test_loss_decreases_on_a_tiny_synthetic_task(self):
        torch = S.torch
        torch.manual_seed(1)
        model = S.GRURanker(20, 8, 8, 1, True)
        opt = torch.optim.Adam(model.parameters(), lr=0.05)
        venues = torch.tensor([[1, 2, 3], [4, 5, 6]])
        gaps = torch.zeros(2, 3, dtype=torch.long)
        lengths = torch.tensor([3, 3])
        cand = torch.tensor([[7, 8, 9, 10], [11, 12, 13, 14]])
        mask = torch.ones(2, 4, dtype=torch.bool)
        target = torch.tensor([1, 2])
        losses = []
        for _ in range(40):
            h = model.encode(venues, gaps, lengths)
            logits = model.score(h, cand).masked_fill(~mask, -1e9)
            loss = torch.nn.functional.cross_entropy(logits, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        self.assertLess(losses[-1], losses[0])


# --------------------------------------------------------------------------- #
# 4. ranking conventions
# --------------------------------------------------------------------------- #
class RankTests(unittest.TestCase):
    def test_rank_matches_the_strict_greater_rule(self):
        scores = np.array([[0.1, 0.5, 0.2, 0.9]])
        ranks = S.ranks_from_scores(scores, np.array([1]))
        self.assertEqual(int(ranks[0]), 2)          # one candidate scores higher

    def test_rank_of_the_best_candidate_is_one(self):
        scores = np.array([[0.9, 0.1, 0.2]])
        self.assertEqual(int(S.ranks_from_scores(scores, np.array([0]))[0]), 1)

    def test_missing_ground_truth_gets_rank_zero(self):
        scores = np.array([[0.9, 0.1]])
        self.assertEqual(int(S.ranks_from_scores(scores, np.array([-1]))[0]), 0)

    def test_rank_is_within_the_candidate_size(self):
        rng = np.random.default_rng(0)
        scores = rng.random((20, 30))
        true_pos = rng.integers(0, 30, 20)
        ranks = S.ranks_from_scores(scores, true_pos)
        self.assertTrue(bool(((ranks >= 1) & (ranks <= 30)).all()))


# --------------------------------------------------------------------------- #
# 5. causality guard
# --------------------------------------------------------------------------- #
class CausalityTests(unittest.TestCase):
    def test_input_builders_do_not_take_a_target_time(self):
        for fn in (S.align_histories, S.gap_bucket, S.ranks_from_scores):
            params = set(inspect.signature(fn).parameters)
            self.assertNotIn("prediction_time", params)
            self.assertNotIn("target_time", params)

    def test_model_input_is_independent_of_prediction_time(self):
        """Two instances that differ only in their target time get the same input.

        The two rows of the fixture differ *only* in ``prediction_time``; the
        comparison is made *between the two rows* (not between two loads of
        the same file), so the assertion really fails if the target time ever
        leaked into the model input.
        """
        rows = [dict(user_id=1, hist_sequence="4 5 6", hist_times="100 200 300",
                     query_time="2012-11-01T00:00:00Z",
                     prediction_time="2012-12-01T00:00:00Z", true_location=9),
                dict(user_id=1, hist_sequence="4 5 6", hist_times="100 200 300",
                     query_time="2012-11-01T00:00:00Z",
                     prediction_time="2013-06-01T00:00:00Z", true_location=9)]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "fake.csv")
            pd.DataFrame(rows).to_csv(path, index=False)
            a = S.load_city_split("NYC", "fake", 20, path=path)
        self.assertEqual(len(a["venues"]), 2)
        # row 0 and row 1 differ only in prediction_time -> identical inputs
        self.assertTrue(np.array_equal(a["venues"][0], a["venues"][1]))
        self.assertTrue(np.array_equal(a["gaps"][0], a["gaps"][1]))
        self.assertEqual(int(a["lengths"][0]), int(a["lengths"][1]))

    def test_the_comparison_above_has_teeth(self):
        """Negative control: a different history *must* change the model input.

        Without this the equality assertion of the previous test could pass
        for the wrong reason (e.g. if the loader dropped the rows).
        """
        rows = [dict(user_id=1, hist_sequence="4 5 6", hist_times="100 200 300",
                     query_time="2012-11-01T00:00:00Z",
                     prediction_time="2012-12-01T00:00:00Z", true_location=9),
                dict(user_id=1, hist_sequence="7 8 9", hist_times="100 200 300",
                     query_time="2012-11-01T00:00:00Z",
                     prediction_time="2012-12-01T00:00:00Z", true_location=9)]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "fake.csv")
            pd.DataFrame(rows).to_csv(path, index=False)
            a = S.load_city_split("NYC", "fake", 20, path=path)
        self.assertFalse(np.array_equal(a["venues"][0], a["venues"][1]))

    def test_encoder_output_is_independent_of_prediction_time(self):
        """The GRU hidden state of the two rows must be identical as well."""
        torch = S.torch
        rows = [dict(user_id=1, hist_sequence="4 5 6", hist_times="100 200 300",
                     query_time="2012-11-01T00:00:00Z",
                     prediction_time="2012-12-01T00:00:00Z", true_location=9),
                dict(user_id=1, hist_sequence="4 5 6", hist_times="100 200 300",
                     query_time="2012-11-01T00:00:00Z",
                     prediction_time="2013-06-01T00:00:00Z", true_location=9)]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "fake.csv")
            pd.DataFrame(rows).to_csv(path, index=False)
            a = S.load_city_split("NYC", "fake", 20, path=path)
        torch.manual_seed(0)
        model = S.GRURanker(20, 8, 8, 1, True)
        venues = torch.from_numpy(a["venues"])
        gaps = torch.from_numpy(a["gaps"])
        lengths = torch.from_numpy(a["lengths"])
        with torch.no_grad():
            h = model.encode(venues, gaps, lengths)
        self.assertTrue(torch.allclose(h[0], h[1], atol=1e-7))

    def test_source_of_the_encoder_never_reads_the_target_time(self):
        """No part of the input construction may mention the target time."""
        with open(os.path.join(ROOT, "src", "step7_gru.py"), encoding="utf-8") as f:
            src = f.read()
        body = src.split("def align_histories", 1)[1].split("def load_city_split", 1)[0]
        self.assertNotIn("prediction_time", body)
        # the encoder itself must not see it either
        encoder = src.split("class GRURanker", 1)[1].split("def train_model", 1)[0]
        self.assertNotIn("prediction_time", encoder)


# --------------------------------------------------------------------------- #
# 6. the method registry and the merged rank frame
# --------------------------------------------------------------------------- #
class RegistryTests(unittest.TestCase):
    def test_gru_is_registered(self):
        self.assertIn("GRU", MR.METHODS)
        self.assertEqual(MR.METHODS[:len(MR.BASE_METHODS)], MR.BASE_METHODS)

    def test_load_rank_frame_merges_the_side_file_by_inst(self):
        with tempfile.TemporaryDirectory() as tmp:
            main = _write_main_rank(tmp, "NYC", "val", MR.BASE_METHODS)
            side = _write_side_rank(tmp, "NYC", "val", "GRU")
            frame = MR.load_rank_frame("NYC", "val", out_dir=tmp)
            self.assertIn("rank_GRU", frame.columns)
            self.assertTrue(np.array_equal(frame["rank_GRU"].to_numpy(),
                                           side["rank_GRU"].to_numpy()))
            self.assertEqual(len(frame), len(main))
            self.assertTrue(np.array_equal(frame["inst"].to_numpy(), main["inst"].to_numpy()))

    def test_load_rank_frame_skips_a_mismatched_side_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_main_rank(tmp, "NYC", "val", MR.BASE_METHODS)
            _write_side_rank(tmp, "NYC", "val", "GRU", inst=[10, 11, 12, 13, 14, 15])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                frame = MR.load_rank_frame("NYC", "val", out_dir=tmp)
            self.assertNotIn("rank_GRU", frame.columns)      # skipped, not merged
            self.assertIn("[warn]", buf.getvalue())

    def test_missing_main_table_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                MR.load_rank_frame("NYC", "val", out_dir=tmp)


# --------------------------------------------------------------------------- #
# 7. method level availability
# --------------------------------------------------------------------------- #
class AvailabilityTests(unittest.TestCase):
    def _fixture(self, tmp, gru_cities):
        for city in MR.CITIES:
            for split in MR.SPLITS:
                methods = MR.BASE_METHODS + (["GRU"] if city in gru_cities else [])
                _write_main_rank(tmp, city, split, methods)

    def test_a_half_available_method_is_dropped_entirely(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._fixture(tmp, gru_cities={"NYC"})       # only NYC has rank_GRU
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                M5.main(out_dir=tmp)
            tab = pd.read_csv(os.path.join(tmp, "metrics_table.csv"))
            pooled = pd.read_csv(os.path.join(tmp, "metrics_pooled_test.csv"))
            bucket = pd.read_csv(os.path.join(tmp, "metrics_by_bucket.csv"))
            self.assertNotIn("GRU", set(tab["method"]))
            self.assertNotIn("GRU", set(pooled["method"]))
            self.assertNotIn("GRU", set(bucket["method"]))
            self.assertIn("V1", set(tab["method"]))
            out = buf.getvalue()
            self.assertIn("method GRU unavailable", out)
            self.assertIn("excluded from all metric tables", out)

    def test_a_complete_method_shows_up_in_all_three_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._fixture(tmp, gru_cities={"NYC", "TKY"})
            with contextlib.redirect_stdout(io.StringIO()):
                M5.main(out_dir=tmp)
            tab = pd.read_csv(os.path.join(tmp, "metrics_table.csv"))
            pooled = pd.read_csv(os.path.join(tmp, "metrics_pooled_test.csv"))
            bucket = pd.read_csv(os.path.join(tmp, "metrics_by_bucket.csv"))
            self.assertEqual(int((tab["method"] == "GRU").sum()), 4)
            self.assertEqual(int((pooled["method"] == "GRU").sum()), 1)
            self.assertEqual(int((bucket["method"] == "GRU").sum()), 6)


# --------------------------------------------------------------------------- #
# 8. the interface check fails gracefully
# --------------------------------------------------------------------------- #
class GracefulFailureTests(unittest.TestCase):
    def test_missing_method_row_is_reported_without_an_index_error(self):
        frames = {"NYC": pd.DataFrame(dict(inst=[0], rank_GRU=[1]))}
        tab = pd.DataFrame([dict(city="NYC", split="test", method="V1", n=1,
                                 candidate_recall=1.0, recall_at_1=1.0,
                                 recall_at_5=1.0, recall_at_10=1.0, mrr=1.0)])
        details, ok = CI.check_metric_tables(frames, tab)
        self.assertFalse(ok)
        self.assertIn("error", details["NYC_GRU"])
        self.assertIn("missing from metrics_table.csv", details["NYC_GRU"]["error"])

    def test_missing_rank_column_is_reported_without_an_index_error(self):
        frames = {"NYC": pd.DataFrame(dict(inst=[0]))}
        tab = pd.DataFrame([dict(city="NYC", split="test", method="V1", n=1,
                                 candidate_recall=1.0, recall_at_1=1.0,
                                 recall_at_5=1.0, recall_at_10=1.0, mrr=1.0)])
        details, ok = CI.check_metric_tables(frames, tab)
        self.assertFalse(ok)
        self.assertIn("missing column", details["NYC_V1"]["error"])


if __name__ == "__main__":
    unittest.main()
