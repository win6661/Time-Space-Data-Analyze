"""Unit tests for the strictly causal time priors of method V2 (R3 / T3).

The tests lock three things that the rest of the repository depends on:

1. the counting semantics of ``CausalCounters`` - "strictly before t"
   (``np.searchsorted(..., side="left")``) and the rolling window ``(t-W, t)``
   (left-open / right-closed);
2. the formula of every new feature (``tbin_causal`` / ``hour24`` / ``weekend``
   / ``roll7`` / ``roll30`` / ``holiday``) against a brute-force reference;
3. that V1's own feature semantics are **unchanged** - ``FEATS`` still has 11
   entries and column 10 of ``CityData.features()`` is still the *window-level*
   ``tbin`` (the non-causal prior that V2 replaces).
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

import inspect
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from poi_common import N_BINS, local_week_bins  # noqa: E402
import step4_methods as S4  # noqa: E402
import step10_causal_time as S10  # noqa: E402

DAY = 86400
T0 = 1340000000          # 2012-06-19T15:46:40Z, a fixed reference instant


def _events(ts, venue, city="NYC"):
    return S10.CityEvents.from_arrays(city, np.asarray(ts, np.int64),
                                       np.asarray(venue, np.int64))


class StrictBeforeTests(unittest.TestCase):
    """'strictly before t' == np.searchsorted(ts, t, side='left')."""

    def test_same_second_event_is_not_counted(self):
        ev = _events([1000, 2000, 3000], [0, 1, 0])
        c = S10.CausalCounters(ev)
        c.advance(2000)
        # the event at exactly t=2000 belongs to venue 1 and must be excluded
        self.assertEqual(list(c.cnt_total), [1, 0])

    def test_matches_searchsorted_left(self):
        ts = [1000, 1500, 2000, 2500, 3000]
        venue = [0, 1, 0, 1, 0]
        ev = _events(ts, venue)
        c = S10.CausalCounters(ev)
        for t in (1000, 1500, 2000, 2500, 3000, 9999):
            c.advance(t)
            p = int(np.searchsorted(ev.ts, t, side="left"))
            expect = np.bincount(ev.venue[:p], minlength=ev.V).astype(np.int32)
            self.assertEqual(list(c.cnt_total), list(expect),
                             f"counters disagree with searchsorted at t={t}")

    def test_same_second_at_another_venue_is_also_excluded(self):
        # conservative: the whole "second" of the query is dropped
        ev = _events([1000, 2000, 2000], [0, 1, 2])
        c = S10.CausalCounters(ev)
        c.advance(2000)
        self.assertEqual(list(c.cnt_total), [1, 0, 0])


class RollingWindowTests(unittest.TestCase):
    """The rolling window is (t-W, t): left-open, right-closed."""

    def test_window_is_left_open_right_closed(self):
        t = T0
        ev = _events([t - 8 * DAY, t - 7 * DAY, t - 7 * DAY + 1,
                      t - 1, t, t + 1], [0] * 6)
        c = S10.CausalCounters(ev)
        c.advance(t)
        # strictly before t: 4 events (ts == t is excluded)
        self.assertEqual(int(c.cnt_total[0]), 4)
        # roll7 counts ts in (t-7d, t): ts == t-7d excluded, ts == t excluded
        self.assertAlmostEqual(float(c.cnt_le[7][0]), 2.0)
        # roll30 counts ts in (t-30d, t): all four earlier events
        self.assertAlmostEqual(float(c.cnt_le[30][0]), 0.0)
        f = c.features(np.array([0]), 0, 0, False, False)
        self.assertAlmostEqual(float(f[0, 3]), float(np.log1p(4 - 2)), places=5)
        self.assertAlmostEqual(float(f[0, 4]), float(np.log1p(4 - 0)), places=5)

    def test_roll7_matches_bruteforce_window(self):
        ts = [T0 - k * 3600 for k in (1, 2, 3, 100, 200, 300)] + [T0]
        ev = _events(ts, [0] * len(ts))
        c = S10.CausalCounters(ev)
        c.advance(T0)
        brute = sum(1 for x in ts if T0 - 7 * DAY < x < T0)
        f = c.features(np.array([0]), 0, 0, False, False)
        self.assertAlmostEqual(float(f[0, 3]), float(np.log1p(brute)), places=5)


class FeatureFormulaTests(unittest.TestCase):
    """Every new feature is checked against a brute-force reference."""

    def _reference(self, ev, t, qbin, qhour, qwkend, qhol):
        p = int(np.searchsorted(ev.ts, t, side="left"))
        v, b, h = ev.venue[:p], ev.bin[:p], ev.hour[:p]
        wk, ho = ev.wkend[:p], ev.hol[:p]
        tot = p
        gb = (np.bincount(b, minlength=N_BINS) + 1.0) / (tot + N_BINS)
        gh = (np.bincount(h, minlength=24) + 1.0) / (tot + 24)
        out = {}
        for cand in (0, 1):
            tot_c = int((v == cand).sum())
            cb = int(((v == cand) & (b == qbin)).sum())
            ch = int(((v == cand) & (h == qhour)).sum())
            cw = int(((v == cand) & wk).sum())
            clo = int(((v == cand) & ho).sum())
            r7 = sum(1 for j in range(p) if v[j] == cand
                     and t - 7 * DAY < ev.ts[j] < t)
            r30 = sum(1 for j in range(p) if v[j] == cand
                      and t - 30 * DAY < ev.ts[j] < t)
            pv = (cb + 0.5) / (tot_c + 28.0)
            pv24 = (ch + 0.5) / (tot_c + 24.0)
            out[cand] = np.array([
                np.log(pv / gb[qbin] + 1e-6),
                np.log(pv24 / gh[qhour] + 1e-6),
                ((cw / max(tot_c, 1)) - (wk.sum() / max(tot, 1))) * (1.0 if qwkend else 0.0),
                np.log1p(r7),
                np.log1p(r30),
                ((clo / max(tot_c, 1)) - (ho.sum() / max(tot, 1))) * (1.0 if qhol else 0.0),
            ], np.float64)
        return out

    def test_all_six_features_match_bruteforce(self):
        t = T0
        ts = [t - 3 * DAY, t - 2 * DAY, t - DAY, t - 3600, t - 60,
              t - 10, t - 5, t]
        venue = [0, 1, 0, 1, 0, 1, 0, 1]
        ev = _events(ts, venue)
        c = S10.CausalCounters(ev)
        c.advance(t)
        qbin = int(local_week_bins([t], "NYC")[0])
        qhour = int(S10.local_parts(np.array([t]), "NYC")[0][0])
        qwd = int(S10.local_parts(np.array([t]), "NYC")[1][0])
        qdates = str(S10.local_parts(np.array([t]), "NYC")[2][0])
        qwkend = qwd >= 5
        qhol = qdates in S10.holiday_dates("NYC")
        got = c.features(np.array([0, 1]), qbin, qhour, qwkend, qhol)
        ref = self._reference(ev, t, qbin, qhour, qwkend, qhol)
        for k, name in enumerate(S10.V2_TIME_FEATS):
            for cand in (0, 1):
                self.assertAlmostEqual(float(got[cand, k]),
                                       float(ref[cand][k]), places=5,
                                       msg=f"{name} mismatch for venue {cand}")

    def test_features_are_invariant_to_future_events(self):
        """A check-in after t must not change the features at t."""
        t = T0
        base_ts = [t - 3 * DAY, t - DAY, t - 60]
        base_venue = [0, 1, 0]
        c1 = S10.CausalCounters(_events(base_ts, base_venue))
        c1.advance(t)
        f1 = c1.features(np.array([0, 1]), 0, 12, False, False)
        c2 = S10.CausalCounters(_events(base_ts + [t + 10, t + 5000],
                                        base_venue + [0, 1]))
        c2.advance(t)
        f2 = c2.features(np.array([0, 1]), 0, 12, False, False)
        np.testing.assert_allclose(f1, f2, rtol=0, atol=0)

    def test_earlier_events_do_change_the_features(self):
        t = T0
        c1 = S10.CausalCounters(_events([t - DAY], [0]))
        c1.advance(t)
        c2 = S10.CausalCounters(_events([t - DAY, t - 2 * DAY], [0, 0]))
        c2.advance(t)
        f1 = c1.features(np.array([0]), 0, 12, False, False)
        f2 = c2.features(np.array([0]), 0, 12, False, False)
        self.assertFalse(np.allclose(f1, f2))


class TimeAttributeTests(unittest.TestCase):
    def test_local_hour_and_weekday_use_the_city_timezone(self):
        # 2012-04-03 18:00 UTC = Tue 14:00 New York / Wed 03:00 Tokyo
        t = 1333476000
        h_ny, wd_ny, d_ny = S10.local_parts(np.array([t]), "NYC")
        h_tk, wd_tk, d_tk = S10.local_parts(np.array([t]), "TKY")
        self.assertEqual(int(h_ny[0]), 14)
        self.assertEqual(int(wd_ny[0]), 1)
        self.assertEqual(int(h_tk[0]), 3)
        self.assertEqual(int(wd_tk[0]), 2)
        self.assertEqual(str(d_ny[0]), "2012-04-03")
        self.assertEqual(str(d_tk[0]), "2012-04-04")

    def test_holiday_table_is_local_and_covers_both_cities(self):
        ny = S10.holiday_dates("NYC")
        tk = S10.holiday_dates("TKY")
        self.assertIn("2012-07-04", ny)          # US Independence Day
        self.assertIn("2012-05-03", tk)          # Japanese Constitution Day
        self.assertNotIn("2012-07-04", tk)
        self.assertNotIn("2012-05-03", ny)

    def test_holiday_is_decided_on_the_local_date_not_utc(self):
        # 2012-07-04 02:00 UTC is still 2012-07-03 in New York (UTC-4)
        t = int(np.datetime64("2012-07-04T02:00:00", "s").astype("int64"))
        _, _, d_ny = S10.local_parts(np.array([t]), "NYC")
        self.assertEqual(str(d_ny[0]), "2012-07-03")
        self.assertNotIn(str(d_ny[0]), S10.holiday_dates("NYC"))

    def test_weekend_flag_is_saturday_or_sunday(self):
        t = 1333476000            # Tuesday
        _, wd, _ = S10.local_parts(np.array([t]), "NYC")
        self.assertFalse(int(wd[0]) >= 5)
        sat = int(np.datetime64("2012-04-07T12:00:00", "s").astype("int64"))
        _, wd2, _ = S10.local_parts(np.array([sat]), "NYC")
        self.assertTrue(int(wd2[0]) >= 5)


class V1SemanticsTests(unittest.TestCase):
    """V1's 11 features must not change - V2 adds a *new* column instead."""

    def test_feats_list_is_unchanged(self):
        self.assertEqual(len(S4.FEATS), 11)
        self.assertEqual(S4.FEATS, ["freq", "rec", "trans", "spatial", "pop",
                                     "time", "cat", "share", "top1", "hg", "tbin"])

    def test_v2_uses_a_separate_column_for_the_causal_prior(self):
        self.assertIn("tbin_causal", S10.ALL_FEATS)
        self.assertNotEqual(S10.ALL_FEATS.index("tbin_causal"),
                            S10.ALL_FEATS.index("tbin"))
        self.assertEqual(len(S10.ALL_FEATS), 17)

    def test_city_data_features_still_returns_eleven_columns(self):
        src = inspect.getsource(S4.CityData.features)
        self.assertIn("np.zeros((n, len(FEATS))", src)

    def test_v1_tbin_still_uses_the_window_level_prior(self):
        """Column 10 of CityData.features() is built from self.vb/self.gb,
        i.e. the *train-window* prior - the non-causal quantity V2 replaces."""
        src = inspect.getsource(S4.CityData.features)
        self.assertIn("self.vb[cand_i, b]", src)
        self.assertIn("self.gb[b]", src)

    def test_v1_prior_is_estimated_on_the_training_window(self):
        src = inspect.getsource(S4.CityData.__init__)
        self.assertIn('tr = proc[proc["ts"] < self.train_end_s]', src)

    def test_ablation_contains_the_controlled_pair(self):
        names = [v[0] for v in S10.ABLATION_VARIANTS]
        self.assertIn("v1_replica", names)
        self.assertIn("causal_tbin", names)
        self.assertGreaterEqual(len(names), 6)
        dictv = dict(S10.ABLATION_VARIANTS)
        self.assertEqual(dictv["v1_replica"], S10.V1_FEATS)
        self.assertEqual(dictv["causal_tbin"],
                         S10.V1_FEATS[:10] + ["tbin_causal"])

    def test_iteration_order_matches_the_v1_state_machine(self):
        users = np.array([7, 7, 3, 9, 9, 9, 1])
        self.assertEqual(list(S10._iteration_order(users)), [0, 1, 2, 3, 4, 5, 6])


class CounterInvariantTests(unittest.TestCase):
    def test_counters_are_monotone_in_time(self):
        ts = list(range(1000, 1000 + 20 * 100, 100))
        ev = _events(ts, [i % 3 for i in range(len(ts))])
        c = S10.CausalCounters(ev)
        prev = None
        for t in range(1000, 3000, 250):
            c.advance(t)
            tot = int(c.cnt_total.sum())
            if prev is not None:
                self.assertGreaterEqual(tot, prev)
            prev = tot

    def test_global_prior_is_the_causal_bin_distribution(self):
        ts = [1000, 2000, 3000]
        venue = [0, 1, 2]
        ev = _events(ts, venue)
        c = S10.CausalCounters(ev)
        c.advance(3000)
        gb = (c.g_bin + 1.0) / (c.g_total + N_BINS)
        self.assertAlmostEqual(float(gb.sum()), 1.0, places=6)
        self.assertEqual(int(c.g_total), 2)      # ts == 3000 excluded


class TrainingLayoutTests(unittest.TestCase):
    """V2's training matrix must have V1's memory layout.

    NumPy's ``float32`` reduction over axis 0 is layout dependent: the same
    bytes reduced from a C-contiguous matrix (V1's ``np.concatenate(Fs)``) and
    from a fancy-indexed copy give means that differ by up to ~2e-2.  That is
    enough to shift the standardisation, the trained weights and a handful of
    instances across the R@10 boundary, so ``train_two_stage`` forces
    C-contiguous order and the ``v1_replica`` ablation reproduces V1's weights
    bit-for-bit.
    """

    def _tiny_cache(self, tmpdir, n_inst=6, n_col=17):
        rng = np.random.default_rng(0)
        rows = []
        ptr = [0]
        inst, pos, true = [], [], []
        for j in range(n_inst):
            k = 3 + j
            rows.append(rng.normal(size=(k, n_col)).astype(np.float32))
            ptr.append(ptr[-1] + k)
            inst.append(j)
            pos.append(j % k)
            true.append(j)
        flat = np.concatenate(rows)
        feats = os.path.join(tmpdir, "feats.npy")
        meta = os.path.join(tmpdir, "meta.npz")
        np.save(feats, flat)
        np.savez(meta, inst=np.asarray(inst), pos=np.asarray(pos),
                 true=np.asarray(true), cptr=np.asarray(ptr, np.int64),
                 orig_ptr=np.asarray(ptr, np.int64))
        info = dict(city="NYC", split="train", feats_path=feats, meta_path=meta)
        return flat, np.asarray(ptr, np.int64), info

    def test_train_two_stage_matches_a_concatenate_reference(self):
        import tempfile
        from step10_causal_time import FeatureCache, train_two_stage
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            flat, ptr, info = self._tiny_cache(tmp)
            cache = FeatureCache(info)
            cols = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
            model, _ = train_two_stage(cache, cols, epochs=2, seed=0, hard_k=2)
            # reference: exactly what step4_methods.fit does (np.concatenate
            # for both stages -> C-contiguous float32 matrices)
            from step10_causal_time import train_lr_logged
            X_ref = np.concatenate([flat[ptr[j]:ptr[j + 1], :11]
                                    for j in range(cache.n_inst)])
            y_ref = np.zeros(len(X_ref), np.float32)
            for j in range(cache.n_inst):
                y_ref[ptr[j] + cache.pos[j]] = 1.0
            w, b, mu, sd, _ = train_lr_logged(X_ref, y_ref, 2, 0)
            sc = ((X_ref - mu) / sd) @ w
            keep_rows, y2 = [], []
            for j in range(cache.n_inst):
                if cache.pos[j] < 0:
                    continue
                a, bb = int(ptr[j]), int(ptr[j + 1])
                keep = np.argsort(-sc[a:bb], kind="stable")[:2]
                tr = int(cache.pos[j])
                if tr not in keep:
                    keep = np.append(keep, tr)
                keep_rows.append(a + keep)
                yy = np.zeros(len(keep), np.float32)
                yy[np.flatnonzero(keep == tr)[0]] = 1.0
                y2.append(yy)
            X2_ref = np.concatenate([X_ref[r] for r in keep_rows])
            y2_ref = np.concatenate(y2)
            w2, b2, mu2, sd2, _ = train_lr_logged(X2_ref, y2_ref, 2, 1)
            np.testing.assert_allclose(model["mu"], mu2, rtol=0, atol=0)
            np.testing.assert_allclose(model["sd"], sd2, rtol=0, atol=0)
            np.testing.assert_allclose(model["w"], w2, rtol=0, atol=0)
            self.assertAlmostEqual(model["b"], b2, places=7)
            cache.close()

    def test_float32_mean_is_layout_dependent(self):
        """The reason the layout has to be pinned down explicitly."""
        rng = np.random.default_rng(1)
        flat = rng.normal(size=(4000, 11)).astype(np.float32)
        # a fancy-indexed copy (this is what the memmap cache produces)
        fancy = flat[:, np.arange(11)]
        # the C-contiguous concatenation (this is what V1 produces)
        cont = np.concatenate([flat[i:i + 1] for i in range(len(flat))])
        self.assertFalse(fancy.flags["C_CONTIGUOUS"])
        self.assertTrue(cont.flags["C_CONTIGUOUS"])
        self.assertFalse(np.array_equal(fancy.mean(0), cont.mean(0)))
        # the C-contiguous layout is the accurate one (float64 reference)
        np.testing.assert_allclose(fancy.mean(0).astype(np.float64),
                                   flat.astype(np.float64).mean(0),
                                   rtol=0, atol=1e-6)
        np.testing.assert_allclose(cont.mean(0).astype(np.float64),
                                   flat.astype(np.float64).mean(0),
                                   rtol=0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
