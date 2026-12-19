"""Small regression tests for the issues fixed in the v1.2 audit."""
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

from poi_common import epoch_s, local_week_bins  # noqa: E402
from step5_metrics import metrics_from_ranks  # noqa: E402


def _ts_utc(value: str) -> int:
    return int(pd.Timestamp(value, tz="UTC").timestamp())


class MetricTests(unittest.TestCase):
    def test_candidate_misses_count_as_failures(self):
        ranks = np.array([0, 1, 2, 5, 6, 11])
        m = metrics_from_ranks(ranks)
        self.assertEqual(m["n"], 6)
        self.assertAlmostEqual(m["candidate_recall"], 5 / 6, places=4)
        self.assertAlmostEqual(m["recall_at_1"], 1 / 6, places=4)
        self.assertAlmostEqual(m["recall_at_5"], 3 / 6, places=4)
        self.assertAlmostEqual(m["recall_at_10"], 4 / 6, places=4)
        self.assertAlmostEqual(
            m["mrr"], (1 + 1 / 2 + 1 / 5 + 1 / 6 + 1 / 11) / 6, places=4)

    def test_all_misses(self):
        m = metrics_from_ranks(np.zeros(4, dtype=np.int64))
        self.assertEqual(m["candidate_recall"], 0.0)
        self.assertEqual(m["mrr"], 0.0)
        self.assertEqual(m["recall_at_10"], 0.0)


class TimeTests(unittest.TestCase):
    def test_epoch_s_handles_pandas_tz_units(self):
        aware = pd.Series([pd.Timestamp("2012-04-03 18:00:00", tz="UTC")])
        naive = pd.Series([pd.Timestamp("2012-04-03 18:00:00")])
        self.assertEqual(int(epoch_s(aware)[0]), 1333476000)
        self.assertEqual(int(epoch_s(naive)[0]), 1333476000)

    def test_local_bins_use_city_timezone(self):
        # 2012-04-03 18:00 UTC is Tue 14:00 in New York and Wed 03:00 in Tokyo.
        t = _ts_utc("2012-04-03 18:00:00")
        self.assertEqual(int(local_week_bins([t], "NYC")[0]), 12)
        self.assertEqual(int(local_week_bins([t], "TKY")[0]), 17)

    def test_local_bins_follow_dst(self):
        # New York is UTC-4 in July and UTC-5 in December.
        summer = _ts_utc("2012-07-01 12:00:00")
        winter = _ts_utc("2012-12-01 12:00:00")
        self.assertEqual(int(local_week_bins([summer], "NYC")[0]), 50)
        self.assertEqual(int(local_week_bins([winter], "NYC")[0]), 42)
        self.assertEqual(int(local_week_bins([summer], "TKY")[0]), 55)


class QueryTimeTests(unittest.TestCase):
    def test_distributed_splits_use_last_observed_checkin(self):
        for split in ("train", "val", "test"):
            path = os.path.join(ROOT, "data", "final", f"{split}.csv.gz")
            if not os.path.exists(path):
                self.skipTest(f"missing distributed data: {path}")
            df = pd.read_csv(path, usecols=["query_time", "prediction_time", "hist_times"])
            query = epoch_s(pd.to_datetime(df["query_time"], utc=True))
            target = epoch_s(pd.to_datetime(df["prediction_time"], utc=True))
            last_hist = (df["hist_times"].astype(str).str.rsplit(n=1).str[-1]
                         .astype("int64").to_numpy())
            self.assertTrue(bool((query < target).all()),
                            f"{split}: query_time must be strictly before target")
            self.assertTrue(bool(np.array_equal(query, last_hist)),
                            f"{split}: query_time must equal last history check-in")


if __name__ == "__main__":
    unittest.main()
