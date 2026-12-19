"""Step 10 (R3 / T3 + T4): method V2 - strictly causal time priors.

Why this file exists
--------------------
V1's 10th feature ``tbin`` is a venue x local 3-hour-week-bin prior estimated on
the *whole training window*.  For an instance inside the training window that
prior contains check-ins that happen *after* the instance's ``query_time`` -
i.e. it is not strictly point-in-time causal (see docs/LEAKAGE_CHECK.md item 7
and section 4 risk 2).  For val/test instances the training window is entirely
in the past, so V1 is legal there.

V2 replaces that feature with a *point-in-time* version:

    tbin_causal = log( pv_before_t / gb_before_t[b] + 1e-6 )
    pv_before_t = (count(v, bin=b, ts < t) + 0.5) / (count(v, *, ts < t) + 28.0)
    gb_before_t[b] = (count(*, bin=b, ts < t) + 1) / (count(*, ts < t) + N_BINS)

and adds five more causal time priors (hour24 / weekend / roll7 / roll30 /
holiday).  Every counter is evaluated at the instance's ``query_time``; the
target time ``prediction_time`` is never read.

Counting semantics (frozen, locked by tests/test_time_prior.py)
---------------------------------------------------------------
* "strictly before t"  == ``np.searchsorted(ts, t, side="left")``.  A check-in
  whose timestamp equals ``t`` is NOT counted (conservative: same-second
  check-ins at other venues are excluded as well).
* rolling window ``(t-W, t)`` is left-open / right-closed: ``ts == t-W`` is
  excluded, ``ts == t`` is excluded, ``ts == t-W+1`` is included.
* the counters are built from the *whole* cleaned city check-in table, but a
  query at time ``t`` only ever sees events with ``ts < t``.  For val/test
  instances that means V2 may use check-ins that lie *inside* the val/test
  window but are still strictly in the past of the query.  That is causal, but
  it is a different accounting convention than V1 ("train window only") - see
  docs/TIME_PRIOR.md.

Implementation
--------------
Instead of one ``searchsorted`` per (candidate, instance) the events are kept in
one globally time-sorted array and the counters are advanced with monotone
pointers while the instances are visited in increasing ``query_time`` order.
That keeps the *exact* strict-before semantics but costs O(events + candidates)
per city/split instead of O(instances x candidates x log V).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sys
import time
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poi_common import (CITY_TZ, LOG_DIR, N_BINS, OUT_DIR, PROC_DIR, SPLIT_DIR,  # noqa: E402
                        epoch_s, local_week_bins, save_json)
from step4_methods import CityData, _train_lr, iter_instances  # noqa: E402

DAY = 86400
RRF_K = 60.0
BLEND_GRID = (0.0, 0.5, 1.0, 2.0)

CACHE_DIR = os.path.join(OUT_DIR, "cache", "v2")
FEATURE_CACHE_VERSION = "v2-causal-2026-12"

#: V1's 11 feature names (read-only, semantics unchanged).
V1_FEATS = ["freq", "rec", "trans", "spatial", "pop", "time", "cat",
            "share", "top1", "hg", "tbin"]
#: the causal time priors added by V2 (index offset 11 in the feature matrix).
V2_TIME_FEATS = ["tbin_causal", "hour24", "weekend", "roll7", "roll30", "holiday"]
ALL_FEATS = V1_FEATS + V2_TIME_FEATS          # 17 columns

# --------------------------------------------------------------------------- #
# holiday tables (small, built-in - no extra dependency)
# --------------------------------------------------------------------------- #
# US federal holidays, 2012-2013 (observed on the actual date).
HOLIDAYS_US = [
    "2012-01-01", "2012-01-16", "2012-02-20", "2012-05-28", "2012-07-04",
    "2012-09-03", "2012-10-08", "2012-11-11", "2012-11-22", "2012-12-25",
    "2013-01-01", "2013-01-21", "2013-02-18", "2013-05-27", "2013-07-04",
    "2013-09-02", "2013-10-14", "2013-11-11", "2013-11-28", "2013-12-25",
]
# Japanese national holidays, 2012-2013 (incl. 国民の休日 and the Sunday
# substitute holidays 振替休日).
HOLIDAYS_JP = [
    "2012-01-01", "2012-01-02", "2012-01-09", "2012-02-11", "2012-02-23",
    "2012-03-20", "2012-04-29", "2012-04-30", "2012-05-03", "2012-05-04",
    "2012-05-05", "2012-07-16", "2012-08-11", "2012-09-17", "2012-09-23",
    "2012-09-24", "2012-10-08", "2012-11-03", "2012-11-23", "2012-12-23",
    "2012-12-24",
    "2013-01-01", "2013-01-14", "2013-02-11", "2013-02-23", "2013-03-20",
    "2013-04-29", "2013-05-03", "2013-05-04", "2013-05-05", "2013-05-06",
    "2013-07-15", "2013-08-12", "2013-09-19", "2013-09-23", "2013-10-14",
    "2013-11-03", "2013-11-04", "2013-11-23", "2013-12-23",
]

HOLIDAY_SETS = {"NYC": set(HOLIDAYS_US), "TKY": set(HOLIDAYS_JP)}


def holiday_dates(city: str) -> set:
    """Local-date strings (YYYY-MM-DD) that are public holidays in ``city``."""
    return HOLIDAY_SETS[city]


def local_parts(ts, city: str):
    """(hour, weekday, local-date-string) of ``ts`` in the city's local time."""
    arr = np.asarray(ts, dtype=np.int64)
    dt = pd.to_datetime(arr, unit="s", utc=True).tz_convert(CITY_TZ[city])
    hour = dt.hour.to_numpy(dtype=np.int64)
    wd = dt.dayofweek.to_numpy(dtype=np.int64)
    dates = pd.Index(dt.strftime("%Y-%m-%d"))
    return hour, wd, dates


# --------------------------------------------------------------------------- #
# events + causal counters
# --------------------------------------------------------------------------- #
def _events_from_proc(city: str, proc: "pd.DataFrame") -> "CityEvents":
    obj = CityEvents.__new__(CityEvents)
    obj.city = city
    ts_a = epoch_s(proc["timestamp"])
    ven = proc["venue_index"].to_numpy(np.int64)
    order = np.argsort(ts_a, kind="stable")
    obj.ts = np.ascontiguousarray(ts_a[order])
    obj.venue = np.ascontiguousarray(ven[order])
    obj.V = int(obj.venue.max()) + 1
    obj.bin = local_week_bins(obj.ts, city)
    hour, wd, dates = local_parts(obj.ts, city)
    obj.hour = hour.astype(np.int8)
    obj.wkend = (wd >= 5)
    hol = holiday_dates(city)
    obj.hol = np.isin(np.asarray(dates, dtype=object), list(hol))
    obj.n = len(obj.ts)
    return obj


class CityEvents:
    """All cleaned check-ins of one city, sorted by time, with local attributes."""

    def __init__(self, city: str):
        proc = pd.read_csv(os.path.join(PROC_DIR, f"processed_{city}.csv"),
                           usecols=["venue_index", "timestamp"],
                           parse_dates=["timestamp"])
        self.__dict__.update(_events_from_proc(city, proc).__dict__)

    @classmethod
    def from_arrays(cls, city: str, ts, venue) -> "CityEvents":
        """Test helper: build the event table from raw arrays."""
        proc = pd.DataFrame({"venue_index": np.asarray(venue, dtype=np.int64),
                             "timestamp": pd.to_datetime(np.asarray(ts, dtype=np.int64),
                                                        unit="s", utc=True)})
        return _events_from_proc(city, proc)


class CausalCounters:
    """Point-in-time counters over :class:`CityEvents`.

    ``advance(t)`` moves the counters to the state that is valid *strictly
    before* ``t``.  It must be called with non-decreasing ``t``.
    """

    def __init__(self, ev: CityEvents, roll_windows=(7, 30)):
        self.ev = ev
        self.V = ev.V
        self.roll_windows = tuple(roll_windows)
        self.cnt_total = np.zeros(self.V, np.int32)
        self.cnt_bin = np.zeros((self.V, N_BINS), np.int32)
        self.cnt_hour = np.zeros((self.V, 24), np.int32)
        self.cnt_wkend = np.zeros(self.V, np.int32)
        self.cnt_hol = np.zeros(self.V, np.int32)
        self.cnt_le = {w: np.zeros(self.V, np.int32) for w in self.roll_windows}
        self.p_hi = 0
        self.p_le = {w: 0 for w in self.roll_windows}
        self.g_bin = np.zeros(N_BINS, np.int64)
        self.g_hour = np.zeros(24, np.int64)
        self.g_wkend = 0
        self.g_hol = 0
        self.g_total = 0

    # ------------------------------------------------------------------ #
    def advance(self, t: int) -> None:
        ev = self.ev
        t = int(t)
        q_hi = int(np.searchsorted(ev.ts, t, side="left"))   # ts < t
        if q_hi > self.p_hi:
            sl = slice(self.p_hi, q_hi)
            v = ev.venue[sl]
            b = ev.bin[sl]
            np.add.at(self.cnt_bin, (v, b), 1)
            self.cnt_total += np.bincount(v, minlength=self.V).astype(np.int32)
            h = ev.hour[sl]
            np.add.at(self.cnt_hour, (v, h), 1)
            wk = ev.wkend[sl]
            if wk.any():
                np.add.at(self.cnt_wkend, v[wk], 1)
            ho = ev.hol[sl]
            if ho.any():
                np.add.at(self.cnt_hol, v[ho], 1)
            self.g_bin += np.bincount(b, minlength=N_BINS)
            self.g_hour += np.bincount(h, minlength=24)
            self.g_wkend += int(wk.sum())
            self.g_hol += int(ho.sum())
            self.g_total += q_hi - self.p_hi
            self.p_hi = q_hi
        for w in self.roll_windows:
            lim = t - w * DAY
            q_lo = int(np.searchsorted(ev.ts, lim, side="right"))   # ts <= lim
            if q_lo > self.p_le[w]:
                sl = slice(self.p_le[w], q_lo)
                v = ev.venue[sl]
                self.cnt_le[w] += np.bincount(v, minlength=self.V).astype(np.int32)
                self.p_le[w] = q_lo

    # ------------------------------------------------------------------ #
    def features(self, cand, qbin: int, qhour: int, qwkend: bool,
                 qhol: bool) -> "np.ndarray":
        """The six causal time-prior features for one instance's candidates."""
        v = np.asarray(cand, dtype=np.int64)
        tot = self.cnt_total[v].astype(np.float64)
        cb = self.cnt_bin[v, int(qbin)].astype(np.float64)
        ch = self.cnt_hour[v, int(qhour)].astype(np.float64)
        cw = self.cnt_wkend[v].astype(np.float64)
        cly = self.cnt_hol[v].astype(np.float64)
        den = np.maximum(tot, 1.0)
        gb = (self.g_bin + 1.0) / (self.g_total + N_BINS)
        gh = (self.g_hour + 1.0) / (self.g_total + 24)
        g_wr = self.g_wkend / max(self.g_total, 1)
        g_hr = self.g_hol / max(self.g_total, 1)

        pv = (cb + 0.5) / (tot + 28.0)
        f_tbin = np.log(pv / gb[int(qbin)] + 1e-6)
        pv24 = (ch + 0.5) / (tot + 24.0)
        f_hour = np.log(pv24 / gh[int(qhour)] + 1e-6)
        f_wkend = ((cw / den) - g_wr) * (1.0 if qwkend else 0.0)
        r7 = tot - self.cnt_le[7][v].astype(np.float64)
        r30 = tot - self.cnt_le[30][v].astype(np.float64)
        f_roll7 = np.log1p(r7)
        f_roll30 = np.log1p(r30)
        f_hol = ((cly / den) - g_hr) * (1.0 if qhol else 0.0)
        return np.stack([f_tbin, f_hour, f_wkend, f_roll7, f_roll30, f_hol],
                        axis=1).astype(np.float32)


# --------------------------------------------------------------------------- #
# feature cache
# --------------------------------------------------------------------------- #
def _cand_path(city: str, split: str) -> str:
    return os.path.join(OUT_DIR, "candidates", f"{city}_{split}.npz")


def _cache_paths(city: str, split: str):
    d = os.path.join(CACHE_DIR, FEATURE_CACHE_VERSION)
    return (os.path.join(d, f"feats_{city}_{split}.npy"),
            os.path.join(d, f"meta_{city}_{split}.npz"),
            os.path.join(d, f"info_{city}_{split}.json"))


def _iteration_order(users: np.ndarray) -> np.ndarray:
    """Instance order used by ``step4_methods.iter_instances``.

    The split frames are sorted by (user_id, prediction_time), so the
    iteration order is simply "group the contiguous runs of equal user id,
    keep the run order".  Reproducing it here lets the cache keep V1's exact
    row order (so ``v1_replica`` is a faithful reproduction) without a second
    pass over the per-user state machine.
    """
    n = len(users)
    if n == 0:
        return np.zeros(0, np.int64)
    change = np.empty(n, bool)
    change[0] = True
    change[1:] = users[1:] != users[:-1]
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], n)
    out = np.empty(n, np.int64)
    pos = 0
    for a, b in zip(starts, ends):
        k = b - a
        out[pos:pos + k] = np.arange(a, b)
        pos += k
    return out


def build_cache(city: str, split: str, cd: CityData, ev: CityEvents,
                sample: "int | None" = None, seed: int = 0,
                force: bool = False, log=print) -> dict:
    """Build (or reuse) the per-(city, split) feature matrix.

    Columns 0..10 are V1's features (bit-identical to ``CityData.features``),
    columns 11..16 are the causal time priors.
    """
    os.makedirs(os.path.dirname(_cache_paths(city, split)[0]), exist_ok=True)
    feats_path, meta_path, info_path = _cache_paths(city, split)
    if not force and os.path.exists(feats_path) and os.path.exists(meta_path):
        info = json.load(open(info_path, encoding="utf-8"))
        if info.get("cache_version") == FEATURE_CACHE_VERSION:
            log(f"[{city}/{split}] cache hit {feats_path}")
            return info

    z = np.load(_cand_path(city, split))
    ptr_all = z["ptr"]
    n_inst_all = len(z["true"])
    users = z["user"]
    cand_all = z["cand"]          # NB: npz members are re-inflated on every
    qt = z["query_time"].astype(np.int64)   # access -> materialise them once
    order = _iteration_order(users)

    t0 = time.time()
    keep = None
    if split == "train" and sample:
        rng = np.random.default_rng(seed)
        keep = set(rng.choice(n_inst_all, size=min(sample, n_inst_all),
                              replace=False).tolist())
    if keep is None:
        kept_inst = order
    else:
        kept_inst = np.asarray([i for i in order if i in keep], np.int64)
    kept_cand = (ptr_all[kept_inst + 1] - ptr_all[kept_inst]).astype(np.int64)
    cptr = np.concatenate([[0], np.cumsum(kept_cand)]).astype(np.int64)
    n_rows = int(cptr[-1])
    log(f"[{city}/{split}] instances {len(kept_inst)} rows {n_rows} "
        f"(plan {time.time() - t0:.1f}s)")

    feats = np.lib.format.open_memmap(feats_path, mode="w+", dtype=np.float32,
                                      shape=(n_rows, len(ALL_FEATS)))
    # ---- pass 1: V1's 11 features (identical semantics to V1) ---------- #
    t1 = time.time()
    j = 0
    pos = np.full(len(kept_inst), -1, np.int64)
    true_id = np.zeros(len(kept_inst), np.int64)
    for i, t, true, cand, state, _cd in iter_instances(city, split, cd):
        if keep is not None and i not in keep:
            continue
        cnt, last_ts, trans, bin_cnt, u_bin, last, _, _, qbin = state
        f = cd.features(cand, cnt, last_ts, trans, bin_cnt, u_bin, last, t,
                        sum(cnt.values()), qbin)
        a, b = int(cptr[j]), int(cptr[j + 1])
        feats[a:b, :11] = f
        hit = np.flatnonzero(cand == true)
        pos[j] = int(hit[0]) if hit.size else -1
        true_id[j] = int(true)
        j += 1
    log(f"[{city}/{split}] base features {time.time() - t1:.1f}s")

    # ---- pass 2: causal time priors (instances visited in time order) --- #
    t2 = time.time()
    qhour, qwd, qdates = local_parts(qt, city)
    qbin = local_week_bins(qt, city)
    qwkend = qwd >= 5
    hol = holiday_dates(city)
    qhol = np.isin(np.asarray(qdates, dtype=object), list(hol))
    by_time = np.argsort(qt[kept_inst], kind="stable")
    counters = CausalCounters(ev)
    for j in by_time:
        i = int(kept_inst[j])
        counters.advance(int(qt[i]))
        cand = cand_all[ptr_all[i]:ptr_all[i + 1]].astype(np.int64)
        f = counters.features(cand, qbin[i], qhour[i], qwkend[i], qhol[i])
        a, b = int(cptr[j]), int(cptr[j + 1])
        feats[a:b, 11:17] = f
    log(f"[{city}/{split}] causal priors {time.time() - t2:.1f}s")
    feats.flush()
    del feats

    np.savez(meta_path, inst=kept_inst.astype(np.int64), pos=pos,
             true=true_id, cptr=cptr, orig_ptr=ptr_all.astype(np.int64))
    info = dict(city=city, split=split, cache_version=FEATURE_CACHE_VERSION,
                n_inst=int(len(kept_inst)), n_rows=n_rows,
                n_feats=len(ALL_FEATS), feats=ALL_FEATS,
                sample=sample, seed=seed,
                wall_sec=round(time.time() - t0, 1),
                feats_path=feats_path, meta_path=meta_path)
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, default=str)
    log(f"[{city}/{split}] cache written {feats_path}")
    return info


class FeatureCache:
    """Read-only view on a cached feature matrix."""

    def __init__(self, info: dict):
        self.info = info
        self.city = info["city"]
        self.split = info["split"]
        self.flat = np.load(info["feats_path"], mmap_mode="r")
        m = np.load(info["meta_path"])
        self.ptr = m["cptr"].astype(np.int64)
        self.inst = m["inst"].astype(np.int64)
        self.pos = m["pos"].astype(np.int64)
        self.true = m["true"].astype(np.int64)
        self.orig_ptr = m["orig_ptr"].astype(np.int64)
        self.n_inst = len(self.inst)
        self._cand = None

    @property
    def cand(self) -> np.ndarray:
        if self._cand is None:
            # npz members are re-inflated on every access -> materialise once
            self._cand = np.load(_cand_path(self.city, self.split))["cand"]
        return self._cand

    def cand_of(self, j: int) -> np.ndarray:
        i = int(self.inst[j])
        return self.cand[self.orig_ptr[i]:self.orig_ptr[i + 1]]

    def labels(self) -> "np.ndarray":
        y = np.zeros(int(self.ptr[-1]), np.float32)
        ok = self.pos >= 0
        rows = self.ptr[:-1][ok] + self.pos[ok]
        y[rows] = 1.0
        return y

    def cols(self, names) -> "np.ndarray":
        return np.asarray([ALL_FEATS.index(n) for n in names], np.int64)

    def close(self) -> None:
        """Release the memory map (Windows keeps the file locked otherwise)."""
        mm = getattr(self.flat, "_mmap", None)
        if mm is not None:
            mm.close()


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
def train_lr_logged(X: np.ndarray, y: np.ndarray, epochs: int, seed: int):
    """Call V1's ``_train_lr`` unchanged and capture its loss history."""
    buf = io.StringIO()
    with redirect_stdout(buf):
        w, b, mu, sd = _train_lr(X, y, epochs, seed)
    losses = []
    for line in buf.getvalue().splitlines():
        m = re.search(r"epoch\s+(\d+)\s+loss\s+([0-9.]+)", line)
        if m:
            losses.append(float(m.group(2)))
    return w, b, mu, sd, losses


def train_two_stage(cache: FeatureCache, cols: np.ndarray, epochs: int = 8,
                    seed: int = 0, hard_k: int = 50):
    """V1's two-stage pointwise LR restricted to ``cols``.

    Stage 1 trains on every candidate of the sampled training instances;
    stage 2 keeps the true venue plus the ``hard_k`` best stage-1 candidates
    and retrains.  Identical to ``step4_methods.fit`` except that the feature
    columns are a subset and the rows come from the shared cache.

    NOTE on the memory layout: V1 builds its training matrix with
    ``np.concatenate(Fs)`` (C-contiguous ``float32``).  NumPy's ``float32``
    reduction over axis 0 is *layout dependent* - a non-contiguous
    fancy-indexed copy of the very same bytes accumulates differently and
    shifts the standardisation means by up to ~2e-2, which is enough to move
    a handful of instances across the R@10 boundary.  The matrices are
    therefore forced into V1's C-contiguous layout so that ``v1_replica``
    reproduces V1's weights bit-for-bit.
    """
    X = np.ascontiguousarray(np.asarray(cache.flat[:, cols], dtype=np.float32))
    y = cache.labels()
    w, b, mu, sd, loss1 = train_lr_logged(X, y, epochs, seed)
    sc = ((X - mu) / sd) @ w
    rows_keep, y2 = [], []
    ptr = cache.ptr
    for j in range(cache.n_inst):
        if cache.pos[j] < 0:
            continue
        a, bb = int(ptr[j]), int(ptr[j + 1])
        seg = sc[a:bb]
        keep = np.argsort(-seg, kind="stable")[:hard_k]
        tr = int(cache.pos[j])
        if tr not in keep:
            keep = np.append(keep, tr)
        rows_keep.append(a + keep)
        yy = np.zeros(len(keep), np.float32)
        yy[np.flatnonzero(keep == tr)[0]] = 1.0
        y2.append(yy)
    idx = np.concatenate(rows_keep)
    X2 = np.ascontiguousarray(X[idx])
    y2 = np.concatenate(y2)
    w2, b2, mu2, sd2, loss2 = train_lr_logged(X2, y2, epochs, seed + 1)
    info = dict(rows1=int(len(X)), pos_rate1=float(y.mean()),
                rows2=int(len(X2)), pos_rate2=float(y2.mean()),
                loss_stage1=loss1, loss_stage2=loss2,
                epochs=epochs, seed=seed, hard_k=hard_k,
                n_train_inst=cache.n_inst)
    model = dict(w=w2, b=b2, mu=mu2, sd=sd2, cols=cols)
    return model, info


def _segment_ranks(scores: np.ndarray, ptr: np.ndarray, lo: int, hi: int,
                   row0: int) -> np.ndarray:
    """Per-segment competition ranks of every candidate (1 = best, ties broken
    by index order) - identical to V1's ``np.argsort(-s, kind='stable')``."""
    out = np.empty(len(scores), np.int64)
    for j in range(lo, hi):
        a, b = int(ptr[j]), int(ptr[j + 1])
        seg = scores[a - row0:b - row0]
        order = np.argsort(-seg, kind="stable")
        r = np.empty(b - a, np.int64)
        r[order] = np.arange(1, b - a + 1)
        out[a - row0:b - row0] = r
    return out


def _true_ranks(blend: np.ndarray, cache: FeatureCache, lo: int, hi: int,
                row0: int) -> np.ndarray:
    """Rank of the true venue inside the blended score (0 when it is not a
    candidate) - same rule as V1's ``_rank_of_true``: ``1 + #strictly larger``."""
    ptr = cache.ptr
    n = hi - lo
    true_score = np.zeros(n, np.float64)
    ok = cache.pos[lo:hi] >= 0
    rows = ptr[lo:hi][ok] + cache.pos[lo:hi][ok]
    true_score[ok] = blend[rows - row0]
    lens = (ptr[lo + 1:hi + 1] - ptr[lo:hi])
    gt = blend > np.repeat(true_score, lens)
    pref = np.concatenate(([0], np.cumsum(gt)))
    a = ptr[lo:hi] - row0
    b = ptr[lo + 1:hi + 1] - row0
    r = 1 + (pref[b] - pref[a])
    r[~ok] = 0
    return r


def metrics_from_ranks(ranks) -> dict:
    """All-instance metrics (rank 0 = candidate miss = failure)."""
    from step5_metrics import metrics_from_ranks as _m
    return _m(np.asarray(ranks))


def evaluate(cache: FeatureCache, cols: np.ndarray, model: dict,
             blends=BLEND_GRID, chunk: int = 4000):
    """Evaluate the model (and its RRF blends with TF) on ``cache``.

    Returns ``{blend_weight: metrics}`` with the all-instance denominator.
    """
    w, b, mu, sd = model["w"], model["b"], model["mu"], model["sd"]
    ptr = cache.ptr
    flat = cache.flat
    acc = {g: [] for g in blends}
    for lo in range(0, cache.n_inst, chunk):
        hi = min(lo + chunk, cache.n_inst)
        row0, row1 = int(ptr[lo]), int(ptr[hi])
        Xc = np.asarray(flat[row0:row1, :], dtype=np.float32)
        s = ((Xc[:, cols] - mu) / sd) @ w + b
        tf = np.log1p(np.expm1(Xc[:, 0]) * (0.5 + Xc[:, 5]))
        r1 = _segment_ranks(s, ptr, lo, hi, row0)
        r2 = _segment_ranks(tf, ptr, lo, hi, row0)
        for g in blends:
            blend = 1.0 / (RRF_K + r1) + g / (RRF_K + r2)
            acc[g].append(_true_ranks(blend, cache, lo, hi, row0))
    out = {}
    for g in blends:
        r = np.concatenate(acc[g]) if acc[g] else np.zeros(0, np.int64)
        out[g] = metrics_from_ranks(r)
    return out


# --------------------------------------------------------------------------- #
# ablation
# --------------------------------------------------------------------------- #
ABLATION_VARIANTS = [
    ("v1_replica", V1_FEATS),
    ("causal_tbin", V1_FEATS[:10] + ["tbin_causal"]),
    ("causal_tbin_hour24", V1_FEATS[:10] + ["tbin_causal", "hour24"]),
    ("causal_tbin_weekend", V1_FEATS[:10] + ["tbin_causal", "weekend"]),
    ("causal_tbin_roll7", V1_FEATS[:10] + ["tbin_causal", "roll7"]),
    ("causal_tbin_roll30", V1_FEATS[:10] + ["tbin_causal", "roll30"]),
    ("full", V1_FEATS[:10] + V2_TIME_FEATS),
]


def run_ablation(city: str, train_cache: FeatureCache, val_cache: FeatureCache,
                 epochs: int = 8, seed: int = 0, hard_k: int = 50,
                 variants=None, log=print) -> list:
    rows = []
    for name, feats in (variants or ABLATION_VARIANTS):
        cols = train_cache.cols(feats)
        t0 = time.time()
        model, info = train_two_stage(train_cache, cols, epochs, seed, hard_k)
        res = evaluate(val_cache, cols, model)
        best = max(res, key=lambda g: (res[g]["mrr"], res[g]["recall_at_10"]))
        met = res[best]
        wall = time.time() - t0
        row = dict(city=city, variant=name, feature_set="+".join(feats),
                   n_train_used=int(train_cache.n_inst), n_epochs=epochs,
                   wall_sec=round(wall, 1),
                   **{f"val_recall@{k}": met[f"recall_at_{k}"]
                      for k in (1, 5, 10)},
                   val_mrr=met["mrr"],
                   note=(f"blend_w={best} selected on val by MRR; "
                         f"stage1_rows={info['rows1']}; stage2_rows={info['rows2']}; "
                         f"final_loss={info['loss_stage2'][-1] if info['loss_stage2'] else 'NA'}"))
        rows.append(row)
        log(f"[{city}] {name:24s} val_mrr={met['mrr']:.4f} "
            f"R@1={met['recall_at_1']:.4f} R@10={met['recall_at_10']:.4f} "
            f"blend={best} {wall:.0f}s")
    return rows


# --------------------------------------------------------------------------- #
# final model + rank files
# --------------------------------------------------------------------------- #
def apply_split(city: str, split: str, cache: FeatureCache, model: dict,
                cols: np.ndarray, blend_w: float, cd: CityData,
                out_path: str, chunk: int = 4000, log=print) -> "pd.DataFrame":
    """Score a split, fuse with TF by RRF and write the independent rank file."""
    w, b, mu, sd = model["w"], model["b"], model["mu"], model["sd"]
    ptr = cache.ptr
    flat = cache.flat
    n_inst = cache.n_inst
    ranks = np.zeros(n_inst, np.int64)
    top10 = [None] * n_inst
    t0 = time.time()
    for lo in range(0, n_inst, chunk):
        hi = min(lo + chunk, n_inst)
        row0, row1 = int(ptr[lo]), int(ptr[hi])
        Xc = np.asarray(flat[row0:row1, :], dtype=np.float32)
        s = ((Xc[:, cols] - mu) / sd) @ w + b
        tf = np.log1p(np.expm1(Xc[:, 0]) * (0.5 + Xc[:, 5]))
        r1 = _segment_ranks(s, ptr, lo, hi, row0)
        r2 = _segment_ranks(tf, ptr, lo, hi, row0)
        blend = 1.0 / (RRF_K + r1) + blend_w / (RRF_K + r2)
        ranks[lo:hi] = _true_ranks(blend, cache, lo, hi, row0)
        for j in range(lo, hi):
            a, bb = int(ptr[j]), int(ptr[j + 1])
            order = np.argsort(-blend[a - row0:bb - row0], kind="stable")[:10]
            top10[j] = " ".join(str(int(x)) for x in cache.cand_of(j)[order])
    log(f"[{city}/{split}] scored {n_inst} instances in {time.time() - t0:.1f}s")

    sp = pd.read_csv(os.path.join(SPLIT_DIR, f"{city}_{split}.csv"),
                     parse_dates=["query_time", "prediction_time"])
    rows = []
    for j in range(n_inst):
        i = int(cache.inst[j])
        true = int(cache.true[j])
        rows.append(dict(
            city=city, inst=i,
            user_id=sp.at[i, "user_id"],
            prediction_time=pd.Timestamp(sp.at[i, "prediction_time"]).strftime("%Y-%m-%dT%H:%M:%SZ"),
            query_time=pd.Timestamp(sp.at[i, "query_time"]).strftime("%Y-%m-%dT%H:%M:%SZ"),
            true_location=str(cd.venue_id[true]),
            cand_size=int(ptr[j + 1] - ptr[j]),
            rank_V2=int(ranks[j]),
            top10_v2=top10[j]))
    df = pd.DataFrame(rows).sort_values("inst").reset_index(drop=True)
    df.to_csv(out_path, index=False)
    log(f"[{city}/{split}] wrote {out_path} ({len(df)} rows)")
    return df


def write_ablation_table(out_path: "str | None" = None, log=print) -> "pd.DataFrame":
    """Rebuild ``outputs/v2_ablation.csv`` from the per-city history files.

    Reading the per-city logs (instead of only the rows of the current run)
    keeps every city in the table when the cities are processed one after the
    other.
    """
    out_path = out_path or os.path.join(OUT_DIR, "v2_ablation.csv")
    rows = []
    for city in ("NYC", "TKY"):
        path = os.path.join(LOG_DIR, f"v2_history_{city}.json")
        if not os.path.exists(path):
            continue
        hist = json.load(open(path, encoding="utf-8"))
        rows.extend(hist.get("ablation", []))
    cols = ["city", "variant", "feature_set", "n_train_used", "n_epochs",
            "wall_sec", "val_recall@1", "val_recall@5", "val_recall@10",
            "val_mrr", "note"]
    tab = pd.DataFrame(rows, columns=cols)
    tab.to_csv(out_path, index=False)
    log(f"wrote {out_path} ({len(tab)} rows)")
    return tab


# --------------------------------------------------------------------------- #
# metrics table
# --------------------------------------------------------------------------- #
def build_metrics_table(out_path: str, log=print) -> "pd.DataFrame":
    """Write outputs/v2_metrics.csv: the existing metrics table + V2 rows.

    The pre-existing rows are recomputed with the *same* code path that
    produced ``outputs/metrics_table.csv`` (``method_registry.load_rank_frame``
    + ``step5_metrics.metrics_from_ranks``) so that they are identical by
    construction; a cross-check against the stored table is printed.
    """
    import method_registry
    from step5_metrics import metrics_from_ranks as _m
    # V2 is a registered method since v1.5, so the registry list already
    # contains it.  The explicit "V2" is kept as a fallback for the case
    # where the registry predates the V2 registration, but it must not
    # produce a duplicate row in the table.
    methods = list(method_registry.METHODS)
    if "V2" not in methods:
        methods.append("V2")
    rows = []
    frames = {}
    for city in method_registry.CITIES:
        for split in method_registry.SPLITS:
            df = method_registry.load_rank_frame(city, split)
            frames[(city, split)] = df
            for m in methods:
                col = method_registry.rank_column(m)
                if col not in df.columns:
                    continue
                met = _m(df[col].to_numpy())
                rows.append(dict(city=city, split=split, method=m, **met))
    for m in methods:
        chunks = []
        ok = True
        for city in method_registry.CITIES:
            df = frames.get((city, "test"))
            col = method_registry.rank_column(m)
            if df is None or col not in df.columns:
                ok = False
                break
            chunks.append(df[col].to_numpy())
        if not ok:
            continue
        met = _m(np.concatenate(chunks))
        rows.append(dict(city="ALL", split="test", method=m, **met))
    tab = pd.DataFrame(rows, columns=["city", "split", "method", "n",
                                       "candidate_recall", "recall_at_1",
                                       "recall_at_5", "recall_at_10", "mrr"])
    tab.to_csv(out_path, index=False)
    log(f"wrote {out_path} ({len(tab)} rows)")

    ref_path = os.path.join(OUT_DIR, "metrics_table.csv")
    if os.path.exists(ref_path):
        ref = pd.read_csv(ref_path)
        merged = ref.merge(tab, on=["city", "split", "method"], how="left",
                           suffixes=("_ref", "_new"))
        for col in ("candidate_recall", "recall_at_1", "recall_at_5",
                    "recall_at_10", "mrr"):
            diff = (merged[f"{col}_ref"] - merged[f"{col}_new"]).abs()
            bad = int((diff > 1e-9).sum())
            log(f"  drift check {col}: {bad} of {len(merged)} rows differ")
    return tab


def paired_v1_v2(city: str, split: str) -> dict:
    """Instance-paired comparison of V1 and V2 on the same instances."""
    from step5_metrics import metrics_from_ranks as _m
    v1 = pd.read_csv(os.path.join(OUT_DIR, f"v1_ranks_{city}_{split}.csv"))
    v2 = pd.read_csv(os.path.join(OUT_DIR, f"v1_ranks_v2_{city}_{split}.csv"))
    m = v1[["inst", "rank_V1"]].merge(v2[["inst", "rank_V2"]], on="inst")
    a = m["rank_V1"].to_numpy(np.int64)
    b = m["rank_V2"].to_numpy(np.int64)
    hit_a, hit_b = a > 0, b > 0
    win = int((hit_a & hit_b & (b < a)).sum())
    loss = int((hit_a & hit_b & (b > a)).sum())
    tie = int((hit_a & hit_b & (b == a)).sum())
    met_a, met_b = _m(a), _m(b)
    # two-sided sign test on the instances where the two ranks are comparable
    n_win_loss = win + loss
    p_sign = float("nan")
    if n_win_loss:
        from scipy.stats import binomtest
        p_sign = float(binomtest(win, n_win_loss, 0.5).pvalue)
    return dict(city=city, split=split, n=int(len(m)),
                v1=dict(mrr=met_a["mrr"], recall_at_1=met_a["recall_at_1"],
                        recall_at_5=met_a["recall_at_5"],
                        recall_at_10=met_a["recall_at_10"],
                        candidate_recall=met_a["candidate_recall"]),
                v2=dict(mrr=met_b["mrr"], recall_at_1=met_b["recall_at_1"],
                        recall_at_5=met_b["recall_at_5"],
                        recall_at_10=met_b["recall_at_10"],
                        candidate_recall=met_b["candidate_recall"]),
                mrr_delta=round(met_b["mrr"] - met_a["mrr"], 4),
                win=win, tie=tie, loss=loss, n_win_loss=n_win_loss,
                sign_test_p=p_sign,
                v1_hit_only=int((hit_a & ~hit_b).sum()),
                v2_hit_only=int((~hit_a & hit_b).sum()),
                note=("win/loss counted on instances where both methods hit the "
                      "candidate set; sign_test_p is a two-sided binomial sign "
                      "test on those instances; candidate_recall is identical "
                      "by construction (same candidate sets)"))


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def run_city(city: str, epochs: int = 8, seed: int = 0, hard_k: int = 50,
             sample: int = 20000, log=print) -> dict:
    t_start = time.time()
    cd = CityData(city)
    ev = CityEvents(city)
    log(f"[{city}] CityData+events ready ({time.time() - t_start:.1f}s), "
        f"V={ev.V} events={ev.n}")

    train_info = build_cache(city, "train", cd, ev, sample=sample, seed=seed, log=log)
    val_info = build_cache(city, "val", cd, ev, log=log)
    test_info = build_cache(city, "test", cd, ev, log=log)
    train_cache = FeatureCache(train_info)
    val_cache = FeatureCache(val_info)
    test_cache = FeatureCache(test_info)

    ab_rows = run_ablation(city, train_cache, val_cache, epochs, seed, hard_k, log=log)
    # ``v1_replica`` is an ablation reference only: its old tbin prior is not
    # strictly causal, so it must never become the shipped V2 model.
    strict_rows = [r for r in ab_rows
                   if "tbin" not in dict(ABLATION_VARIANTS)[r["variant"]]]
    if not strict_rows:
        raise RuntimeError("no strictly causal V2 variant available")
    best = max(strict_rows, key=lambda r: (r["val_mrr"], r["val_recall@10"]))
    variant = best["variant"]
    feats = dict(ABLATION_VARIANTS)[variant]
    if "tbin" in feats:
        raise AssertionError("V2 must not ship the old tbin feature")
    cols = train_cache.cols(feats)
    log(f"[{city}] selected variant '{variant}' on val MRR={best['val_mrr']}")

    model, info = train_two_stage(train_cache, cols, epochs, seed, hard_k)
    res = evaluate(val_cache, cols, model)
    blend_w = max(res, key=lambda g: (res[g]["mrr"], res[g]["recall_at_10"]))
    log(f"[{city}] final blend_w={blend_w} (val mrr {res[blend_w]['mrr']})")

    hist = dict(city=city, config=None, ablation=ab_rows,
                selected_variant=variant, selected_feats=feats,
                blend_w=blend_w, blend_grid_val={str(g): res[g] for g in res},
                training=info,
                feature_cache=dict(train=train_info.get("feats_path"),
                                   val=val_info.get("feats_path"),
                                   test=test_info.get("feats_path"),
                                   cache_version=FEATURE_CACHE_VERSION),
                wall_sec=round(time.time() - t_start, 1))
    for split, cache in (("val", val_cache), ("test", test_cache)):
        out_path = os.path.join(OUT_DIR, f"v1_ranks_v2_{city}_{split}.csv")
        apply_split(city, split, cache, model, cols, blend_w, cd, out_path, log=log)

    config = dict(city=city, method="V2", feats=feats, blend_w=blend_w,
                  rrf_k=RRF_K, epochs=epochs, seed=seed, hard_k=hard_k,
                  train_sample=sample, n_train_inst=int(train_cache.n_inst),
                  variant=variant, cache_version=FEATURE_CACHE_VERSION,
                  selected_on="val MRR (variant) and val MRR (blend weight)",
                  # stage-2 weights so that rank_V2 can be recomputed from the
                  # cached features without retraining
                  model=dict(w=[float(x) for x in model["w"]],
                             b=float(model["b"]),
                             mu=[float(x) for x in model["mu"]],
                             sd=[float(x) for x in model["sd"]]))
    config["config_hash"] = hashlib.sha256(
        json.dumps({k: v for k, v in config.items() if k != "config_hash"},
                   sort_keys=True, default=str).encode()).hexdigest()[:16]
    hist["config"] = config
    save_json(config, f"v2_config_{city}.json")
    save_json(hist, f"v2_history_{city}.json")
    for split in ("val", "test"):
        save_json(paired_v1_v2(city, split), f"v2_paired_{city}_{split}.json")
    log(f"[{city}] done in {time.time() - t_start:.1f}s")
    return dict(ablation=ab_rows, config=config)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="V2: strictly causal time priors")
    ap.add_argument("stage", choices=["cache", "ablate", "all", "metrics"])
    ap.add_argument("--city", default="NYC,TKY")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hard-k", type=int, default=50)
    ap.add_argument("--sample", type=int, default=20000)
    args = ap.parse_args(argv)
    cities = args.city.split(",")

    if args.stage in ("cache", "all"):
        for city in cities:
            cd = CityData(city)
            ev = CityEvents(city)
            build_cache(city, "train", cd, ev, sample=args.sample, seed=args.seed)
            build_cache(city, "val", cd, ev)
            build_cache(city, "test", cd, ev)
    if args.stage in ("ablate", "all"):
        for city in cities:
            run_city(city, args.epochs, args.seed, args.hard_k, args.sample)
        write_ablation_table()
    if args.stage in ("metrics", "all"):
        build_metrics_table(os.path.join(OUT_DIR, "v2_metrics.csv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
