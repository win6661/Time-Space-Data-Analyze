"""Step 3b: candidate-set sweep (size K / strategy ablations) -> docs/figures.

For a given (K, n_repeat, n_spatial, pop_n, radius) config, rebuild candidate sets
on one split and report containment recall + mean size. Used for fig3 and the
"candidate design" table in the report; the frozen production design is K=300 in
step3_candidates.py and must stay unchanged.
"""
from __future__ import annotations

import heapq
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poi_common import (PROC_DIR, SPLIT_DIR, OUT_DIR, GridIndex, epoch_s,  # noqa: E402
                        haversine_km, save_json)

DAY = 86400


def recall_for(city: str, split: str, K: int, n_repeat: int, n_spatial: int,
               pop_n: int, radius: float) -> dict:
    ven = pd.read_csv(os.path.join(PROC_DIR, f"venues_{city}.csv")).sort_values("venue_index")
    lat = ven["lat"].to_numpy(float)
    lon = ven["lon"].to_numpy(float)
    V = len(lat)
    grid = GridIndex(lat, lon)

    proc = pd.read_csv(os.path.join(PROC_DIR, f"processed_{city}.csv"),
                       usecols=["user_id", "venue_index", "timestamp"])
    proc["ts"] = epoch_s(pd.to_datetime(proc["timestamp"]))
    proc = proc.sort_values(["user_id", "ts"]).reset_index(drop=True)
    ts_all = proc["ts"].to_numpy()
    v_all = proc["venue_index"].to_numpy(np.int64)
    first_ts = np.full(V, 2**62, np.int64)
    np.minimum.at(first_ts, v_all, ts_all)

    day0 = int(ts_all.min())
    n_days = int((ts_all.max() - day0) // DAY) + 1
    order = np.argsort(ts_all, kind="stable")
    dday = ((ts_all[order] - day0) // DAY).astype(np.int64)
    vord = v_all[order]
    cum = np.zeros(V, np.int64)
    tops = np.zeros((n_days + 1, max(pop_n, 1)), np.int32)
    cur = 0
    for day in range(n_days + 1):
        # Strictly earlier days: the v1.1 leak fix must also apply to the sweep.
        while cur < len(order) and dday[cur] < day:
            cum[vord[cur]] += 1
            cur += 1
        nz = np.flatnonzero(cum)
        if len(nz):
            k = min(pop_n, len(nz))
            tops[day, :k] = nz[np.argsort(-cum[nz], kind="stable")[:k]]

    sp = pd.read_csv(os.path.join(SPLIT_DIR, f"{city}_{split}.csv"),
                     parse_dates=["query_time", "prediction_time"]).sort_values(
        ["user_id", "prediction_time"]).reset_index(drop=True)
    times = epoch_s(sp["query_time"])
    trues = sp["true_location"].to_numpy(np.int32)
    user_hist = {int(u): (g["venue_index"].to_numpy(np.int64), g["ts"].to_numpy())
                 for u, g in proc.groupby("user_id")}
    near_cache = {}
    hit, sizes = 0, []
    row_idx = 0
    for uid, g in sp.groupby("user_id", sort=False):
        vs, us = user_hist[int(uid)]
        cnt, last_seen, ptr = {}, {}, 0
        for i in g.index.to_numpy():
            t = int(times[i])
            while ptr < len(us) and us[ptr] <= t:
                v = int(vs[ptr])
                cnt[v] = cnt.get(v, 0) + 1
                last_seen[v] = int(us[ptr])
                ptr += 1
            row = [v for v, _ in heapq.nlargest(
                n_repeat, cnt.items(),
                key=lambda kv: (kv[1], last_seen.get(kv[0], -1), -kv[0]))]
            seen = set(row)
            if ptr and n_spatial:
                last = int(vs[ptr - 1])
                near = near_cache.get(last)
                if near is None:
                    ids = grid.within(lat[last], lon[last], radius)
                    if len(ids):
                        dd = haversine_km(lat[last], lon[last], lat[ids], lon[ids])
                        ids = ids[np.argsort(dd, kind="stable")]
                    near = ids.astype(np.int32)
                    near_cache[last] = near
                added = 0
                for x in near:
                    x = int(x)
                    if x in seen or first_ts[x] > t:
                        continue
                    row.append(x)
                    seen.add(x)
                    added += 1
                    if added >= n_spatial:
                        break
            if pop_n:
                day = min(int((t - day0) // DAY), n_days)
                for x in tops[day]:
                    if len(row) >= K:
                        break
                    x = int(x)
                    if x < 0 or x in seen or first_ts[x] > t:
                        continue
                    row.append(x)
                    seen.add(x)
            hit += int(trues[row_idx]) in seen
            sizes.append(len(row))
            row_idx += 1
    n = len(trues)
    return dict(city=city, split=split, K=K, n_repeat=n_repeat, n_spatial=n_spatial,
                pop_n=pop_n, radius=radius, n=n,
                candidate_recall=round(hit / n, 4), size_mean=round(float(np.mean(sizes)), 1))


CONFIGS = []
for K, rep, spa, pop in [(20, 10, 7, 20), (50, 25, 17, 50), (100, 50, 33, 100),
                         (200, 100, 67, 200), (300, 150, 100, 200), (500, 250, 167, 200)]:
    CONFIGS.append(dict(K=K, n_repeat=rep, n_spatial=spa, pop_n=pop, radius=1.5))
CONFIGS += [
    dict(K=300, n_repeat=300, n_spatial=0, pop_n=0, radius=1.5),      # freq only
    dict(K=300, n_repeat=150, n_spatial=150, pop_n=0, radius=1.5),    # freq + spatial
    dict(K=300, n_repeat=150, n_spatial=0, pop_n=150, radius=1.5),    # freq + popular
    dict(K=300, n_repeat=150, n_spatial=100, pop_n=200, radius=3.0),  # larger radius
]


def main():
    city = sys.argv[1] if len(sys.argv) > 1 else "NYC"
    rows = []
    for c in CONFIGS:
        r = recall_for(city, "val", **c)
        rows.append(r)
        print(json.dumps(r), flush=True)
    save_json(rows, f"candidate_sweep_{city}.json")


if __name__ == "__main__":
    main()
