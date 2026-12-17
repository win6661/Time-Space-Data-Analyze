"""Step 3: time-aware candidate set construction (K=300, frozen design).

Frozen design (members 2/3 must not change the outputs of this file)
--------------------------------------------------------------------
For query time t (the timestamp of the last observed check-in; the target
check-in's own timestamp is never used) the candidate set is filled in this
priority order:

  1. REPEAT  : the user's own venues before t, by visit frequency desc,
               ties broken by most recent visit                       (<=150)
  2. SPATIAL : venues within RADIUS_KM of the last visited venue, nearest
               first, that already existed at t                          (<=100)
  3. POPULAR : the day-granular top-POP_N global venues that already
               existed at t                                            (rest)

Every venue additionally satisfies "global first appearance <= t", so a venue
that only appears later in the dataset can never be a candidate, and the ground
truth is never inserted. Candidate recall (containment rate) is reported as a
first-class metric.

Outputs
-------
outputs/candidates/<CITY>_<split>.npz
    inst (N,), user (N,), query_time (N,), time (N, target_time) int64 epoch s,
    true (N,) int32,
    cand (int32 flat, concatenated), ptr (N+1,) offsets into cand
outputs/candidates/<CITY>_<split>_sample.csv   first 2000 rows, human readable
"""
from __future__ import annotations

import heapq
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poi_common import (PROC_DIR, SPLIT_DIR, OUT_DIR, GridIndex, epoch_s,  # noqa: E402
                        haversine_km, save_json)

K = 300
N_REPEAT = 150
N_SPATIAL = 100
POP_N = 200
RADIUS_KM = 1.5
DAY = 86400


def build(city: str, split: str):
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
    tops = np.zeros((n_days + 1, POP_N), np.int32)
    cur = 0
    for day in range(n_days + 1):
        while cur < len(order) and dday[cur] < day:  # strictly earlier days: no same-day future
            cum[vord[cur]] += 1
            cur += 1
        nz = np.flatnonzero(cum)
        if len(nz):
            k = min(POP_N, len(nz))
            tops[day, :k] = nz[np.argsort(-cum[nz], kind="stable")[:k]]

    sp = pd.read_csv(os.path.join(SPLIT_DIR, f"{city}_{split}.csv"),
                     parse_dates=["query_time", "prediction_time"]).sort_values(
        ["user_id", "prediction_time"]).reset_index(drop=True)
    query_times = epoch_s(sp["query_time"])
    target_times = epoch_s(sp["prediction_time"])
    trues = sp["true_location"].to_numpy(np.int32)
    user_hist = {int(u): (g["venue_index"].to_numpy(np.int64), g["ts"].to_numpy())
                 for u, g in proc.groupby("user_id")}

    near_cache: dict[int, np.ndarray] = {}
    flats: list[np.ndarray] = []
    ptrs = [0]
    hit = 0
    sizes = []

    for uid, g in sp.groupby("user_id", sort=False):
        vs, us = user_hist[int(uid)]
        cnt: dict[int, int] = {}
        last_seen: dict[int, int] = {}
        ptr = 0
        for i in g.index.to_numpy():
            t = int(query_times[i])
            # Include the last observed check-in (t == query_time), but never
            # the target check-in, whose timestamp is strictly later.
            while ptr < len(us) and us[ptr] <= t:
                v = int(vs[ptr])
                cnt[v] = cnt.get(v, 0) + 1
                last_seen[v] = int(us[ptr])
                ptr += 1

            top_freq = heapq.nlargest(
                N_REPEAT, cnt.items(),
                key=lambda kv: (kv[1], last_seen.get(kv[0], -1), -kv[0]),
            )
            row = [v for v, _ in top_freq]
            seen = set(row)

            if ptr:
                last = int(vs[ptr - 1])
                near = near_cache.get(last)
                if near is None:
                    ids = grid.within(lat[last], lon[last], RADIUS_KM)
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
                    if added >= N_SPATIAL:
                        break

            day = min(int((t - day0) // DAY), n_days)
            for x in tops[day]:
                if len(row) >= K:
                    break
                x = int(x)
                if x < 0 or x in seen or first_ts[x] > t:
                    continue
                row.append(x)
                seen.add(x)

            arr = np.asarray(row, dtype=np.int32)
            flats.append(arr)
            ptrs.append(ptrs[-1] + len(arr))
            hit += int(trues[i]) in seen
            sizes.append(len(arr))

    cand = np.concatenate(flats) if flats else np.zeros(0, np.int32)
    base = os.path.join(OUT_DIR, "candidates", f"{city}_{split}")
    os.makedirs(os.path.dirname(base), exist_ok=True)
    np.savez_compressed(base + ".npz", inst=np.arange(len(sp), dtype=np.int32),
                        user=sp["user_id"].to_numpy(np.int32),
                        time=target_times.astype(np.int64),
                        query_time=query_times.astype(np.int64), true=trues,
                        cand=cand, ptr=np.asarray(ptrs, dtype=np.int64))

    n0 = min(2000, len(sp))
    pd.DataFrame({
        "inst_id": np.arange(n0, dtype=np.int32),
        "user_id": sp["user_id"].to_numpy()[:n0],
        "query_time": sp["query_time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy()[:n0],
        "prediction_time": sp["prediction_time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy()[:n0],
        "true_location": trues[:n0],
        "cand_ids": [" ".join(map(str, cand[ptrs[i]:ptrs[i + 1]])) for i in range(n0)],
    }).to_csv(base + "_sample.csv", index=False)

    stats = dict(city=city, split=split, instances=int(len(sp)), K=K,
                 candidate_recall=round(hit / max(1, len(sp)), 4),
                 size_mean=round(float(np.mean(sizes)), 1),
                 size_p95=float(np.percentile(sizes, 95)), size_max=int(max(sizes)))
    save_json(stats, f"candidates_{city}_{split}.json")
    print(stats)
    return stats


if __name__ == "__main__":
    city = sys.argv[1] if len(sys.argv) > 1 else "NYC"
    splits = sys.argv[2].split(",") if len(sys.argv) > 2 else ["train", "val", "test"]
    for s in splits:
        build(city, s)
