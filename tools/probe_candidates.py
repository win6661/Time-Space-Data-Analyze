"""Probe: how much of the ground truth can each candidate pool cover?

Usage: python tools/probe_candidates.py NYC [n_sample]
Prints pool coverage for the test split so K=20 pool design can be tuned
before the official step3 run. Not part of the deliverable pipeline.
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from poi_common import PROC_DIR, SPLIT_DIR, OUT_DIR, GridIndex  # noqa: E402

DAY = 86400


def main(city="NYC", n_sample=4000):
    ven = pd.read_csv(os.path.join(PROC_DIR, f"venues_{city}.csv")).sort_values("venue_index")
    lat = ven["lat"].to_numpy(float)
    lon = ven["lon"].to_numpy(float)
    V = len(lat)
    grid = GridIndex(lat, lon)
    proc = pd.read_csv(os.path.join(PROC_DIR, f"processed_{city}.csv"),
                       usecols=["user_id", "venue_index", "timestamp"])
    proc["ts"] = pd.to_datetime(proc["timestamp"]).astype("int64") // 10**9
    proc = proc.sort_values(["user_id", "ts"]).reset_index(drop=True)
    first_ts = np.full(V, 2**62, np.int64)
    np.minimum.at(first_ts, proc["venue_index"].to_numpy(np.int64), proc["ts"].to_numpy())

    # category table: venue -> category (mode)
    cat = (pd.read_csv(os.path.join(PROC_DIR, f"processed_{city}.csv"),
                       usecols=["venue_index", "category_name"])
           .drop_duplicates("venue_index").set_index("venue_index")["category_name"])
    cat_id = cat.astype("category").cat.codes.to_numpy()
    by_cat = {}
    for v, c in enumerate(cat_id):
        by_cat.setdefault(c, []).append(v)
    by_cat = {k: np.array(v) for k, v in by_cat.items()}

    day0 = int(proc["ts"].min())
    n_days = int((proc["ts"].max() - day0) // DAY) + 1
    order = np.argsort(proc["ts"].to_numpy(), kind="stable")
    d = ((proc["ts"].to_numpy()[order] - day0) // DAY).astype(np.int64)
    vv = proc["venue_index"].to_numpy()[order]
    tmp = np.zeros(V, np.int32)
    tops = np.zeros((n_days + 1, 300), np.int32)
    cur = 0
    for day in range(n_days + 1):
        while cur < len(order) and d[cur] <= day:
            tmp[vv[cur]] += 1
            cur += 1
        nz = np.flatnonzero(tmp)
        if len(nz):
            k = min(300, len(nz))
            tops[day, :k] = nz[np.argsort(-tmp[nz], kind="stable")[:k]]

    sp = pd.read_csv(os.path.join(SPLIT_DIR, f"{city}_test.csv"))
    rng = np.random.default_rng(0)
    idx = rng.choice(len(sp), size=min(n_sample, len(sp)), replace=False)
    sp = sp.iloc[idx]

    user_pos = {}
    for uid, g in proc.groupby("user_id"):
        user_pos[uid] = (g["venue_index"].to_numpy(), g["ts"].to_numpy())

    cov = dict(recent10=0, freq20=0, freq50=0, all50=0, spatial1=0, spatial3=0,
               pop200=0, cat2=0, recent_spatial=0, recent_spatial_freq=0,
               recent_spatial_freq_pop=0, best_union=0)
    n = 0
    for r in sp.itertuples(index=False):
        hist = [int(x) for x in str(r.hist_sequence).split()]
        t = int(pd.Timestamp(r.prediction_time).timestamp())
        true_v = int(r.true_location)
        day = min(int((t - day0) // DAY), n_days)
        n += 1

        recent10 = set(list(dict.fromkeys(reversed(hist)))[:10])
        vs, ts_u = user_pos[r.user_id]
        past = vs[ts_u < t]
        cnt = pd.Series(past).value_counts()
        freq20 = set(cnt.index[:20])
        freq50 = set(cnt.index[:50])
        all50 = set(cnt.index[:50])
        pop200 = set(tops[day][tops[day] > 0].tolist())
        if hist:
            a, b = lat[hist[-1]], lon[hist[-1]]
            near = grid.within(a, b, 1.0)
            spatial1 = {int(x) for x in near if first_ts[x] <= t}
            near3 = grid.within(a, b, 3.0)
            spatial3 = {int(x) for x in near3 if first_ts[x] <= t}
            c = cat_id[hist[-1]]
            cand_c = by_cat.get(c, np.array([], dtype=int))
            cat2 = {int(x) for x in cand_c if first_ts[x] <= t}
            dd = np.abs(lat[cand_c] - a) + np.abs(lon[cand_c] - b) if len(cand_c) else np.array([])
            if len(cand_c):
                cat2 = set(int(cand_c[j]) for j in np.argsort(dd)[:100] if first_ts[cand_c[j]] <= t)
        else:
            spatial1 = spatial3 = cat2 = set()

        cov["recent10"] += true_v in recent10
        cov["freq20"] += true_v in freq20
        cov["freq50"] += true_v in freq50
        cov["spatial1"] += true_v in spatial1
        cov["spatial3"] += true_v in spatial3
        cov["pop200"] += true_v in pop200
        cov["cat2"] += true_v in cat2
        u1 = recent10 | spatial1
        u2 = recent10 | spatial1 | freq50
        u3 = recent10 | spatial1 | freq50 | cat2 | pop200
        cov["recent_spatial"] += true_v in u1
        cov["recent_spatial_freq"] += true_v in u2
        cov["recent_spatial_freq_pop"] += true_v in u3
        cov["best_union"] += true_v in u3

    print(f"{city} test sample n={n}")
    for k, v in cov.items():
        print(f"  {k:26s} {v / n:.3f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "NYC",
         int(sys.argv[2]) if len(sys.argv) > 2 else 4000)