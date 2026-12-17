"""Step 2: clean raw check-ins, build the point-in-time instances and the time split.

Outputs
-------
data/processed/processed_<CITY>.csv  cleaned full check-in table
data/processed/venues.csv              venue id -> integer index, coordinates
data/splits/train.csv, val.csv, test.csv
logs/build_stats.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poi_common import (  # noqa: E402
    LOG_DIR, PROC_DIR, SPLIT_DIR, MIN_HISTORY, MIN_TRAIN_CHECKINS,
    TRAIN_FRAC, VAL_FRAC, load_raw, save_json,
)

# Consecutive check-ins at the same venue within this gap are treated as one visit.
DEDUP_GAP_MIN = 10
HIST_CAP = 30

BBOX = {
    "NYC": (40.30, 41.10, -74.40, -73.50),
    "TKY": (35.20, 36.10, 139.00, 140.30),
}


def clean(df: pd.DataFrame, city: str) -> tuple[pd.DataFrame, dict]:
    s: dict = {}
    s["raw_rows"] = int(len(df))
    s["missing"] = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()}
    s["bad_timestamp"] = int(df["timestamp"].isna().sum())
    df = df[df["timestamp"].notna()].copy()

    lat0, lat1, lon0, lon1 = BBOX[city]
    in_box = df["lat"].between(lat0, lat1) & df["lon"].between(lon0, lon1)
    s["out_of_bbox"] = int((~in_box).sum())
    s["bad_coords"] = int((df["lat"].isna() | df["lon"].isna()).sum())
    df = df[in_box & df["lat"].notna() & df["lon"].notna()].copy()

    dup_key = ["user_id", "venue_id", "timestamp"]
    dup = df.duplicated(subset=dup_key, keep="first")
    s["exact_duplicates"] = int(dup.sum())
    df = df[~dup].copy()

    df = df.sort_values(["user_id", "timestamp", "venue_id"]).reset_index(drop=True)

    # Collapse consecutive same-venue check-ins (visit refresh) within DEDUP_GAP_MIN.
    prev_venue = df.groupby("user_id")["venue_id"].shift(1)
    prev_ts = df.groupby("user_id")["timestamp"].shift(1)
    gap_min = (df["timestamp"] - prev_ts).dt.total_seconds() / 60.0
    same_visit = (prev_venue == df["venue_id"]) & (gap_min <= DEDUP_GAP_MIN)
    s["consecutive_same_venue_collapsed"] = int(same_visit.sum())
    df = df[~same_visit].copy().reset_index(drop=True)

    s["clean_rows"] = int(len(df))
    s["users"] = int(df["user_id"].nunique())
    s["venues"] = int(df["venue_id"].nunique())
    s["categories"] = int(df["category_id"].nunique())
    s["time_min"] = str(df["timestamp"].min())
    s["time_max"] = str(df["timestamp"].max())
    s["span_days"] = float((df["timestamp"].max() - df["timestamp"].min()).total_seconds() / 86400)
    return df, s


def build(city: str) -> dict:
    df = load_raw(city)
    df, stats = clean(df, city)

    # Integer encodings (deterministic: sorted ids).
    venues = (df.groupby("venue_id")[["lat", "lon"]].median()
              .reset_index().sort_values("venue_id").reset_index(drop=True))
    venues["venue_index"] = np.arange(len(venues), dtype=np.int32)
    venues["lat"] = venues["lat"].round(7)
    venues["lon"] = venues["lon"].round(7)
    vmap = dict(zip(venues["venue_id"], venues["venue_index"]))
    df["venue_index"] = df["venue_id"].map(vmap).astype(np.int32)

    users = (df.groupby("user_id").size().reset_index(name="n_checkins")
             .sort_values("user_id").reset_index(drop=True))
    users["user_index"] = np.arange(len(users), dtype=np.int32)
    umap = dict(zip(users["user_id"], users["user_index"]))
    df["user_index"] = df["user_id"].map(umap).astype(np.int32)

    # ---- global time split -------------------------------------------------
    ts = df["timestamp"].sort_values().to_numpy()
    n = len(ts)
    t_train_end = ts[int(n * TRAIN_FRAC)]
    t_val_end = ts[int(n * VAL_FRAC)]
    stats["train_end"] = str(pd.Timestamp(t_train_end))
    stats["val_end"] = str(pd.Timestamp(t_val_end))

    df["split_window"] = np.where(
        df["timestamp"].to_numpy() < t_train_end, "train",
        np.where(df["timestamp"].to_numpy() < t_val_end, "val", "test"),
    )

    # ---- valid users: enough train-window check-ins -------------------------
    train_cnt = df.loc[df.split_window == "train"].groupby("user_index").size()
    valid_users = set(train_cnt[train_cnt >= MIN_TRAIN_CHECKINS].index.tolist())
    stats["min_train_checkins"] = MIN_TRAIN_CHECKINS
    stats["users_total"] = int(df["user_index"].nunique())
    stats["users_valid"] = len(valid_users)
    stats["checkins_of_valid_users"] = int(df["user_index"].isin(valid_users).sum())

    # ---- point-in-time instances -------------------------------------------
    df = df.sort_values(["user_index", "timestamp", "venue_index"]).reset_index(drop=True)
    rows = {k: [] for k in ("user_index", "query_time", "prediction_time", "true_location",
                            "hist_venue", "hist_ts", "split", "hist_len")}
    counts = {"train": 0, "val": 0, "test": 0}
    skipped_short_history = 0

    for uid, g in df.groupby("user_index", sort=False):
        if uid not in valid_users:
            continue
        v = g["venue_index"].to_numpy()
        t = g["timestamp"].to_numpy()
        w = g["split_window"].to_numpy()
        for i in range(len(v)):
            # Strictly earlier history: np.searchsorted(..., side="left")
            # excludes any earlier-sorted check-in that has the *same*
            # timestamp as the target.  This matters when one user has
            # simultaneous check-ins at different venues.
            j = int(np.searchsorted(t, t[i], side="left"))
            if j < MIN_HISTORY:
                skipped_short_history += 1
                continue
            lo = max(0, j - HIST_CAP)
            hv = v[lo:j]
            ht = t[lo:j]
            rows["user_index"].append(uid)
            # The model may only know history through the last observed
            # check-in.  The target check-in's timestamp is evaluation
            # metadata and must not be used as a feature.
            rows["query_time"].append(t[j - 1])
            rows["prediction_time"].append(t[i])
            rows["true_location"].append(v[i])
            rows["hist_venue"].append(" ".join(map(str, hv)))
            rows["hist_ts"].append(" ".join(str(int(pd.Timestamp(x).timestamp())) for x in ht))
            rows["split"].append(w[i])
            rows["hist_len"].append(j)
            counts[w[i]] += 1

    inst = pd.DataFrame(rows)
    stats["instances"] = counts
    stats["skipped_short_history"] = skipped_short_history
    stats["hist_cap"] = HIST_CAP

    # train.csv only carries train-window instances (labels for the ranker).
    for split in ("train", "val", "test"):
        sub = inst[inst.split == split].copy()
        out = pd.DataFrame({
            "user_id": users.set_index("user_index").loc[sub.user_index, "user_id"].to_numpy(),
            "hist_sequence": sub.hist_venue.to_numpy(),
            "query_time": pd.to_datetime(sub.query_time).dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy(),
            "prediction_time": pd.to_datetime(sub.prediction_time).dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy(),
            "true_location": sub.true_location.to_numpy(),
            "hist_times": sub.hist_ts.to_numpy(),
            "hist_len": sub.hist_len.to_numpy(),
            "split": split,
        })
        out = out.sort_values(["user_id", "prediction_time"]).reset_index(drop=True)
        out.to_csv(os.path.join(SPLIT_DIR, f"{city}_{split}.csv"), index=False)
        stats[f"{split}_file_rows"] = int(len(out))

    # ---- processed table + venue table -------------------------------------
    proc = pd.DataFrame({
        "user_id": df["user_id"], "venue_id": df["venue_id"],
        "timestamp": df["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lat": df["lat"], "lon": df["lon"],
        "category_name": df["category_name"], "city": df["city"],
        "user_index": df["user_index"], "venue_index": df["venue_index"],
        "split_window": df["split_window"],
    })
    proc.to_csv(os.path.join(PROC_DIR, f"processed_{city}.csv"), index=False)

    venues["n_checkins"] = venues["venue_index"].map(df.groupby("venue_index").size())
    venues[["venue_index", "venue_id", "lat", "lon", "n_checkins"]].to_csv(
        os.path.join(PROC_DIR, f"venues_{city}.csv"), index=False)

    stats["processed_bytes"] = os.path.getsize(os.path.join(PROC_DIR, f"processed_{city}.csv"))
    save_json(stats, f"build_stats_{city}.json")
    print(json.dumps(stats, ensure_ascii=False, indent=2, default=str))
    return stats


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "NYC")
