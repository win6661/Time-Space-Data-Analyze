"""Merge per-city outputs into the group interface files (interface A).

Outputs
-------
data/final/processed_checkins.csv  user_id, venue_id, timestamp, lat, lon, city,
                                   user_index, venue_index, category_name, split_window
data/final/train.csv, val.csv, test.csv
                                   user_id, hist_sequence (venue_index, space separated),
                                   query_time (UTC ISO), prediction_time (UTC ISO),
                                   true_location (venue_index),
                                   hist_times, hist_len, city
data/final/venues.csv              venue_index, venue_id, lat, lon, n_checkins, city
outputs/v1_predictions.csv         user_id, query_time, prediction_time, true_location (venue_id),
                                   rank1..rank10 (venue_id), true_rank, city
outputs/v1_predictions_val.csv     same for the validation split
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poi_common import PROC_DIR, SPLIT_DIR, OUT_DIR, ROOT  # noqa: E402

FINAL = os.path.join(ROOT, "data", "final")


def main():
    os.makedirs(FINAL, exist_ok=True)
    cities = ("NYC", "TKY")

    proc = pd.concat([pd.read_csv(os.path.join(PROC_DIR, f"processed_{c}.csv")) for c in cities],
                     ignore_index=True)
    proc.to_csv(os.path.join(FINAL, "processed_checkins.csv"), index=False)
    print("processed_checkins.csv", len(proc))

    ven = pd.concat([pd.read_csv(os.path.join(PROC_DIR, f"venues_{c}.csv")).assign(city=c)
                     for c in cities], ignore_index=True)
    ven.to_csv(os.path.join(FINAL, "venues.csv"), index=False)

    for split in ("train", "val", "test"):
        parts = []
        for c in cities:
            d = pd.read_csv(os.path.join(SPLIT_DIR, f"{c}_{split}.csv"))
            d["city"] = c
            parts.append(d)
        out = pd.concat(parts, ignore_index=True)
        out.to_csv(os.path.join(FINAL, f"{split}.csv"), index=False)
        print(split, len(out))

    for split, name in (("test", "v1_predictions.csv"), ("val", "v1_predictions_val.csv")):
        rows = []
        for c in cities:
            path = os.path.join(OUT_DIR, f"v1_ranks_{c}_{split}.csv")
            d = pd.read_csv(path)
            vid = pd.read_csv(os.path.join(PROC_DIR, f"venues_{c}.csv")) \
                .sort_values("venue_index")["venue_id"].to_numpy()
            top = np.vstack([np.asarray(s.split(), dtype=object) for s in d["top10"]])
            pred = pd.DataFrame({
                "user_id": d["user_id"],
                "query_time": d["query_time"],
                "prediction_time": d["prediction_time"],
                "true_location": d["true_location"],
                "city": c,
            })
            for k in range(10):
                col = top[:, k]
                pred[f"rank{k + 1}"] = [vid[int(x)] if x not in ("", None) and str(x) != "" else ""
                                        for x in col]
            pred["true_rank"] = d["rank_V1"].replace(0, np.nan).fillna(0).astype(int)
            rows.append(pred)
        out = pd.concat(rows, ignore_index=True)
        out.to_csv(os.path.join(OUT_DIR, name), index=False)
        print(name, len(out))


if __name__ == "__main__":
    main()
