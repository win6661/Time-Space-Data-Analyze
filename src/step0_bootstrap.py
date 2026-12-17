"""Step 0: rebuild the working data layout from the shipped CSV.GZ snapshots.

The repository intentionally does not contain the raw Foursquare files or the
large intermediate CSV files in ``data/processed`` / ``data/splits``.  The
``data/final/*.csv.gz`` files are the distributed interface.  This script
creates the files the numbered pipeline expects:

    data/processed/processed_<CITY>.csv
    data/processed/venues_<CITY>.csv
    data/splits/<CITY>_<split>.csv
    data/final/venues.csv
    data/final/*.csv (decompressed copies of the interface files)

Running this before step3 means a fresh clone can rebuild the candidate sets,
retrain the models and recreate the evaluation outputs without needing raw data
or a private intermediate checkout.
"""
from __future__ import annotations

import argparse
import gzip
import os
import shutil
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poi_common import FINAL_DIR, PROC_DIR, SPLIT_DIR  # noqa: E402

CITIES = ("NYC", "TKY")
FINAL_TABLES = ("processed_checkins", "train", "val", "test")
SPLITS = ("train", "val", "test")


def unpack_gz(src: str, dst: str, force: bool = False) -> None:
    if os.path.exists(dst) and not force:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    with gzip.open(src, "rb") as fin, open(tmp, "wb") as fout:
        shutil.copyfileobj(fin, fout)
    os.replace(tmp, dst)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true",
                        help="recreate derived CSVs even if they already exist")
    args = parser.parse_args(argv)

    for name in FINAL_TABLES:
        gz = os.path.join(FINAL_DIR, f"{name}.csv.gz")
        csv = os.path.join(FINAL_DIR, f"{name}.csv")
        if not os.path.exists(gz):
            raise FileNotFoundError(
                f"missing {gz}; the distributed data/final/*.csv.gz files are required")
        unpack_gz(gz, csv, force=args.force)

    proc_path = os.path.join(FINAL_DIR, "processed_checkins.csv")
    proc = pd.read_csv(proc_path, parse_dates=["timestamp"])
    required = {"user_id", "venue_id", "venue_index", "city", "split_window",
                "timestamp", "lat", "lon", "category_name"}
    missing = required - set(proc.columns)
    if missing:
        raise ValueError(f"processed_checkins.csv is missing columns: {sorted(missing)}")

    # Split files are a row-order-critical interface for the candidate builder.
    split_frames = {s: pd.read_csv(os.path.join(FINAL_DIR, f"{s}.csv"))
                    for s in SPLITS}
    all_venues = []
    for city in CITIES:
        sub = proc[proc["city"] == city].sort_values(
            ["user_index", "timestamp", "venue_index"], kind="stable").reset_index(drop=True)
        if sub.empty:
            raise ValueError(f"no processed check-ins for {city}")
        out_proc = os.path.join(PROC_DIR, f"processed_{city}.csv")
        if args.force or not os.path.exists(out_proc):
            sub.to_csv(out_proc, index=False)

        for split in SPLITS:
            frame = split_frames[split]
            part = (frame[frame["city"] == city]
                    .drop(columns=["city"])
                    .sort_values(["user_id", "prediction_time"], kind="stable")
                    .reset_index(drop=True))
            out_split = os.path.join(SPLIT_DIR, f"{city}_{split}.csv")
            if args.force or not os.path.exists(out_split):
                part.to_csv(out_split, index=False)

        venues = (sub.groupby(["venue_index", "venue_id"], as_index=False)
                  .agg(lat=("lat", "median"), lon=("lon", "median"),
                       n_checkins=("user_id", "size"))
                  .sort_values("venue_index").reset_index(drop=True))
        venues["lat"] = venues["lat"].round(7)
        venues["lon"] = venues["lon"].round(7)
        out_venues = os.path.join(PROC_DIR, f"venues_{city}.csv")
        if args.force or not os.path.exists(out_venues):
            venues[["venue_index", "venue_id", "lat", "lon", "n_checkins"]].to_csv(
                out_venues, index=False)
        all_venues.append(venues.assign(city=city))
        print(f"{city}: processed={len(sub):,} venues={len(venues):,}")

    final_venues = pd.concat(all_venues, ignore_index=True)
    final_venues = final_venues[["venue_index", "venue_id", "lat", "lon",
                                 "n_checkins", "city"]]
    out_final_venues = os.path.join(FINAL_DIR, "venues.csv")
    if args.force or not os.path.exists(out_final_venues):
        final_venues.to_csv(out_final_venues, index=False)

    print("bootstrap ready:",
          os.path.join(PROC_DIR, "processed_<CITY>.csv"),
          os.path.join(SPLIT_DIR, "<CITY>_<split>.csv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
