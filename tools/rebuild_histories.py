"""Repair split-history rows and refresh the causal query-time field.

The original v1.0 instance builder used the previous array index as history,
which could include an earlier-sorted check-in with the same timestamp as the
target.  This tool repairs exactly those rows and rebuilds their
``hist_sequence`` / ``hist_times`` / ``hist_len`` from ``processed_checkins``
using the fixed rule:

    history = check-ins with timestamp < prediction_time

It keeps the instance set (user, target time, true location, split) unchanged.
It also sets ``query_time`` to the last observed check-in time so the model never
uses the target check-in's timestamp as a feature.  Run it after
``step0_bootstrap.py`` on an older checkout; fresh repositories already carry
the repaired ``data/final/*.csv.gz`` files.
"""
from __future__ import annotations

import gzip
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from poi_common import epoch_s  # noqa: E402
from step2_build import HIST_CAP, MIN_HISTORY  # noqa: E402

FINAL = os.path.join(ROOT, "data", "final")
SPLITS = ("train", "val", "test")


def write_gz(csv_path: str) -> None:
    gz_path = csv_path + ".gz"
    tmp = gz_path + ".tmp"
    with open(csv_path, "rb") as fin, open(tmp, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0,
                           compresslevel=6) as gz:
            while True:
                chunk = fin.read(1 << 20)
                if not chunk:
                    break
                gz.write(chunk)
    os.replace(tmp, gz_path)


def main() -> int:
    proc = pd.read_csv(os.path.join(FINAL, "processed_checkins.csv"),
                       parse_dates=["timestamp"])
    proc["ts"] = epoch_s(proc["timestamp"])
    proc = proc.sort_values(["city", "user_id", "ts", "venue_index"],
                            kind="stable").reset_index(drop=True)
    hist = {}
    for (city, uid), g in proc.groupby(["city", "user_id"], sort=False):
        hist[(city, int(uid))] = (
            g["venue_index"].to_numpy(np.int64),
            g["ts"].to_numpy(np.int64),
        )

    changed_before = 0
    for split in SPLITS:
        path = os.path.join(FINAL, f"{split}.csv")
        sp = pd.read_csv(path)
        target = epoch_s(pd.to_datetime(sp["prediction_time"], utc=True))
        old_last = sp["hist_times"].astype(str).str.rsplit(n=1).str[-1].astype("int64")
        bad_pos = np.flatnonzero(old_last.to_numpy() >= target)
        seq = sp["hist_sequence"].astype(str).tolist()
        times_s = sp["hist_times"].astype(str).tolist()
        lens = sp["hist_len"].to_numpy(copy=True)
        for pos in bad_pos:
            city = sp.at[pos, "city"]
            uid = int(sp.at[pos, "user_id"])
            target_i = int(target[pos])
            venues, times = hist[(city, uid)]
            end = int(np.searchsorted(times, target_i, side="left"))
            if end < MIN_HISTORY:
                raise ValueError(
                    f"{split}: {city}/user {uid} has an instance with fewer than "
                    f"{MIN_HISTORY} strictly earlier check-ins")
            lo = max(0, end - HIST_CAP)
            seq[pos] = " ".join(str(int(x)) for x in venues[lo:end])
            times_s[pos] = " ".join(str(int(x)) for x in times[lo:end])
            lens[pos] = end
        repaired = len(bad_pos)
        sp["hist_sequence"] = seq
        sp["hist_times"] = times_s
        sp["hist_len"] = lens
        # Causal query time = last observed check-in.  The target time remains
        # evaluation metadata only.
        last_hist = sp["hist_times"].astype(str).str.rsplit(n=1).str[-1].astype("int64")
        query_time = (pd.to_datetime(last_hist, unit="s", utc=True)
                      .dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
        if "query_time" in sp.columns:
            sp["query_time"] = query_time
        else:
            sp.insert(2, "query_time", query_time)
        changed_before += repaired
        sp.to_csv(path, index=False)
        write_gz(path)
        print(f"{split}: rows={len(sp):,} repaired={repaired:,}", flush=True)
    print(f"history rows repaired: {changed_before:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
