"""Executable compliance checks for the distributed interface and outputs.

The old COMPLIANCE_CHECK.md referenced a ``split_check.json`` that did not
exist.  This tool produces that evidence.  It validates:

* split files: columns, cities, history lengths, sorted / strictly-before
  history timestamps, query-time alignment and train < val < test boundaries;
* candidate arrays: row alignment, query/target time alignment, pointer
  monotonicity, candidate size and ground-truth alignment;
* scored metrics: the shipped test metrics match a fresh recomputation from
  the rank files of every registered method, using the all-instance
  denominator.

A missing method (no rank column, or no row in ``metrics_table.csv``) is
reported as a *graceful* failure with an explicit message - never as a bare
``IndexError`` traceback.

Exit code is non-zero if any hard check fails.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from poi_common import epoch_s  # noqa: E402
from step5_metrics import metrics_from_ranks  # noqa: E402
from method_registry import CITIES, METHODS, load_rank_frame, rank_column  # noqa: E402

FINAL = os.path.join(ROOT, "data", "final")
OUT = os.path.join(ROOT, "outputs")
CAND = os.path.join(OUT, "candidates")
SPLITS = ("train", "val", "test")


def check_histories(df: pd.DataFrame) -> dict:
    seq_len = df["hist_sequence"].astype(str).str.split().str.len()
    time_len = df["hist_times"].astype(str).str.split().str.len()
    target = epoch_s(pd.to_datetime(df["prediction_time"], utc=True))
    query = epoch_s(pd.to_datetime(df["query_time"], utc=True))
    last_hist = (df["hist_times"].astype(str).str.rsplit(n=1).str[-1]
                 .astype("int64").to_numpy())
    lengths_ok = bool((seq_len == time_len).all() and (seq_len <= 30).all()
                      and (seq_len > 0).all())
    hist_len_ok = bool((df["hist_len"] >= seq_len).all())
    sorted_ok = True
    before_ok = True
    ties = 0
    for hist, target_ts in zip(df["hist_times"].astype(str), target):
        arr = np.fromstring(hist, dtype=np.int64, sep=" ")
        if len(arr) > 1:
            if not bool((np.diff(arr) >= 0).all()):
                sorted_ok = False
            ties += int((np.diff(arr) == 0).sum())
        if arr[-1] >= int(target_ts):
            before_ok = False
    return dict(
        history_lengths_ok=lengths_ok,
        history_len_field_ok=hist_len_ok,
        history_nondecreasing_ok=sorted_ok,
        history_strictly_before_target_ok=before_ok,
        query_time_matches_last_history_ok=bool(np.array_equal(query, last_hist)),
        query_time_strictly_before_target_ok=bool((query < target).all()),
        adjacent_equal_timestamps=ties,
        max_history_length=int(seq_len.max()),
    )


def check_metric_tables(frames: dict, tab: pd.DataFrame) -> tuple:
    """Compare the shipped metrics table with a fresh recomputation.

    ``frames`` maps city -> merged rank frame of the *test* split.  Returns
    ``(details, ok)``; a method that is missing on either side is reported as
    an ``error`` entry instead of raising.
    """
    details = {}
    ok = True
    for city in CITIES:
        df = frames.get(city)
        for method in METHODS:
            key = f"{city}_{method}"
            col = rank_column(method)
            if df is None:
                details[key] = {"error": f"method {method}: no rank frame for {city}"}
                ok = False
                continue
            if col not in df.columns:
                details[key] = {"error": f"method {method}: missing column {col} "
                                         f"in the rank file of {city}"}
                ok = False
                continue
            rows = tab[(tab.city == city) & (tab.split == "test")
                       & (tab.method == method)]
            if rows.empty:
                details[key] = {"error": f"method {method}: missing from metrics_table.csv"}
                ok = False
                continue
            row = rows.iloc[0]
            met = metrics_from_ranks(df[col].to_numpy())
            compare = ("n", "candidate_recall", "recall_at_1", "recall_at_5",
                       "recall_at_10", "mrr")
            details[key] = {}
            for field in compare:
                expected = row[field]
                got = met[field]
                good = bool(abs(float(expected) - float(got)) <= 1e-9)
                details[key][field] = dict(table=float(expected),
                                           recomputed=float(got), ok=good)
                ok = ok and good
    return details, ok


def main() -> int:
    report = {"ok": True, "data": {}, "candidates": {}, "metrics": {}}

    frames = {}
    for split in SPLITS:
        path = os.path.join(FINAL, f"{split}.csv")
        df = pd.read_csv(path)
        frames[split] = df
        required = {"user_id", "hist_sequence", "query_time", "prediction_time",
                    "true_location", "hist_times", "hist_len", "split", "city"}
        missing = required - set(df.columns)
        if missing:
            report["data"][split] = {"ok": False, "missing_columns": sorted(missing)}
            report["ok"] = False
            continue
        info = check_histories(df)
        info.update(
            rows=int(len(df)),
            cities=sorted(df["city"].unique().tolist()),
            split_column_ok=bool((df["split"] == split).all()),
        )
        info["ok"] = bool(info["history_lengths_ok"] and info["history_len_field_ok"]
                         and info["history_nondecreasing_ok"]
                         and info["history_strictly_before_target_ok"]
                         and info["query_time_matches_last_history_ok"]
                         and info["query_time_strictly_before_target_ok"]
                         and info["split_column_ok"])
        report["data"][split] = info
        report["ok"] = report["ok"] and info["ok"]

    boundaries = {}
    for city in CITIES:
        bounds = {}
        for split in SPLITS:
            d = frames[split]
            d = d[d["city"] == city]
            bounds[split] = [str(d["prediction_time"].min()),
                             str(d["prediction_time"].max())]
        boundaries[city] = bounds
        if not (bounds["train"][1] < bounds["val"][0] < bounds["val"][1] < bounds["test"][0]):
            report["ok"] = False
            report["data"].setdefault("errors", []).append(
                f"time split boundary violated for {city}: {bounds}")
    report["split_boundaries"] = boundaries

    for city in CITIES:
        for split in SPLITS:
            key = f"{city}_{split}"
            z = np.load(os.path.join(CAND, f"{key}.npz"))
            sp = frames[split]
            sp = sp[sp["city"] == city].sort_values(
                ["user_id", "prediction_time"]).reset_index(drop=True)
            size = np.diff(z["ptr"])
            info = dict(
                instances=int(len(size)),
                true_alignment_ok=bool(np.array_equal(z["true"], sp["true_location"].to_numpy(np.int32))),
                inst_alignment_ok=bool(np.array_equal(z["inst"], np.arange(len(size), dtype=np.int32))),
                query_alignment_ok=bool(np.array_equal(
                    z["query_time"], epoch_s(pd.to_datetime(sp["query_time"], utc=True)))),
                target_alignment_ok=bool(np.array_equal(
                    z["time"], epoch_s(pd.to_datetime(sp["prediction_time"], utc=True)))),
                ptr_ok=bool(len(z["ptr"]) == len(size) + 1
                            and np.all(size >= 0) and np.all(size <= 300)),
            )
            info["ok"] = bool(info["true_alignment_ok"] and info["inst_alignment_ok"]
                              and info["query_alignment_ok"]
                              and info["target_alignment_ok"]
                              and info["ptr_ok"] and len(size) == len(sp))
            report["candidates"][key] = info
            report["ok"] = report["ok"] and info["ok"]

    tab = pd.read_csv(os.path.join(OUT, "metrics_table.csv"))
    rank_frames = {}
    for city in CITIES:
        try:
            rank_frames[city] = load_rank_frame(city, "test", out_dir=OUT)
        except Exception as exc:
            rank_frames[city] = None
            report["ok"] = False
            report["metrics"][f"{city}_load_error"] = {"error": str(exc)}
    details, metrics_ok = check_metric_tables(rank_frames, tab)
    report["metrics"].update(details)
    report["ok"] = report["ok"] and metrics_ok

    os.makedirs(OUT, exist_ok=True)
    out_path = os.path.join(OUT, "interface_check.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    if not report["ok"]:
        for key, val in report["metrics"].items():
            if isinstance(val, dict) and "error" in val:
                print(f"[fail] {key}: {val['error']}")
    print("wrote", out_path)
    # the verdict is the *last* line on purpose: run_final.* ends with it
    print("interface check:", "PASS" if report["ok"] else "FAIL")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
