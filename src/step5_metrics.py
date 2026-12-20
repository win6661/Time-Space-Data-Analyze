"""Step 5: metrics for every registered method (Recall@1/5/10, MRR) + breakdowns.

All methods share the same candidate sets, the same instances and the same
*all-instance* denominator: an instance whose ground truth is not in the
candidate set is encoded as ``rank = 0`` and counts as a failure.

Outputs
-------
outputs/metrics_table.csv        tidy table: city,split,method,n,recall@1,...
outputs/metrics_pooled_test.csv  pooled test metrics over both cities
outputs/metrics_by_bucket.csv    user-activity buckets x method (test, per city)
outputs/v1_metrics.csv           interface file: metric,value
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poi_common import OUT_DIR, LOG_DIR, PROC_DIR, save_json  # noqa: E402
from method_registry import (CITIES, METHODS, SPLITS, available_methods,  # noqa: E402
                             load_rank_frame)

EXPECTED_PAIRS = [(c, s) for c in CITIES for s in SPLITS]


def metrics_from_ranks(ranks: np.ndarray) -> dict:
    """Compute metrics with *all* instances in the denominator.

    A candidate miss is encoded as rank 0 and must count as a failure.  The
    previous implementation filtered zeros out first, silently turning R@k
    into a conditional metric on candidate-hit instances only.
    """
    ranks = np.asarray(ranks)
    n = len(ranks)
    hit = ranks > 0
    safe = np.maximum(ranks, 1)
    return dict(
        n=n,
        candidate_recall=round(float(hit.mean()), 4) if n else 0.0,
        recall_at_1=round(float(((ranks > 0) & (ranks <= 1)).mean()), 4) if n else 0.0,
        recall_at_5=round(float(((ranks > 0) & (ranks <= 5)).mean()), 4) if n else 0.0,
        recall_at_10=round(float(((ranks > 0) & (ranks <= 10)).mean()), 4) if n else 0.0,
        mrr=round(float(np.where(hit, 1.0 / safe, 0.0).mean()), 4) if n else 0.0,
    )


def _load_frames(out_dir: str) -> dict:
    frames = {}
    for city in CITIES:
        for split in SPLITS:
            try:
                frames[(city, split)] = load_rank_frame(city, split, out_dir=out_dir)
            except FileNotFoundError as exc:
                print(f"[warn] rank frame missing: {exc}")
            except Exception as exc:
                print(f"[warn] rank frame unreadable ({city}/{split}): {exc}")
    return frames


def _user_activity_buckets(city: str, df: pd.DataFrame) -> pd.Series:
    """Bucket by the user's *training-window* check-in count.

    Test-window activity is future information and must not define an
    evaluation bucket.
    """
    proc = pd.read_csv(os.path.join(PROC_DIR, f"processed_{city}.csv"),
                       usecols=["user_id", "split_window"])
    train_counts = (proc.loc[proc["split_window"] == "train"]
                    .groupby("user_id").size())
    test_users = df["user_id"].drop_duplicates()
    cnt = train_counts.reindex(test_users).fillna(0).astype(int)
    q1, q2 = cnt.quantile(1 / 3), cnt.quantile(2 / 3)
    lab = lambda k: "cold" if k <= q1 else ("warm" if k <= q2 else "hot")
    return df["user_id"].map(lambda u: lab(cnt[u]))


def main(out_dir: str | None = None) -> dict:
    out_dir = out_dir if out_dir is not None else OUT_DIR
    frames = _load_frames(out_dir)

    # --- method level availability: all three tables use the same filter ---
    avail = available_methods(frames, expected_pairs=EXPECTED_PAIRS)
    methods = [m for m in METHODS if m in avail]

    rows = []
    for (city, split), df in frames.items():
        for m in methods:
            met = metrics_from_ranks(df[f"rank_{m}"].to_numpy())
            rows.append(dict(city=city, split=split, method=m, **met))

    tab = pd.DataFrame(rows, columns=["city", "split", "method", "n", "candidate_recall",
                                      "recall_at_1", "recall_at_5", "recall_at_10", "mrr"])
    tab.to_csv(os.path.join(out_dir, "metrics_table.csv"), index=False)
    print(tab.to_string(index=False) if len(tab) else "(metrics_table.csv is empty)")

    # ---- pooled test: a method must exist for *both* cities -----------------
    pooled = []
    for m in methods:
        chunks, ok = [], True
        for c in CITIES:
            df = frames.get((c, "test"))
            if df is None or f"rank_{m}" not in df.columns:
                print(f"[warn] method {m} incomplete for pooled test, skipped")
                ok = False
                break
            chunks.append(df[f"rank_{m}"].to_numpy())
        if not ok:
            continue
        met = metrics_from_ranks(np.concatenate(chunks))
        pooled.append(dict(city="ALL", split="test", method=m, **met))
    pooled = pd.DataFrame(pooled, columns=["city", "split", "method", "n",
                                           "candidate_recall", "recall_at_1",
                                           "recall_at_5", "recall_at_10", "mrr"])
    pooled.to_csv(os.path.join(out_dir, "metrics_pooled_test.csv"), index=False)

    # ---- user activity buckets (test) ---------------------------------------
    buckets = []
    for c in CITIES:
        df = frames.get((c, "test"))
        if df is None:
            continue
        df = df.assign(bucket=_user_activity_buckets(c, df))
        for b in ("cold", "warm", "hot"):
            sub = df[df.bucket == b]
            for m in methods:
                met = metrics_from_ranks(sub[f"rank_{m}"].to_numpy())
                buckets.append(dict(city=c, bucket=b, method=m, **met))
    bk = pd.DataFrame(buckets, columns=["city", "bucket", "method", "n",
                                        "candidate_recall", "recall_at_1",
                                        "recall_at_5", "recall_at_10", "mrr"])
    bk.to_csv(os.path.join(out_dir, "metrics_by_bucket.csv"), index=False)

    # ---- interface file: metric,value (test, V1, all cities pooled) --------
    head = []
    v1_rows = pooled[pooled.method == "V1"] if len(pooled) else pd.DataFrame()
    if len(v1_rows):
        v1 = v1_rows.iloc[0]
        head = [
            dict(metric="test_candidate_recall", value=v1["candidate_recall"]),
            dict(metric="test_recall@1", value=v1["recall_at_1"]),
            dict(metric="test_recall@5", value=v1["recall_at_5"]),
            dict(metric="test_recall@10", value=v1["recall_at_10"]),
            dict(metric="test_mrr", value=v1["mrr"]),
            dict(metric="test_n_instances", value=int(v1["n"])),
        ]
    else:
        print("[warn] V1 missing from the pooled test table; "
              "v1_metrics.csv written without the headline block")
    for _, r in tab.iterrows():
        for k in ("recall_at_1", "recall_at_5", "recall_at_10", "mrr", "candidate_recall"):
            head.append(dict(metric=f"{r['split']}_{r['city']}_{r['method']}_{k}", value=r[k]))
    pd.DataFrame(head).to_csv(os.path.join(out_dir, "v1_metrics.csv"), index=False)
    summary = dict(pooled=pooled.to_dict("records"))
    if out_dir == OUT_DIR:
        save_json(summary, "metrics_summary.json")
    else:
        with open(os.path.join(out_dir, "metrics_summary.json"), "w",
                  encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    print("\npooled test:")
    print(pooled.to_string(index=False) if len(pooled) else "(metrics_pooled_test.csv is empty)")
    return dict(methods=methods, available=sorted(avail))


if __name__ == "__main__":
    main()
