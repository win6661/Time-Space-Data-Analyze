"""Step 5: metrics for V1 (Recall@1/5/10, MRR) + candidate recall + breakdowns.

Outputs
-------
outputs/v1_metrics.csv        interface file: metric,value  (test split, V1 method)
outputs/metrics_table.csv     tidy table: city,split,method,n,recall@1,recall@5,recall@10,mrr
outputs/metrics_by_bucket.csv user-activity buckets x method (test, pooled cities)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poi_common import OUT_DIR, LOG_DIR, PROC_DIR, save_json  # noqa: E402

METHODS = ["POP", "FREQ", "REC", "TF", "LR", "V1"]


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


def main():
    rows = []
    frames = {}
    for city in ("NYC", "TKY"):
        for split in ("val", "test"):
            path = os.path.join(OUT_DIR, f"v1_ranks_{city}_{split}.csv")
            if not os.path.exists(path):
                print("missing", path)
                continue
            df = pd.read_csv(path)
            frames[(city, split)] = df
            for m in METHODS:
                met = metrics_from_ranks(df[f"rank_{m}"].to_numpy())
                rows.append(dict(city=city, split=split, method=m, **met))

    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT_DIR, "metrics_table.csv"), index=False)
    print(tab.to_string(index=False))

    # ---- pooled + bucket analysis on test ----
    pooled = []
    for m in METHODS:
        rs = np.concatenate([frames[(c, "test")][f"rank_{m}"].to_numpy() for c in ("NYC", "TKY")])
        met = metrics_from_ranks(rs)
        pooled.append(dict(city="ALL", split="test", method=m, **met))
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(os.path.join(OUT_DIR, "metrics_pooled_test.csv"), index=False)

    buckets = []
    # Bucket by the user's *training-window* check-in count.  Test-window
    # activity is future information and must not define an evaluation bucket.
    train_counts = {}
    for c in ("NYC", "TKY"):
        proc = pd.read_csv(os.path.join(PROC_DIR, f"processed_{c}.csv"),
                           usecols=["user_id", "split_window"])
        train_counts[c] = (proc.loc[proc["split_window"] == "train"]
                           .groupby("user_id").size())
    for c in ("NYC", "TKY"):
        df = frames[(c, "test")]
        test_users = df["user_id"].drop_duplicates()
        cnt = train_counts[c].reindex(test_users).fillna(0).astype(int)
        q1, q2 = cnt.quantile(1 / 3), cnt.quantile(2 / 3)
        lab = lambda k: "cold" if k <= q1 else ("warm" if k <= q2 else "hot")
        df = df.assign(bucket=df["user_id"].map(lambda u: lab(cnt[u])))
        for b in ("cold", "warm", "hot"):
            sub = df[df.bucket == b]
            for m in METHODS:
                met = metrics_from_ranks(sub[f"rank_{m}"].to_numpy())
                buckets.append(dict(city=c, bucket=b, method=m, **met))
    bk = pd.DataFrame(buckets)
    bk.to_csv(os.path.join(OUT_DIR, "metrics_by_bucket.csv"), index=False)

    # ---- interface file: metric,value (test, V1, all cities pooled) ----
    v1 = pooled[pooled.method == "V1"].iloc[0]
    head = [
        dict(metric="test_candidate_recall", value=v1["candidate_recall"]),
        dict(metric="test_recall@1", value=v1["recall_at_1"]),
        dict(metric="test_recall@5", value=v1["recall_at_5"]),
        dict(metric="test_recall@10", value=v1["recall_at_10"]),
        dict(metric="test_mrr", value=v1["mrr"]),
        dict(metric="test_n_instances", value=int(v1["n"])),
    ]
    for _, r in tab.iterrows():
        for k in ("recall_at_1", "recall_at_5", "recall_at_10", "mrr", "candidate_recall"):
            head.append(dict(metric=f"{r['split']}_{r['city']}_{r['method']}_{k}", value=r[k]))
    pd.DataFrame(head).to_csv(os.path.join(OUT_DIR, "v1_metrics.csv"), index=False)
    save_json(dict(pooled=pooled.to_dict("records")), "metrics_summary.json")
    print("\npooled test:")
    print(pooled.to_string(index=False))


if __name__ == "__main__":
    main()
