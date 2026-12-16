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
from poi_common import OUT_DIR, LOG_DIR, save_json  # noqa: E402

METHODS = ["POP", "FREQ", "REC", "TF", "V1"]


def metrics_from_ranks(ranks: np.ndarray) -> dict:
    r = ranks[ranks > 0]
    n = len(ranks)
    return dict(
        n=n,
        candidate_recall=round(float((ranks > 0).mean()), 4),
        recall_at_1=round(float((r == 1).mean()), 4) if n else 0.0,
        recall_at_5=round(float((r <= 5).mean()), 4) if n else 0.0,
        recall_at_10=round(float((r <= 10).mean()), 4) if n else 0.0,
        mrr=round(float((1.0 / r).mean()), 4) if n else 0.0,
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
    for c in ("NYC", "TKY"):
        df = frames[(c, "test")]
        cnt = df.groupby("user_id").size()
        q1, q2 = cnt.quantile(1 / 3), cnt.quantile(2 / 3)
        lab = lambda k: "cold" if k <= q1 else ("warm" if k <= q2 else "hot")
        df = df.assign(bucket=df["user_id"].map(lab))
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