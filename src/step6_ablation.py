"""Step 6: feature-group ablation on cached instance features.

Caches per-instance feature matrices once (train sample / val sample), then trains
stage-1 LR for several feature subsets and reports top-1 / R@10 on the val cache.
This keeps each ablation variant cheap (~seconds) instead of a full apply pass.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poi_common import OUT_DIR, LOG_DIR, save_json  # noqa: E402
from step4_methods import FEATS, CityData, iter_instances, _train_lr  # noqa: E402

# The cache must be rebuilt whenever the feature engine changes.  Bump this
# version (or use a new directory) instead of silently reusing stale features.
CACHE_VERSION = "v3-2026-12"
CACHE = os.path.join(OUT_DIR, "cache", CACHE_VERSION)

GROUPS = {
    "freq": ["freq", "share", "top1"],
    "recency": ["rec", "hg"],
    "temporal": ["time", "tbin", "cat"],
    "spatial": ["spatial"],
    "transfer": ["trans"],
    "popularity": ["pop"],
}
VARIANTS = [
    ("freq", ["freq", "share", "top1"]),
    ("freq+recency", ["freq", "share", "top1", "rec", "hg"]),
    ("freq+recency+temporal", ["freq", "share", "top1", "rec", "hg", "time", "tbin", "cat"]),
    ("freq+recency+temporal+spatial",
     ["freq", "share", "top1", "rec", "hg", "time", "tbin", "cat", "spatial"]),
    ("all (V1 features)",
     ["freq", "share", "top1", "rec", "hg", "time", "tbin", "cat", "spatial", "trans", "pop"]),
]


def build_cache(city: str, sample: int, seed: int, tag: str) -> None:
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"feats_{city}_{tag}.npz")
    if os.path.exists(path):
        return
    cd = CityData(city)
    rng = np.random.default_rng(seed)
    n_inst = len(np.load(os.path.join(OUT_DIR, "candidates", f"{city}_{tag}.npz"))["true"])
    chosen = set(rng.choice(n_inst, size=min(sample, n_inst), replace=False).tolist())
    F, T, P = [], [], []
    for i, t, true, cand, state, cd in iter_instances(city, tag, cd):
        if i not in chosen:
            continue
        cnt, last_ts, trans, bin_cnt, u_bin, last, _, _, qbin = state
        F.append(cd.features(cand, cnt, last_ts, trans, bin_cnt, u_bin, last, t,
                             sum(cnt.values()), qbin))
        T.append(true)
        P.append(int(np.flatnonzero(cand == true)[0]) if np.any(cand == true) else -1)
    flat = np.concatenate(F)
    ptr = np.cumsum([0] + [len(x) for x in F])
    np.savez_compressed(path, flat=flat, ptr=ptr, true=np.array(T, np.int32),
                        pos=np.array(P, np.int32))
    print("cached", path, flat.shape)


def load_cache(city: str, tag: str):
    z = np.load(os.path.join(CACHE, f"feats_{city}_{tag}.npz"))
    return z["flat"], z["ptr"], z["true"], z["pos"]


def eval_variant(w, b, mu, sd, cols, flat, ptr, true, pos):
    X = flat[:, cols]
    X = (X - mu[cols]) / sd[cols]
    s = X @ w[cols] + b
    top1, r10 = [], []
    top1_hit, r10_hit = [], []
    for j in range(len(ptr) - 1):
        if pos[j] < 0:
            # Candidate miss: a failure for the main all-instance metric.
            top1.append(False)
            r10.append(False)
            continue
        seg = s[ptr[j]:ptr[j + 1]]
        tt = seg[pos[j]]
        rk = 1 + int((seg > tt).sum())
        top1.append(rk == 1)
        r10.append(rk <= 10)
        top1_hit.append(rk == 1)
        r10_hit.append(rk <= 10)
    hit_n = len(top1_hit)
    return dict(
        n=len(top1),
        hit_n=hit_n,
        top1=round(float(np.mean(top1)), 4) if top1 else 0.0,
        recall_at_10=round(float(np.mean(r10)), 4) if r10 else 0.0,
        top1_hit=round(float(np.mean(top1_hit)), 4) if hit_n else 0.0,
        recall_at_10_hit=round(float(np.mean(r10_hit)), 4) if hit_n else 0.0,
    )


def main(city: str = "NYC"):
    build_cache(city, 12000, 0, "train")
    build_cache(city, 8000, 1, "val")
    Xtr, ptr_tr, _, pos_tr = load_cache(city, "train")
    Xva, ptr_va, _, pos_va = load_cache(city, "val")
    # labels: 1 at the true position inside each instance segment
    y = np.zeros(ptr_tr[-1], np.float32)
    for j in range(len(ptr_tr) - 1):
        if pos_tr[j] >= 0:
            y[ptr_tr[j] + pos_tr[j]] = 1.0
    rows = []
    for name, feats in VARIANTS:
        cols = np.array([FEATS.index(f) for f in feats])
        w, b, mu, sd = _train_lr(Xtr[:, cols], y, epochs=6, seed=0)
        # keep full-length vectors for eval_variant indexing
        wf, muf, sdf = np.zeros(len(FEATS), np.float32), np.zeros(len(FEATS), np.float32), np.ones(len(FEATS), np.float32)
        wf[cols], muf[cols], sdf[cols] = w, mu, sd
        met = eval_variant(wf, b, muf, sdf, cols, Xva, ptr_va, None, pos_va)
        met.update(variant=name, n_feats=len(feats))
        rows.append(met)
        print(met, flush=True)
    save_json(dict(city=city, ablation=rows), f"ablation_{city}.json")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "NYC")
