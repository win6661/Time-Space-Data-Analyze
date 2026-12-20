"""Step 9: performance-optimisation track (parallel to the PDC main flow).

Routes implemented here (all evaluated on the frozen interface of the project):

* ``ensemble``    (route A) - multi-method rank fusion on the frozen K=300
  candidate sets: RRF and normalised-score fusion; the weights and the
  constant ``k`` are searched on **val** only.
* ``distill``     (route B) - listwise soft-label distillation of a strictly
  causal feature-based teacher into the GRU student of ``step7_gru`` (imported,
  never modified) plus a strictly causal candidate-level popularity bias.
* ``tune``        (route C) - GRU regularisation / objective grid (val only).
* ``transformer`` (route D) - self-attention encoder with LoRA-style low rank
  adapters on the QKV projections vs. full fine-tuning.
* ``hybrid``      (route E) - cross-encoder reranker: GRU user vector + a few
  strictly causal candidate features -> MLP -> score over the 300 candidates.

Compliance rules honoured by every route
-----------------------------------------
1. ``prediction_time`` never enters a model, a feature, a candidate set or a
   ranking; the time anchor is always ``query_time`` (the last observed
   check-in).
2. Every method scores the **same** candidate set of the **same** instances
   with the **same all-instance denominator**; a ground truth outside the
   candidate set gets ``rank = 0`` and counts as a failure.
3. The rank convention equals ``step4_methods._rank_of_true``
   (``1 + (scores > s).sum()``); the RRF inputs use the same dense-argsort
   convention as ``step4_methods.apply`` builds for V1.
4. Hyper-parameters / fusion weights / method selection are decided on
   **val**; the test split is scored once and reported once.
5. No route of this track uses the ``tbin`` feature (index 10 of
   ``step4_methods.FEATS``): the strictly causal feature block is
   ``FEATS[:10]``.  The *published* member-1 methods ``LR``/``V1`` do contain
   ``tbin``; every comparison against them is therefore an **end-to-end
   system comparison** and is disclosed as such in ``docs/STRONG_MODEL.md``.
   The route-A fusion is reported twice: once with the strictly causal
   members only (the shippable method) and once including the published
   ``LR``/``V1`` (disclosed end-to-end reference, never shipped).
6. Cities stay independent; the time zone comes from ``poi_common.CITY_TZ``.
7. Every reported number comes from an actual run of this script.

Technical notes
---------------
* ``numpy``'s BLAS and the ``libiomp5md`` copy that ``torch`` links against
  clash in one process ("OMP: Error #15").  All linear algebra in this
  module is therefore written element-wise (no ``@`` on numpy arrays); torch
  keeps its own (single) OpenMP runtime.
* The feature cache stores **float32** - float16 silently underflows the very
  small recency scores and breaks the tie structure of the rankings.

Sub-commands
------------
``snapshot``    freeze the rank files and the model checkpoints into
                ``outputs/cache/strong/snap/`` so that this track always reads
                a frozen copy (never a file another track is rewriting).
``features``    extract the causal feature cache of a split.
``ensemble``    route A.
``distill``     route B.
``tune``        route C.
``transformer`` route D.
``hybrid``      route E.
``report``      collect all routes into ``outputs/strong_ablation.csv`` and
                ``outputs/strong_paired_comparison.csv`` and write the final
                rank files ``outputs/v1_ranks_strong_<CITY>_<split>.csv``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poi_common import (LOG_DIR, OUT_DIR, PROC_DIR, SPLIT_DIR,  # noqa: E402
                        haversine_km, save_json)
from step4_methods import (BLEND_W, CityData, FEATS, RRF_K,  # noqa: E402
                           _rank_of_true, iter_instances)
from step5_metrics import metrics_from_ranks  # noqa: E402
import step7_gru as S7  # noqa: E402  (import only - the file is never modified)

CITIES = ("NYC", "TKY")
SPLITS = ("val", "test")
K_MAX = 300

#: index of ``tbin`` inside ``step4_methods.FEATS``
TBIN_IDX = FEATS.index("tbin")
#: the strictly causal feature block (everything before ``tbin``)
CAUSAL_FEATS = list(FEATS[:TBIN_IDX])
CAUSAL_COLS = list(range(TBIN_IDX))

STRONG_DIR = os.path.join(OUT_DIR, "cache", "strong")
FEAT_DIR = os.path.join(STRONG_DIR, "feats")
SNAP_DIR = os.path.join(STRONG_DIR, "snap")

#: strictly causal members of the route-A fusion
CAUSAL_POOL = ("POP", "FREQ", "REC", "TF", "LRNB", "GRU", "SEQ2", "TRANSFORMER")
#: the published member-1 methods additionally (they contain ``tbin``)
PUBLISHED_POOL = ("LR", "V1")

FINAL_METHOD = "STRONG"
CHUNK = 2048


# --------------------------------------------------------------------------- #
# generic helpers
# --------------------------------------------------------------------------- #
def log(*args) -> None:
    print(*args, flush=True)


def ensure_dirs() -> None:
    for d in (STRONG_DIR, FEAT_DIR, SNAP_DIR):
        os.makedirs(d, exist_ok=True)


def metrics_exact(ranks: np.ndarray) -> dict:
    """Metrics with the all-instance denominator (unrounded)."""
    ranks = np.asarray(ranks, dtype=np.int64)
    n = len(ranks)
    if n == 0:
        return dict(n=0, candidate_recall=0.0, recall_at_1=0.0, recall_at_5=0.0,
                    recall_at_10=0.0, mrr=0.0)
    hit = ranks > 0
    safe = np.maximum(ranks, 1)
    return dict(n=n,
                candidate_recall=float(hit.mean()),
                recall_at_1=float(((ranks > 0) & (ranks <= 1)).mean()),
                recall_at_5=float(((ranks > 0) & (ranks <= 5)).mean()),
                recall_at_10=float(((ranks > 0) & (ranks <= 10)).mean()),
                mrr=float(np.where(hit, 1.0 / safe, 0.0).mean()))


def ranks_from_scores(scores: np.ndarray, true_pos: np.ndarray,
                      valid: np.ndarray) -> np.ndarray:
    """Vectorised ``_rank_of_true`` over a whole split.

    ``rank = 1 + #{valid c : score(c) > score(true)}``; ``0`` when the ground
    truth is not inside the candidate set.  Same tie rule as
    ``step4_methods._rank_of_true`` (ties are counted optimistically: a tied
    candidate is not ranked ahead of the ground truth).
    """
    scores = np.asarray(scores, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    true_pos = np.asarray(true_pos, dtype=np.int64)
    out = np.zeros(len(true_pos), dtype=np.int64)
    hit = (true_pos >= 0) & (true_pos < scores.shape[1])
    if not hit.any():
        return out
    idx = np.flatnonzero(hit)
    s = np.where(valid[idx], scores[idx], -np.inf)
    t = s[np.arange(len(idx)), true_pos[idx]]
    out[idx] = 1 + ((s > t[:, None]) & valid[idx]).sum(axis=1)
    return out


def dense_rank_matrix(scores: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Dense rank of **every** candidate (1..K), the convention of V1.

    ``step4_methods.apply`` builds the RRF inputs of V1 with
    ``r[np.argsort(-s, kind='stable')] = arange(1, K+1)`` - every candidate
    gets its own position, ties are broken by the (stable) candidate order.
    The same convention is used here so that the fusion is directly
    comparable with the published V1.
    """
    scores = np.asarray(scores, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    s = np.where(valid, scores, -np.inf)
    order = np.argsort(-s, axis=1, kind="stable")
    out = np.zeros(scores.shape, dtype=np.int32)
    np.put_along_axis(out, order,
                      np.broadcast_to(np.arange(1, scores.shape[1] + 1,
                                                dtype=np.int32), scores.shape),
                      axis=1)
    out[~valid] = 0
    return out


def check_no_tbin(cols) -> None:
    """Guard: a route of this track may never look at the ``tbin`` column."""
    if any(c >= TBIN_IDX for c in cols):
        raise AssertionError("the tbin column reached a route of this track")


def _dot_rows(f: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Row-wise dot product without BLAS (see the module docstring)."""
    return (f * w).sum(axis=-1)


# --------------------------------------------------------------------------- #
# candidates / metadata
# --------------------------------------------------------------------------- #
def candidates(city: str, split: str) -> dict:
    z = np.load(os.path.join(OUT_DIR, "candidates", f"{city}_{split}.npz"))
    ptr = z["ptr"].astype(np.int64)
    lens = np.diff(ptr)
    n = len(lens)
    mask = np.arange(K_MAX)[None, :] < lens[:, None]
    return dict(cand=z["cand"].astype(np.int64), ptr=ptr, lens=lens,
                true=z["true"].astype(np.int64),
                query_time=z["query_time"].astype(np.int64), mask=mask, n=n)


def true_positions(city: str, split: str) -> np.ndarray:
    pack = candidates(city, split)
    pos = np.full(pack["n"], -1, dtype=np.int64)
    for i in range(pack["n"]):
        row = pack["cand"][pack["ptr"][i]:pack["ptr"][i + 1]]
        hit = np.flatnonzero(row == pack["true"][i])
        if hit.size:
            pos[i] = int(hit[0])
    return pos


def instance_meta(city: str, split: str) -> pd.DataFrame:
    """Identity columns of one split, in the candidate-array order."""
    sp = pd.read_csv(os.path.join(SPLIT_DIR, f"{city}_{split}.csv"),
                     parse_dates=["query_time", "prediction_time"])
    sp = sp.sort_values(["user_id", "prediction_time"], kind="stable").reset_index(drop=True)
    ven = pd.read_csv(os.path.join(PROC_DIR, f"venues_{city}.csv")).sort_values("venue_index")
    vid = ven["venue_id"].to_numpy(dtype=object)
    tl = sp["true_location"].to_numpy(np.int64)
    return pd.DataFrame(dict(
        user_id=sp["user_id"].to_numpy(),
        query_time=sp["query_time"].to_numpy(),
        prediction_time=sp["prediction_time"].to_numpy(),
        true_location=np.array([str(v) for v in vid[tl]]),
    ))


# --------------------------------------------------------------------------- #
# snapshot
# --------------------------------------------------------------------------- #
def cmd_snapshot(args) -> int:
    ensure_dirs()
    import glob
    force = bool(getattr(args, "force", False))
    n = 0
    for path in glob.glob(os.path.join(OUT_DIR, "v1_ranks_*.csv")):
        dst = os.path.join(SNAP_DIR, os.path.basename(path))
        if force or not os.path.exists(dst):
            shutil.copy2(path, dst)
        n += 1
    for sub in ("gru", "seq2"):
        src_dir = os.path.join(OUT_DIR, "cache", sub)
        if not os.path.isdir(src_dir):
            continue
        dst_dir = os.path.join(SNAP_DIR, sub)
        os.makedirs(dst_dir, exist_ok=True)
        for path in glob.glob(os.path.join(src_dir, "*.pt")):
            dst = os.path.join(dst_dir, os.path.basename(path))
            if force or not os.path.exists(dst):
                shutil.copy2(path, dst)
            n += 1
    log(f"[snapshot] {n} files frozen under {SNAP_DIR}")
    return 0


def snap_path(city: str, split: str) -> str:
    return os.path.join(SNAP_DIR, f"v1_ranks_{city}_{split}.csv")


def reference_rank_path(city: str, split: str) -> str:
    """Frozen reference if present, otherwise the current main rank table."""
    p = snap_path(city, split)
    if os.path.exists(p):
        return p
    return os.path.join(OUT_DIR, f"v1_ranks_{city}_{split}.csv")


def published_ranks(city: str, split: str, method: str) -> np.ndarray:
    """Published ``rank_<method>`` of one (city, split) - from the snapshot."""
    df = pd.read_csv(reference_rank_path(city, split))
    return df[f"rank_{method}"].to_numpy(np.int64)


# --------------------------------------------------------------------------- #
# causal feature cache
# --------------------------------------------------------------------------- #
def feat_paths(city: str, split: str) -> dict:
    base = os.path.join(FEAT_DIR, f"{city}_{split}")
    return dict(flat=base + "_flat.npy", ptr=base + "_ptr.npy",
                pos=base + "_pos.npy", true=base + "_true.npy")


def build_features(city: str, split: str, force: bool = False) -> dict:
    """Extract the candidate features of one split into a float32 cache.

    The cache stores the **full** 11-column feature matrix of
    ``step4_methods.CityData.features``; every route of this track reads only
    the strictly causal prefix ``[:10]`` (``tbin`` is column 10).  Keeping
    the full matrix makes the published ``LR``/``V1`` reproducible for the
    disclosed end-to-end comparison.
    """
    ensure_dirs()
    paths = feat_paths(city, split)
    if not force and os.path.exists(paths["flat"]) and os.path.exists(paths["ptr"]):
        return paths
    pack = candidates(city, split)
    cd = CityData(city)
    n = pack["n"]
    total = int(pack["ptr"][-1])
    flat = np.lib.format.open_memmap(paths["flat"], mode="w+",
                                      dtype=np.float32, shape=(total, len(FEATS)))
    ptr = np.zeros(n + 1, dtype=np.int64)
    pos = np.full(n, -1, dtype=np.int64)
    w = 0
    for i, t, true, cand, state, cd2 in iter_instances(city, split, cd):
        cnt, last_ts, trans, bin_cnt, u_bin, last, _, _, qbin = state
        f = cd.features(cand, cnt, last_ts, trans, bin_cnt, u_bin, last, t,
                        sum(cnt.values()), qbin)
        k = len(cand)
        flat[w:w + k] = f
        w += k
        ptr[i + 1] = w
        p = np.flatnonzero(cand == true)
        pos[i] = int(p[0]) if p.size else -1
    flat.flush()
    del flat
    np.save(paths["ptr"], ptr)
    np.save(paths["pos"], pos)
    np.save(paths["true"], pack["true"])
    log(f"[{city}/{split}] feature cache: ({total}, {len(FEATS)}) float32 "
        f"-> {paths['flat']}")
    return paths


class FeatStore:
    """Read-only access to the feature cache of one split."""

    def __init__(self, city: str, split: str):
        p = feat_paths(city, split)
        self.flat = np.load(p["flat"], mmap_mode="r")
        self.ptr = np.load(p["ptr"])
        self.pos = np.load(p["pos"])
        self.true = np.load(p["true"])
        self.n = len(self.ptr) - 1
        self.pack = candidates(city, split)
        self.mask = self.pack["mask"]
        self.cand = self.pack["cand"]

    def chunk(self, idx: np.ndarray) -> tuple:
        """(features (B, K, F), mask (B, K)) of a list of instances."""
        cs, fs, ms = [], [], []
        for i in idx:
            k = int(self.ptr[i + 1] - self.ptr[i])
            cs.append(self.cand[self.ptr[i]:self.ptr[i + 1]])
            fs.append(np.asarray(self.flat[self.ptr[i]:self.ptr[i + 1]],
                                 dtype=np.float32))
            ms.append(self.mask[i, :k])
        maxk = max(len(c) for c in cs)
        feat = np.zeros((len(idx), maxk, self.flat.shape[1]), np.float32)
        mask = np.zeros((len(idx), maxk), bool)
        for j, (c, f, m) in enumerate(zip(cs, fs, ms)):
            k = len(c)
            feat[j, :k] = f
            mask[j, :k] = m
        return feat, mask

    def feature_block(self, idx: np.ndarray) -> np.ndarray:
        """The strictly causal features (B, K, 10) of a list of instances."""
        check_no_tbin(CAUSAL_COLS)
        feat, mask = self.chunk(idx)
        return feat[:, :, CAUSAL_COLS]


# --------------------------------------------------------------------------- #
# feature based scores
# --------------------------------------------------------------------------- #
def scores_pop(f: np.ndarray) -> np.ndarray:
    return f[..., 4]


def scores_freq(f: np.ndarray) -> np.ndarray:
    return f[..., 0]


def scores_rec(f: np.ndarray) -> np.ndarray:
    return f[..., 1]


def scores_tf(f: np.ndarray) -> np.ndarray:
    return np.log1p(np.expm1(f[..., 0]) * (0.5 + f[..., 5]))


def scores_lr(f: np.ndarray, w: np.ndarray, mu: np.ndarray, sd: np.ndarray,
               b: float) -> np.ndarray:
    """Linear score of the LR models (element-wise, BLAS free)."""
    return _dot_rows((f - mu) / sd, w) + b


def _train_lr_np(X: np.ndarray, y: np.ndarray, epochs: int, seed: int,
                 bs: int = 8192) -> tuple:
    """Pointwise logistic regression (element-wise, BLAS free).

    Same optimiser as ``step4_methods._train_lr`` (mini batches, decaying
    learning rate, L2 pull towards zero) but without the BLAS call, so that it
    can run in the same process as torch.
    """
    rng = np.random.default_rng(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    w = np.zeros(Xn.shape[1], np.float32)
    b = 0.0
    for ep in range(epochs):
        lr = 0.05 * (0.6 ** ep)
        idx = rng.permutation(len(Xn))
        for j in range(0, len(Xn), bs):
            s = idx[j:j + bs]
            xb, yb = Xn[s], y[s]
            z = _dot_rows(xb, w) + b
            pr = 1.0 / (1.0 + np.exp(-z))
            g = pr - yb
            w -= lr * ((g[:, None] * xb).sum(axis=0) / len(s) + 1e-4 * w)
            b -= lr * g.mean()
    return w, float(b), mu, sd


def fit_lrnb(city: str, sample: int = 20000, epochs: int = 8, seed: int = 0,
             hard_k: int = 50) -> dict:
    """Two-stage pointwise LR on the strictly causal feature block.

    Mirrors ``step4_methods.fit`` (same sampling, same two stages) but the
    ``tbin`` column is dropped.  This is the strongest strictly causal
    feature-based method of the track and the teacher of route B.
    """
    path = os.path.join(LOG_DIR, f"strong_lrnb_{city}.json")
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    rng = np.random.default_rng(seed)
    cd = CityData(city)
    z = np.load(os.path.join(OUT_DIR, "candidates", f"{city}_train.npz"))
    n_inst = len(z["true"])
    chosen = set(rng.choice(n_inst, size=min(sample, n_inst), replace=False).tolist())
    Fs, trues = [], []
    for i, t, true, cand, state, cd2 in iter_instances(city, "train", cd):
        if i not in chosen:
            continue
        cnt, last_ts, trans, bin_cnt, u_bin, last, _, _, qbin = state
        f = cd.features(cand, cnt, last_ts, trans, bin_cnt, u_bin, last, t,
                        sum(cnt.values()), qbin)[:, CAUSAL_COLS]
        Fs.append(f.astype(np.float32))
        trues.append(int(np.flatnonzero(cand == true)[0]) if np.any(cand == true) else -1)
    X1 = np.concatenate(Fs)
    y1 = np.zeros(len(X1), np.float32)
    off = 0
    for f, tr in zip(Fs, trues):
        if tr >= 0:
            y1[off + tr] = 1.0
        off += len(f)
    w, b, mu, sd = _train_lr_np(X1, y1, epochs, seed)
    res = dict(city=city, stage=1, feats=CAUSAL_FEATS, w=w.tolist(), b=b,
               mu=mu.tolist(), sd=sd.tolist(), rows=int(len(X1)),
               note="two-stage pointwise LR on the strictly causal block")
    if hard_k:
        X2, y2 = [], []
        for f, tr in zip(Fs, trues):
            if tr < 0:
                continue
            sc = _dot_rows((f - mu) / sd, w)
            keep = np.argsort(-sc, kind="stable")[:hard_k]
            if tr not in keep:
                keep = np.append(keep, tr)
            X2.append(f[keep])
            yy = np.zeros(len(keep), np.float32)
            yy[np.flatnonzero(keep == tr)[0]] = 1.0
            y2.append(yy)
        X2 = np.concatenate(X2)
        y2 = np.concatenate(y2)
        w2, b2, mu2, sd2 = _train_lr_np(X2, y2, epochs, seed + 1)
        res.update(stage=2, w2=w2.tolist(), b2=b2, mu2=mu2.tolist(),
                   sd2=sd2.tolist(), rows2=int(len(X2)), hard_k=int(hard_k))
    save_json(res, f"strong_lrnb_{city}.json")
    log(f"[{city}] LRNB fitted ({len(Fs)} instances) -> {path}")
    return res


def lrnb_scorer(city: str) -> dict:
    wj = fit_lrnb(city)
    if wj.get("stage") == 2:
        return dict(w=np.asarray(wj["w2"], np.float32), mu=np.asarray(wj["mu2"], np.float32),
                    sd=np.asarray(wj["sd2"], np.float32), b=float(wj["b2"]))
    return dict(w=np.asarray(wj["w"], np.float32), mu=np.asarray(wj["mu"], np.float32),
                sd=np.asarray(wj["sd"], np.float32), b=float(wj["b"]))


def published_lr_scorer(city: str) -> dict:
    """The published member-1 LR (contains ``tbin`` - end-to-end only)."""
    wj = json.load(open(os.path.join(LOG_DIR, f"weights_v1_{city}.json"), encoding="utf-8"))
    if wj.get("stage") == 2:
        return dict(w=np.asarray(wj["w2"], np.float32), mu=np.asarray(wj["mu2"], np.float32),
                    sd=np.asarray(wj["sd2"], np.float32), b=float(wj["b2"]))
    return dict(w=np.asarray(wj["w"], np.float32), mu=np.asarray(wj["mu"], np.float32),
                sd=np.asarray(wj["sd"], np.float32), b=float(wj["b"]))


# --------------------------------------------------------------------------- #
# sequence models
# --------------------------------------------------------------------------- #
def load_gru(city: str):
    ckpt = os.path.join(SNAP_DIR, "gru", f"{city}_model.pt")
    if not os.path.exists(ckpt):
        ckpt = os.path.join(OUT_DIR, "cache", "gru", f"{city}_model.pt")
    if not os.path.exists(ckpt):
        raise SystemExit(f"missing GRU checkpoint for {city}")
    blob = torch.load(ckpt, weights_only=False)
    cfg = blob["config"]
    model = S7.GRURanker(S7.venue_table(city)["n"], cfg["emb_dim"], cfg["hidden_dim"],
                         cfg["n_layers"], cfg["use_time_gap"],
                         bool(cfg.get("use_history", True)))
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, cfg


class TransformerRankerCopy(nn.Module):
    """Copy of ``step8_seq2.TransformerRanker``.

    ``src/step8_seq2.py`` is edited concurrently by another track, so the
    model definition is mirrored here to keep this track independent.  Same
    parameters and semantics as the original.
    """

    def __init__(self, n_venues: int, emb_dim: int = 64, n_layers: int = 1,
                 nhead: int = 4, ffn_dim: int = 256, dropout: float = 0.1,
                 use_time_gap: bool = False, n_gap_buckets: int = 16):
        super().__init__()
        self.venue_emb = nn.Embedding(n_venues, emb_dim)
        self.gap_emb = nn.Embedding(n_gap_buckets, emb_dim) if use_time_gap else None
        layer = nn.TransformerEncoderLayer(d_model=emb_dim, nhead=nhead,
                                           dim_feedforward=ffn_dim, dropout=dropout,
                                           batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.logit_scale = nn.Parameter(torch.tensor(1.0 / float(emb_dim) ** 0.5))

    def encode(self, venues, gaps, lengths):
        emb = self.venue_emb(venues)
        if self.gap_emb is not None:
            emb = emb + self.gap_emb(gaps)
        L = venues.shape[1]
        pos = torch.arange(L, device=venues.device).unsqueeze(0)
        pad_mask = pos >= lengths.unsqueeze(1)
        out = self.encoder(emb, src_key_padding_mask=pad_mask)
        idx = (lengths - 1).clamp(min=0)
        return out[torch.arange(out.shape[0], device=out.device), idx]

    def score(self, h, cand):
        B, K = cand.shape
        ce = self.venue_emb(cand.reshape(-1)).reshape(B, K, -1)
        return self.logit_scale * torch.einsum("bd,bkd->bk", h, ce)


def load_transformer(city: str):
    ckpt = os.path.join(SNAP_DIR, "seq2", f"{city}_transformer.pt")
    if not os.path.exists(ckpt):
        ckpt = os.path.join(OUT_DIR, "cache", "seq2", f"{city}_transformer.pt")
    if not os.path.exists(ckpt):
        raise SystemExit(f"missing transformer checkpoint for {city}")
    blob = torch.load(ckpt, weights_only=False)
    cfg = blob["config"]
    model = TransformerRankerCopy(S7.venue_table(city)["n"], cfg["emb_dim"],
                                   cfg["n_layers"], cfg["nhead"], cfg["ffn_dim"],
                                   cfg["dropout"], bool(cfg.get("use_time_gap", False)))
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, cfg


class FallbackPrior:
    """The R2 fallback prior (pop / spatial / cat) - strictly causal.

    Mirrors ``step8_seq2.FallbackPrior``; that file is edited concurrently by
    another track, so the three signals are recomputed here from the same
    definitions.  The popularity is read from the cumulative day table at the
    *query* day, the spatial and the category signal are static venue
    properties.
    """

    def __init__(self, city: str):
        conf = json.load(open(os.path.join(LOG_DIR, f"seq2_config_{city}.json"),
                              encoding="utf-8"))
        cd = CityData(city)
        proc = pd.read_csv(os.path.join(PROC_DIR, f"processed_{city}.csv"),
                           usecols=["venue_index", "split_window"])
        train_venues = proc.loc[proc["split_window"] == "train",
                                "venue_index"].to_numpy(np.int64)
        cold = np.ones(cd.V, dtype=bool)
        cold[train_venues] = False
        fb = conf["fallback"]
        self.city = city
        self.lat, self.lon, self.cat = cd.lat, cd.lon, cd.cat
        self.cum_day, self.day0, self.n_days = cd.cum_day, int(cd.day0), int(cd.n_days)
        self.cold = cold
        self.mu_pop = float(fb["mu_pop"])
        self.sd_pop = float(fb["sd_pop"])
        self.w_spatial = float(fb.get("w_spatial", 1.0))
        self.w_cat = float(fb.get("w_cat", 1.0))
        self.tau = float(fb.get("spatial_tau_km", 1.5))
        self.lam = float(conf["selected"]["lam"])
        self.scope = str(conf["selected"]["scope"])

    def day_index(self, query_time: np.ndarray) -> np.ndarray:
        return np.clip((np.asarray(query_time) - self.day0) // 86400, 0, self.n_days)

    def scores(self, day_idx: np.ndarray, cand: np.ndarray, last_venue: np.ndarray,
               has_hist: np.ndarray) -> np.ndarray:
        pop = self.cum_day[day_idx[:, None], cand]
        z_pop = (np.log1p(pop) - self.mu_pop) / self.sd_pop
        lat, lon = self.lat, self.lon
        ok_last = has_hist & np.isfinite(lat[last_venue]) & np.isfinite(lon[last_venue])
        ok_cand = np.isfinite(lat[cand]) & np.isfinite(lon[cand])
        dist = haversine_km(lat[last_venue][:, None], lon[last_venue][:, None],
                            lat[cand], lon[cand])
        dist = np.where(np.isfinite(dist), dist, np.inf)
        spatial = np.exp(-dist / self.tau)
        spatial[~(ok_last[:, None] & ok_cand)] = 0.0
        same_cat = ((self.cat[cand] == self.cat[last_venue][:, None]) &
                    (self.cat[cand] >= 0)).astype(np.float64)
        return z_pop + self.w_spatial * spatial + self.w_cat * same_cat


# --------------------------------------------------------------------------- #
# the score bank: one matrix of candidate scores per method
# --------------------------------------------------------------------------- #
def bank_scores(city: str, split: str, methods=CAUSAL_POOL,
                 store: FeatStore | None = None) -> dict:
    """Per-method candidate score matrices of one split (float32).

    The feature based methods are computed from the cached features, the
    sequence methods from their (frozen) checkpoints.  All matrices have the
    shape ``(n, K_MAX)``; the padded slots hold ``-inf``.
    """
    if store is None:
        store = FeatStore(city, split)
    pack = store.pack
    n = store.n
    out = {}
    need_feat = any(m in methods for m in ("POP", "FREQ", "REC", "TF", "LRNB"))
    if need_feat:
        lrn = lrnb_scorer(city)
        check_no_tbin((0, 1, 3, 4, 5, 6, 7))
        s = {m: np.full((n, K_MAX), -np.inf, np.float32)
             for m in ("POP", "FREQ", "REC", "TF", "LRNB")}
        for j in range(0, n, CHUNK):
            idx = np.arange(j, min(j + CHUNK, n))
            feat, mask = store.chunk(idx)
            f = feat[:, :, CAUSAL_COLS]
            s["POP"][idx] = np.where(mask, scores_pop(f), -np.inf)
            s["FREQ"][idx] = np.where(mask, scores_freq(f), -np.inf)
            s["REC"][idx] = np.where(mask, scores_rec(f), -np.inf)
            s["TF"][idx] = np.where(mask, scores_tf(f), -np.inf)
            s["LRNB"][idx] = np.where(mask, scores_lr(f, lrn["w"], lrn["mu"],
                                                       lrn["sd"], lrn["b"]), -np.inf)
        out.update(s)
    need_pub = any(m in methods for m in ("LR", "V1"))
    if need_pub:
        # the published member-1 LR / V1 - they contain the tbin prior and are
        # only used for the disclosed end-to-end comparison
        lr = published_lr_scorer(city)
        s_lr = np.full((n, K_MAX), -np.inf, np.float32)
        for j in range(0, n, CHUNK):
            idx = np.arange(j, min(j + CHUNK, n))
            feat, mask = store.chunk(idx)
            s_lr[idx] = np.where(mask, scores_lr(feat, lr["w"], lr["mu"], lr["sd"],
                                                  lr["b"]), -np.inf)
        s_tf = out.get("TF")
        if s_tf is None:
            s_tf = np.full((n, K_MAX), -np.inf, np.float32)
            for j in range(0, n, CHUNK):
                idx = np.arange(j, min(j + CHUNK, n))
                feat, mask = store.chunk(idx)
                s_tf[idx] = np.where(mask, scores_tf(feat[:, :, CAUSAL_COLS]), -np.inf)
        r_lr = dense_rank_matrix(s_lr, pack["mask"])
        r_tf = dense_rank_matrix(s_tf, pack["mask"])
        s_v1 = np.where(pack["mask"], 1.0 / (RRF_K + r_lr) + BLEND_W / (RRF_K + r_tf),
                        -np.inf)
        out["LR"] = s_lr
        out["V1"] = s_v1.astype(np.float32)
    need_seq = any(m in methods for m in ("GRU", "SEQ2", "TRANSFORMER"))
    if need_seq:
        data = S7.load_city_split(city, split, 30)
        gmodel, _ = load_gru(city)
        tmodel, _ = load_transformer(city)
        fb = FallbackPrior(city)
        day = fb.day_index(pack["query_time"])
        s_gru = np.full((n, K_MAX), -np.inf, np.float32)
        s_tr = np.full((n, K_MAX), -np.inf, np.float32)
        with torch.no_grad():
            for j in range(0, n, 1024):
                idx = np.arange(j, min(j + 1024, n))
                v = torch.from_numpy(data["venues"][idx])
                g = torch.from_numpy(data["gaps"][idx])
                ln = torch.from_numpy(data["lengths"][idx])
                cm, m = S7.candidate_batch(pack, idx)
                sc = gmodel.score(gmodel.encode(v, g, ln), torch.from_numpy(cm)).numpy()
                sc[~m] = -np.inf
                s_gru[idx] = sc
                st = tmodel.score(tmodel.encode(v, g, ln), torch.from_numpy(cm)).numpy()
                st[~m] = -np.inf
                s_tr[idx] = st
        lengths = data["lengths"]
        last = data["venues"][np.arange(n), np.maximum(lengths - 1, 0)]
        cand_mat = np.zeros((n, K_MAX), np.int64)
        for i in range(n):
            k = int(pack["lens"][i])
            cand_mat[i, :k] = pack["cand"][pack["ptr"][i]:pack["ptr"][i + 1]]
        fbv = fb.scores(day, cand_mat, last, lengths > 0)
        if fb.scope == "all":
            s_seq2 = s_gru + fb.lam * fbv
        else:
            s_seq2 = s_gru + fb.lam * fbv * fb.cold[cand_mat]
        out["GRU"] = s_gru
        out["SEQ2"] = np.where(pack["mask"], s_seq2, -np.inf).astype(np.float32)
        out["TRANSFORMER"] = s_tr
    return out


# --------------------------------------------------------------------------- #
# route A - fusion
# --------------------------------------------------------------------------- #
def zscore(scores: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-instance standardised score (the "normalised score fusion")."""
    s = np.where(mask, np.asarray(scores, dtype=np.float64), np.nan)
    mu = np.nanmean(s, axis=1, keepdims=True)
    sd = np.nanstd(s, axis=1, keepdims=True)
    sd = np.where(sd > 0, sd, 1.0)
    return np.where(mask, (np.asarray(scores, dtype=np.float64) - mu) / sd, 0.0)


class FusionBank:
    """Pre-computed fusion inputs of one split.

    ``contrib[(m, k)]``  the RRF contribution matrix ``1 / (k + rank_m)``
    ``zs[m]``            the per-instance standardised score matrix

    The matrices are float32 and are retained for the whole search, one
    ``(n, K_MAX)`` block per (method, k) plus one per method for ``zs``.
    One block is about 100 MB on the Tokyo val split, so the published grid
    needs a few GB of RAM; build them one method at a time but do not assume
    the peak is a single block.
    """

    def __init__(self, city: str, split: str, methods=CAUSAL_POOL,
                 ks=(60.0,), need_z: bool = True, store_scores: bool = False):
        self.city, self.split, self.methods = city, split, tuple(methods)
        self.mask = candidates(city, split)["mask"]
        self.pos = true_positions(city, split)
        self.ks = tuple(ks)
        self.contrib = {}
        self.zs = {}
        self.scores = {}
        for m in self.methods:
            sc = bank_scores(city, split, (m,))
            if store_scores:
                self.scores[m] = sc[m]
            for k in self.ks:
                r = dense_rank_matrix(sc[m], self.mask)
                self.contrib[(m, k)] = np.where(
                    self.mask, (1.0 / (k + r.astype(np.float64))).astype(np.float32),
                    0.0).astype(np.float32)
                del r
            if need_z:
                self.zs[m] = zscore(sc[m], self.mask).astype(np.float32)
            del sc

    def fuse(self, sel: list, k: float, family: str) -> np.ndarray:
        n = self.mask.shape[0]
        out = np.zeros((n, K_MAX), np.float32)
        for m, w in sel:
            if family == "rrf":
                out += np.float32(w) * self.contrib[(m, k)]
            elif family == "z":
                out += np.float32(w) * self.zs[m]
            else:
                raise ValueError(f"unknown fusion family {family!r}")
        return np.where(self.mask, out, -np.inf)

    def evaluate(self, sel: list, k: float, family: str) -> dict:
        sc = self.fuse(sel, k, family)
        return metrics_exact(ranks_from_scores(sc, self.pos, self.mask))


def cmd_deep_ensemble(args) -> int:
    """Route A, second stage: an **exhaustive** search over the strong members.

    The greedy forward selection of ``ensemble`` can miss a combination that
    only pays off with a different starting member.  This command enumerates
    every subset of size 1..3 of the strong members with every weight
    combination of the grid, on **val** only, and writes the full grid to
    ``outputs/strong_ensemble_grid_deep_<CITY>.csv``.  It exists to prove
    that the greedy result was not a local optimum.
    """
    import itertools
    ensure_dirs()
    cities = args.city.split(",") if args.city else list(CITIES)
    pool = tuple(args.methods.split(",")) if args.methods else \
        ("LRNB", "TF", "FREQ", "GRU", "SEQ2", "TRANSFORMER")
    weights = [float(x) for x in args.weights.split(",")] if args.weights else [0.5, 1.0, 2.0]
    ks = [float(x) for x in args.ks.split(",")] if args.ks else [10.0]
    for city in cities:
        t0 = time.time()
        build_features(city, "val")
        bank = FusionBank(city, "val", pool, ks=tuple(ks))
        log(f"[{city}] bank ready in {time.time() - t0:.1f}s")
        rows = []
        best = None
        for size in (1, 2, 3):
            for combo in itertools.combinations(pool, size):
                for wts in itertools.product(weights, repeat=size):
                    sel = list(zip(combo, wts))
                    for k in ks:
                        met = bank.evaluate(sel, k, "rrf")
                        rows.append(dict(city=city, family="rrf", k=k,
                                         sel=";".join(f"{m}:{w:g}" for m, w in sel),
                                         val_mrr=round(met["mrr"], 6),
                                         val_recall_at_1=round(met["recall_at_1"], 6),
                                         val_recall_at_5=round(met["recall_at_5"], 6),
                                         val_recall_at_10=round(met["recall_at_10"], 6)))
                        if best is None or met["mrr"] > best[0] + 1e-12:
                            best = (met["mrr"], sel, met, k)
            log(f"[{city}] size {size} done ({len(rows)} combos, "
                f"best {best[0]:.4f} {[f'{m}:{w:g}' for m, w in best[1]]}, "
                f"{time.time() - t0:.0f}s)")
        out = dict(city=city, sel=[f"{m}:{w:g}" for m, w in best[1]],
                   val_mrr=best[0], val_recall_at_1=best[2]["recall_at_1"],
                   val_recall_at_5=best[2]["recall_at_5"],
                   val_recall_at_10=best[2]["recall_at_10"], k=best[3],
                   family="rrf", n_combos=len(rows))
        save_json(out, f"strong_deepA_{city}.json")
        pd.DataFrame(rows).to_csv(
            os.path.join(OUT_DIR, f"strong_ensemble_grid_deep_{city}.csv"),
            index=False)
        log(f"[{city}] BEST {out['sel']} val MRR {out['val_mrr']:.4f} "
            f"({out['n_combos']} combinations)")
    return 0


def cmd_features(args) -> int:
    cities = args.city.split(",") if args.city else list(CITIES)
    splits = args.split.split(",") if args.split else list(SPLITS)
    for city in cities:
        for split in splits:
            t0 = time.time()
            build_features(city, split, force=bool(args.force))
            log(f"[{city}/{split}] features in {time.time() - t0:.1f}s")
    return 0


def cmd_ensemble(args) -> int:
    """Route A: fusion weight search on val, then a single test run."""
    ensure_dirs()
    cities = args.city.split(",") if args.city else list(CITIES)
    pool = tuple(args.methods.split(",")) if args.methods else CAUSAL_POOL
    weights = [float(x) for x in args.weights.split(",")] if args.weights else [0.25, 0.5, 1.0, 2.0, 4.0]
    ks = [float(x) for x in args.ks.split(",")] if args.ks else [10.0, 30.0, 60.0]
    families = args.families.split(",") if args.families else ["rrf", "z"]
    tag = args.tag or ""
    method = args.method or FINAL_METHOD
    grid_path = os.path.join(OUT_DIR,
                             f"strong_ensemble_grid{('_' + tag) if tag else ''}.csv")
    grid_rows = (pd.read_csv(grid_path).to_dict("records")
                 if os.path.exists(grid_path) else [])

    for city in cities:
        # replace only this city's rows, preserving the other city's grid
        grid_rows = [r for r in grid_rows if r.get("city") != city]
        t0 = time.time()
        build_features(city, "val")
        bank = FusionBank(city, "val", pool, ks=tuple(ks))
        log(f"[{city}] val bank ready in {time.time() - t0:.1f}s")

        # ---- stage 1: greedy forward selection (weights from the grid) ----
        sel: list = []
        best_mrr = -1.0
        for step in range(args.steps):
            best = None
            for m in pool:
                for w in weights:
                    cand_sel = sel + [(m, w)]
                    met = bank.evaluate(cand_sel, ks[0], "rrf")
                    if best is None or met["mrr"] > best[0] + 1e-12:
                        best = (met["mrr"], cand_sel, met)
            if best is None or best[0] <= best_mrr + 1e-9:
                break
            best_mrr = best[0]
            sel = best[1]
            grid_rows.append(dict(
                city=city, family="rrf", k=ks[0], step=step + 1,
                sel=";".join(f"{m}:{w:g}" for m, w in sel),
                n=best[2]["n"], val_mrr=round(best[2]["mrr"], 6),
                val_recall_at_1=round(best[2]["recall_at_1"], 6),
                val_recall_at_5=round(best[2]["recall_at_5"], 6),
                val_recall_at_10=round(best[2]["recall_at_10"], 6),
                wall_sec=round(time.time() - t0, 1),
                note="greedy forward selection (val only)"))
            log(f"[{city}] greedy step {step+1}: "
                f"{[f'{m}:{w:g}' for m, w in sel]} val MRR {best[2]['mrr']:.4f}")
        # ---- stage 2: (family, k) refinement of the selected combination ----
        best_cfg = None
        for family in families:
            for k in ks:
                met = bank.evaluate(sel, k, family)
                grid_rows.append(dict(
                    city=city, family=family, k=k, step=0,
                    sel=";".join(f"{m}:{w:g}" for m, w in sel),
                    n=met["n"], val_mrr=round(met["mrr"], 6),
                    val_recall_at_1=round(met["recall_at_1"], 6),
                    val_recall_at_5=round(met["recall_at_5"], 6),
                    val_recall_at_10=round(met["recall_at_10"], 6),
                    wall_sec=round(time.time() - t0, 1),
                    note="(family, k) refinement of the selected combination"))
                if best_cfg is None or met["mrr"] > best_cfg["mrr"] + 1e-12:
                    best_cfg = dict(family=family, k=k, sel=list(sel), mrr=met["mrr"],
                                    met=met)
        # ---- stage 3: coordinate refinement of the individual weights ----
        if args.refine:
            improved = True
            rounds = 0
            while improved and rounds < args.refine_rounds:
                improved = False
                rounds += 1
                for pos, (m, _w) in enumerate(list(best_cfg["sel"])):
                    for w in weights:
                        cand_sel = list(best_cfg["sel"])
                        cand_sel[pos] = (m, w)
                        met = bank.evaluate(cand_sel, best_cfg["k"], best_cfg["family"])
                        grid_rows.append(dict(
                            city=city, family=best_cfg["family"], k=best_cfg["k"],
                            step=-rounds,
                            sel=";".join(f"{mm}:{ww:g}" for mm, ww in cand_sel),
                            n=met["n"], val_mrr=round(met["mrr"], 6),
                            val_recall_at_1=round(met["recall_at_1"], 6),
                            val_recall_at_5=round(met["recall_at_5"], 6),
                            val_recall_at_10=round(met["recall_at_10"], 6),
                            wall_sec=round(time.time() - t0, 1),
                            note="coordinate weight refinement (val only)"))
                        if met["mrr"] > best_cfg["mrr"] + 1e-12:
                            best_cfg["sel"] = cand_sel
                            best_cfg["mrr"] = met["mrr"]
                            best_cfg["met"] = met
                            improved = True
            log(f"[{city}] refined weights -> "
                f"{[f'{m}:{w:g}' for m, w in best_cfg['sel']]} "
                f"val MRR {best_cfg['mrr']:.4f}")
        # ---- single-method references for the ablation table ----
        for m in pool:
            met = bank.evaluate([(m, 1.0)], ks[0], "rrf")
            grid_rows.append(dict(
                city=city, family="rrf", k=ks[0], step=0, sel=f"{m}:1",
                n=met["n"], val_mrr=round(met["mrr"], 6),
                val_recall_at_1=round(met["recall_at_1"], 6),
                val_recall_at_5=round(met["recall_at_5"], 6),
                val_recall_at_10=round(met["recall_at_10"], 6),
                wall_sec=round(time.time() - t0, 1),
                note="single method reference"))
        pd.DataFrame(grid_rows).to_csv(grid_path, index=False)
        log(f"[{city}] selected: family={best_cfg['family']} k={best_cfg['k']} "
            f"{[f'{m}:{w:g}' for m, w in best_cfg['sel']]} "
            f"val MRR {best_cfg['mrr']:.4f}")

        # ---- the one and only test run of the selected combination ----
        t1 = time.time()
        build_features(city, "test")
        sel_methods = tuple(dict.fromkeys(m for m, _ in best_cfg["sel"]))
        bank_t = FusionBank(city, "test", sel_methods,
                            ks=(best_cfg["k"],),
                            need_z=(best_cfg["family"] == "z"))
        met_t = bank_t.evaluate(best_cfg["sel"], best_cfg["k"], best_cfg["family"])
        rec = dict(
            city=city, route="A", pool=list(pool),
            family=best_cfg["family"], k=best_cfg["k"],
            selection=dict({m: w for m, w in best_cfg["sel"]}),
            selection_split="val",
            val_n=best_cfg["met"]["n"],
            val_mrr=round(best_cfg["mrr"], 6),
            val_recall_at_1=round(best_cfg["met"]["recall_at_1"], 6),
            val_recall_at_5=round(best_cfg["met"]["recall_at_5"], 6),
            val_recall_at_10=round(best_cfg["met"]["recall_at_10"], 6),
            test_n=met_t["n"],
            test_mrr=round(met_t["mrr"], 6),
            test_recall_at_1=round(met_t["recall_at_1"], 6),
            test_recall_at_5=round(met_t["recall_at_5"], 6),
            test_recall_at_10=round(met_t["recall_at_10"], 6),
            wall_sec=round(time.time() - t1, 1),
            note="route A: fusion weights selected on val only; test scored once")
        save_json(rec, f"strong_ensemble{('_' + tag) if tag else ''}_{city}.json")
        # the rank file of the fused method (val and test)
        for split, bk in (("val", bank), ("test", bank_t)):
            sc = bk.fuse(best_cfg["sel"], best_cfg["k"], best_cfg["family"])
            rr = ranks_from_scores(sc, bk.pos, bk.mask)
            write_rank_file(city, split, rr, sc, bk.mask, method=method, tag=tag)
        log(f"[{city}] TEST MRR {met_t['mrr']:.4f} R@1 {met_t['recall_at_1']:.4f} "
            f"R@5 {met_t['recall_at_5']:.4f}")
    return 0


def write_rank_file(city: str, split: str, ranks: np.ndarray, scores: np.ndarray,
                    mask: np.ndarray, method: str = FINAL_METHOD,
                    tag: str = "") -> str:
    """Write ``outputs/v1_ranks_strong_<CITY>_<split>.csv``.

    The schema is the side-file schema: identity columns plus the new
    ``rank_<method>`` / ``top10_<method>`` columns.  The published baseline
    ranks live in the main table and are not rewritten here.
    """
    meta = instance_meta(city, split)
    pack = candidates(city, split)
    df = pd.DataFrame(dict(
        city=city,
        inst=np.arange(pack["n"], dtype=np.int64),
        user_id=meta["user_id"].to_numpy(),
        prediction_time=pd.to_datetime(meta["prediction_time"], utc=True)
        .dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy(),
        query_time=pd.to_datetime(meta["query_time"], utc=True)
        .dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy(),
        true_location=meta["true_location"].to_numpy(),
        cand_size=pack["lens"].astype(np.int64),
    ))
    # Only the new columns are written.  The schema of a *side* rank file in
    # this project (``outputs/v1_ranks_<method>_<CITY>_<split>.csv``) is the
    # identity columns plus its own ``rank_``/``top10_`` columns; copying the
    # published rank columns into this file would make
    # ``method_registry.load_rank_frame`` overwrite the *main* table's rank
    # columns with the values of the snapshot.
    df[f"rank_{method}"] = ranks
    top = []
    for i in range(pack["n"]):
        k = int(mask[i].sum())
        order = np.argsort(-scores[i, :k], kind="stable")[:10]
        top.append(" ".join(str(int(x)) for x in
                            pack["cand"][pack["ptr"][i]:pack["ptr"][i + 1]][order]))
    df[f"top10_{method.lower()}"] = top
    if tag:
        path = os.path.join(OUT_DIR, f"strong_ranks_{tag}_{city}_{split}.csv")
    else:
        path = os.path.join(OUT_DIR, f"v1_ranks_strong_{city}_{split}.csv")
    df.to_csv(path, index=False)
    return path


def save_side_ranks(city: str, split: str, method: str, ranks: np.ndarray,
                    top10: list | None = None) -> str:
    """Write a per-method side rank file (the schema of the R1/R2 files)."""
    meta = instance_meta(city, split)
    pack = candidates(city, split)
    df = pd.DataFrame(dict(
        city=city, inst=np.arange(pack["n"], dtype=np.int64),
        user_id=meta["user_id"].to_numpy(),
        prediction_time=pd.to_datetime(meta["prediction_time"], utc=True)
        .dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy(),
        query_time=pd.to_datetime(meta["query_time"], utc=True)
        .dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy(),
        true_location=meta["true_location"].to_numpy(),
        cand_size=pack["lens"].astype(np.int64),
    ))
    df[f"rank_{method}"] = ranks
    if top10 is not None:
        df[f"top10_{method.lower()}"] = top10
    path = os.path.join(OUT_DIR, f"v1_ranks_{method.lower()}_{city}_{split}.csv")
    df.to_csv(path, index=False)
    return path


# --------------------------------------------------------------------------- #
# route B - distillation of a causal teacher into the GRU student
# --------------------------------------------------------------------------- #
class DistillStudent(nn.Module):
    """GRU student of route B.

    The encoder is ``step7_gru.GRURanker`` (imported and reused, the original
    file is never modified), plus two additions of route B:

    * a **candidate-level popularity bias** ``beta * z_pop(c)`` where
      ``z_pop`` is the strictly causal ``cum_day`` popularity of the
      candidate at the *query* day - the venues that never appear in the
      training window have no trained embedding, and this term gives them a
      sensible prior;
    * a temperature-scaled listwise soft-label loss against the teacher
      distribution over the candidate set.
    """

    def __init__(self, n_venues: int, emb_dim: int = 64, hidden_dim: int = 64,
                 n_layers: int = 1, use_time_gap: bool = False,
                 use_history: bool = True, pop_bias: bool = False):
        super().__init__()
        self.encoder = S7.GRURanker(n_venues, emb_dim, hidden_dim, n_layers,
                                    use_time_gap, use_history)
        self.pop_bias = bool(pop_bias)
        self.beta = nn.Parameter(torch.zeros(1))

    def encode(self, venues, gaps, lengths):
        return self.encoder.encode(venues, gaps, lengths)

    def score(self, h, cand, z_pop=None):
        ce = self.encoder.venue_emb(cand.reshape(-1)).reshape(cand.shape[0],
                                                                cand.shape[1], -1)
        s = torch.einsum("bd,bkd->bk", h, ce)
        if self.pop_bias and z_pop is not None:
            s = s + self.beta * z_pop
        return s


def teacher_scores(city: str, split: str, teacher_sel: list, teacher_k: float,
                   store: FeatStore | None = None) -> np.ndarray:
    """The teacher score of every candidate of every instance.

    The teacher is a strictly causal feature-based fusion (LRNB + TF + FREQ);
    the score is the RRF fusion of the member ranks.  The teacher never sees
    ``prediction_time`` and never sees the ground truth.
    """
    if store is None:
        store = FeatStore(city, split)
    mask = store.mask
    n = store.n
    lrn = lrnb_scorer(city)
    out = np.zeros((n, K_MAX), np.float32)
    for j in range(0, n, CHUNK):
        idx = np.arange(j, min(j + CHUNK, n))
        feat, m = store.chunk(idx)
        f = feat[:, :, CAUSAL_COLS]
        raw = {}
        for name in {m_ for m_, _ in teacher_sel}:
            if name == "LRNB":
                raw[name] = scores_lr(f, lrn["w"], lrn["mu"], lrn["sd"], lrn["b"])
            elif name == "TF":
                raw[name] = scores_tf(f)
            elif name == "FREQ":
                raw[name] = scores_freq(f)
            elif name == "POP":
                raw[name] = scores_pop(f)
            elif name == "REC":
                raw[name] = scores_rec(f)
            else:
                raise ValueError(f"unknown teacher member {name!r}")
        ranks = {name: dense_rank_matrix(raw[name], m) for name in raw}
        acc = np.zeros((len(idx), K_MAX), np.float32)
        for name, w in teacher_sel:
            acc += np.float32(w) * np.where(m, 1.0 / (teacher_k + ranks[name]), 0.0)
        out[idx] = acc
    return np.where(mask, out, -np.inf)


def teacher_distribution(scores: np.ndarray, mask: np.ndarray,
                         temperature: float = 1.0) -> np.ndarray:
    """Softmax of the teacher score with a temperature."""
    out = np.zeros_like(scores)
    for i in range(scores.shape[0]):
        s = scores[i, mask[i]]
        if s.size == 0:
            continue
        s = s - s.max()
        e = np.exp(s / temperature)
        out[i, mask[i]] = e / e.sum()
    return out


def teacher_batch(store: FeatStore, idx: np.ndarray, teacher_sel: list,
                  teacher_k: float, lrn: dict,
                  temperature: float = 1.0) -> np.ndarray:
    """The teacher distribution of a *batch* of instances.

    Computed on the fly from the cached features (the teacher never sees the
    ground truth and never sees ``prediction_time``).  Working per batch
    instead of materialising the whole train split keeps the peak memory at
    one batch, which matters for the large Tokyo split.
    """
    feat, m = store.chunk(idx)
    f = feat[:, :, CAUSAL_COLS]
    raw = {}
    for name in {m_ for m_, _ in teacher_sel}:
        if name == "LRNB":
            raw[name] = scores_lr(f, lrn["w"], lrn["mu"], lrn["sd"], lrn["b"])
        elif name == "TF":
            raw[name] = scores_tf(f)
        elif name == "FREQ":
            raw[name] = scores_freq(f)
        elif name == "POP":
            raw[name] = scores_pop(f)
        elif name == "REC":
            raw[name] = scores_rec(f)
        else:
            raise ValueError(f"unknown teacher member {name!r}")
    ranks = {name: dense_rank_matrix(raw[name], m) for name in raw}
    acc = np.zeros((len(idx), K_MAX), np.float32)
    for name, w in teacher_sel:
        acc += np.float32(w) * np.where(m, 1.0 / (teacher_k + ranks[name]), 0.0)
    # softmax over the candidate set, per instance
    out = np.zeros_like(acc)
    for i in range(acc.shape[0]):
        s = acc[i, m[i]]
        if s.size == 0:
            continue
        s = s - s.max()
        e = np.exp(s / temperature)
        out[i, m[i]] = e / e.sum()
    return out


def popularity_batch(fb: "FallbackPrior", day: np.ndarray, cand: np.ndarray,
                     mask: np.ndarray) -> np.ndarray:
    """The strictly causal candidate popularity bias of a batch."""
    pop = fb.cum_day[day[:, None], cand]
    z = (np.log1p(pop) - fb.mu_pop) / fb.sd_pop
    return np.where(mask, z, 0.0).astype(np.float32)


def distill_loss(student_logits: torch.Tensor, teacher: torch.Tensor,
                 target: torch.Tensor, mask: torch.Tensor,
                 alpha: float = 0.5, label_smooth: float = 0.0) -> torch.Tensor:
    """Listwise soft-label distillation loss.

    ``alpha`` weights the teacher term (the cross-entropy between the
    teacher distribution and the student distribution), ``1 - alpha`` the hard
    cross-entropy against the ground truth, plus optional label smoothing.
    """
    logp = F.log_softmax(student_logits.masked_fill(~mask, -1e9), dim=1)
    t = teacher.masked_fill(~mask, 0.0)
    t = t / t.sum(dim=1, keepdim=True).clamp(min=1e-9)
    kl = (t * (torch.log(t.clamp(min=1e-9)) - logp)).sum(dim=1)
    tgt = torch.zeros_like(t)
    tgt.scatter_(1, target.clamp(min=0).unsqueeze(1), 1.0)
    if label_smooth > 0:
        tgt = tgt * (1.0 - label_smooth) + label_smooth / mask.sum(dim=1, keepdim=True).clamp(min=1)
    ce = -(tgt * logp).sum(dim=1)
    return (alpha * kl + (1.0 - alpha) * ce).mean()


DISTILL_CFG = dict(emb_dim=64, hidden_dim=64, n_layers=1, hist_len=30,
                   use_time_gap=False, use_history=True, batch_size=256,
                   lr=1e-3, epochs=4, seed=20261217, alpha=0.5,
                   label_smooth=0.0, pop_bias=True, weight_decay=0.0,
                   temperature=1.0)


def popularity_bias(city: str, split: str) -> np.ndarray:
    """(n, K_MAX) standardised ``cum_day`` popularity at the query day."""
    fb = FallbackPrior(city)
    pack = candidates(city, split)
    day = fb.day_index(pack["query_time"])
    out = np.zeros((pack["n"], K_MAX), np.float32)
    for i in range(pack["n"]):
        k = int(pack["lens"][i])
        cand = pack["cand"][pack["ptr"][i]:pack["ptr"][i + 1]]
        pop = fb.cum_day[day[i], cand].astype(np.float64)
        out[i, :k] = ((np.log1p(pop) - fb.mu_pop) / fb.sd_pop).astype(np.float32)
    return out


def train_distill(city: str, cfg: dict, max_train: int | None = None,
                  teacher_sel: list | None = None, teacher_k: float = 60.0,
                  verbose: bool = True) -> tuple:
    """Train the distilled GRU student on the train split (val is untouched)."""
    t0 = time.time()
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])

    data = S7.load_city_split(city, "train", cfg["hist_len"])
    pack = S7.load_candidates(city, "train")
    true_pos = S7.compute_true_pos(pack)
    n = len(data["lengths"])
    usable = np.flatnonzero(true_pos >= 0)
    n_dropped = int(n - len(usable))
    sampling = "full"
    if max_train is not None and len(usable) > max_train:
        usable = rng.choice(usable, size=max_train, replace=False)
        usable.sort()
        sampling = f"sampled:{max_train}"

    # ---- the teacher: a strictly causal feature-based fusion ----
    build_features(city, "train")
    store = FeatStore(city, "train")
    lrn = lrnb_scorer(city)
    fb = FallbackPrior(city)
    day = fb.day_index(pack["query_time"])
    cand_mat = np.zeros((n, K_MAX), np.int64)
    for i in range(n):
        k = int(pack["lens"][i])
        cand_mat[i, :k] = pack["cand"][pack["ptr"][i]:pack["ptr"][i + 1]]
    temperature = float(cfg.get("temperature", 1.0))

    n_venues = S7.venue_table(city)["n"]
    model = DistillStudent(n_venues, cfg["emb_dim"], cfg["hidden_dim"],
                           cfg["n_layers"], cfg["use_time_gap"],
                           bool(cfg.get("use_history", True)),
                           bool(cfg.get("pop_bias", False)))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg.get("weight_decay", 0.0))
    alpha = float(cfg.get("alpha", 0.5))
    ls = float(cfg.get("label_smooth", 0.0))

    bs = int(cfg["batch_size"])
    loss_curve = []
    for epoch in range(int(cfg["epochs"])):
        perm = rng.permutation(usable)
        total, nb = 0.0, 0
        t_ep = time.time()
        model.train()
        for j in range(0, len(perm), bs):
            idx = perm[j:j + bs]
            v = torch.from_numpy(data["venues"][idx])
            g = torch.from_numpy(data["gaps"][idx])
            ln = torch.from_numpy(data["lengths"][idx])
            cm, m = S7.candidate_batch(pack, idx)
            h = model.encode(v, g, ln)
            zp = None
            if model.pop_bias:
                zp = torch.from_numpy(popularity_batch(fb, day[idx], cand_mat[idx], m))
            teacher = torch.from_numpy(
                teacher_batch(store, idx, teacher_sel, teacher_k, lrn, temperature))
            logits = model.score(h, torch.from_numpy(cm), zp)
            loss = distill_loss(logits, teacher,
                                torch.from_numpy(true_pos[idx]),
                                torch.from_numpy(m), alpha, ls)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            nb += 1
        entry = dict(epoch=epoch + 1, loss=round(total / max(1, nb), 6),
                     batches=nb, seconds=round(time.time() - t_ep, 1))
        loss_curve.append(entry)
        if verbose:
            log(f"[{city}/distill] epoch {epoch+1}/{cfg['epochs']} "
                f"loss {entry['loss']:.4f} ({entry['seconds']}s)")
    history = dict(city=city, route="B", loss_curve=loss_curve,
                   wall_sec_fit=round(time.time() - t0, 1),
                   n_train_instances=int(n), n_train_used=int(len(usable)),
                   n_dropped_without_positive=n_dropped, sampling=sampling,
                   batch_size=bs, seed=cfg["seed"], config=dict(cfg),
                   teacher=dict(sel=[f"{m}:{w:g}" for m, w in teacher_sel],
                                k=teacher_k,
                                temperature=float(cfg.get("temperature", 1.0))))
    return model, history


def score_distill_split(city: str, split: str, model: DistillStudent,
                         cfg: dict) -> tuple:
    """Rank the ground truth of every instance of a split."""
    data = S7.load_city_split(city, split, cfg["hist_len"])
    pack = S7.load_candidates(city, split)
    true_pos = S7.compute_true_pos(pack)
    n = len(data["lengths"])
    fb = FallbackPrior(city)
    day = fb.day_index(pack["query_time"])
    cand_mat = np.zeros((n, K_MAX), np.int64)
    for i in range(n):
        k = int(pack["lens"][i])
        cand_mat[i, :k] = pack["cand"][pack["ptr"][i]:pack["ptr"][i + 1]]
    ranks = np.zeros(n, dtype=np.int64)
    top10 = [""] * n
    model.eval()
    with torch.no_grad():
        for j in range(0, n, 1024):
            idx = np.arange(j, min(j + 1024, n))
            v = torch.from_numpy(data["venues"][idx])
            g = torch.from_numpy(data["gaps"][idx])
            ln = torch.from_numpy(data["lengths"][idx])
            cm, m = S7.candidate_batch(pack, idx)
            h = model.encode(v, g, ln)
            zp = None
            if model.pop_bias:
                zp = torch.from_numpy(popularity_batch(fb, day[idx], cand_mat[idx], m))
            sc = model.score(h, torch.from_numpy(cm), zp).numpy()
            sc[~m] = -1e9
            ranks[idx] = S7.ranks_from_scores(sc, true_pos[idx])
            order = np.argsort(-sc, axis=1, kind="stable")[:, :10]
            for k in range(len(idx)):
                nv = int(pack["lens"][idx[k]])
                top10[idx[k]] = " ".join(str(int(x)) for x in cm[k][order[k][:min(10, nv)]])
    return ranks, top10


def cmd_distill(args) -> int:
    """Route B: distil a strictly causal teacher into the GRU student."""
    ensure_dirs()
    cities = args.city.split(",") if args.city else list(CITIES)
    teacher_sel = ([(m, float(w)) for m, w in
                    (x.split(":") for x in args.teacher.split(";"))] if args.teacher
                   else [("LRNB", 1.0), ("TF", 1.0), ("FREQ", 1.0)])
    teacher_k = args.teacher_k if args.teacher_k else 60.0
    rows = []
    for city in cities:
        cfg = dict(DISTILL_CFG)
        for item in args.config or []:
            key, _, value = item.partition("=")
            if key not in cfg:
                raise SystemExit(f"unknown config key: {key}")
            if isinstance(cfg[key], bool):
                cfg[key] = str(value).lower() in ("1", "true", "yes")
            else:
                cfg[key] = type(cfg[key])(value)
        if args.epochs is not None:
            cfg["epochs"] = int(args.epochs)
        t0 = time.time()
        model, hist = train_distill(city, cfg, args.max_train, teacher_sel, teacher_k)
        ck = os.path.join(STRONG_DIR, f"distill_{city}.pt")
        torch.save(dict(state_dict=model.state_dict(), config=cfg, city=city,
                        history=hist), ck)
        t1 = time.time()
        ranks_val, _ = score_distill_split(city, "val", model, cfg)
        met_val = metrics_exact(ranks_val)
        wall_val = round(time.time() - t1, 1)
        log(f"[{city}] DISTILL val MRR {met_val['mrr']:.4f} "
            f"R@1 {met_val['recall_at_1']:.4f} R@5 {met_val['recall_at_5']:.4f}")
        t2 = time.time()
        ranks_test, _ = score_distill_split(city, "test", model, cfg)
        met_test = metrics_exact(ranks_test)
        wall_test = round(time.time() - t2, 1)
        log(f"[{city}] DISTILL test MRR {met_test['mrr']:.4f} "
            f"R@1 {met_test['recall_at_1']:.4f} R@5 {met_test['recall_at_5']:.4f}")
        rec = dict(city=city, route="B", config=json.dumps(cfg, default=str),
                   teacher=[f"{m}:{w:g}" for m, w in teacher_sel],
                   selection_split="val",
                   val_mrr=round(met_val["mrr"], 6),
                   val_recall_at_1=round(met_val["recall_at_1"], 6),
                   val_recall_at_5=round(met_val["recall_at_5"], 6),
                   val_recall_at_10=round(met_val["recall_at_10"], 6),
                   test_mrr=round(met_test["mrr"], 6),
                   test_recall_at_1=round(met_test["recall_at_1"], 6),
                   test_recall_at_5=round(met_test["recall_at_5"], 6),
                   test_recall_at_10=round(met_test["recall_at_10"], 6),
                   wall_sec=round(time.time() - t0, 1),
                   wall_sec_val=wall_val, wall_sec_test=wall_test,
                   note="route B: listwise soft-label distillation + strictly "
                        "causal candidate popularity bias; test scored once")
        save_json(rec, f"strong_distill_{city}.json")
        for split, rr in (("val", ranks_val), ("test", ranks_test)):
            save_side_ranks(city, split, "DISTILL", rr)
        rows.append(dict(city=city, route="B", config="distill_gru",
                         val_mrr=rec["val_mrr"], val_recall_at_1=rec["val_recall_at_1"],
                         val_recall_at_5=rec["val_recall_at_5"],
                         val_recall_at_10=rec["val_recall_at_10"],
                         test_mrr=rec["test_mrr"], test_recall_at_1=rec["test_recall_at_1"],
                         test_recall_at_5=rec["test_recall_at_5"],
                         test_recall_at_10=rec["test_recall_at_10"],
                         wall_sec=rec["wall_sec"], note=rec["note"]))
        pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "strong_distill_grid.csv"),
                                  index=False)
    return 0


# --------------------------------------------------------------------------- #
# route C - GRU regularisation / objective grid (val only)
# --------------------------------------------------------------------------- #
TUNE_GRID = [
    ("base", {}),
    ("dropout0.2", {"dropout": 0.2}),
    ("dropout0.4", {"dropout": 0.4}),
    ("wd1e-5", {"weight_decay": 1e-5}),
    ("ls0.1", {"label_smooth": 0.1}),
    ("neg_hard", {"hard_negative": True}),
    ("hist_len50", {"hist_len": 50}),
    ("emb128", {"emb_dim": 128, "hidden_dim": 128}),
]


def train_gru_variant(city: str, cfg: dict, max_train: int | None = None,
                       verbose: bool = True) -> tuple:
    """Train a plain GRU (route C) - the objective/regularisation variants."""
    t0 = time.time()
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    data = S7.load_city_split(city, "train", cfg["hist_len"])
    pack = S7.load_candidates(city, "train")
    true_pos = S7.compute_true_pos(pack)
    n = len(data["lengths"])
    usable = np.flatnonzero(true_pos >= 0)
    sampling = "full"
    if max_train is not None and len(usable) > max_train:
        usable = rng.choice(usable, size=max_train, replace=False)
        usable.sort()
        sampling = f"sampled:{max_train}"
    n_venues = S7.venue_table(city)["n"]
    model = S7.GRURanker(n_venues, cfg["emb_dim"], cfg["hidden_dim"],
                         cfg["n_layers"], cfg["use_time_gap"],
                         bool(cfg.get("use_history", True)))
    drop = float(cfg.get("dropout", 0.0))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg.get("weight_decay", 0.0))
    ls = float(cfg.get("label_smooth", 0.0))
    hard = bool(cfg.get("hard_negative", False))
    bs = int(cfg["batch_size"])
    loss_curve = []
    for epoch in range(int(cfg["epochs"])):
        perm = rng.permutation(usable)
        total, nb = 0.0, 0
        t_ep = time.time()
        model.train()
        for j in range(0, len(perm), bs):
            idx = perm[j:j + bs]
            v = torch.from_numpy(data["venues"][idx])
            g = torch.from_numpy(data["gaps"][idx])
            ln = torch.from_numpy(data["lengths"][idx])
            cm, m = S7.candidate_batch(pack, idx)
            h = model.encode(v, g, ln)
            if drop > 0:
                h = F.dropout(h, p=drop, training=True)
            logits = model.score(h, torch.from_numpy(cm))
            logits = logits.masked_fill(~torch.from_numpy(m), -1e9)
            target = torch.from_numpy(true_pos[idx])
            if hard:
                # hard-negative mining: with probability 0.3 the positive of
                # the instance is replaced by the hardest negative of the
                # batch (a classic negative-sampling curriculum)
                with torch.no_grad():
                    wrong = logits.clone()
                    wrong.scatter_(1, target.clamp(min=0).unsqueeze(1), -1e9)
                    hard_idx = wrong.argmax(dim=1)
                take_hard = torch.rand(len(idx)) < 0.3
                target = torch.where(take_hard, hard_idx, target)
            loss = F.cross_entropy(logits, target,
                                   label_smoothing=ls if ls > 0 else 0.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            nb += 1
        entry = dict(epoch=epoch + 1, loss=round(total / max(1, nb), 6),
                     batches=nb, seconds=round(time.time() - t_ep, 1))
        loss_curve.append(entry)
        if verbose:
            log(f"[{city}/tune] epoch {epoch+1}/{cfg['epochs']} "
                f"loss {entry['loss']:.4f} ({entry['seconds']}s)")
    history = dict(city=city, route="C", loss_curve=loss_curve,
                   wall_sec_fit=round(time.time() - t0, 1),
                   n_train_instances=int(n), n_train_used=int(len(usable)),
                   sampling=sampling, batch_size=bs, config=dict(cfg))
    return model, history


def score_gru_split(city: str, split: str, model, cfg: dict) -> np.ndarray:
    data = S7.load_city_split(city, split, cfg["hist_len"])
    pack = S7.load_candidates(city, split)
    true_pos = S7.compute_true_pos(pack)
    n = len(data["lengths"])
    ranks = np.zeros(n, dtype=np.int64)
    model.eval()
    drop = float(cfg.get("dropout", 0.0))
    with torch.no_grad():
        for j in range(0, n, 1024):
            idx = np.arange(j, min(j + 1024, n))
            v = torch.from_numpy(data["venues"][idx])
            g = torch.from_numpy(data["gaps"][idx])
            ln = torch.from_numpy(data["lengths"][idx])
            cm, m = S7.candidate_batch(pack, idx)
            h = model.encode(v, g, ln)
            sc = model.score(h, torch.from_numpy(cm)).numpy()
            sc[~m] = -1e9
            ranks[idx] = S7.ranks_from_scores(sc, true_pos[idx])
    return ranks


def cmd_tune(args) -> int:
    """Route C: the GRU regularisation / objective grid - val only."""
    ensure_dirs()
    cities = args.city.split(",") if args.city else list(CITIES)
    rows = []
    path = os.path.join(OUT_DIR, "strong_tune_grid.csv")
    for city in cities:
        for variant, override in TUNE_GRID:
            if args.variants and variant not in args.variants.split(","):
                continue
            cfg = dict(S7.default_config())
            cfg.update(override)
            if args.epochs is not None:
                cfg["epochs"] = int(args.epochs)
            t0 = time.time()
            model, hist = train_gru_variant(city, cfg, args.max_train)
            ranks = score_gru_split(city, "val", model, cfg)
            met = metrics_exact(ranks)
            wall = round(time.time() - t0, 1)
            rows.append(dict(city=city, route="C", config=variant,
                             val_mrr=round(met["mrr"], 6),
                             val_recall_at_1=round(met["recall_at_1"], 6),
                             val_recall_at_5=round(met["recall_at_5"], 6),
                             val_recall_at_10=round(met["recall_at_10"], 6),
                             wall_sec=wall,
                             note=json.dumps(override) if override else "reference config"))
            log(f"[{city}] tune {variant}: val MRR {met['mrr']:.4f} ({wall}s)")
            pd.DataFrame(rows).to_csv(path, index=False)
    log(f"saved {path}")
    return 0


# --------------------------------------------------------------------------- #
# route D - Transformer encoder with LoRA-style low rank adapters
# --------------------------------------------------------------------------- #
class LoRASelfAttention(nn.Module):
    """Multi-head self-attention with LoRA adapters on the QKV projection.

    The base projections ``W_q``/``W_k``/``W_v`` are frozen; two learnable
    low rank factors ``A (r x d)`` and ``B (d x r)`` per projection add the
    adapter ``B @ A @ x * (alpha / r)``.  The biases stay trainable.
    """

    def __init__(self, dim: int, nhead: int, rank: int = 8, alpha: float = 16.0,
                 dropout: float = 0.1):
        super().__init__()
        self.dim, self.nhead, self.rank = dim, nhead, rank
        self.scale = (dim // nhead) ** -0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.lora_A = nn.ParameterDict({
            p: nn.Parameter(torch.zeros(rank, dim)) for p in ("q", "k", "v")})
        self.lora_B = nn.ParameterDict({
            p: nn.Parameter(torch.zeros(dim, rank)) for p in ("q", "k", "v")})
        for p in self.lora_A.values():
            nn.init.kaiming_uniform_(p, a=5 ** 0.5)
        self.scaling = alpha / rank
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        H = self.nhead
        q = self.q_proj(x) + F.linear(F.linear(x, self.lora_A["q"]),
                                       self.lora_B["q"]) * self.scaling
        k = self.k_proj(x) + F.linear(F.linear(x, self.lora_A["k"]),
                                       self.lora_B["k"]) * self.scaling
        v = self.v_proj(x) + F.linear(F.linear(x, self.lora_A["v"]),
                                       self.lora_B["v"]) * self.scaling
        q = q.view(B, L, H, D // H).transpose(1, 2)
        k = k.view(B, L, H, D // H).transpose(1, 2)
        v = v.view(B, L, H, D // H).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * self.scale
        att = att.masked_fill(pad_mask[:, None, None, :], float("-inf"))
        att = self.drop(torch.softmax(att, dim=-1))
        o = (att @ v).transpose(1, 2).reshape(B, L, D)
        return self.out_proj(o)


class LoRATransformerRanker(nn.Module):
    """Route D encoder: pre-LayerNorm self-attention blocks + LoRA on QKV.

    ``variant='full'`` trains every parameter (the full fine-tuning
    reference); ``variant='lora'`` freezes the base projection weights and
    trains only the low rank factors and the biases.
    """

    def __init__(self, n_venues: int, emb_dim: int = 64, n_layers: int = 2,
                 nhead: int = 4, ffn_dim: int = 256, dropout: float = 0.1,
                 rank: int = 8, alpha: float = 16.0, variant: str = "lora",
                 use_time_gap: bool = False, n_gap_buckets: int = 16,
                 pos_encoding: bool = True, max_hist: int = 64):
        super().__init__()
        self.venue_emb = nn.Embedding(n_venues, emb_dim)
        self.gap_emb = nn.Embedding(n_gap_buckets, emb_dim) if use_time_gap else None
        self.pos_encoding = pos_encoding
        if pos_encoding:
            self.pos = nn.Parameter(torch.zeros(1, max_hist, emb_dim))
            nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            self.blocks.append(nn.ModuleDict(dict(
                ln1=nn.LayerNorm(emb_dim),
                attn=LoRASelfAttention(emb_dim, nhead, rank, alpha, dropout),
                ln2=nn.LayerNorm(emb_dim),
                ff=nn.Sequential(nn.Linear(emb_dim, ffn_dim), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(ffn_dim, emb_dim)),
                ln3=nn.LayerNorm(emb_dim),
            )))
        self.drop = nn.Dropout(dropout)
        self.logit_scale = nn.Parameter(torch.tensor(1.0 / float(emb_dim) ** 0.5))
        self.variant = variant
        if variant == "lora":
            for name, p in self.named_parameters():
                if name.startswith("venue_emb") or name.startswith("gap_emb"):
                    p.requires_grad_(False)
                elif ".attn." in name and ("lora_A" in name or "lora_B" in name):
                    p.requires_grad_(True)
                elif ".attn." in name and ("q_proj" in name or "k_proj" in name
                                           or "v_proj" in name or "out_proj" in name):
                    p.requires_grad_(False)
                elif name.endswith("bias"):
                    p.requires_grad_(True)
                else:
                    p.requires_grad_(False)

    def encode(self, venues, gaps, lengths):
        emb = self.venue_emb(venues)
        if self.gap_emb is not None:
            emb = emb + self.gap_emb(gaps)
        if self.pos_encoding:
            L = venues.shape[1]
            pos = torch.arange(L, device=venues.device)[None, :]
            emb = emb + self.pos[:, :L]
        L = venues.shape[1]
        pos = torch.arange(L, device=venues.device).unsqueeze(0)
        pad = (pos >= lengths.unsqueeze(1))          # True = ignore
        x = self.drop(emb)
        for b in self.blocks:
            h = b["ln1"](x)
            x = x + b["attn"](h, pad)
            x = x + b["ln2"](b["ff"](x))
            x = b["ln3"](x)
        idx = (lengths - 1).clamp(min=0)
        return x[torch.arange(x.shape[0], device=x.device), idx]

    def score(self, h, cand):
        B, K = cand.shape
        ce = self.venue_emb(cand.reshape(-1)).reshape(B, K, -1)
        return self.logit_scale * torch.einsum("bd,bkd->bk", h, ce)


TRANSFORMER_CFG = dict(emb_dim=64, n_layers=2, nhead=4, ffn_dim=256,
                        dropout=0.1, hist_len=30, use_time_gap=False,
                        batch_size=256, lr=1e-3, epochs=4, seed=20261217,
                        rank=8, alpha=16.0, pos_encoding=True)


def train_lora_transformer(city: str, cfg: dict, max_train: int | None = None,
                            verbose: bool = True) -> tuple:
    t0 = time.time()
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    data = S7.load_city_split(city, "train", cfg["hist_len"])
    pack = S7.load_candidates(city, "train")
    true_pos = S7.compute_true_pos(pack)
    n = len(data["lengths"])
    usable = np.flatnonzero(true_pos >= 0)
    sampling = "full"
    if max_train is not None and len(usable) > max_train:
        usable = rng.choice(usable, size=max_train, replace=False)
        usable.sort()
        sampling = f"sampled:{max_train}"
    n_venues = S7.venue_table(city)["n"]
    model = LoRATransformerRanker(n_venues, cfg["emb_dim"], cfg["n_layers"],
                                   cfg["nhead"], cfg["ffn_dim"], cfg["dropout"],
                                   cfg["rank"], cfg["alpha"], cfg["variant"],
                                   bool(cfg.get("use_time_gap", False)),
                                   pos_encoding=bool(cfg.get("pos_encoding", True)))
    params = [p for p in model.parameters() if p.requires_grad]
    n_train_params = int(sum(p.numel() for p in params))
    n_all_params = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.Adam(params, lr=cfg["lr"])
    bs = int(cfg["batch_size"])
    loss_curve = []
    for epoch in range(int(cfg["epochs"])):
        perm = rng.permutation(usable)
        total, nb = 0.0, 0
        t_ep = time.time()
        model.train()
        for j in range(0, len(perm), bs):
            idx = perm[j:j + bs]
            v = torch.from_numpy(data["venues"][idx])
            g = torch.from_numpy(data["gaps"][idx])
            ln = torch.from_numpy(data["lengths"][idx])
            cm, m = S7.candidate_batch(pack, idx)
            h = model.encode(v, g, ln)
            logits = model.score(h, torch.from_numpy(cm))
            logits = logits.masked_fill(~torch.from_numpy(m), -1e9)
            loss = F.cross_entropy(logits, torch.from_numpy(true_pos[idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            nb += 1
        entry = dict(epoch=epoch + 1, loss=round(total / max(1, nb), 6),
                     batches=nb, seconds=round(time.time() - t_ep, 1))
        loss_curve.append(entry)
        if verbose:
            log(f"[{city}/transformer-{cfg['variant']}] epoch {epoch+1}/{cfg['epochs']} "
                f"loss {entry['loss']:.4f} ({entry['seconds']}s)")
    history = dict(city=city, route="D", variant=cfg["variant"],
                   loss_curve=loss_curve, wall_sec_fit=round(time.time() - t0, 1),
                   n_train_instances=int(n), n_train_used=int(len(usable)),
                   sampling=sampling, batch_size=bs, config=dict(cfg),
                   n_trainable_params=n_train_params, n_total_params=n_all_params)
    return model, history


def score_transformer_split(city: str, split: str, model, cfg: dict) -> np.ndarray:
    data = S7.load_city_split(city, split, cfg["hist_len"])
    pack = S7.load_candidates(city, split)
    true_pos = S7.compute_true_pos(pack)
    n = len(data["lengths"])
    ranks = np.zeros(n, dtype=np.int64)
    model.eval()
    with torch.no_grad():
        for j in range(0, n, 1024):
            idx = np.arange(j, min(j + 1024, n))
            v = torch.from_numpy(data["venues"][idx])
            g = torch.from_numpy(data["gaps"][idx])
            ln = torch.from_numpy(data["lengths"][idx])
            cm, m = S7.candidate_batch(pack, idx)
            sc = model.score(model.encode(v, g, ln), torch.from_numpy(cm)).numpy()
            sc[~m] = -1e9
            ranks[idx] = S7.ranks_from_scores(sc, true_pos[idx])
    return ranks


def cmd_transformer(args) -> int:
    """Route D: Transformer + LoRA vs full fine-tuning (val only)."""
    ensure_dirs()
    cities = args.city.split(",") if args.city else list(CITIES)
    path = os.path.join(OUT_DIR, "strong_transformer_grid.csv")
    # the grid is *appended*: the three controls (1 layer full / 2 layers full /
    # 2 layers LoRA) are produced by separate runs and must all survive
    rows = []
    if os.path.exists(path):
        rows = pd.read_csv(path).to_dict("records")
    variants = args.variants.split(",") if args.variants else ["lora", "full"]
    for city in cities:
        for variant in variants:
            cfg = dict(TRANSFORMER_CFG)
            cfg["variant"] = variant
            if args.epochs is not None:
                cfg["epochs"] = int(args.epochs)
            if args.n_layers is not None:
                cfg["n_layers"] = int(args.n_layers)
            t0 = time.time()
            model, hist = train_lora_transformer(city, cfg, args.max_train)
            ranks = score_transformer_split(city, "val", model, cfg)
            met = metrics_exact(ranks)
            wall = round(time.time() - t0, 1)
            ck = os.path.join(STRONG_DIR, f"transformer_{city}_{variant}.pt")
            torch.save(dict(state_dict=model.state_dict(), config=cfg, city=city,
                            history=hist), ck)
            cfg_name = (f"transformer_{variant}" if cfg["n_layers"] == 2
                        else f"transformer_{variant}_L{cfg['n_layers']}")
            rows = [r for r in rows
                    if not (r.get("city") == city and r.get("config") == cfg_name)]
            rows.append(dict(city=city, route="D", config=cfg_name,
                             val_mrr=round(met["mrr"], 6),
                             val_recall_at_1=round(met["recall_at_1"], 6),
                             val_recall_at_5=round(met["recall_at_5"], 6),
                             val_recall_at_10=round(met["recall_at_10"], 6),
                             wall_sec=wall,
                             n_trainable_params=hist["n_trainable_params"],
                             n_total_params=hist["n_total_params"],
                             note=("1-layer pre-LN encoder, full fine-tuning "
                                   "(the R2 reference config)" if cfg["n_layers"] == 1
                                   else "2-layer pre-LN encoder, "
                                        + ("LoRA r=8 on the QKV projections "
                                           "(base frozen)" if variant == "lora"
                                           else "full fine-tuning"))
                                  + "; val only"))
            log(f"[{city}] {cfg_name}: val MRR {met['mrr']:.4f} ({wall}s)")
            pd.DataFrame(rows).to_csv(path, index=False)
    log(f"saved {path}")
    return 0


# --------------------------------------------------------------------------- #
# route E - sequence x feature hybrid reranker
# --------------------------------------------------------------------------- #
HYBRID_FEATS = ("freq", "rec", "trans", "spatial", "pop", "time", "cat",
                 "share", "top1", "hg")
#: column indices inside the strictly causal feature block (all ten of them -
#: the excluded column 10 is the ``tbin`` prior of the training window)
HYBRID_COLS = tuple(range(10))


class HybridReranker(nn.Module):
    """Cross-encoder reranker (route E).

    The user representation is the GRU hidden state of the instance; every
    candidate is described by the **ten strictly causal** features of the
    feature block (personal frequency, recency, transition count, spatial
    proximity, cumulative popularity at the query day, the user's own
    time-of-day affinity, category match, personal share, the frequency
    maximum flag and the hours since the last visit).  The excluded column is
    the ``tbin`` prior of the training window.  The concatenation goes
    through a small MLP that scores every candidate of the instance - the
    classic cross-encoder reranking setup.
    """

    def __init__(self, n_venues: int, emb_dim: int = 64, hidden_dim: int = 64,
                 n_layers: int = 1, use_time_gap: bool = False,
                 n_feat: int = 10, mlp_hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.gru = S7.GRURanker(n_venues, emb_dim, hidden_dim, n_layers,
                                use_time_gap, True)
        self.n_feat = n_feat
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim + n_feat, mlp_hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(mlp_hidden, 1))
        self.register_buffer("feat_mu", torch.zeros(n_feat))
        self.register_buffer("feat_sd", torch.ones(n_feat))

    def encode(self, venues, gaps, lengths):
        return self.gru.encode(venues, gaps, lengths)

    def score(self, h, cand, feats):
        """``feats``: (B, K, n_feat) strictly causal candidate features."""
        B, K, F = feats.shape
        hh = h.unsqueeze(1).expand(B, K, h.shape[1])
        x = torch.cat([hh, feats], dim=-1)
        return self.mlp(x).squeeze(-1)


def hybrid_features(store: FeatStore, idx: np.ndarray) -> np.ndarray:
    """(B, K, 6) strictly causal candidate features of the given instances."""
    check_no_tbin(HYBRID_COLS)
    feat, mask = store.chunk(idx)
    return feat[:, :, list(HYBRID_COLS)] * mask[:, :, None]


HYBRID_CFG = dict(emb_dim=64, hidden_dim=64, n_layers=1, hist_len=30,
                  use_time_gap=False, batch_size=256, lr=1e-3, epochs=4,
                  seed=20261217, mlp_hidden=64, dropout=0.1,
                  weight_decay=0.0, fgm_eps=0.0)
#: final HYBRID is an RRF of the base and FGM branches
HYBRID_FGM_EPS = 0.2
HYBRID_RRF_K = 10.0
HYBRID_RRF_W = 1.0


def train_hybrid(city: str, cfg: dict, max_train: int | None = None,
                 verbose: bool = True) -> tuple:
    t0 = time.time()
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    store = FeatStore(city, "train")
    data = S7.load_city_split(city, "train", cfg["hist_len"])
    pack = S7.load_candidates(city, "train")
    true_pos = S7.compute_true_pos(pack)
    n = store.n
    if not np.array_equal(data["small"]["true_location"].to_numpy(np.int64),
                          pack["true"]):
        raise ValueError(f"{city}/train: split rows and candidate rows are not aligned")
    usable = np.flatnonzero(true_pos >= 0)
    sampling = "full"
    if max_train is not None and len(usable) > max_train:
        usable = rng.choice(usable, size=max_train, replace=False)
        usable.sort()
        sampling = f"sampled:{max_train}"
    n_venues = S7.venue_table(city)["n"]
    model = HybridReranker(n_venues, cfg["emb_dim"], cfg["hidden_dim"],
                           cfg["n_layers"], cfg["use_time_gap"],
                           len(HYBRID_COLS), cfg.get("mlp_hidden", 64),
                           cfg.get("dropout", 0.1))
    # the causal feature standardisation comes from the train split only
    sample = usable[:min(2000, len(usable))]
    fs = hybrid_features(store, sample)
    flat = fs.reshape(-1, fs.shape[-1])
    mu = flat.mean(0)
    sd = flat.std(0) + 1e-6
    model.feat_mu = torch.from_numpy(mu.astype(np.float32))
    model.feat_sd = torch.from_numpy(sd.astype(np.float32))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg.get("weight_decay", 0.0))
    bs = int(cfg["batch_size"])
    fgm_eps = float(cfg.get("fgm_eps", 0.0))
    loss_curve = []
    for epoch in range(int(cfg["epochs"])):
        perm = rng.permutation(usable)
        total, nb = 0.0, 0
        t_ep = time.time()
        model.train()
        for j in range(0, len(perm), bs):
            idx = perm[j:j + bs]
            v = torch.from_numpy(data["venues"][idx])
            g = torch.from_numpy(data["gaps"][idx])
            ln = torch.from_numpy(data["lengths"][idx])
            cm, m = S7.candidate_batch(pack, idx)
            fx = hybrid_features(store, idx)
            fx = (fx - model.feat_mu.numpy()) / model.feat_sd.numpy()
            fx = torch.from_numpy(fx.astype(np.float32))
            cm_t = torch.from_numpy(cm)
            mask_t = torch.from_numpy(m)
            target = torch.from_numpy(true_pos[idx])

            def forward_logits():
                h = model.encode(v, g, ln)
                logits = model.score(h, cm_t, fx)
                return logits.masked_fill(~mask_t, -1e9)

            captured = {}
            capture_handle = None
            if fgm_eps > 0:
                def capture(module, inputs, output):
                    output.retain_grad()
                    captured["emb"] = output
                    return output
                capture_handle = model.gru.venue_emb.register_forward_hook(capture)

            loss = F.cross_entropy(forward_logits(), target)
            opt.zero_grad()
            loss.backward()

            if capture_handle is not None:
                capture_handle.remove()
                emb = captured.get("emb")
                if emb is not None and emb.grad is not None:
                    grad = emb.grad.detach()
                    norm = grad.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    delta = (fgm_eps * grad / norm).detach()
                    pos = torch.arange(delta.shape[1],
                                       device=delta.device).unsqueeze(0)
                    valid = (pos < ln.unsqueeze(1)).unsqueeze(-1)
                    delta = delta * valid

                    def add_fgm(module, inputs, output, delta=delta):
                        return output + delta

                    adv_handle = model.gru.venue_emb.register_forward_hook(add_fgm)
                    try:
                        loss_adv = F.cross_entropy(forward_logits(), target)
                        loss_adv.backward()
                    finally:
                        adv_handle.remove()
            opt.step()
            total += float(loss.detach())
            nb += 1
        entry = dict(epoch=epoch + 1, loss=round(total / max(1, nb), 6),
                     batches=nb, seconds=round(time.time() - t_ep, 1))
        loss_curve.append(entry)
        if verbose:
            log(f"[{city}/hybrid] epoch {epoch+1}/{cfg['epochs']} "
                f"loss {entry['loss']:.4f} ({entry['seconds']}s)")
    history = dict(city=city, route="E", loss_curve=loss_curve,
                   wall_sec_fit=round(time.time() - t0, 1),
                   n_train_instances=int(n), n_train_used=int(len(usable)),
                   sampling=sampling, batch_size=bs, config=dict(cfg),
                   feats=list(HYBRID_FEATS))
    return model, history


def hybrid_score_matrix(city: str, split: str, model, cfg: dict) -> tuple:
    """Full candidate scores of one HYBRID branch (padded slots are -inf)."""
    store = FeatStore(city, split)
    data = S7.load_city_split(city, split, cfg["hist_len"])
    pack = S7.load_candidates(city, split)
    true_pos = S7.compute_true_pos(pack)
    mask = candidates(city, split)["mask"]
    n = store.n
    scores = np.full((n, K_MAX), -np.inf, np.float32)
    model.eval()
    mu = model.feat_mu.numpy()
    sd = model.feat_sd.numpy()
    with torch.no_grad():
        for j in range(0, n, 1024):
            idx = np.arange(j, min(j + 1024, n))
            v = torch.from_numpy(data["venues"][idx])
            g = torch.from_numpy(data["gaps"][idx])
            ln = torch.from_numpy(data["lengths"][idx])
            cm, m = S7.candidate_batch(pack, idx)
            h = model.encode(v, g, ln)
            fx = hybrid_features(store, idx)
            fx = torch.from_numpy(((fx - mu) / sd).astype(np.float32))
            sc = model.score(h, torch.from_numpy(cm), fx).numpy()
            sc[~m] = -np.inf
            scores[idx] = sc
    return scores, pack, true_pos, mask


def score_hybrid_split(city: str, split: str, model, cfg: dict) -> np.ndarray:
    scores, _, true_pos, _ = hybrid_score_matrix(city, split, model, cfg)
    return S7.ranks_from_scores(scores, true_pos)


def rrf_hybrid_scores(scores_base: np.ndarray, scores_fgm: np.ndarray,
                      mask: np.ndarray) -> np.ndarray:
    """Final HYBRID RRF scores: base branch + FGM branch, k=10, equal weight."""
    r_base = dense_rank_matrix(scores_base, mask)
    r_fgm = dense_rank_matrix(scores_fgm, mask)
    fused = (1.0 / (HYBRID_RRF_K + r_base)
             + HYBRID_RRF_W / (HYBRID_RRF_K + r_fgm))
    return np.where(mask, fused, -np.inf).astype(np.float32)


def predict_hybrid_split(city: str, split: str, model, cfg: dict,
                         topk: int = 10) -> tuple[np.ndarray, list[list[int]]]:
    """Rank and Top-10 candidate venue indices of the saved HYBRID model."""
    store = FeatStore(city, split)
    data = S7.load_city_split(city, split, cfg["hist_len"])
    pack = S7.load_candidates(city, split)
    true_pos = S7.compute_true_pos(pack)
    n = store.n
    ranks = np.zeros(n, dtype=np.int64)
    top: list[list[int]] = []
    model.eval()
    mu = model.feat_mu.numpy()
    sd = model.feat_sd.numpy()
    with torch.no_grad():
        for j in range(0, n, 1024):
            idx = np.arange(j, min(j + 1024, n))
            v = torch.from_numpy(data["venues"][idx])
            g = torch.from_numpy(data["gaps"][idx])
            ln = torch.from_numpy(data["lengths"][idx])
            cm, mask = S7.candidate_batch(pack, idx)
            h = model.encode(v, g, ln)
            fx = hybrid_features(store, idx)
            fx = torch.from_numpy(((fx - mu) / sd).astype(np.float32))
            sc = model.score(h, torch.from_numpy(cm), fx).numpy()
            sc[~mask] = -1e9
            ranks[idx] = S7.ranks_from_scores(sc, true_pos[idx])
            for t in range(len(idx)):
                valid = np.flatnonzero(mask[t])
                order = valid[np.argsort(-sc[t, valid], kind="stable")][:topk]
                top.append([int(cm[t, o]) for o in order])
    return ranks, top


def predict_hybrid_rrf_split(city: str, split: str, model_base,
                             cfg_base: dict, model_fgm, cfg_fgm: dict,
                             topk: int = 10
                             ) -> tuple[np.ndarray, list[list[int]]]:
    """Final HYBRID: RRF of the base and FGM branches, with Top-10 lists."""
    s_base, pack, true_pos, mask = hybrid_score_matrix(
        city, split, model_base, cfg_base)
    s_fgm, _, _, _ = hybrid_score_matrix(city, split, model_fgm, cfg_fgm)
    fused = rrf_hybrid_scores(s_base, s_fgm, mask)
    ranks = S7.ranks_from_scores(fused, true_pos)
    top: list[list[int]] = []
    for t in range(len(true_pos)):
        valid = np.flatnonzero(mask[t])
        order = valid[np.argsort(-fused[t, valid], kind="stable")][:topk]
        top.append([int(pack["cand"][pack["ptr"][t] + o]) for o in order])
    return ranks, top


def cmd_export_hybrid(args) -> int:
    """Write Top-10 predictions for the final HYBRID model (val/test)."""
    ensure_dirs()
    cities = args.city.split(",") if args.city else list(CITIES)
    splits = args.split.split(",") if args.split else ["val", "test"]
    for split in splits:
        rows = []
        for city in cities:
            ck_base = os.path.join(STRONG_DIR, f"hybrid_{city}.pt")
            ck_fgm = os.path.join(STRONG_DIR, f"hybrid_fgm_{city}.pt")
            for ck in (ck_base, ck_fgm):
                if not os.path.exists(ck):
                    raise SystemExit(f"missing HYBRID checkpoint: {ck}")
            blob_base = torch.load(ck_base, weights_only=False)
            blob_fgm = torch.load(ck_fgm, weights_only=False)
            cfg_base = blob_base["config"]
            cfg_fgm = blob_fgm["config"]
            models = []
            for blob in (blob_base, blob_fgm):
                cfg = blob["config"]
                model = HybridReranker(
                    S7.venue_table(city)["n"], cfg["emb_dim"], cfg["hidden_dim"],
                    cfg["n_layers"], cfg["use_time_gap"], len(HYBRID_COLS),
                    cfg.get("mlp_hidden", 64), cfg.get("dropout", 0.1))
                model.load_state_dict(blob["state_dict"])
                model.eval()
                models.append(model)
            build_features(city, split)
            ranks, top = predict_hybrid_rrf_split(
                city, split, models[0], cfg_base, models[1], cfg_fgm)
            meta = instance_meta(city, split)
            ids = S7.venue_table(city)["ids"]
            pred = pd.DataFrame(dict(
                user_id=meta["user_id"].to_numpy(),
                query_time=(pd.to_datetime(meta["query_time"], utc=True)
                            .dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy()),
                prediction_time=(pd.to_datetime(meta["prediction_time"], utc=True)
                                 .dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy()),
                true_location=meta["true_location"].to_numpy(),
                city=city,
            ))
            for k in range(10):
                pred[f"rank{k + 1}"] = [
                    str(ids[t[k]]) if len(t) > k else "" for t in top]
            pred["true_rank"] = ranks
            rows.append(pred)
        out = pd.concat(rows, ignore_index=True)
        name = ("hybrid_predictions.csv" if split == "test"
                else f"hybrid_predictions_{split}.csv")
        path = os.path.join(OUT_DIR, name)
        out.to_csv(path, index=False)
        log(f"saved {path} ({len(out)} rows)")
    return 0


def cmd_hybrid(args) -> int:
    """Route E: the sequence x feature hybrid reranker."""
    ensure_dirs()
    cities = args.city.split(",") if args.city else list(CITIES)
    path = os.path.join(OUT_DIR, "strong_hybrid_grid.csv")
    # the grid is appended: the two cities are produced by separate runs
    rows = []
    if os.path.exists(path):
        rows = pd.read_csv(path).to_dict("records")
    for city in cities:
        cfg = dict(HYBRID_CFG)
        for item in args.config or []:
            key, _, value = item.partition("=")
            if key not in cfg:
                raise SystemExit(f"unknown config key: {key}")
            cfg[key] = type(cfg[key])(value)
        if args.epochs is not None:
            cfg["epochs"] = int(args.epochs)
        cfg["fgm_eps"] = 0.0
        cfg_fgm = dict(cfg)
        cfg_fgm["fgm_eps"] = (float(args.fgm_eps)
                              if getattr(args, "fgm_eps", None) is not None
                              else HYBRID_FGM_EPS)
        t0 = time.time()
        for split in ("train", "val", "test"):
            build_features(city, split)
        model_b, hist_b = train_hybrid(city, cfg, args.max_train)
        model_f, hist_f = train_hybrid(city, cfg_fgm, args.max_train)
        ck_b = os.path.join(STRONG_DIR, f"hybrid_{city}.pt")
        ck_f = os.path.join(STRONG_DIR, f"hybrid_fgm_{city}.pt")
        torch.save(dict(state_dict=model_b.state_dict(), config=cfg, city=city,
                        history=hist_b, branch="base"), ck_b)
        torch.save(dict(state_dict=model_f.state_dict(), config=cfg_fgm,
                        city=city, history=hist_f, branch="fgm"), ck_f)

        scores_val_b, pack_val, true_val, mask_val = hybrid_score_matrix(
            city, "val", model_b, cfg)
        scores_val_f, _, _, _ = hybrid_score_matrix(
            city, "val", model_f, cfg_fgm)
        ranks_val_b = S7.ranks_from_scores(scores_val_b, true_val)
        ranks_val_f = S7.ranks_from_scores(scores_val_f, true_val)
        ranks_val = S7.ranks_from_scores(
            rrf_hybrid_scores(scores_val_b, scores_val_f, mask_val), true_val)
        met_val = metrics_exact(ranks_val)
        met_val_b = metrics_exact(ranks_val_b)
        met_val_f = metrics_exact(ranks_val_f)
        wall_val = round(time.time() - t0, 1)
        log(f"[{city}] HYBRID val MRR {met_val['mrr']:.4f} "
            f"R@1 {met_val['recall_at_1']:.4f} R@5 {met_val['recall_at_5']:.4f}")

        scores_test_b, pack_test, true_test, mask_test = hybrid_score_matrix(
            city, "test", model_b, cfg)
        scores_test_f, _, _, _ = hybrid_score_matrix(
            city, "test", model_f, cfg_fgm)
        ranks_test_b = S7.ranks_from_scores(scores_test_b, true_test)
        ranks_test_f = S7.ranks_from_scores(scores_test_f, true_test)
        ranks_test = S7.ranks_from_scores(
            rrf_hybrid_scores(scores_test_b, scores_test_f, mask_test), true_test)
        met_test = metrics_exact(ranks_test)
        met_test_b = metrics_exact(ranks_test_b)
        met_test_f = metrics_exact(ranks_test_f)
        log(f"[{city}] HYBRID test MRR {met_test['mrr']:.4f} "
            f"R@1 {met_test['recall_at_1']:.4f} R@5 {met_test['recall_at_5']:.4f}")
        save_side_ranks(city, "val", "HYBRID", ranks_val)
        save_side_ranks(city, "test", "HYBRID", ranks_test)
        rows = [r for r in rows if not (r.get("city") == city
                                        and r.get("route") == "E")]
        rows.append(dict(city=city, route="E", config="hybrid_reranker",
                         val_mrr=round(met_val["mrr"], 6),
                         val_recall_at_1=round(met_val["recall_at_1"], 6),
                         val_recall_at_5=round(met_val["recall_at_5"], 6),
                         val_recall_at_10=round(met_val["recall_at_10"], 6),
                         test_mrr=round(met_test["mrr"], 6),
                         test_recall_at_1=round(met_test["recall_at_1"], 6),
                         test_recall_at_5=round(met_test["recall_at_5"], 6),
                         test_recall_at_10=round(met_test["recall_at_10"], 6),
                         wall_sec=wall_val,
                         note="RRF(base HYBRID, FGM HYBRID "
                              f"eps={cfg_fgm['fgm_eps']}, k={HYBRID_RRF_K:g}, "
                              f"w={HYBRID_RRF_W:g}); each branch is GRU user "
                              "vector + strictly causal candidate features "
                              "-> MLP reranker"))
        pd.DataFrame(rows).to_csv(path, index=False)
        save_json(dict(city=city, route="E", config=cfg,
                       fgm_config=cfg_fgm, rrf=dict(k=HYBRID_RRF_K,
                                                   w=HYBRID_RRF_W),
                       val_mrr=met_val["mrr"], test_mrr=met_test["mrr"],
                       val_metrics=met_val, val_base=met_val_b,
                       val_fgm=met_val_f, test_metrics=met_test,
                       test_base=met_test_b, test_fgm=met_test_f,
                       history_base=hist_b, history_fgm=hist_f),
                   f"strong_hybrid_{city}.json")
    log(f"saved {path}")
    return 0


# --------------------------------------------------------------------------- #
# report - collect every route into the unified ablation table
# --------------------------------------------------------------------------- #
ABLATION_COLS = ["city", "route", "config", "val_mrr", "val_recall@1",
                 "val_recall@5", "val_recall@10", "test_mrr", "test_recall@1",
                 "test_recall@5", "test_recall@10", "wall_sec", "note"]


def _read_json(name: str) -> dict | None:
    path = os.path.join(LOG_DIR, name)
    if not os.path.exists(path):
        return None
    return json.load(open(path, encoding="utf-8"))


def collect_ablation() -> pd.DataFrame:
    """Unified schema: one row per route x config x city."""
    rows = []

    def row(city, route, config, val=None, test=None, wall=None, note=""):
        v = val or {}
        t = test or {}
        return {
            "city": city, "route": route, "config": config,
            "val_mrr": v.get("mrr"), "val_recall@1": v.get("recall_at_1"),
            "val_recall@5": v.get("recall_at_5"), "val_recall@10": v.get("recall_at_10"),
            "test_mrr": t.get("mrr"), "test_recall@1": t.get("recall_at_1"),
            "test_recall@5": t.get("recall_at_5"), "test_recall@10": t.get("recall_at_10"),
            "wall_sec": wall, "note": note,
        }

    # --- published references (from the frozen snapshot, val and test) ---
    for city in CITIES:
        for split in SPLITS:
            df = pd.read_csv(reference_rank_path(city, split))
            for method in ("POP", "FREQ", "REC", "TF", "LR", "V1", "GRU",
                           "SEQ2", "TRANSFORMER"):
                col = "rank_" + method
                if col not in df.columns:
                    continue
                met = metrics_from_ranks(df[col].to_numpy(np.int64))
                rows.append(row(city, "reference", method + "_" + split,
                                val=met if split == "val" else None,
                                test=met if split == "test" else None,
                                note="published reference (frozen snapshot)"))
    # --- route A ---
    for city in CITIES:
        j = _read_json("strong_ensemble_%s.json" % city)
        if not j:
            continue
        cfg = "fusion_%s_k%g_" % (j["family"], j["k"])
        cfg += ";".join("%s:%g" % (k, v) for k, v in j["selection"].items())
        rows.append(row(city, "A", cfg,
                        val=dict(mrr=j["val_mrr"],
                                 recall_at_1=j["val_recall_at_1"],
                                 recall_at_5=j["val_recall_at_5"],
                                 recall_at_10=j["val_recall_at_10"]),
                        test=dict(mrr=j["test_mrr"],
                                  recall_at_1=j["test_recall_at_1"],
                                  recall_at_5=j["test_recall_at_5"],
                                  recall_at_10=j["test_recall_at_10"]),
                        wall=j["wall_sec"], note=j["note"]))
    # --- route B ---
    for city in CITIES:
        j = _read_json("strong_distill_%s.json" % city)
        if not j:
            continue
        rows.append(row(city, "B", "distill_gru",
                        val=dict(mrr=j["val_mrr"], recall_at_1=j["val_recall_at_1"],
                                 recall_at_5=j["val_recall_at_5"],
                                 recall_at_10=j["val_recall_at_10"]),
                        test=dict(mrr=j["test_mrr"], recall_at_1=j["test_recall_at_1"],
                                  recall_at_5=j["test_recall_at_5"],
                                  recall_at_10=j["test_recall_at_10"]),
                        wall=j["wall_sec"], note=j["note"]))
    # --- route C (val only) ---
    p = os.path.join(OUT_DIR, "strong_tune_grid.csv")
    if os.path.exists(p):
        for r in pd.read_csv(p).to_dict("records"):
            rows.append(row(r["city"], "C", r["config"],
                            val=dict(mrr=r["val_mrr"], recall_at_1=r["val_recall_at_1"],
                                     recall_at_5=r["val_recall_at_5"],
                                     recall_at_10=r["val_recall_at_10"]),
                            wall=r["wall_sec"],
                            note="val only (route C is a tuning study, no test run)"))
    # --- route D (val only) ---
    p = os.path.join(OUT_DIR, "strong_transformer_grid.csv")
    if os.path.exists(p):
        for r in pd.read_csv(p).to_dict("records"):
            rows.append(row(r["city"], "D", r["config"],
                            val=dict(mrr=r["val_mrr"], recall_at_1=r["val_recall_at_1"],
                                     recall_at_5=r["val_recall_at_5"],
                                     recall_at_10=r["val_recall_at_10"]),
                            wall=r["wall_sec"], note=r["note"]))
    # --- route E ---
    p = os.path.join(OUT_DIR, "strong_hybrid_grid.csv")
    if os.path.exists(p):
        for r in pd.read_csv(p).to_dict("records"):
            rows.append(row(r["city"], "E", r.get("config", "hybrid_reranker"),
                            val=dict(mrr=r["val_mrr"], recall_at_1=r["val_recall_at_1"],
                                     recall_at_5=r["val_recall_at_5"],
                                     recall_at_10=r["val_recall_at_10"]),
                            test=dict(mrr=r["test_mrr"], recall_at_1=r["test_recall_at_1"],
                                      recall_at_5=r["test_recall_at_5"],
                                      recall_at_10=r["test_recall_at_10"]),
                            wall=r["wall_sec"],
                            note="GRU user vector + strictly causal candidate "
                                 "features -> MLP reranker (cross-encoder)"))
    df = pd.DataFrame(rows)
    for c in ABLATION_COLS:
        if c not in df.columns:
            df[c] = None
    return df[ABLATION_COLS]


def pooled_test_metrics() -> pd.DataFrame:
    """Pooled test metrics over both cities (the headline table)."""
    frames = []
    for city in CITIES:
        path = os.path.join(OUT_DIR, f"v1_ranks_{city}_test.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        for side in ("distill", "hybrid"):
            sp = os.path.join(OUT_DIR, f"v1_ranks_{side}_{city}_test.csv")
            if os.path.exists(sp):
                extra = pd.read_csv(sp)
                for c in extra.columns:
                    if c.startswith("rank_"):
                        df[c] = extra[c].to_numpy()
        strong = os.path.join(OUT_DIR, f"v1_ranks_strong_{city}_test.csv")
        if os.path.exists(strong):
            extra = pd.read_csv(strong)
            for c in extra.columns:
                if c.startswith("rank_"):
                    df[c] = extra[c].to_numpy()
        frames.append(df)
    methods = set()
    for df in frames:
        methods |= {c[5:] for c in df.columns if c.startswith("rank_")}
    out = []
    for method in sorted(methods):
        chunks = []
        ok = True
        for df in frames:
            col = "rank_" + method
            if col not in df.columns:
                ok = False
                break
            chunks.append(df[col].to_numpy(np.int64))
        if not ok or not chunks:
            continue
        met = metrics_from_ranks(np.concatenate(chunks))
        out.append(dict(city="ALL", split="test", method=method, **met))
    return pd.DataFrame(out)


def cmd_finalize(args) -> int:
    """Rewrite the rank files of the selected fusion with the side-file schema.

    The selection itself is *not* repeated here: the configuration is read
    from ``logs/strong_ensemble_<CITY>.json`` (written by the ``ensemble``
    run), so the hyper-parameters still come from val only.  Only the two
    rank files are re-emitted, with the schema the project's side rank files
    use (identity columns + the new ``rank_STRONG`` column), which is what
    ``method_registry.load_rank_frame`` expects.
    """
    ensure_dirs()
    cities = args.city.split(",") if args.city else list(CITIES)
    for city in cities:
        conf_path = os.path.join(LOG_DIR, f"strong_ensemble{('_' + args.tag) if args.tag else ''}_{city}.json")
        if not os.path.exists(conf_path):
            log(f"[{city}] no selection file ({conf_path}) - skipped")
            continue
        conf = json.load(open(conf_path, encoding="utf-8"))
        sel = [(m, float(w)) for m, w in conf["selection"].items()]
        methods = tuple(dict.fromkeys(m for m, _ in sel))
        k = float(conf["k"])
        family = str(conf["family"])
        method = args.method or FINAL_METHOD
        for split in ("val", "test"):
            build_features(city, split)
            bank = FusionBank(city, split, methods, ks=(k,),
                              need_z=(family == "z"))
            sc = bank.fuse(sel, k, family)
            rr = ranks_from_scores(sc, bank.pos, bank.mask)
            path = write_rank_file(city, split, rr, sc, bank.mask,
                                   method=method, tag=args.tag)
            met = metrics_exact(rr)
            log(f"[{city}/{split}] {method}: MRR {met['mrr']:.4f} "
                f"R@1 {met['recall_at_1']:.4f} R@5 {met['recall_at_5']:.4f} -> {path}")
    return 0


def _paired_row(rows: list, city: str, split: str, s: np.ndarray, method: str,
                 other: str, o: np.ndarray) -> None:
    """One paired row: how often is ``method`` better than ``other``?"""
    both = (s > 0) & (o > 0)
    rows.append(dict(
        city=city, split=split, method=method, versus=other,
        n=int(len(s)), both_hit=int(both.sum()),
        strong_better=int((s[both] < o[both]).sum()),
        other_better=int((o[both] < s[both]).sum()),
        tie=int((s[both] == o[both]).sum()),
        strong_rank0=int((s == 0).sum()), other_rank0=int((o == 0).sum()),
        strong_mrr=round(float(np.where(s > 0, 1.0 / np.maximum(s, 1), 0.0).mean()), 6),
        other_mrr=round(float(np.where(o > 0, 1.0 / np.maximum(o, 1), 0.0).mean()), 6)))


def _paired_rows(rows: list, city: str, split: str, s: np.ndarray,
                 method: str) -> None:
    """The paired comparison of one method against every published method."""
    path = reference_rank_path(city, split)
    if not os.path.exists(path):
        return
    df2 = pd.read_csv(path)
    for side in ("distill", "hybrid"):
        sp = os.path.join(OUT_DIR, f"v1_ranks_{side}_{city}_{split}.csv")
        if os.path.exists(sp):
            extra = pd.read_csv(sp)
            for c in extra.columns:
                if c.startswith("rank_"):
                    df2[c] = extra[c].to_numpy()
    for other in ("V1", "FREQ", "LR", "GRU", "SEQ2", "TRANSFORMER",
                  "HYBRID", "DISTILL"):
        col = "rank_" + other
        if col not in df2.columns:
            continue
        o = df2[col].to_numpy(np.int64)
        if len(o) != len(s):
            continue
        _paired_row(rows, city, split, s, method, other, o)


def cmd_report(args) -> int:
    """Collect the routes into the unified tables."""
    df = collect_ablation()
    df.to_csv(os.path.join(OUT_DIR, "strong_ablation.csv"), index=False)
    log(f"saved {os.path.join(OUT_DIR, 'strong_ablation.csv')} ({len(df)} rows)")
    pooled = pooled_test_metrics()
    pooled.to_csv(os.path.join(OUT_DIR, "strong_pooled_test.csv"), index=False)
    log(pooled.to_string(index=False))
    # ---- the paired comparison of the shipped method ----
    rows = []
    for city in CITIES:
        for split in ("val", "test"):
            strong = os.path.join(OUT_DIR, f"v1_ranks_strong_{city}_{split}.csv")
            if not os.path.exists(strong):
                continue
            s = pd.read_csv(strong)["rank_" + FINAL_METHOD].to_numpy(np.int64)
            _paired_rows(rows, city, split, s, FINAL_METHOD)
            path = reference_rank_path(city, split)
            if not os.path.exists(path):
                continue
            df2 = pd.read_csv(path)
            for side in ("distill", "hybrid"):
                sp = os.path.join(OUT_DIR, f"v1_ranks_{side}_{city}_{split}.csv")
                if os.path.exists(sp):
                    extra = pd.read_csv(sp)
                    for c in extra.columns:
                        if c.startswith("rank_"):
                            df2[c] = extra[c].to_numpy()
            for other in ("V1", "FREQ", "LR", "GRU", "SEQ2", "TRANSFORMER",
                          "HYBRID", "DISTILL"):
                col = "rank_" + other
                if col not in df2.columns:
                    continue
                o = df2[col].to_numpy(np.int64)
                if len(o) != len(s):
                    continue
                _paired_row(rows, city, split, s, FINAL_METHOD, other, o)
    # the paired comparison of the shipped methods themselves
    for city in CITIES:
        for split in ("val", "test"):
            hp = os.path.join(OUT_DIR, f"v1_ranks_hybrid_{city}_{split}.csv")
            if not os.path.exists(hp):
                continue
            h = pd.read_csv(hp)["rank_HYBRID"].to_numpy(np.int64)
            _paired_rows(rows, city, split, h, "HYBRID")
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "strong_paired_comparison.csv"),
                              index=False)
    log(f"saved {os.path.join(OUT_DIR, 'strong_paired_comparison.csv')}")
    return 0


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("snapshot", help="freeze the rank files / checkpoints")
    s.add_argument("--city", default="")
    s.add_argument("--force", action="store_true",
                   help="refresh the snapshot even if a frozen file exists")
    s.set_defaults(func=cmd_snapshot)

    f = sub.add_parser("features", help="extract the causal feature cache")
    f.add_argument("--city", default="")
    f.add_argument("--split", default="train,val,test")
    f.add_argument("--force", action="store_true")
    f.set_defaults(func=cmd_features)

    e = sub.add_parser("ensemble", help="route A: fusion weight search on val")
    e.add_argument("--city", default="")
    e.add_argument("--methods", default="")
    e.add_argument("--weights", default="")
    e.add_argument("--ks", default="")
    e.add_argument("--families", default="")
    e.add_argument("--steps", type=int, default=6)
    e.add_argument("--refine", action="store_true",
                   help="coordinate refinement of the individual weights (val only)")
    e.add_argument("--refine-rounds", dest="refine_rounds", type=int, default=2)
    e.add_argument("--tag", default="",
                   help="suffix for the output files (a second variant)")
    e.add_argument("--method", default="",
                   help="method name of the rank column (default STRONG)")
    e.set_defaults(func=cmd_ensemble)

    d = sub.add_parser("distill", help="route B: teacher -> GRU distillation")
    d.add_argument("--city", default="")
    d.add_argument("--config", action="append")
    d.add_argument("--epochs", type=int)
    d.add_argument("--max-train", dest="max_train", type=int)
    d.add_argument("--teacher", default="")
    d.add_argument("--teacher-k", dest="teacher_k", type=float, default=60.0)
    d.set_defaults(func=cmd_distill)

    t = sub.add_parser("tune", help="route C: GRU regularisation grid (val only)")
    t.add_argument("--city", default="")
    t.add_argument("--variants", default="")
    t.add_argument("--epochs", type=int)
    t.add_argument("--max-train", dest="max_train", type=int)
    t.set_defaults(func=cmd_tune)

    tr = sub.add_parser("transformer", help="route D: Transformer + LoRA")
    tr.add_argument("--city", default="")
    tr.add_argument("--variants", default="")
    tr.add_argument("--epochs", type=int)
    tr.add_argument("--max-train", dest="max_train", type=int)
    tr.add_argument("--n-layers", dest="n_layers", type=int,
                    help="override the number of encoder layers (1 = the R2 "
                         "single-layer reference)")
    tr.set_defaults(func=cmd_transformer)

    h = sub.add_parser("hybrid", help="route E: sequence x feature reranker")
    h.add_argument("--city", default="")
    h.add_argument("--config", action="append")
    h.add_argument("--epochs", type=int)
    h.add_argument("--max-train", dest="max_train", type=int)
    h.add_argument("--fgm-eps", dest="fgm_eps", type=float,
                   help="optional FGM embedding perturbation; 0 disables")
    h.set_defaults(func=cmd_hybrid)

    eh = sub.add_parser("export-hybrid",
                        help="write Top-10 predictions for the saved HYBRID model")
    eh.add_argument("--city", default="")
    eh.add_argument("--split", default="val,test")
    eh.set_defaults(func=cmd_export_hybrid)

    de = sub.add_parser("deep-ensemble",
                        help="route A: exhaustive subset search (val only)")
    de.add_argument("--city", default="")
    de.add_argument("--methods", default="")
    de.add_argument("--weights", default="")
    de.add_argument("--ks", default="")
    de.set_defaults(func=cmd_deep_ensemble)

    fi = sub.add_parser("finalize",
                        help="rewrite the rank files of the selected fusion")
    fi.add_argument("--city", default="")
    fi.add_argument("--tag", default="")
    fi.add_argument("--method", default="")
    fi.set_defaults(func=cmd_finalize)

    r = sub.add_parser("report", help="collect the routes into the tables")
    r.set_defaults(func=cmd_report)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
