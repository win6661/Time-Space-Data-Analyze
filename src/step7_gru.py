"""Step 7: GRU sequence model for next-POI recommendation (member 2).

The model sees *only* the user's observed check-in history:

* ``hist_sequence`` - the venue index sequence (truncated to the last 30),
* ``hist_times``    - the matching epoch seconds, last entry == ``query_time``.

``prediction_time`` (the real time of the next check-in) is never read by the
model; it is used for the time split and for the evaluation only.  Every
method - baselines, V1 and this model - scores the *same* frozen K=300
candidate set of the *same* instances, and an instance whose ground truth is
not inside the candidate set is ranked 0 and counts as a failure in
Recall@k / MRR (all-instance denominator).

Sub-commands
------------
``fit``       train the model on the train split of one city
``apply``     score val/test and write the ``rank_GRU`` column
``ablate``    train the ablation variants, evaluate them on val only
``breakdown`` cold / warm ground-truth venue diagnostic table

Files written by ``fit``    : outputs/cache/gru/<CITY>_model.pt,
                              logs/gru_config_<CITY>.json,
                              logs/gru_history_<CITY>.json
Files written by ``apply``  : outputs/v1_ranks_gru_<CITY>_<split>.csv and the
                              ``rank_GRU`` column of the main rank table
Files written by ``ablate`` : outputs/gru_ablation.csv and
                              outputs/cache/gru/ablate/<CITY>_<variant>.pt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poi_common import (LOG_DIR, OUT_DIR, PROC_DIR, SPLIT_DIR, save_json)  # noqa: E402
from method_registry import METHODS, load_rank_frame  # noqa: E402
from step5_metrics import metrics_from_ranks  # noqa: E402

CITIES = ("NYC", "TKY")
K_MAX = 300                      # frozen candidate set size
N_GAP_BUCKETS = 16               # time-gap buckets (0 = unknown / first item)
GAP_HORIZON_S = 7 * 86400.0      # a gap of one week or more shares bucket 15
MODEL_DIR = os.path.join(OUT_DIR, "cache", "gru")
ABLATE_DIR = os.path.join(MODEL_DIR, "ablate")
METHOD_NAME = "GRU"

DEFAULT_CONFIG = dict(
    emb_dim=64,
    hidden_dim=64,
    n_layers=1,
    hist_len=30,          # selected on val (see docs/SEQUENCE_MODEL.md, ablation table)
    # the time-gap channel was implemented and evaluated on val, but it did not
    # help (see the ablation table) -> the shipped model does not use it
    use_time_gap=False,
    use_history=True,
    batch_size=256,
    lr=1e-3,
    epochs=4,
    seed=20261217,
)

ABLATION_VARIANTS = [
    ("base", {}),
    ("with_time_gap", {"use_time_gap": True}),
    ("epochs12", {"epochs": 12}),
    ("no_history", {"use_history": False}),
    ("emb32", {"emb_dim": 32, "hidden_dim": 32}),
    ("emb128", {"emb_dim": 128, "hidden_dim": 128}),
    ("hist_len10", {"hist_len": 10}),
    ("hist_len20", {"hist_len": 20}),
]


# --------------------------------------------------------------------------- #
# configuration / hashing
# --------------------------------------------------------------------------- #
def default_config() -> dict:
    return dict(DEFAULT_CONFIG)


def code_hash() -> str:
    """Content hash of this module - part of the idempotency key."""
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def config_hash(cfg: dict) -> str:
    payload = json.dumps({"config": cfg, "code": code_hash()},
                         sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# history parsing
# --------------------------------------------------------------------------- #
def _parse_int_column(series: pd.Series, dtype):
    """Space separated integer strings -> (values, lengths)."""
    parts = series.str.split(expand=True)
    lengths = parts.notna().sum(axis=1).to_numpy(dtype=np.int64)
    values = parts.fillna("0").to_numpy(dtype=dtype)
    return values, lengths


def gap_bucket(dt: np.ndarray) -> np.ndarray:
    """Map a time gap (seconds) to a bucket id.

    Bucket 0 is reserved for "no gap known" (the first history item) and for
    non-positive gaps.  Positive gaps are mapped logarithmically onto
    [1, N_GAP_BUCKETS - 1] with one week as the horizon.
    """
    out = np.zeros(dt.shape, dtype=np.int64)
    pos = dt > 0
    if pos.any():
        v = np.log1p(dt[pos]) / np.log1p(GAP_HORIZON_S) * (N_GAP_BUCKETS - 2)
        out[pos] = np.clip(np.floor(v).astype(np.int64) + 1, 1, N_GAP_BUCKETS - 1)
    return out


def align_histories(values: np.ndarray, lengths: np.ndarray, times: np.ndarray,
                    hist_len: int) -> tuple:
    """Keep the most recent ``hist_len`` items, chronological, right padded.

    Returns ``(venues (n, L), gap_bucket (n, L), lengths (n,))``.  The valid
    items occupy positions ``0 .. m-1`` (oldest first) and the padding sits
    *after* them, so the GRU (a causal encoder) never sees the padding before
    the state that is read out.
    """
    n = len(lengths)
    m = np.minimum(lengths, hist_len).astype(np.int64)
    src = lengths[:, None] - m[:, None] + np.arange(hist_len, dtype=np.int64)[None, :]
    valid = np.arange(hist_len, dtype=np.int64)[None, :] < m[:, None]
    src = np.minimum(src, values.shape[1] - 1)
    rows = np.arange(n)[:, None]
    venues = np.where(valid, values[rows, src], 0)
    t_aligned = np.where(valid, times[rows, src], 0)
    dt = np.zeros_like(t_aligned)
    dt[:, 1:] = t_aligned[:, 1:] - t_aligned[:, :-1]
    gaps = gap_bucket(dt)
    gaps[:, 0] = 0
    gaps[:, 1:] = np.where(valid[:, 1:], gaps[:, 1:], 0)
    return venues.astype(np.int64), gaps.astype(np.int64), m


def load_city_split(city: str, split: str, hist_len: int,
                    chunksize: int = 100_000, path: str | None = None) -> dict:
    """Read ``data/splits/<city>_<split>.csv`` (one chunk at a time).

    The rows are returned in the same order as the candidate arrays
    (``user_id``, ``prediction_time`` - the sort order of the frozen
    interface), which is asserted against the candidate npz by the caller.
    """
    path = path or os.path.join(SPLIT_DIR, f"{city}_{split}.csv")
    v_parts, g_parts, l_parts = [], [], []
    u_parts, q_parts, p_parts, t_parts = [], [], [], []
    for chunk in pd.read_csv(path, chunksize=chunksize):
        v_raw, v_len = _parse_int_column(chunk["hist_sequence"], np.int64)
        t_raw, t_len = _parse_int_column(chunk["hist_times"], np.int64)
        if not np.array_equal(v_len, t_len):
            raise ValueError(f"{path}: hist_sequence / hist_times length mismatch")
        venues, gaps, lengths = align_histories(v_raw, v_len, t_raw, hist_len)
        v_parts.append(venues)
        g_parts.append(gaps)
        l_parts.append(lengths)
        u_parts.append(chunk["user_id"].to_numpy())
        q_parts.append(chunk["query_time"].astype(str).to_numpy())
        p_parts.append(chunk["prediction_time"].astype(str).to_numpy())
        t_parts.append(chunk["true_location"].to_numpy(np.int64))

    venues = np.concatenate(v_parts)
    gaps = np.concatenate(g_parts)
    lengths = np.concatenate(l_parts)
    small = pd.DataFrame(dict(user_id=np.concatenate(u_parts),
                              query_time=np.concatenate(q_parts),
                              prediction_time=np.concatenate(p_parts),
                              true_location=np.concatenate(t_parts)))
    order = small.sort_values(["user_id", "prediction_time"], kind="stable").index.to_numpy()
    if not np.array_equal(order, np.arange(len(small))):
        venues, gaps, lengths = venues[order], gaps[order], lengths[order]
        small = small.iloc[order].reset_index(drop=True)
    return dict(venues=venues, gaps=gaps, lengths=lengths, small=small)


# --------------------------------------------------------------------------- #
# candidates
# --------------------------------------------------------------------------- #
def load_candidates(city: str, split: str) -> dict:
    z = np.load(os.path.join(OUT_DIR, "candidates", f"{city}_{split}.npz"))
    ptr = z["ptr"].astype(np.int64)
    return dict(cand=z["cand"], ptr=ptr, true=z["true"].astype(np.int64),
                lens=np.diff(ptr), inst=z["inst"].astype(np.int64),
                query_time=z["query_time"].astype(np.int64))


def compute_true_pos(pack: dict) -> np.ndarray:
    """Position of the ground truth inside the candidate list (-1 if absent)."""
    cand, ptr, true, lens = pack["cand"], pack["ptr"], pack["true"], pack["lens"]
    out = np.full(len(true), -1, dtype=np.int64)
    for i in range(len(true)):
        row = cand[ptr[i]:ptr[i + 1]]
        hit = np.flatnonzero(row == true[i])
        if hit.size:
            out[i] = int(hit[0])
    return out


def candidate_batch(pack: dict, idx: np.ndarray) -> tuple:
    """(candidates (B, K) int64, mask (B, K) bool) for the given instances."""
    cand, ptr, lens = pack["cand"], pack["ptr"], pack["lens"]
    offs = np.arange(K_MAX, dtype=np.int64)[None, :]
    starts = ptr[:-1][idx][:, None]
    mask = offs < lens[idx][:, None]
    flat_idx = np.minimum(starts + offs, len(cand) - 1)
    rows = np.where(mask, cand[flat_idx], 0).astype(np.int64)
    return rows, mask


def venue_table(city: str) -> dict:
    ven = pd.read_csv(os.path.join(PROC_DIR, f"venues_{city}.csv")).sort_values("venue_index")
    return dict(ids=ven["venue_id"].to_numpy(dtype=object), n=len(ven))


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
class GRURanker(nn.Module):
    """venue embedding (+ time-gap embedding) -> GRU -> dot product scoring."""

    def __init__(self, n_venues: int, emb_dim: int, hidden_dim: int, n_layers: int,
                 use_time_gap: bool, use_history: bool = True,
                 n_gap_buckets: int = N_GAP_BUCKETS):
        super().__init__()
        if emb_dim != hidden_dim:
            raise ValueError("the candidate embedding is scored by a dot product, "
                             "so emb_dim must equal hidden_dim")
        self.venue_emb = nn.Embedding(n_venues, emb_dim)
        self.gap_emb = nn.Embedding(n_gap_buckets, emb_dim) if use_time_gap else None
        self.gru = nn.GRU(emb_dim, hidden_dim, num_layers=n_layers, batch_first=True)
        self.use_history = bool(use_history)
        # control arm: a learned global vector, i.e. the model *without* any
        # sequence information (used by the "no_history" ablation)
        self.global_vec = nn.Parameter(torch.zeros(hidden_dim)) \
            if not self.use_history else None

    def encode(self, venues: torch.Tensor, gaps: torch.Tensor,
               lengths: torch.Tensor) -> torch.Tensor:
        if not self.use_history:
            return self.global_vec.unsqueeze(0).expand(venues.shape[0], -1)
        emb = self.venue_emb(venues)
        if self.gap_emb is not None:
            emb = emb + self.gap_emb(gaps)
        L = venues.shape[1]
        pos = torch.arange(L, device=venues.device).unsqueeze(0)
        valid = (pos < lengths.unsqueeze(1)).unsqueeze(-1).to(emb.dtype)
        emb = emb * valid                       # padding contributes nothing
        out, _ = self.gru(emb)
        idx = (lengths - 1).clamp(min=0)
        return out[torch.arange(out.shape[0], device=out.device), idx]

    def score(self, h: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
        B, K = cand.shape
        ce = self.venue_emb(cand.reshape(-1)).reshape(B, K, -1)
        return torch.einsum("bd,bkd->bk", h, ce)


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def train_model(city: str, cfg: dict, max_train: int | None = None,
                verbose: bool = True) -> tuple:
    """Train the GRU with a listwise softmax over the candidate set.

    Instances whose ground truth is *not* inside the candidate set cannot
    provide a positive example and are dropped from training (they are still
    scored at inference time and count as a failure).
    """
    t0 = time.time()
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])

    data = load_city_split(city, "train", cfg["hist_len"])
    pack = load_candidates(city, "train")
    true_pos = compute_true_pos(pack)
    n = len(data["lengths"])
    if not np.array_equal(data["small"]["true_location"].to_numpy(np.int64), pack["true"]):
        raise ValueError(f"{city}/train: split rows and candidate rows are not aligned")

    usable = np.flatnonzero(true_pos >= 0)
    n_dropped = int(n - len(usable))
    sampling = "full"
    if max_train is not None and len(usable) > max_train:
        usable = rng.choice(usable, size=max_train, replace=False)
        usable.sort()
        sampling = f"sampled:{max_train}"

    n_venues = venue_table(city)["n"]
    model = GRURanker(n_venues, cfg["emb_dim"], cfg["hidden_dim"], cfg["n_layers"],
                      cfg["use_time_gap"], bool(cfg.get("use_history", True)))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    bs = int(cfg["batch_size"])
    loss_curve = []
    for epoch in range(int(cfg["epochs"])):
        perm = rng.permutation(usable)
        total, nb = 0.0, 0
        t_ep = time.time()
        for j in range(0, len(perm), bs):
            idx = perm[j:j + bs]
            v = torch.from_numpy(data["venues"][idx])
            g = torch.from_numpy(data["gaps"][idx])
            ln = torch.from_numpy(data["lengths"][idx])
            cm, mask = candidate_batch(pack, idx)
            cm_t = torch.from_numpy(cm)
            mask_t = torch.from_numpy(mask)
            h = model.encode(v, g, ln)
            logits = model.score(h, cm_t)
            logits = logits.masked_fill(~mask_t, -1e9)
            target = torch.from_numpy(true_pos[idx])
            loss = F.cross_entropy(logits, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            nb += 1
        entry = dict(epoch=epoch + 1, loss=round(total / max(1, nb), 6), batches=nb,
                     seconds=round(time.time() - t_ep, 1))
        loss_curve.append(entry)
        if verbose:
            print(f"[{city}] epoch {epoch + 1}/{cfg['epochs']} "
                  f"loss {entry['loss']:.4f} ({entry['seconds']}s, {nb} batches)", flush=True)

    wall = time.time() - t0
    history = dict(city=city, loss_curve=loss_curve, wall_sec_fit=round(wall, 1),
                   n_train_instances=int(n), n_train_used=int(len(usable)),
                   n_dropped_without_positive=n_dropped, sampling=sampling,
                   batch_size=bs, seed=cfg["seed"])
    return model, history


# --------------------------------------------------------------------------- #
# inference
# --------------------------------------------------------------------------- #
def ranks_from_scores(scores: np.ndarray, true_pos: np.ndarray) -> np.ndarray:
    """Rank of the ground truth inside its own candidate list.

    Same tie rule as ``step4_methods._rank_of_true``: the rank is
    ``1 + #(candidates with a strictly greater score)``.  An instance whose
    ground truth is not inside the candidate list gets ``rank = 0`` and counts
    as a failure in the all-instance denominator.
    """
    scores = np.asarray(scores)
    true_pos = np.asarray(true_pos)
    ranks = np.zeros(len(true_pos), dtype=np.int64)
    hit = true_pos >= 0
    if hit.any():
        idx = np.flatnonzero(hit)
        s = scores[idx, true_pos[idx]]
        ranks[idx] = 1 + (scores[idx] > s[:, None]).sum(axis=1)
    return ranks


def score_split(city: str, split: str, model: GRURanker, cfg: dict) -> dict:
    """Score every instance of a split and return the ranks + top-10 lists."""
    data = load_city_split(city, split, cfg["hist_len"])
    pack = load_candidates(city, split)
    true_pos = compute_true_pos(pack)
    n = len(data["lengths"])
    if not np.array_equal(data["small"]["true_location"].to_numpy(np.int64), pack["true"]):
        raise ValueError(f"{city}/{split}: split rows and candidate rows are not aligned")

    ranks = np.zeros(n, dtype=np.int64)
    top10 = [""] * n
    model.eval()
    bs = 1024
    with torch.no_grad():
        for j in range(0, n, bs):
            idx = np.arange(j, min(j + bs, n))
            v = torch.from_numpy(data["venues"][idx])
            g = torch.from_numpy(data["gaps"][idx])
            ln = torch.from_numpy(data["lengths"][idx])
            cm, mask = candidate_batch(pack, idx)
            h = model.encode(v, g, ln)
            scores = model.score(h, torch.from_numpy(cm)).numpy()
            scores[~mask] = -1e9
            ranks[idx] = ranks_from_scores(scores, true_pos[idx])
            order = np.argsort(-scores, axis=1, kind="stable")[:, :10]
            for k in range(len(idx)):
                n_valid = int(pack["lens"][idx[k]])
                top10[idx[k]] = " ".join(str(int(x)) for x in cm[k][order[k][:min(10, n_valid)]])
    return dict(ranks=ranks, top10=top10, data=data, pack=pack, true_pos=true_pos)


def _fmt_time(values) -> np.ndarray:
    return (pd.to_datetime(pd.Series(values), utc=True)
            .dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy())


def merge_rank_into_main(city: str, split: str, ranks: np.ndarray) -> str:
    """Add the ``rank_GRU`` column to the main rank table.

    The existing columns keep their values *and* their order; the new column
    is appended.  The alignment is checked against ``inst`` before anything is
    written.
    """
    path = os.path.join(OUT_DIR, f"v1_ranks_{city}_{split}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing - run step4_methods.py apply first")
    df = pd.read_csv(path)
    orig_cols = list(df.columns)
    if len(df) != len(ranks):
        raise ValueError(f"{path}: {len(df)} rows but {len(ranks)} ranks")
    if "inst" not in df.columns:
        raise ValueError(f"{path}: no 'inst' column")
    if not np.array_equal(df["inst"].to_numpy(), np.arange(len(df), dtype=np.int64)):
        raise ValueError(f"{path}: 'inst' is not 0..n-1 in order")
    before = {c: df[c].to_numpy() for c in orig_cols if c != "rank_GRU"}
    if "rank_GRU" in orig_cols:
        df["rank_GRU"] = ranks
    else:
        orig_cols = orig_cols + ["rank_GRU"]
        df["rank_GRU"] = ranks
    df = df[orig_cols]
    for c, old in before.items():
        if not np.array_equal(df[c].to_numpy(), old):
            raise ValueError(f"{path}: existing column {c} changed during the merge")
    df.to_csv(path, index=False)
    return path


# --------------------------------------------------------------------------- #
# sub-commands
# --------------------------------------------------------------------------- #
def cmd_fit(args) -> int:
    city = args.city
    cfg = default_config()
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
    if args.max_train is not None:
        cfg["max_train"] = int(args.max_train)

    chash = config_hash(cfg)
    cfg_path = os.path.join(LOG_DIR, f"gru_config_{city}.json")
    ckpt = os.path.join(MODEL_DIR, f"{city}_model.pt")
    if os.path.exists(cfg_path) and os.path.exists(ckpt):
        old = json.load(open(cfg_path, encoding="utf-8"))
        if old.get("config_hash") == chash:
            print(f"[skip] GRU {city} config unchanged", flush=True)
            return 0
        print(f"[info] GRU {city} config changed, retraining", flush=True)

    model, history = train_model(city, cfg, max_train=cfg.get("max_train"))
    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(), config=cfg, config_hash=chash,
                    city=city), ckpt)

    config_record = dict(city=city, config=cfg, config_hash=chash,
                         code_hash=code_hash(), seed=cfg["seed"],
                         n_train_instances=history["n_train_instances"],
                         n_train_used=history["n_train_used"],
                         n_dropped_without_positive=history["n_dropped_without_positive"],
                         sampling=history["sampling"], epochs=cfg["epochs"],
                         wall_sec_fit=history["wall_sec_fit"])
    save_json(config_record, f"gru_config_{city}.json")

    # The training phase only times the *val* inference.  The test split is
    # scored once, in `apply`, which also records the timings - touching test
    # while fitting would blur the "test is reported once" discipline.
    t0 = time.time()
    score_split(city, "val", model, cfg)
    inference = {"val": round(time.time() - t0, 1)}
    history["wall_sec_inference"] = inference
    history["config_hash"] = chash
    history["wall_sec_total"] = round(history["wall_sec_fit"] + inference["val"], 1)
    save_json(history, f"gru_history_{city}.json")
    print(f"[{city}] fitted in {history['wall_sec_fit']}s, "
          f"val inference {inference}, model -> {ckpt}", flush=True)
    return 0


def cmd_apply(args) -> int:
    city = args.city
    ckpt = os.path.join(MODEL_DIR, f"{city}_model.pt")
    if not os.path.exists(ckpt):
        raise SystemExit(f"missing model checkpoint {ckpt} - run 'fit' first")
    blob = torch.load(ckpt, weights_only=False)
    cfg = blob["config"]
    model = GRURanker(venue_table(city)["n"], cfg["emb_dim"], cfg["hidden_dim"],
                      cfg["n_layers"], cfg["use_time_gap"],
                      bool(cfg.get("use_history", True)))
    model.load_state_dict(blob["state_dict"])

    venue_ids = venue_table(city)["ids"]
    inference = {}
    for split in args.splits:
        t0 = time.time()
        out = score_split(city, split, model, cfg)
        inference[split] = round(time.time() - t0, 1)
        small = out["data"]["small"]
        true_idx = out["pack"]["true"]
        df = pd.DataFrame(dict(
            city=city,
            inst=np.arange(len(out["ranks"]), dtype=np.int64),
            user_id=small["user_id"].to_numpy(),
            prediction_time=_fmt_time(small["prediction_time"]),
            query_time=_fmt_time(small["query_time"]),
            true_location=[str(venue_ids[t]) for t in true_idx],
            cand_size=out["pack"]["lens"].astype(np.int64),
            rank_GRU=out["ranks"],
            top10_gru=out["top10"],
        ))
        side = os.path.join(OUT_DIR, f"v1_ranks_{METHOD_NAME.lower()}_{city}_{split}.csv")
        df.to_csv(side, index=False)
        print("saved", side, len(df), flush=True)
        merge_rank_into_main(city, split, out["ranks"])
        print("merged rank_GRU into", os.path.join(OUT_DIR, f"v1_ranks_{city}_{split}.csv"),
              flush=True)

    # the test split is scored exactly once, here; record the timings so the
    # "train + inference" budget can be audited from logs/gru_history_<CITY>.json
    hist_path = os.path.join(LOG_DIR, f"gru_history_{city}.json")
    if os.path.exists(hist_path):
        hist = json.load(open(hist_path, encoding="utf-8"))
        hist.setdefault("wall_sec_inference", {}).update(inference)
        hist["wall_sec_total"] = round(
            float(hist.get("wall_sec_fit", 0)) + sum(hist["wall_sec_inference"].values()), 1)
        save_json(hist, f"gru_history_{city}.json")
    print(f"[{city}] inference timings {inference}", flush=True)
    return 0


def cmd_ablate(args) -> int:
    cities = args.city.split(",") if args.city else list(CITIES)
    only = set(args.variants.split(",")) if getattr(args, "variants", "") else None
    rows = []
    path = os.path.join(OUT_DIR, "gru_ablation.csv")
    if os.path.exists(path):
        old = pd.read_csv(path)
        rows = old.to_dict("records")
    for city in cities:
        for variant, override in ABLATION_VARIANTS:
            if only is not None and variant not in only:
                continue
            cfg = default_config()
            cfg.update(override)
            t0 = time.time()
            model, history = train_model(city, cfg)
            out = score_split(city, "val", model, cfg)
            wall = time.time() - t0
            met = metrics_from_ranks(out["ranks"])
            os.makedirs(ABLATE_DIR, exist_ok=True)
            torch.save(dict(state_dict=model.state_dict(), config=cfg,
                            config_hash=config_hash(cfg), city=city, variant=variant),
                       os.path.join(ABLATE_DIR, f"{city}_{variant}.pt"))
            rows = [r for r in rows
                    if not (r.get("city") == city and r.get("variant") == variant)]
            rows.append(dict(
                city=city, variant=variant, emb_dim=cfg["emb_dim"],
                hidden_dim=cfg["hidden_dim"], n_layers=cfg["n_layers"],
                hist_len=cfg["hist_len"], use_time_gap=cfg["use_time_gap"],
                n_train_used=history["n_train_used"],
                n_dropped_without_positive=history["n_dropped_without_positive"],
                n_epochs=cfg["epochs"], wall_sec=round(wall, 1),
                sampling=history["sampling"],
                # the training loss curve is persisted so that the numbers
                # quoted in docs/SEQUENCE_MODEL.md can be recomputed
                loss_curve=";".join(f"ep{e['epoch']}={e['loss']:.6f}"
                                    for e in history["loss_curve"]),
                val_n=met["n"], val_candidate_recall=met["candidate_recall"],
                **{"val_recall@1": met["recall_at_1"],
                   "val_recall@5": met["recall_at_5"],
                   "val_recall@10": met["recall_at_10"],
                   "val_mrr": met["mrr"]}))
            print(f"[{city}] variant {variant}: "
                  f"R@1={met['recall_at_1']} R@5={met['recall_at_5']} "
                  f"MRR={met['mrr']} ({wall:.1f}s)", flush=True)
            pd.DataFrame(rows).to_csv(path, index=False)
    print("saved", path, flush=True)
    return 0


def cmd_breakdown(args) -> int:
    """Cold / warm ground-truth venue diagnostic.

    ``venue_cold`` = the ground truth venue has *no* check-in at all inside the
    training window (the venue set is taken from
    ``data/processed/processed_<CITY>.csv`` with ``split_window == "train"``).
    This is a different bucketing than the user-activity ``cold/warm/hot``
    table in ``metrics_by_bucket.csv`` - the two must not be mixed.
    """
    cities = args.city.split(",") if args.city else list(CITIES)
    rows = []
    for city in cities:
        proc = pd.read_csv(os.path.join(PROC_DIR, f"processed_{city}.csv"),
                           usecols=["venue_index", "split_window"])
        train_venues = set(proc.loc[proc["split_window"] == "train", "venue_index"].unique())
        for split in ("val", "test"):
            frame = load_rank_frame(city, split)
            pack = load_candidates(city, split)
            inst = frame["inst"].to_numpy(np.int64)
            true = pack["true"][inst]
            hit = compute_true_pos(pack)[inst] >= 0
            cold = np.array([t not in train_venues for t in true])
            for group, sel in (("venue_cold", cold), ("venue_warm", ~cold)):
                n = int(sel.sum())
                n_hit = int((sel & hit).sum())
                for method in METHODS:
                    col = f"rank_{method}"
                    if col not in frame.columns:
                        continue
                    met = metrics_from_ranks(frame[col].to_numpy()[sel])
                    rows.append(dict(
                        city=city, split=split, bucket_kind="venue_freshness",
                        venue_group=group, n=n, n_candidate_hit=n_hit,
                        method=method, n_scored=met["n"],
                        **{f"recall@{k}": met[f"recall_at_{k}"] for k in (1, 5, 10)},
                        mrr=met["mrr"]))
    out = os.path.join(OUT_DIR, "cold_venue_breakdown.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("saved", out, len(rows), flush=True)
    return 0


def cmd_paired(args) -> int:
    """Instance level paired comparison of GRU against V1.

    The two methods share the candidate sets and the instances, so the ranks
    can be compared instance by instance.  ``rank = 0`` means "the ground
    truth is not inside the candidate set" and counts as a failure for both
    methods, so such instances are excluded from the win/loss counts.
    """
    cities = args.city.split(",") if args.city else list(CITIES)
    rows = []
    for city in cities:
        for split in ("val", "test"):
            df = pd.read_csv(os.path.join(OUT_DIR, f"v1_ranks_{city}_{split}.csv"))
            v1 = df["rank_V1"].to_numpy()
            gru = df["rank_GRU"].to_numpy()
            both = (v1 > 0) & (gru > 0)
            rows.append(dict(
                city=city, split=split, n=int(len(v1)),
                both_hit=int(both.sum()),
                gru_better=int((gru[both] < v1[both]).sum()),
                v1_better=int((v1[both] < gru[both]).sum()),
                tie=int((v1[both] == gru[both]).sum()),
                gru_rank0=int((gru == 0).sum()), v1_rank0=int((v1 == 0).sum())))
    out = os.path.join(OUT_DIR, "gru_paired_comparison.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("saved", out, len(rows), flush=True)
    return 0


def cmd_counterfactual(args) -> int:
    """Counterfactual on the cold ground-truth venues.

    The venues that never appear in the training window receive no gradient,
    so their embedding rows stay at their random initialisation.  Keeping the
    GRU hidden state fixed and re-drawing *only* the scoring embedding of
    those venues shows how much of the cold-venue metric is decided by that
    untrained embedding instead of by the model.
    """
    cities = args.city.split(",") if args.city else list(CITIES)
    trials = int(args.trials)
    rows = []
    for city in cities:
        ckpt = os.path.join(MODEL_DIR, f"{city}_model.pt")
        if not os.path.exists(ckpt):
            raise SystemExit(f"missing model checkpoint {ckpt}")
        blob = torch.load(ckpt, weights_only=False)
        cfg = blob["config"]
        model = GRURanker(venue_table(city)["n"], cfg["emb_dim"], cfg["hidden_dim"],
                          cfg["n_layers"], cfg["use_time_gap"],
                          bool(cfg.get("use_history", True)))
        model.load_state_dict(blob["state_dict"])
        model.eval()

        proc = pd.read_csv(os.path.join(PROC_DIR, f"processed_{city}.csv"),
                           usecols=["venue_index", "split_window"])
        train_venues = set(proc.loc[proc.split_window == "train", "venue_index"].unique())
        cold = np.array(sorted(set(proc["venue_index"]) - train_venues))

        for split in ("val", "test"):
            data = load_city_split(city, split, cfg["hist_len"])
            pack = load_candidates(city, split)
            true_pos = compute_true_pos(pack)
            true = pack["true"]
            weight = model.venue_emb.weight.detach().numpy().astype(np.float64)

            # the hidden state is computed once with the shipped weights
            hidden = []
            with torch.no_grad():
                for j in range(0, len(true_pos), 2048):
                    b = np.arange(j, min(j + 2048, len(true_pos)))
                    v = torch.from_numpy(data["venues"][b])
                    g = torch.from_numpy(data["gaps"][b])
                    ln = torch.from_numpy(data["lengths"][b])
                    hidden.append(model.encode(v, g, ln).numpy())
            hidden = np.concatenate(hidden).astype(np.float64)

            def ranks_with(weights):
                out = np.zeros(len(true_pos), dtype=np.int64)
                for j in range(0, len(true_pos), 2048):
                    b = np.arange(j, min(j + 2048, len(true_pos)))
                    cm, mask = candidate_batch(pack, b)
                    s = np.einsum("bd,bkd->bk", hidden[b], weights[cm])
                    s[~mask] = -1e9
                    out[b] = ranks_from_scores(s, true_pos[b])
                return out

            is_cold = np.isin(true, cold)
            base = ranks_with(weight)
            hit = is_cold & (base > 0)
            rr = base[hit]
            rows.append(dict(
                city=city, split=split, trial="baseline",
                cold_hit_n=int(hit.sum()),
                recall_at_1=round(float((rr == 1).mean()), 6) if len(rr) else 0.0,
                recall_at_5=round(float((rr <= 5).mean()), 6) if len(rr) else 0.0,
                mrr=round(float(np.where(rr > 0, 1.0 / np.maximum(rr, 1), 0.0).mean()), 6)
                if len(rr) else 0.0))
            rng = np.random.default_rng(0)
            for trial in range(trials):
                w2 = weight.copy()
                w2[cold] = rng.normal(0, 1, size=(len(cold), weight.shape[1]))
                r = ranks_with(w2)
                rr = r[hit]
                rows.append(dict(
                    city=city, split=split, trial=f"rerandomised_{trial}",
                    cold_hit_n=int(hit.sum()),
                    recall_at_1=round(float((rr == 1).mean()), 6) if len(rr) else 0.0,
                    recall_at_5=round(float((rr <= 5).mean()), 6) if len(rr) else 0.0,
                    mrr=round(float(np.where(rr > 0, 1.0 / np.maximum(rr, 1), 0.0).mean()), 6)
                    if len(rr) else 0.0))
    out = os.path.join(OUT_DIR, "gru_cold_counterfactual.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("saved", out, len(rows), flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fit", help="train the GRU on the train split")
    f.add_argument("city")
    f.add_argument("--config", action="append", help="key=value override")
    f.add_argument("--epochs", type=int)
    f.add_argument("--max-train", dest="max_train", type=int)
    f.set_defaults(func=cmd_fit)

    a = sub.add_parser("apply", help="score val/test and write rank_GRU")
    a.add_argument("city")
    a.add_argument("splits", nargs="?", default="val,test")
    a.set_defaults(func=cmd_apply)

    ab = sub.add_parser("ablate", help="train the ablation variants (val only)")
    ab.add_argument("--city", default="")
    ab.add_argument("--variants", default="",
                    help="comma separated subset of variants to (re-)run")
    ab.set_defaults(func=cmd_ablate)

    br = sub.add_parser("breakdown", help="cold/warm ground-truth venue table")
    br.add_argument("--city", default="")
    br.set_defaults(func=cmd_breakdown)

    pr = sub.add_parser("paired", help="instance level GRU vs V1 comparison")
    pr.add_argument("--city", default="")
    pr.set_defaults(func=cmd_paired)

    cf = sub.add_parser("counterfactual",
                         help="cold-venue counterfactual (re-draw the untrained embeddings)")
    cf.add_argument("--city", default="")
    cf.add_argument("--trials", type=int, default=5)
    cf.set_defaults(func=cmd_counterfactual)

    args = p.parse_args(argv)
    if args.cmd == "apply":
        args.splits = tuple(s for s in str(args.splits).split(",") if s)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
