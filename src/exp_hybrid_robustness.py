"""Controlled experiments for long-tail class weighting and FGM on HYBRID.

These experiments do not touch the published 12-method registry, the main
``strong_hybrid_grid.csv`` or the final checkpoints.  They write only to
``outputs/cache/exp/``, ``outputs/exp_hybrid_*`` and ``logs/exp_hybrid_*``.

Class weighting is per training instance: the true venue class is weighted by
``(train_target_frequency / ... ) ** -alpha`` (computed on the full training
target distribution, normalized to mean 1 on the sampled training set).
FGM perturbs the GRU history-token embeddings, not the model weights.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import step7_gru as S7  # noqa: E402
import step9_strong as S9  # noqa: E402
from poi_common import LOG_DIR, OUT_DIR, PROC_DIR  # noqa: E402


CONFIGS = {
    "base": dict(alpha=0.0, fgm_eps=0.0, cand_emb=False),
    "cw025": dict(alpha=0.25, fgm_eps=0.0, cand_emb=False),
    "cw05": dict(alpha=0.5, fgm_eps=0.0, cand_emb=False),
    "fgm02": dict(alpha=0.0, fgm_eps=0.2, cand_emb=False),
    "fgm05": dict(alpha=0.0, fgm_eps=0.5, cand_emb=False),
    "cw05_fgm02": dict(alpha=0.5, fgm_eps=0.2, cand_emb=False),
    "cw025_fgm02": dict(alpha=0.25, fgm_eps=0.2, cand_emb=False),
    "candemb": dict(alpha=0.0, fgm_eps=0.0, cand_emb=True),
    "full": dict(alpha=0.0, fgm_eps=0.0, cand_emb=False),
}


class HybridRerankerCandEmb(nn.Module):
    """HYBRID variant that also feeds the candidate venue embedding to the MLP."""

    def __init__(self, n_venues: int, emb_dim: int = 64, hidden_dim: int = 64,
                 n_layers: int = 1, use_time_gap: bool = False,
                 n_feat: int = 10, mlp_hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.gru = S7.GRURanker(n_venues, emb_dim, hidden_dim, n_layers,
                                use_time_gap, True)
        self.n_feat = n_feat
        self.emb_dim = emb_dim
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim + n_feat + emb_dim, mlp_hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(mlp_hidden, 1))
        self.register_buffer("feat_mu", torch.zeros(n_feat))
        self.register_buffer("feat_sd", torch.ones(n_feat))

    def encode(self, venues, gaps, lengths):
        return self.gru.encode(venues, gaps, lengths)

    def score(self, h, cand, feats):
        B, K, F = feats.shape
        hh = h.unsqueeze(1).expand(B, K, h.shape[1])
        ce = self.gru.venue_emb(cand)
        x = torch.cat([hh, feats, ce], dim=-1)
        return self.mlp(x).squeeze(-1)


def _cold_mask(city: str) -> np.ndarray:
    proc = pd.read_csv(os.path.join(PROC_DIR, f"processed_{city}.csv"),
                       usecols=["venue_index", "split_window"])
    train_venues = set(proc.loc[proc["split_window"] == "train",
                                 "venue_index"].unique())
    pack = S7.load_candidates(city, "val")
    return np.array([t not in train_venues for t in pack["true"]])


def train_one(city: str, cfg: dict, max_train: int | None,
              alpha: float, fgm_eps: float, cand_emb: bool, name: str,
              log=print):
    t0 = time.time()
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])

    store = S9.FeatStore(city, "train")
    data = S7.load_city_split(city, "train", cfg["hist_len"])
    pack = S7.load_candidates(city, "train")
    true_pos = S7.compute_true_pos(pack)
    n = store.n
    if not np.array_equal(data["small"]["true_location"].to_numpy(np.int64),
                          pack["true"]):
        raise ValueError(f"{city}/train: split rows and candidate rows are not aligned")

    usable_full = np.flatnonzero(true_pos >= 0)
    sampling = "full"
    usable = usable_full
    if max_train is not None and len(usable) > max_train:
        usable = rng.choice(usable, size=max_train, replace=False)
        usable.sort()
        sampling = f"sampled:{max_train}"

    n_venues = S7.venue_table(city)["n"]
    class_w = np.ones(n_venues, dtype=np.float32)
    if alpha > 0:
        freq = np.bincount(pack["true"][usable_full],
                           minlength=n_venues).astype(np.float64)
        nz = freq > 0
        class_w[nz] = (1.0 / freq[nz]) ** alpha
    sw = class_w[pack["true"][usable]].astype(np.float32)
    sw = sw / sw.mean()
    weight_by_inst = np.zeros(n, dtype=np.float32)
    weight_by_inst[usable] = sw
    log(f"[{city}/{name}] usable={len(usable)}/{len(usable_full)} "
        f"weight mean={sw.mean():.4f} min={sw.min():.4f} max={sw.max():.4f}")

    model_cls = HybridRerankerCandEmb if cand_emb else S9.HybridReranker
    model = model_cls(
        n_venues, cfg["emb_dim"], cfg["hidden_dim"], cfg["n_layers"],
        cfg["use_time_gap"], len(S9.HYBRID_COLS),
        cfg.get("mlp_hidden", 64), cfg.get("dropout", 0.1))
    sample = usable[:min(2000, len(usable))]
    fs = S9.hybrid_features(store, sample)
    flat = fs.reshape(-1, fs.shape[-1])
    mu = flat.mean(0)
    sd = flat.std(0) + 1e-6
    model.feat_mu = torch.from_numpy(mu.astype(np.float32))
    model.feat_sd = torch.from_numpy(sd.astype(np.float32))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg.get("weight_decay", 0.0))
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
            cm_t = torch.from_numpy(cm)
            mask_t = torch.from_numpy(m)
            target = torch.from_numpy(true_pos[idx])
            fx_np = S9.hybrid_features(store, idx)
            fx_np = ((fx_np - model.feat_mu.numpy())
                     / model.feat_sd.numpy()).astype(np.float32)
            fx = torch.from_numpy(fx_np)
            w_t = torch.from_numpy(weight_by_inst[idx])

            def forward_logits():
                h = model.encode(v, g, ln)
                logits = model.score(h, cm_t, fx)
                return logits.masked_fill(~mask_t, -1e9)

            def weighted_loss(logits):
                ce = F.cross_entropy(logits, target, reduction="none")
                return (ce * w_t).mean()

            captured = {}
            capture_handle = None
            if fgm_eps > 0:
                def capture(module, inputs, output):
                    output.retain_grad()
                    captured["emb"] = output
                    return output
                capture_handle = model.gru.venue_emb.register_forward_hook(capture)

            loss = weighted_loss(forward_logits())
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
                        loss_adv = weighted_loss(forward_logits())
                        loss_adv.backward()
                    finally:
                        adv_handle.remove()
            opt.step()
            total += float(loss.detach())
            nb += 1

        entry = dict(epoch=epoch + 1, loss=round(total / max(1, nb), 6),
                     batches=nb, seconds=round(time.time() - t_ep, 1))
        loss_curve.append(entry)
        log(f"[{city}/{name}] epoch {epoch+1}/{cfg['epochs']} "
            f"loss {entry['loss']:.4f} ({entry['seconds']}s)")

    history = dict(city=city, route="E-exp", name=name, alpha=alpha,
                   fgm_eps=fgm_eps, cand_emb=cand_emb, loss_curve=loss_curve,
                   wall_sec_fit=round(time.time() - t0, 1),
                   n_train_instances=int(n), n_train_used=int(len(usable)),
                   sampling=sampling, batch_size=bs, config=dict(cfg),
                   feats=list(S9.HYBRID_FEATS))
    return model, history


def evaluate_val(city: str, model, cfg: dict, cold: np.ndarray) -> dict:
    ranks = S9.score_hybrid_split(city, "val", model, cfg)
    met = S9.metrics_exact(ranks)
    cm = S9.metrics_exact(ranks[cold])
    wm = S9.metrics_exact(ranks[~cold])
    return dict(
        val_mrr=met["mrr"], val_r1=met["recall_at_1"],
        val_r5=met["recall_at_5"], val_r10=met["recall_at_10"],
        val_cold_n=cm["n"], val_cold_mrr=cm["mrr"],
        val_cold_r1=cm["recall_at_1"], val_cold_r5=cm["recall_at_5"],
        val_cold_r10=cm["recall_at_10"],
        val_warm_mrr=wm["mrr"], val_warm_r1=wm["recall_at_1"],
        val_warm_r5=wm["recall_at_5"],
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--city", required=True, choices=["NYC", "TKY"])
    p.add_argument("--names", default="base,cw05,fgm02,cw05_fgm02")
    p.add_argument("--max-train", type=int, default=-1,
                   help="-1 = published budget (TKY 100000, NYC full)")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()

    torch.set_num_threads(max(1, args.threads))
    os.makedirs(os.path.join(OUT_DIR, "cache", "exp"), exist_ok=True)
    cold = _cold_mask(args.city)
    result_path = os.path.join(OUT_DIR,
                               f"exp_hybrid_robustness_{args.city}.csv")
    rows = (pd.read_csv(result_path).to_dict("records")
            if os.path.exists(result_path) else [])
    cfg = dict(S9.HYBRID_CFG)
    if args.epochs is not None:
        cfg["epochs"] = int(args.epochs)
    max_train = args.max_train
    if max_train == -1:
        max_train = 100000 if args.city == "TKY" else None

    for name in args.names.split(","):
        name = name.strip()
        if name not in CONFIGS:
            raise SystemExit(f"unknown config {name}; choose from {sorted(CONFIGS)}")
        conf = CONFIGS[name]
        alpha = float(conf["alpha"])
        fgm_eps = float(conf["fgm_eps"])
        cand_emb = bool(conf["cand_emb"])
        if fgm_eps > 0 and cand_emb:
            raise SystemExit("FGM + candidate-embedding is not implemented in this experiment")
        print(f"=== {args.city} {name}: alpha={alpha} fgm_eps={fgm_eps} "
              f"cand_emb={cand_emb} "
              f"max_train={max_train} ===", flush=True)
        model, hist = train_one(args.city, cfg, max_train, alpha, fgm_eps,
                                cand_emb, name)
        metrics = evaluate_val(args.city, model, cfg, cold)
        ckpt = os.path.join(OUT_DIR, "cache", "exp",
                            f"hybrid_{name}_{args.city}.pt")
        torch.save(dict(state_dict=model.state_dict(), config=cfg,
                        city=args.city, name=name, alpha=alpha,
                        fgm_eps=fgm_eps, cand_emb=cand_emb, history=hist), ckpt)
        with open(os.path.join(LOG_DIR,
                               f"exp_hybrid_{name}_{args.city}.json"),
                  "w", encoding="utf-8") as fh:
            json.dump(hist, fh, ensure_ascii=False, indent=2)
        row = dict(name=name, city=args.city, alpha=alpha, fgm_eps=fgm_eps,
                   cand_emb=cand_emb,
                   max_train=max_train, epochs=cfg["epochs"],
                   n_train_used=hist["n_train_used"],
                   wall_sec=hist["wall_sec_fit"], **metrics)
        rows = [r for r in rows
                if not (r.get("city") == args.city and r.get("name") == name)]
        rows.append(row)
        pd.DataFrame(rows).sort_values(["city", "name"]).to_csv(
            result_path, index=False)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
