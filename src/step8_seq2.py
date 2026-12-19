"""Step 8: sequence route 2 - GRU + cold-venue fallback fusion (member 2, R2).

R1 delivered a *pure* sequence route (the GRU of ``src/step7_gru.py``) and the
honest conclusion that it is **weaker than V1** on this frozen interface
(NYC val MRR 0.1747 vs V1 0.2380, TKY 0.2004 vs 0.2514).  R1 also showed that
a part of that gap is *structural*: the venues that never appear in the
training window receive **no gradient**, so their embedding rows stay at their
random initialisation and their score is decided by noise
(``outputs/gru_cold_counterfactual.csv``).

R2 answers the two remaining questions with a **second sequence route** that
does **not** retrain the GRU:

    score(c) = gru_score(c) + lambda * fb(c) * scope(c)

``fb`` is a hand-made fallback prior built from **three strictly causal
signals** and nothing else:

* ``pop(c)``     cumulative check-in count of ``c`` *strictly before* the
                 query day (the same cumulative day table V1 uses),
* ``spatial(c)`` exp(-haversine_km(loc(v0), loc(c)) / 1.5) where ``v0`` is the
                 last venue of the user's history,
* ``cat(c)``     1 when the candidate has the same venue category as ``v0``.

The time-of-day prior ``tbin`` is **deliberately not used** (its training
features are not strictly per-instant causal - see ``docs/LEAKAGE_CHECK.md``),
so this module never calls ``CityData.features()``.

``scope`` decides where the fallback is applied:

* ``"all"``       every candidate of the instance,
* ``"cold_only"`` only the candidates whose venue never appears in the
                  training window (the cold set of the R1 diagnostic).

``lambda`` and ``scope`` are chosen **on the val split only** (max val MRR,
ties -> the smaller lambda); the test split is scored once with the selected
pair and reported once.

``prediction_time`` is never read: the popularity is read at the *query* day,
the spatial and the category signal are static venue properties.

Sub-commands
------------
``fit``        select (lambda, scope) on val, write logs/seq2_config_<CITY>.json
``apply``      score val/test with the selected pair, write rank_SEQ2
``ablate``     fusion ablation table (val only) -> outputs/seq2_ablation.csv
``breakdown``  cold/warm ground-truth venue table with the fallback applied
``paired``     instance level SEQ2 vs V1 (and vs GRU) comparison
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poi_common import (LOG_DIR, OUT_DIR, PROC_DIR, haversine_km,  # noqa: E402
                        save_json)
import method_registry as MR  # noqa: E402
from method_registry import load_rank_frame  # noqa: E402
from step5_metrics import metrics_from_ranks  # noqa: E402
from step7_gru import (GRURanker, candidate_batch, code_hash,  # noqa: E402
                       compute_true_pos, config_hash, default_config,
                       load_candidates, load_city_split, ranks_from_scores,
                       venue_table)
from step4_methods import CityData  # noqa: E402

CITIES = ("NYC", "TKY")
METHOD_NAME = "SEQ2"
K_MAX = 300

#: the fusion grid - lambda x scope.  ``lambda = 0`` is the pure GRU.
LAMBDAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
SCOPES = ("all", "cold_only")

#: hand-set weights of the fallback prior (fixed, not tuned - documented in
#: docs/SEQUENCE_MODEL.md section 16).
W_SPATIAL = 1.0
W_CAT = 1.0
SPATIAL_TAU_KM = 1.5

SEQ2_DIR = os.path.join(OUT_DIR, "cache", "seq2")
GRU_DIR = os.path.join(OUT_DIR, "cache", "gru")

#: the optional R2-B variant: the same input and the same listwise objective as
#: the GRU, but a small self-attention encoder instead of the recurrence.
#: It is deliberately *small* (1 layer, d=64, 4 heads, no time-gap channel):
#: the point is a controlled "second pure sequence route", not a full
#: Transformer (see docs/SEQUENCE_MODEL.md section 15).
TRANSFORMER_CONFIG = dict(
    emb_dim=64,
    n_layers=1,
    nhead=4,
    ffn_dim=256,
    dropout=0.1,
    hist_len=30,
    use_time_gap=False,
    batch_size=256,
    lr=1e-3,
    epochs=4,
    seed=20261217,
)


# --------------------------------------------------------------------------- #
# fallback prior
# --------------------------------------------------------------------------- #
class FallbackPrior:
    """The three fallback signals of one city (pop / spatial / cat).

    The class is deliberately free of any reference to ``prediction_time``:

    * the popularity is read from the cumulative day table at the *query* day
      (``cum_day[d]`` only contains check-ins that happened **strictly before**
      day ``d``),
    * the spatial signal and the category signal are static properties of the
      venues.

    The instance is built from :class:`step4_methods.CityData` but only uses
    its ``lat`` / ``lon`` / ``cat`` / ``cum_day`` / ``day0`` / ``n_days``
    attributes - ``CityData.features()`` is **never** called because it also
    returns the ``tbin`` prior, which this route must not use.
    """

    def __init__(self, lat, lon, cat, cum_day, day0, n_days, cold_mask,
                 mu_pop=0.0, sd_pop=1.0, city=""):
        self.city = str(city)
        self.lat = np.asarray(lat, dtype=np.float64)
        self.lon = np.asarray(lon, dtype=np.float64)
        self.cat = np.asarray(cat, dtype=np.int64)
        self.cum_day = np.asarray(cum_day)
        self.day0 = int(day0)
        self.n_days = int(n_days)
        self.n_venues = int(self.lat.shape[0])
        self.cold_mask = np.asarray(cold_mask, dtype=bool)
        self.mu_pop = float(mu_pop)
        self.sd_pop = float(sd_pop) if float(sd_pop) > 0 else 1.0
        self._cum_flat = self.cum_day.reshape(-1)

    # -- construction ------------------------------------------------------ #
    @classmethod
    def from_city(cls, city: str, mu_pop=None, sd_pop=None) -> "FallbackPrior":
        cd = CityData(city)
        proc = pd.read_csv(os.path.join(PROC_DIR, f"processed_{city}.csv"),
                           usecols=["venue_index", "split_window"])
        train_venues = proc.loc[proc["split_window"] == "train",
                                "venue_index"].to_numpy(np.int64)
        # "cold" == the venue has *no* check-in at all inside the training
        # window - the same rule as the R1 cold / warm diagnostic.
        cold = np.ones(cd.V, dtype=bool)
        cold[train_venues] = False
        obj = cls(cd.lat, cd.lon, cd.cat, cd.cum_day, cd.day0, cd.n_days, cold,
                  0.0, 1.0, city=city)
        if mu_pop is None or sd_pop is None:
            mu_pop, sd_pop = train_pop_stats(obj)
        obj.mu_pop = float(mu_pop)
        obj.sd_pop = float(sd_pop) if float(sd_pop) > 0 else 1.0
        return obj

    # -- signals ----------------------------------------------------------- #
    def day_index(self, query_time) -> np.ndarray:
        """Index of the cumulative day table for a query timestamp."""
        q = np.asarray(query_time, dtype=np.int64)
        d = (q - self.day0) // 86400
        return np.clip(d, 0, self.n_days).astype(np.int64)

    def pop(self, day_idx: np.ndarray, cand: np.ndarray) -> np.ndarray:
        """Cumulative check-in count of every candidate at its query day."""
        idx = day_idx[:, None].astype(np.int64) * self.n_venues \
            + cand.astype(np.int64)
        return self._cum_flat[idx].astype(np.float64)

    def scores(self, day_idx: np.ndarray, cand: np.ndarray,
               last_venue: np.ndarray,
               has_hist: np.ndarray | None = None,
               pop_mode: str = "z") -> np.ndarray:
        """fb(c) = z_pop(c) + w_sp * spatial(c) + w_cat * cat(c).

        ``day_idx``  the query day of every instance (never the target time),
        ``cand``     the candidate venues (B, K),
        ``last_venue`` the last venue of the user's history (B,),
        ``pop_mode`` ``"z"`` is the frozen R2-A term (the popularity standardised
                     with the train-split statistics); ``"raw"`` keeps the
                     unstandardised ``log1p(pop)`` and is only used by the
                     exploratory ablation variant (see docs/SEQUENCE_MODEL.md).
        """
        pop = self.pop(day_idx, cand)
        if pop_mode == "z":
            z_pop = (np.log1p(pop) - self.mu_pop) / self.sd_pop
        elif pop_mode == "raw":
            z_pop = np.log1p(pop)
        else:
            raise ValueError(f"unknown pop_mode: {pop_mode!r}")

        if has_hist is None:
            has_hist = np.ones(len(cand), dtype=bool)
        last = np.asarray(last_venue, dtype=np.int64)
        ok_last = has_hist & np.isfinite(self.lat[last]) & np.isfinite(self.lon[last])
        ok_cand = np.isfinite(self.lat[cand]) & np.isfinite(self.lon[cand])
        dist = haversine_km(self.lat[last][:, None], self.lon[last][:, None],
                            self.lat[cand], self.lon[cand])
        dist = np.where(np.isfinite(dist), dist, np.inf)
        spatial = np.exp(-dist / SPATIAL_TAU_KM)
        spatial[~(ok_last[:, None] & ok_cand)] = 0.0

        same_cat = ((self.cat[cand] == self.cat[last][:, None])
                    & (self.cat[cand] >= 0))
        return z_pop + W_SPATIAL * spatial + W_CAT * same_cat.astype(np.float64)

    # -- description ------------------------------------------------------- #
    def describe(self) -> dict:
        return dict(
            city=self.city, n_venues=int(self.n_venues),
            n_cold_venues=int(self.cold_mask.sum()),
            day0=int(self.day0), n_days=int(self.n_days),
            mu_pop=round(self.mu_pop, 6), sd_pop=round(self.sd_pop, 6),
            w_spatial=W_SPATIAL, w_cat=W_CAT, spatial_tau_km=SPATIAL_TAU_KM,
            signals=["pop", "spatial", "cat"],
            uses_time_of_day_prior=False,
        )


def train_pop_stats(prior: FallbackPrior, chunk: int = 4096) -> tuple:
    """mu / sd of ``log1p(pop)`` over the **train split's** candidate venues.

    Only the train split is used, and only the venues that really appear in a
    candidate list, so the normalisation constants are a property of the
    training data alone.
    """
    pack = load_candidates(prior.city, "train")
    day = prior.day_index(pack["query_time"])
    n_inst = len(pack["lens"])
    total, total_sq, count = 0.0, 0.0, 0
    for j in range(0, n_inst, chunk):
        idx = np.arange(j, min(j + chunk, n_inst))
        rows, mask = candidate_batch(pack, idx)
        pop = prior.pop(day[idx], rows)
        vals = np.log1p(pop[mask])
        total += float(vals.sum())
        total_sq += float(np.square(vals).sum())
        count += int(vals.size)
    mean = total / max(count, 1)
    var = max(total_sq / max(count, 1) - mean * mean, 0.0)
    return float(mean), float(np.sqrt(var)) if var > 0 else 1.0


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _fmt_time(values) -> np.ndarray:
    return (pd.to_datetime(pd.Series(values), utc=True)
            .dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy())


def load_gru(city: str):
    """Load the R1 GRU checkpoint (weights are *not* retrained in R2)."""
    ckpt = os.path.join(GRU_DIR, f"{city}_model.pt")
    if not os.path.exists(ckpt):
        raise SystemExit(f"missing GRU checkpoint {ckpt} - run "
                         f"'python src/step7_gru.py fit {city}' first")
    blob = torch.load(ckpt, weights_only=False)
    cfg = blob["config"]
    model = GRURanker(venue_table(city)["n"], cfg["emb_dim"], cfg["hidden_dim"],
                      cfg["n_layers"], cfg["use_time_gap"],
                      bool(cfg.get("use_history", True)))
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, cfg, blob


def combo_list(lamdas=LAMBDAS, scopes=SCOPES) -> list:
    """The (lambda, scope) grid, ordered by ascending lambda then scope."""
    return [(float(lam), str(scope)) for lam in lamdas for scope in scopes]


def select_best(grid_rows: list) -> dict:
    """Pick (lambda, scope) on the **val** split only.

    The rule is: maximum val MRR; on a tie the *smaller* lambda wins (the grid
    is ordered by ascending lambda, so the first row of a tie is kept); on a
    tie inside one lambda the scope order ``all`` < ``cold_only`` applies.
    Any row that does not come from the val split is rejected.
    """
    best = None
    for row in grid_rows:
        if str(row.get("split", "")) != "val":
            raise ValueError("the fusion hyper-parameters must be selected on "
                             "the val split only")
        if best is None or float(row["val_mrr"]) > float(best["val_mrr"]) + 1e-12:
            best = row
    if best is None:
        raise ValueError("empty grid")
    return best


# --------------------------------------------------------------------------- #
# the optional R2-B variant: a small self-attention encoder
# --------------------------------------------------------------------------- #
class TransformerRanker(torch.nn.Module):
    """venue embedding -> self-attention encoder -> dot product scoring.

    The interface is the one of :class:`step7_gru.GRURanker`
    (``encode(venues, gaps, lengths)`` / ``score(h, cand)``), so the very same
    scoring, ranking and fusion code can be used for both routes.

    The encoder is **bidirectional** over the (padded) history and the state
    is read at the last *valid* position, which is the direct analogue of the
    GRU read-out: the representation of the query instance may use the whole
    history, never the future.
    """

    def __init__(self, n_venues: int, emb_dim: int = 64, n_layers: int = 1,
                 nhead: int = 4, ffn_dim: int = 256, dropout: float = 0.1,
                 use_time_gap: bool = False, n_gap_buckets: int = 16):
        super().__init__()
        self.venue_emb = torch.nn.Embedding(n_venues, emb_dim)
        self.gap_emb = torch.nn.Embedding(n_gap_buckets, emb_dim) if use_time_gap else None
        layer = torch.nn.TransformerEncoderLayer(
            d_model=emb_dim, nhead=nhead, dim_feedforward=ffn_dim,
            dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = torch.nn.TransformerEncoder(layer, num_layers=n_layers)
        # The read-out of a transformer encoder is LayerNorm normalised, so the
        # dot products with the venue embedding are ~sqrt(d) times larger than
        # the ones of the (tanh bounded) GRU state.  Without a scale the first
        # training loss is 15.0 instead of ~5.7 and the comparison would
        # measure the logit scale instead of the encoder.  The scalar is
        # learned, initialised at 1/sqrt(d).
        self.logit_scale = torch.nn.Parameter(
            torch.tensor(1.0 / float(emb_dim) ** 0.5))

    def encode(self, venues, gaps, lengths):
        emb = self.venue_emb(venues)
        if self.gap_emb is not None:
            emb = emb + self.gap_emb(gaps)
        L = venues.shape[1]
        pos = torch.arange(L, device=venues.device).unsqueeze(0)
        pad_mask = pos >= lengths.unsqueeze(1)          # True = ignore
        out = self.encoder(emb, src_key_padding_mask=pad_mask)
        idx = (lengths - 1).clamp(min=0)
        return out[torch.arange(out.shape[0], device=out.device), idx]

    def score(self, h, cand):
        B, K = cand.shape
        ce = self.venue_emb(cand.reshape(-1)).reshape(B, K, -1)
        return self.logit_scale * torch.einsum("bd,bkd->bk", h, ce)


def train_transformer(city: str, cfg: dict, max_train: int | None = None,
                      verbose: bool = True) -> tuple:
    """Train the R2-B encoder with the *same* listwise objective as the GRU.

    This mirrors ``step7_gru.train_model`` step by step (same seed, same
    instances, same dropped instances without a positive, same listwise
    softmax over the candidate set) - only the encoder differs.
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

    model = TransformerRanker(venue_table(city)["n"], cfg["emb_dim"],
                              cfg["n_layers"], cfg["nhead"], cfg["ffn_dim"],
                              cfg["dropout"], bool(cfg.get("use_time_gap", False)))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loss_fn = torch.nn.CrossEntropyLoss()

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
            cm, mask = candidate_batch(pack, idx)
            h = model.encode(v, g, ln)
            logits = model.score(h, torch.from_numpy(cm))
            logits = logits.masked_fill(~torch.from_numpy(mask), -1e9)
            target = torch.from_numpy(true_pos[idx])
            loss = loss_fn(logits, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            nb += 1
        entry = dict(epoch=epoch + 1, loss=round(total / max(1, nb), 6),
                     batches=nb, seconds=round(time.time() - t_ep, 1))
        loss_curve.append(entry)
        if verbose:
            print(f"[{city}/transformer] epoch {epoch + 1}/{cfg['epochs']} "
                  f"loss {entry['loss']:.4f} ({entry['seconds']}s, {nb} batches)",
                  flush=True)

    wall = time.time() - t0
    history = dict(city=city, model="transformer", loss_curve=loss_curve,
                   wall_sec_fit=round(wall, 1), n_train_instances=int(n),
                   n_train_used=int(len(usable)),
                   n_dropped_without_positive=n_dropped, sampling=sampling,
                   batch_size=bs, seed=cfg["seed"], config=dict(cfg))
    return model, history


def load_or_train_transformer(city: str, cfg: dict, retrain: bool = False,
                              max_train: int | None = None) -> tuple:
    """Load the cached R2-B checkpoint (or train it once)."""
    os.makedirs(SEQ2_DIR, exist_ok=True)
    ckpt = os.path.join(SEQ2_DIR, f"{city}_transformer.pt")
    if os.path.exists(ckpt) and not retrain:
        blob = torch.load(ckpt, weights_only=False)
        model = TransformerRanker(venue_table(city)["n"], blob["config"]["emb_dim"],
                                  blob["config"]["n_layers"], blob["config"]["nhead"],
                                  blob["config"]["ffn_dim"], blob["config"]["dropout"],
                                  bool(blob["config"].get("use_time_gap", False)))
        model.load_state_dict(blob["state_dict"])
        model.eval()
        return model, blob["history"], blob["config"]
    model, history = train_transformer(city, cfg, max_train=max_train)
    torch.save(dict(state_dict=model.state_dict(), config=dict(cfg),
                    history=history, city=city), ckpt)
    return model, history, dict(cfg)


def fuse_scores(gru_scores: np.ndarray, fb: np.ndarray, lam: float,
                scope: str, cold: np.ndarray | None = None,
                valid: np.ndarray | None = None) -> np.ndarray:
    """score(c) = gru_score(c) + lam * fb(c) * scope(c).

    ``scope`` is either ``"all"`` (every candidate of the instance) or
    ``"cold_only"`` (only the candidates whose venue never appears in the
    training window).  ``valid`` masks the padded candidates; they keep the
    ``-1e9`` sentinel of the R1 scorer.
    """
    scores = np.asarray(gru_scores, dtype=np.float64).copy()
    fb = np.asarray(fb, dtype=np.float64)
    if scope == "all":
        scores = scores + float(lam) * fb
    elif scope == "cold_only":
        if cold is None:
            raise ValueError("scope 'cold_only' needs the cold candidate mask")
        scores = scores + float(lam) * fb * cold
    else:
        raise ValueError(f"unknown scope: {scope!r}")
    if valid is not None:
        scores[~valid] = -1e9
    return scores


def evaluate_split(prior: FallbackPrior, city: str, split: str, model, cfg,
                   combos: list, batch: int = 1024, want_top10: bool = False,
                   pop_mode: str = "z") -> dict:
    """Rank the ground truth for every (lambda, scope) combo in one pass.

    The GRU scores and the fallback prior are computed once per batch and
    then fused for every combo, so the whole grid costs one forward pass.
    """
    data = load_city_split(city, split, cfg["hist_len"])
    pack = load_candidates(city, split)
    true_pos = compute_true_pos(pack)
    n = len(data["lengths"])
    if not np.array_equal(data["small"]["true_location"].to_numpy(np.int64),
                          pack["true"]):
        raise ValueError(f"{city}/{split}: split rows and candidate rows "
                         "are not aligned")
    day = prior.day_index(pack["query_time"])

    ranks = {c: np.zeros(n, dtype=np.int64) for c in combos}
    top10 = {c: [""] * n for c in combos} if want_top10 else None
    need_cold = any(scope == "cold_only" for _, scope in combos)

    model.eval()
    with torch.no_grad():
        for j in range(0, n, batch):
            idx = np.arange(j, min(j + batch, n))
            v = torch.from_numpy(data["venues"][idx])
            g = torch.from_numpy(data["gaps"][idx])
            ln = torch.from_numpy(data["lengths"][idx])
            cm, mask = candidate_batch(pack, idx)
            h = model.encode(v, g, ln)
            gru_scores = model.score(h, torch.from_numpy(cm)).numpy().astype(np.float64)
            gru_scores[~mask] = -1e9

            lengths = data["lengths"][idx]
            last = data["venues"][idx, np.maximum(lengths - 1, 0)]
            fb = prior.scores(day[idx], cm, last, lengths > 0, pop_mode=pop_mode)
            cold = prior.cold_mask[cm] if need_cold else None

            for combo in combos:
                lam, scope = combo
                scores = fuse_scores(gru_scores, fb, lam, scope,
                                     cold=cold, valid=mask)
                ranks[combo][idx] = ranks_from_scores(scores, true_pos[idx])
                if want_top10:
                    order = np.argsort(-scores, axis=1, kind="stable")[:, :10]
                    for k in range(len(idx)):
                        n_valid = int(pack["lens"][idx[k]])
                        top10[combo][idx[k]] = " ".join(
                            str(int(x)) for x in cm[k][order[k][:min(10, n_valid)]])

    return dict(ranks=ranks, top10=top10, data=data, pack=pack,
                true_pos=true_pos, day=day, n=n)


def merge_rank_into_main(city: str, split: str, ranks: np.ndarray,
                         method: str = METHOD_NAME, out_dir: str | None = None) -> str:
    """Add the ``rank_<method>`` column to the main rank table.

    Same contract as the R1 helper: the existing columns keep their values
    *and* their order, the new column is appended, and the alignment is
    checked against ``inst`` before anything is written.
    """
    out_dir = out_dir if out_dir is not None else OUT_DIR
    path = os.path.join(out_dir, f"v1_ranks_{city}_{split}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing - run step4_methods.py apply first")
    col = f"rank_{method}"
    df = pd.read_csv(path)
    orig_cols = list(df.columns)
    if len(df) != len(ranks):
        raise ValueError(f"{path}: {len(df)} rows but {len(ranks)} ranks")
    if "inst" not in df.columns:
        raise ValueError(f"{path}: no 'inst' column")
    if not np.array_equal(df["inst"].to_numpy(), np.arange(len(df), dtype=np.int64)):
        raise ValueError(f"{path}: 'inst' is not 0..n-1 in order")
    before = {c: df[c].to_numpy() for c in orig_cols if c != col}
    if col in orig_cols:
        df[col] = ranks
    else:
        orig_cols = orig_cols + [col]
        df[col] = ranks
    df = df[orig_cols]
    for c, old in before.items():
        if not np.array_equal(df[c].to_numpy(), old):
            raise ValueError(f"{path}: existing column {c} changed during the merge")
    df.to_csv(path, index=False)
    return path


# --------------------------------------------------------------------------- #
# sub-commands
# --------------------------------------------------------------------------- #
def _grid_rows(prior, city, split, model, cfg, combos, pop_mode="z",
               cold=None) -> tuple:
    """Score one split for the whole grid and return the metric rows."""
    out = evaluate_split(prior, city, split, model, cfg, combos,
                          pop_mode=pop_mode)
    if cold is None:
        cold = np.zeros(out["n"], dtype=bool)
    rows = [_metric_row(city, split, combo, out["ranks"][combo], cold)
            for combo in combos]
    return rows, out


def cmd_fit(args) -> int:
    """Select (lambda, scope) on val and persist the configuration."""
    city = args.city
    model, cfg, blob = load_gru(city)

    t0 = time.time()
    prior = FallbackPrior.from_city(city)
    t_stats = time.time() - t0

    combos = combo_list()
    t0 = time.time()
    grid, out = _grid_rows(prior, city, "val", model, cfg, combos)
    t_val = time.time() - t0
    # the cold bucket of the val split (the R1 "venue_cold" rule) - the grid
    # rows carry it so that the trade-off is visible in the config file
    cold = cold_truth_mask(city, out["pack"])
    for row in grid:
        combo = (row["lam"], row["scope"])
        cmet = metrics_from_ranks(out["ranks"][combo][cold])
        row["val_cold_n"] = cmet["n"]
        for k in (1, 5, 10):
            row[f"val_cold_recall@{k}"] = cmet[f"recall_at_{k}"]
        row["val_cold_mrr"] = cmet["mrr"]

    best = select_best(grid)
    config_record = dict(
        city=city, method=METHOD_NAME, route="gru + fallback fusion",
        selection_split="val",
        selection_rule="max val MRR; ties -> smaller lambda; then scope order "
                       "all < cold_only",
        fallback_signals=["pop", "spatial", "cat"],
        time_of_day_prior="not used by this route (the V1 'tbin' prior is "
                          "excluded on purpose)",
        selected=dict(lam=float(best["lam"]), scope=str(best["scope"]),
                      val_mrr=float(best["val_mrr"]),
                      val_recall_at_1=float(best["val_recall@1"]),
                      val_recall_at_5=float(best["val_recall@5"]),
                      val_recall_at_10=float(best["val_recall@10"])),
        grid=grid,
        lambdas=list(LAMBDAS), scopes=list(SCOPES),
        fallback=prior.describe(),
        gru_config_hash=blob.get("config_hash"),
        gru_config=cfg,
        code_hash=code_hash(),
        seq2_code_hash=_seq2_code_hash(),
        n_val_instances=int(out["n"]),
    )
    path = save_json(config_record, f"seq2_config_{city}.json")
    print(f"[{city}] selected lambda={best['lam']} scope={best['scope']} "
          f"(val MRR {best['val_mrr']}) -> {path}", flush=True)

    hist = dict(city=city, method=METHOD_NAME,
                wall_sec_train_stats=round(t_stats, 1),
                wall_sec_val_grid=round(t_val, 1),
                n_val_instances=int(out["n"]),
                n_cold_venues=int(prior.cold_mask.sum()),
                n_venues=int(prior.n_venues),
                mu_pop=round(prior.mu_pop, 6), sd_pop=round(prior.sd_pop, 6),
                sampling="full", config_hash=blob.get("config_hash"))
    save_json(hist, f"seq2_history_{city}.json")
    print(f"[{city}] grid on val took {t_val:.1f}s", flush=True)
    return 0


def cmd_apply(args) -> int:
    """Score val/test with the selected (lambda, scope) and write rank_SEQ2."""
    city = args.city
    cfg_path = os.path.join(LOG_DIR, f"seq2_config_{city}.json")
    if not os.path.exists(cfg_path):
        raise SystemExit(f"missing {cfg_path} - run "
                         f"'python src/step8_seq2.py fit {city}' first")
    conf = json.load(open(cfg_path, encoding="utf-8"))
    lam = float(conf["selected"]["lam"])
    scope = str(conf["selected"]["scope"])
    combo = (lam, scope)

    model, cfg, blob = load_gru(city)
    prior = FallbackPrior.from_city(city,
                                     conf["fallback"]["mu_pop"],
                                     conf["fallback"]["sd_pop"])
    venue_ids = venue_table(city)["ids"]
    inference = {}
    for split in args.splits:
        t0 = time.time()
        out = evaluate_split(prior, city, split, model, cfg, [combo],
                             want_top10=True)
        inference[split] = round(time.time() - t0, 1)
        ranks = out["ranks"][combo]
        small = out["data"]["small"]
        true_idx = out["pack"]["true"]
        df = pd.DataFrame(dict(
            city=city,
            inst=np.arange(len(ranks), dtype=np.int64),
            user_id=small["user_id"].to_numpy(),
            prediction_time=_fmt_time(small["prediction_time"]),
            query_time=_fmt_time(small["query_time"]),
            true_location=[str(venue_ids[t]) for t in true_idx],
            cand_size=out["pack"]["lens"].astype(np.int64),
            rank_SEQ2=ranks,
            top10_seq2=out["top10"][combo],
        ))
        side = os.path.join(OUT_DIR, f"v1_ranks_{METHOD_NAME.lower()}_{city}_{split}.csv")
        df.to_csv(side, index=False)
        print("saved", side, len(df), flush=True)
        merge_rank_into_main(city, split, ranks, method=METHOD_NAME)
        print("merged rank_SEQ2 into",
              os.path.join(OUT_DIR, f"v1_ranks_{city}_{split}.csv"), flush=True)

    hist_path = os.path.join(LOG_DIR, f"seq2_history_{city}.json")
    hist = json.load(open(hist_path, encoding="utf-8")) if os.path.exists(hist_path) else {}
    hist.setdefault("wall_sec_inference", {}).update(inference)
    hist["selected"] = dict(lam=lam, scope=scope)
    hist["wall_sec_total"] = round(float(hist.get("wall_sec_train_stats", 0))
                                   + float(hist.get("wall_sec_val_grid", 0))
                                   + sum(inference.values()), 1)
    save_json(hist, f"seq2_history_{city}.json")
    print(f"[{city}] inference timings {inference}", flush=True)
    return 0


def cold_truth_mask(city: str, pack: dict) -> np.ndarray:
    """True for the instances whose ground-truth venue never appears in the
    training window (the R1 ``venue_cold`` rule)."""
    proc = pd.read_csv(os.path.join(PROC_DIR, f"processed_{city}.csv"),
                       usecols=["venue_index", "split_window"])
    train_venues = set(proc.loc[proc["split_window"] == "train",
                                 "venue_index"].unique())
    return np.array([t not in train_venues for t in pack["true"]])


def _metric_row(city: str, split: str, combo, ranks: np.ndarray,
                cold: np.ndarray) -> dict:
    """Overall and cold-bucket metrics of one (lambda, scope) combo."""
    met = metrics_from_ranks(ranks)
    cmet = metrics_from_ranks(ranks[cold])
    return dict(city=city, split=split, lam=combo[0], scope=combo[1],
                n=met["n"], candidate_recall=met["candidate_recall"],
                **{f"val_recall@{k}": met[f"recall_at_{k}"] for k in (1, 5, 10)},
                val_mrr=met["mrr"],
                val_cold_n=cmet["n"],
                **{f"val_cold_recall@{k}": cmet[f"recall_at_{k}"] for k in (1, 5, 10)},
                val_cold_mrr=cmet["mrr"])


def cmd_ablate(args) -> int:
    """Fusion ablation table (val only) -> outputs/seq2_ablation.csv."""
    cities = args.city.split(",") if args.city else list(CITIES)
    path = os.path.join(OUT_DIR, "seq2_ablation.csv")
    rows = []
    if os.path.exists(path):
        rows = pd.read_csv(path).to_dict("records")

    r1_path = os.path.join(OUT_DIR, "gru_ablation.csv")
    r1 = pd.read_csv(r1_path) if os.path.exists(r1_path) else pd.DataFrame()

    for city in cities:
        model, cfg, blob = load_gru(city)
        prior = FallbackPrior.from_city(city)
        combos = combo_list()

        # the frozen R2-A grid (standardised popularity)
        t0 = time.time()
        out_z = evaluate_split(prior, city, "val", model, cfg, combos)
        wall = time.time() - t0
        cold = cold_truth_mask(city, out_z["pack"])
        grid = [_metric_row(city, "val", c, out_z["ranks"][c], cold) for c in combos]
        by_combo = {(r["lam"], r["scope"]): r for r in grid}

        # exploratory second grid: the popularity term is *not* standardised
        # (it stays >= 0), which is the only way a fallback can lift the cold
        # venues - the frozen R2-A term is negative for them by construction.
        # Val only, never used for the shipped method.
        t0 = time.time()
        out_raw = evaluate_split(prior, city, "val", model, cfg, combos,
                                 pop_mode="raw")
        wall_raw = time.time() - t0
        raw_grid = [_metric_row(city, "val", c, out_raw["ranks"][c], cold) for c in combos]

        best_all = select_best([r for r in grid if r["scope"] == "all"])
        best_cold = select_best([r for r in grid if r["scope"] == "cold_only"])
        selected = select_best(grid)
        # the exploratory variant is judged on the *cold bucket* (that is what
        # it is for); the whole lambda sweep is reported so that the trade-off
        # between the cold bucket and the overall metric stays visible
        raw_cold_rows = [r for r in raw_grid if r["scope"] == "cold_only"]

        variants = [
            ("fusion_lam0", (0.0, "all"), "fusion",
             "lambda=0 -> identical to the pure GRU (no retraining)"),
            ("fusion_scope_all", (float(best_all["lam"]), "all"), "fusion",
             "best lambda of the 'all' scope (max val MRR)"),
            ("fusion_scope_cold_only", (float(best_cold["lam"]), "cold_only"),
             "fusion", "best lambda of the 'cold_only' scope (max val MRR)"),
            ("fusion_selected", (float(selected["lam"]), str(selected["scope"])),
             "fusion", "the pair selected on val (used for the test split)"),
        ]
        new_rows = []
        # the R1 baseline is quoted, not recomputed (it is a *training* result)
        if len(r1):
            base = r1[(r1["city"] == city) & (r1["variant"] == "base")]
            if len(base):
                b = base.iloc[0]
                cold_row = by_combo[(0.0, "all")]
                new_rows.append(dict(
                    city=city, variant="gru_base", route="gru", lam=0.0,
                    scope="none", emb_dim=int(b["emb_dim"]),
                    n_layers=int(b["n_layers"]), hist_len=int(b["hist_len"]),
                    n_train_used=int(b["n_train_used"]), n_epochs=int(b["n_epochs"]),
                    wall_sec=float(b["wall_sec"]),
                    **{f"val_recall@{k}": float(b[f"val_recall@{k}"])
                       for k in (1, 5, 10)},
                    val_mrr=float(b["val_mrr"]),
                    val_cold_n=int(cold_row["val_cold_n"]),
                    **{f"val_cold_recall@{k}": float(cold_row[f"val_cold_recall@{k}"])
                       for k in (1, 5, 10)},
                    val_cold_mrr=float(cold_row["val_cold_mrr"]),
                    note="R1 baseline (outputs/gru_ablation.csv, training time); "
                         "the cold columns are recomputed here (identical ranks)"))

        # the fusion retrains nothing: the training size of the frozen GRU is
        # quoted so that the column keeps the meaning of the R1 table
        n_train_used = r1_n_train_used(r1, city)
        for name, combo, route, note in variants:
            row = by_combo[(float(combo[0]), str(combo[1]))]
            new_rows.append(dict(
                city=city, variant=name, route=route, lam=float(combo[0]),
                scope=str(combo[1]), emb_dim=int(cfg["emb_dim"]),
                n_layers=int(cfg["n_layers"]), hist_len=int(cfg["hist_len"]),
                n_train_used=n_train_used,
                n_epochs=int(cfg["epochs"]), wall_sec=round(wall, 1),
                **{f"val_recall@{k}": float(row[f"val_recall@{k}"])
                   for k in (1, 5, 10)},
                val_mrr=float(row["val_mrr"]),
                val_cold_n=int(row["val_cold_n"]),
                **{f"val_cold_recall@{k}": float(row[f"val_cold_recall@{k}"])
                   for k in (1, 5, 10)},
                val_cold_mrr=float(row["val_cold_mrr"]),
                note=note))
        # the exploratory cold prior (val only, never shipped): the whole
        # lambda sweep is reported because the variant trades the overall
        # metric against the cold bucket
        for raw_row in raw_cold_rows:
            if float(raw_row["lam"]) not in (0.5, 1.0, 2.0, 4.0):
                continue
            new_rows.append(dict(
                city=city,
                variant=f"fallback_cold_prior_lam{raw_row['lam']:g}",
                route="fusion+", lam=float(raw_row["lam"]), scope="cold_only",
                emb_dim=int(cfg["emb_dim"]), n_layers=int(cfg["n_layers"]),
                hist_len=int(cfg["hist_len"]), n_train_used=n_train_used,
                n_epochs=int(cfg["epochs"]), wall_sec=round(wall_raw, 1),
                **{f"val_recall@{k}": float(raw_row[f"val_recall@{k}"])
                   for k in (1, 5, 10)},
                val_mrr=float(raw_row["val_mrr"]),
                val_cold_n=int(raw_row["val_cold_n"]),
                **{f"val_cold_recall@{k}": float(raw_row[f"val_cold_recall@{k}"])
                   for k in (1, 5, 10)},
                val_cold_mrr=float(raw_row["val_cold_mrr"]),
                note="exploratory (val only, NOT shipped): the popularity term "
                     "is not standardised, so the fallback is non-negative and "
                     "can lift the cold venues; the price is paid on the "
                     "overall metric"))

        # the optional R2-B route: the same input, the same listwise objective,
        # a self-attention encoder instead of the recurrence.  It is a *pure*
        # sequence model (no fallback, no manual features).
        if not args.no_transformer:
            t_cfg = dict(TRANSFORMER_CONFIG)
            t_model, t_hist, t_cfg = load_or_train_transformer(
                city, t_cfg,
                retrain=bool(getattr(args, "retrain_transformer", False)))
            t_out = evaluate_split(prior, city, "val", t_model, t_cfg,
                                   [(0.0, "all")])
            t_row = _metric_row(city, "val", (0.0, "all"),
                                 t_out["ranks"][(0.0, "all")], cold)
            new_rows.append(dict(
                city=city, variant="transformer", route="transformer", lam=0.0,
                scope="none", emb_dim=int(t_cfg["emb_dim"]),
                n_layers=int(t_cfg["n_layers"]), hist_len=int(t_cfg["hist_len"]),
                n_train_used=int(t_hist["n_train_used"]),
                n_epochs=int(t_cfg["epochs"]),
                wall_sec=float(t_hist["wall_sec_fit"]),
                **{f"val_recall@{k}": float(t_row[f"val_recall@{k}"])
                   for k in (1, 5, 10)},
                val_mrr=float(t_row["val_mrr"]),
                val_cold_n=int(t_row["val_cold_n"]),
                **{f"val_cold_recall@{k}": float(t_row[f"val_cold_recall@{k}"])
                   for k in (1, 5, 10)},
                val_cold_mrr=float(t_row["val_cold_mrr"]),
                note="R2-B: 1-layer self-attention encoder, d=64, 4 heads, "
                     "same input and listwise objective as the GRU "
                     "(val only, shipped only if it beats the GRU base)"))

        rows = [r for r in rows
                if not (r.get("city") == city
                        and r.get("variant") in {n for n, _, _, _ in variants}
                        | {"gru_base", "transformer", "fallback_cold_prior"}
                        | {f"fallback_cold_prior_lam{x:g}"
                           for x in (0.5, 1.0, 2.0, 4.0)})]
        rows.extend(new_rows)
        cols = ["city", "variant", "route", "lam", "scope", "emb_dim", "n_layers",
                "hist_len", "n_train_used", "n_epochs", "wall_sec",
                "val_recall@1", "val_recall@5", "val_recall@10", "val_mrr",
                "val_cold_n", "val_cold_recall@1", "val_cold_recall@5",
                "val_cold_recall@10", "val_cold_mrr", "note"]
        out_df = pd.DataFrame(rows)
        for c in cols:
            if c not in out_df.columns:
                out_df[c] = None
        out_df = out_df[cols]
        out_df.to_csv(path, index=False)
        for row in new_rows:
            print(f"[{city}] {row['variant']}: lam={row['lam']} scope={row['scope']} "
                  f"R@1={row['val_recall@1']} MRR={row['val_mrr']} "
                  f"cold MRR={row['val_cold_mrr']}", flush=True)
    print("saved", path, flush=True)
    return 0


def r1_n_train_used(r1: pd.DataFrame, city: str) -> int:
    if len(r1):
        base = r1[(r1["city"] == city) & (r1["variant"] == "base")]
        if len(base):
            return int(base.iloc[0]["n_train_used"])
    return 0


def breakdown_rows_for(city: str, split: str, frame, pack, train_venues: set,
                       methods) -> list:
    """Cold / warm ground-truth venue rows of one (city, split).

    ``venue_cold`` = the ground truth venue has *no* check-in at all inside the
    training window - the same rule as the R1 diagnostic.
    """
    rows = []
    inst = frame["inst"].to_numpy(np.int64)
    true = pack["true"][inst]
    hit = compute_true_pos(pack)[inst] >= 0
    cold = np.array([t not in train_venues for t in true])
    for group, sel in (("venue_cold", cold), ("venue_warm", ~cold)):
        n = int(sel.sum())
        n_hit = int((sel & hit).sum())
        for method in methods:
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
    return rows


def _cold_breakdown_rows(cities, methods) -> list:
    """Cold / warm ground-truth venue table (same logic as the R1 table)."""
    rows = []
    for city in cities:
        proc = pd.read_csv(os.path.join(PROC_DIR, f"processed_{city}.csv"),
                           usecols=["venue_index", "split_window"])
        train_venues = set(proc.loc[proc["split_window"] == "train",
                                     "venue_index"].unique())
        for split in ("val", "test"):
            frame = load_rank_frame(city, split)
            pack = load_candidates(city, split)
            rows.extend(breakdown_rows_for(city, split, frame, pack,
                                           train_venues, methods))
    return rows


def cmd_fit_transformer(args) -> int:
    """Train (once) the R2-B self-attention encoder and record its history."""
    city = args.city
    cfg = dict(TRANSFORMER_CONFIG)
    model, history, cfg = load_or_train_transformer(
        city, cfg, retrain=bool(getattr(args, "retrain_transformer", False)),
        max_train=getattr(args, "max_train", None))
    record = dict(city=city, method="TRANSFORMER",
                  route="pure sequence (self-attention encoder)", config=cfg,
                  n_train_instances=history["n_train_instances"],
                  n_train_used=history["n_train_used"],
                  n_dropped_without_positive=history["n_dropped_without_positive"],
                  sampling=history["sampling"], epochs=cfg["epochs"],
                  wall_sec_fit=history["wall_sec_fit"],
                  loss_curve=history["loss_curve"],
                  checkpoint=os.path.join(SEQ2_DIR, f"{city}_transformer.pt"))
    path = save_json(record, f"seq2_transformer_history_{city}.json")
    print(f"[{city}] transformer ready (fit {history['wall_sec_fit']}s) -> {path}",
          flush=True)
    return 0


def cmd_apply_transformer(args) -> int:
    """Score val/test with the R2-B encoder and write rank_TRANSFORMER."""
    city = args.city
    cfg = dict(TRANSFORMER_CONFIG)
    model, history, cfg = load_or_train_transformer(city, cfg)
    venue_ids = venue_table(city)["ids"]
    inference = {}
    for split in args.splits:
        t0 = time.time()
        out = evaluate_split(FallbackPrior.from_city(city), city, split, model,
                             cfg, [(0.0, "all")], want_top10=True)
        inference[split] = round(time.time() - t0, 1)
        ranks = out["ranks"][(0.0, "all")]
        small = out["data"]["small"]
        true_idx = out["pack"]["true"]
        df = pd.DataFrame(dict(
            city=city,
            inst=np.arange(len(ranks), dtype=np.int64),
            user_id=small["user_id"].to_numpy(),
            prediction_time=_fmt_time(small["prediction_time"]),
            query_time=_fmt_time(small["query_time"]),
            true_location=[str(venue_ids[t]) for t in true_idx],
            cand_size=out["pack"]["lens"].astype(np.int64),
            rank_TRANSFORMER=ranks,
            top10_transformer=out["top10"][(0.0, "all")],
        ))
        side = os.path.join(OUT_DIR, f"v1_ranks_transformer_{city}_{split}.csv")
        df.to_csv(side, index=False)
        print("saved", side, len(df), flush=True)
        merge_rank_into_main(city, split, ranks, method="TRANSFORMER")
        print("merged rank_TRANSFORMER into",
              os.path.join(OUT_DIR, f"v1_ranks_{city}_{split}.csv"), flush=True)
    hist_path = os.path.join(LOG_DIR, f"seq2_transformer_history_{city}.json")
    if os.path.exists(hist_path):
        hist = json.load(open(hist_path, encoding="utf-8"))
        hist.setdefault("wall_sec_inference", {}).update(inference)
        save_json(hist, f"seq2_transformer_history_{city}.json")
    print(f"[{city}] transformer inference timings {inference}", flush=True)
    return 0


def cmd_breakdown(args) -> int:
    """Cold / warm ground-truth venue table **with** the fallback applied.

    Two files are written:

    * ``outputs/cold_venue_breakdown_with_fallback.csv`` - the new table, it
      contains every registered method (POP ... V1, GRU, SEQ2) so that the
      "before the fallback (GRU) vs after the fallback (SEQ2)" difference can
      be read off directly on the cold bucket;
    * ``outputs/cold_venue_breakdown.csv`` - the frozen R1 table, regenerated
      with the *R1 method set only* (base methods + GRU) so that it stays byte
      identical to the R1 delivery (``step7_gru.py breakdown`` would now append
      the methods registered later, because the registry grew).
    """
    cities = args.city.split(",") if args.city else list(CITIES)
    # the frozen R1 table only contains the R1 methods (base + GRU); every
    # method registered later (SEQ2, TRANSFORMER) would change it.
    r1_methods = list(MR.BASE_METHODS) + ["GRU"]

    rows = _cold_breakdown_rows(cities, MR.METHODS)
    out = os.path.join(OUT_DIR, "cold_venue_breakdown_with_fallback.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("saved", out, len(rows), flush=True)

    r1_rows = _cold_breakdown_rows(cities, r1_methods)
    r1_out = os.path.join(OUT_DIR, "cold_venue_breakdown.csv")
    pd.DataFrame(r1_rows).to_csv(r1_out, index=False)
    print("saved (frozen R1 method set)", r1_out, len(r1_rows), flush=True)
    return 0


def cmd_paired(args) -> int:
    """Instance level paired comparison: SEQ2 vs V1 (and vs GRU)."""
    cities = args.city.split(",") if args.city else list(CITIES)
    rows = []
    for city in cities:
        for split in ("val", "test"):
            df = pd.read_csv(os.path.join(OUT_DIR, f"v1_ranks_{city}_{split}.csv"))
            v1 = df["rank_V1"].to_numpy()
            seq2 = df[f"rank_{METHOD_NAME}"].to_numpy()
            gru = df["rank_GRU"].to_numpy()
            tr = df["rank_TRANSFORMER"].to_numpy() if "rank_TRANSFORMER" in df else None
            both = (v1 > 0) & (seq2 > 0)
            bg = (gru > 0) & (seq2 > 0)
            row = dict(
                city=city, split=split, n=int(len(v1)),
                both_hit=int(both.sum()),
                seq2_better=int((seq2[both] < v1[both]).sum()),
                v1_better=int((v1[both] < seq2[both]).sum()),
                tie=int((v1[both] == seq2[both]).sum()),
                seq2_rank0=int((seq2 == 0).sum()),
                v1_rank0=int((v1 == 0).sum()),
                # the same comparison against the R1 GRU (extra columns)
                both_hit_vs_gru=int(bg.sum()),
                seq2_better_vs_gru=int((seq2[bg] < gru[bg]).sum()),
                gru_better_vs_gru=int((gru[bg] < seq2[bg]).sum()),
                tie_vs_gru=int((gru[bg] == seq2[bg]).sum()),
                gru_rank0=int((gru == 0).sum()))
            if tr is not None:
                bt = (tr > 0) & (v1 > 0)
                row.update(
                    both_hit_vs_transformer=int(bt.sum()),
                    transformer_better_vs_v1=int((tr[bt] < v1[bt]).sum()),
                    v1_better_vs_transformer=int((v1[bt] < tr[bt]).sum()),
                    tie_vs_transformer=int((v1[bt] == tr[bt]).sum()),
                    transformer_rank0=int((tr == 0).sum()))
            rows.append(row)
    out = os.path.join(OUT_DIR, "seq2_paired_comparison.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("saved", out, len(rows), flush=True)
    return 0


def _seq2_code_hash() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fit", help="select (lambda, scope) on the val split")
    f.add_argument("city")
    f.set_defaults(func=cmd_fit)

    a = sub.add_parser("apply", help="score val/test and write rank_SEQ2")
    a.add_argument("city")
    a.add_argument("splits", nargs="?", default="val,test")
    a.set_defaults(func=cmd_apply)

    ab = sub.add_parser("ablate", help="fusion ablation table (val only)")
    ab.add_argument("--city", default="")
    ab.add_argument("--no-transformer", dest="no_transformer", action="store_true",
                    help="skip the optional R2-B self-attention variant")
    ab.add_argument("--retrain-transformer", dest="retrain_transformer",
                    action="store_true", help="retrain the R2-B variant")
    ab.set_defaults(func=cmd_ablate)

    br = sub.add_parser("breakdown", help="cold/warm ground-truth venue table")
    br.add_argument("--city", default="")
    br.set_defaults(func=cmd_breakdown)

    pr = sub.add_parser("paired", help="instance level SEQ2 vs V1 comparison")
    pr.add_argument("--city", default="")
    pr.set_defaults(func=cmd_paired)

    ft = sub.add_parser("fit-transformer",
                        help="train the R2-B self-attention encoder (once)")
    ft.add_argument("city")
    ft.add_argument("--max-train", dest="max_train", type=int)
    ft.add_argument("--retrain-transformer", dest="retrain_transformer",
                    action="store_true")
    ft.set_defaults(func=cmd_fit_transformer)

    at = sub.add_parser("apply-transformer",
                        help="score val/test and write rank_TRANSFORMER")
    at.add_argument("city")
    at.add_argument("splits", nargs="?", default="val,test")
    at.set_defaults(func=cmd_apply_transformer)

    args = p.parse_args(argv)
    if args.cmd in ("apply", "apply-transformer"):
        args.splits = tuple(s for s in str(args.splits).split(",") if s)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
