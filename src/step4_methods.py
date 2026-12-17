"""Step 4: baselines + our model V1 (hybrid: LR ranker + rank fusion with TF).

Method definitions
------------------
POP  global popularity  : rank by cumulative check-in count of the venue up to t
FREQ personal frequency : rank by how often the user visited the venue before t
REC  recency            : rank by exp(-Delta_hours / 72)
TF   temporal-frequency : rank by freq * (0.5 + 3h-bin match)      (strong baseline)
LR   logistic ranker    : pointwise LR over 11 features (learned on train split)
V1   = RRF(LR, TF)      : rank fusion, fusion weight tuned on the val split

All methods score the *same* 300-candidate set (step 3), so differences are ranking
quality, not candidate recall.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poi_common import (PROC_DIR, SPLIT_DIR, OUT_DIR, LOG_DIR, N_BINS,  # noqa: E402
                        epoch_s, local_week_bins, save_json)

DAY = 86400
TAU_REC_H = 72.0
TAU_SP_KM = 1.5
TA_SP_DEFAULT = 5.0
FEATS = ["freq", "rec", "trans", "spatial", "pop", "time", "cat",
         "share", "top1", "hg", "tbin"]
BLEND_W = 1.0                          # final value selected on val (v1.0 grid)
RRF_K = 60.0


# --------------------------------------------------------------------------- #
# data access
# --------------------------------------------------------------------------- #
def load_split(city: str, split: str):
    z = np.load(os.path.join(OUT_DIR, "candidates", f"{city}_{split}.npz"))
    sp = pd.read_csv(os.path.join(SPLIT_DIR, f"{city}_{split}.csv"),
                     parse_dates=["query_time", "prediction_time"]).sort_values(
        ["user_id", "prediction_time"]).reset_index(drop=True)
    assert np.array_equal(z["true"], sp["true_location"].to_numpy(np.int32))
    assert np.array_equal(z["query_time"], epoch_s(sp["query_time"]))
    assert np.array_equal(z["time"], epoch_s(sp["prediction_time"]))
    return z, sp


class CityData:
    def __init__(self, city: str):
        self.city = city
        ven = pd.read_csv(os.path.join(PROC_DIR, f"venues_{city}.csv")).sort_values("venue_index")
        self.venue_id = ven["venue_id"].to_numpy(dtype=object)
        self.lat = ven["lat"].to_numpy(np.float64)
        self.lon = ven["lon"].to_numpy(np.float64)
        self.V = len(ven)
        proc = pd.read_csv(os.path.join(PROC_DIR, f"processed_{city}.csv"),
                           parse_dates=["timestamp"])
        proc["ts"] = epoch_s(proc["timestamp"])
        proc = proc.sort_values(["user_id", "ts", "venue_index"]).reset_index(drop=True)
        cat = pd.Categorical(proc.groupby("venue_index")["category_name"].first()
                             .reindex(range(self.V)).astype(str))
        self.cat = cat.codes.astype(np.int16)

        ts_all = proc["ts"].to_numpy()
        v_all = proc["venue_index"].to_numpy(np.int64)
        self.first_ts = np.full(self.V, 2**62, np.int64)
        np.minimum.at(self.first_ts, v_all, ts_all)
        self.day0 = int(ts_all.min())
        self.n_days = int((ts_all.max() - self.day0) // DAY) + 1

        order = np.argsort(ts_all, kind="stable")
        dday = ((ts_all[order] - self.day0) // DAY).astype(np.int64)
        vord = v_all[order]
        cum = np.zeros(self.V, np.int64)
        self.cum_day = np.zeros((self.n_days + 1, self.V), np.int32)
        cur = 0
        for day in range(self.n_days + 1):
            while cur < len(order) and dday[cur] < day:  # strictly earlier days: no same-day future
                cum[vord[cur]] += 1
                cur += 1
            self.cum_day[day] = cum

        # venue x local week-bin prior, estimated on the train window only.
        # The split label is the authoritative source; build_stats is only a
        # fallback for older processed snapshots that lack split_window.
        if "split_window" in proc.columns:
            val_ts = proc.loc[proc["split_window"] == "val", "ts"]
            train_ts = proc.loc[proc["split_window"] == "train", "ts"]
            if len(val_ts):
                self.train_end_s = int(val_ts.min())
            elif len(train_ts):
                self.train_end_s = int(train_ts.max()) + 1
            else:
                self.train_end_s = int(proc["ts"].min()) + 1
        else:
            st = json.load(open(os.path.join(LOG_DIR, f"build_stats_{city}.json"),
                                encoding="utf-8"))
            self.train_end_s = int(pd.Timestamp(st["train_end"]).timestamp())
        tr = proc[proc["ts"] < self.train_end_s]
        b = self.bins_array(tr["ts"].to_numpy())
        self.vb = np.zeros((self.V, N_BINS), np.float32)
        np.add.at(self.vb, (tr["venue_index"].to_numpy(np.int64), b), 1.0)
        self.vb_tot = self.vb.sum(1, keepdims=True)
        self.gb = np.bincount(b, minlength=N_BINS).astype(np.float64) + 1.0
        self.gb /= self.gb.sum()

        proc["local_bin"] = self.bins_array(proc["ts"].to_numpy())
        self.user_hist = {
            int(u): (g["venue_index"].to_numpy(np.int64),
                     g["ts"].to_numpy(np.int64),
                     g["local_bin"].to_numpy(np.int64))
            for u, g in proc.groupby("user_id", sort=False)
        }

    def bins_array(self, ts) -> np.ndarray:
        """3-hour bin inside the local week (0..55), city timezone aware."""
        return local_week_bins(ts, self.city)

    def bins(self, t: int) -> int:
        return int(self.bins_array(np.array([t]))[0])

    # ------------------------------------------------------------------ #
    def features(self, cand, cnt, last_ts, trans, bin_cnt, u_bin, last, t,
                 tot_cnt, qbin):
        n = len(cand)
        cand_i = np.asarray(cand, dtype=np.int64)
        lat, lon = self.lat, self.lon
        if last >= 0:
            d = 2 * 6371.0088 * np.arcsin(np.sqrt(
                np.sin(np.radians(lat[cand_i] - lat[last]) / 2) ** 2 +
                np.cos(np.radians(lat[last])) * np.cos(np.radians(lat[cand_i])) *
                np.sin(np.radians(lon[cand_i] - lon[last]) / 2) ** 2))
        else:
            d = np.full(n, TA_SP_DEFAULT)
        pop = self.cum_day[min(int((t - self.day0) // DAY), self.n_days)][cand_i].astype(np.float32)
        b = int(qbin)
        get_cnt = cnt.get
        kk = np.fromiter((get_cnt(int(c), 0) for c in cand_i), np.float32, n)
        get_lt = last_ts.get
        lts = np.fromiter((get_lt(int(c), 0) for c in cand_i), np.int64, n)
        get_bin = bin_cnt.get
        bc = np.fromiter((get_bin((int(c), b), 0) for c in cand_i), np.float32, n)
        f = np.zeros((n, len(FEATS)), dtype=np.float32)
        f[:, 0] = np.log1p(kk)
        f[:, 1] = np.where(lts > 0, np.exp(-(t - lts) / 3600.0 / TAU_REC_H), 0.0)
        f[:, 3] = np.exp(-d / TAU_SP_KM)
        f[:, 4] = np.log1p(pop)
        f[:, 5] = (bc + 0.1) / (u_bin.get(b, 0) + 1.0)
        if last >= 0:
            f[:, 6] = ((self.cat[cand_i] == self.cat[last]) & (self.cat[cand_i] >= 0)).astype(np.float32)
            get_tr = trans.get
            tr = np.fromiter((get_tr((last, int(c)), 0) for c in cand_i), np.float32, n)
            f[:, 2] = np.log1p(tr) - np.log1p(max(1, get_cnt(last, 0)))
        maxk = max(cnt.values()) if cnt else 1
        f[:, 7] = kk / max(1, tot_cnt)
        f[:, 8] = ((kk >= maxk) & (kk > 0)).astype(np.float32)
        f[:, 9] = np.where(lts > 0, np.log1p((t - lts) / 3600.0), 0.0)
        pv = (self.vb[cand_i, b] + 0.5) / (self.vb_tot[cand_i, 0] + 28.0)
        f[:, 10] = np.log(pv / self.gb[b] + 1e-6)
        return f


# --------------------------------------------------------------------------- #
# instance iteration with the leak-free per-user state
# --------------------------------------------------------------------------- #
def iter_instances(city: str, split: str, cd=None):
    if cd is None:
        cd = CityData(city)
    z, _ = load_split(city, split)
    cand_flat, ptr = z["cand"], z["ptr"]
    users, query_times, trues = z["user"], z["query_time"], z["true"]
    query_bins = cd.bins_array(query_times)

    bounds, start = {}, 0
    for j in range(1, len(users) + 1):
        if j == len(users) or users[j] != users[start]:
            bounds[int(users[start])] = (start, j)
            start = j

    for uid, (lo, hi) in bounds.items():
        hist, hts, hbins = cd.user_hist[int(uid)]
        cnt, last_ts, trans, bin_cnt, u_bin = {}, {}, {}, {}, {}
        prev = -1
        hp = 0
        for i in range(lo, hi):
            t = int(query_times[i])
            # Query time is the last observed check-in; include it in state.
            while hp < len(hts) and hts[hp] <= t:
                v = int(hist[hp])
                cnt[v] = cnt.get(v, 0) + 1
                if prev >= 0:
                    trans[(prev, v)] = trans.get((prev, v), 0) + 1
                b = int(hbins[hp])
                bin_cnt[(v, b)] = bin_cnt.get((v, b), 0) + 1
                u_bin[b] = u_bin.get(b, 0) + 1
                last_ts[v] = int(hts[hp])
                prev = v
                hp += 1
            cand = cand_flat[ptr[i]:ptr[i + 1]].astype(np.int64)
            state = (cnt, last_ts, trans, bin_cnt, u_bin, prev, t, hp, int(query_bins[i]))
            yield i, t, int(trues[i]), cand, state, cd


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
def _rank_of_true(scores: np.ndarray, true_pos: int) -> int:
    s = scores[true_pos]
    return int(1 + (scores > s).sum())


def _train_lr(X: np.ndarray, y: np.ndarray, epochs: int, seed: int, bs: int = 8192):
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
            pr = 1 / (1 + np.exp(-(xb @ w + b)))
            g = pr - yb
            w -= lr * (xb.T @ g / len(s) + 1e-4 * w)
            b -= lr * g.mean()
        pr = 1 / (1 + np.exp(-(Xn @ w + b)))
        loss = float(-(y * np.log(pr + 1e-9) + (1 - y) * np.log(1 - pr + 1e-9)).mean())
        print(f"    epoch {ep + 1} loss {loss:.4f}", flush=True)
    return w, float(b), mu, sd


def fit(city: str, sample: int = 20000, epochs: int = 8, seed: int = 0,
        hard_k: int = 50) -> dict:
    """Two-stage pointwise LR: stage 1 on all 300 candidates, stage 2 on hard top-k."""
    rng = np.random.default_rng(seed)
    cd = CityData(city)
    z = np.load(os.path.join(OUT_DIR, "candidates", f"{city}_train.npz"))
    n_inst = len(z["true"])
    chosen = set(rng.choice(n_inst, size=min(sample, n_inst), replace=False).tolist())
    Fs, ys, trues = [], [], []
    for i, t, true, cand, state, cd in iter_instances(city, "train", cd):
        if i not in chosen:
            continue
        cnt, last_ts, trans, bin_cnt, u_bin, last, _, _, qbin = state
        Fs.append(cd.features(cand, cnt, last_ts, trans, bin_cnt, u_bin, last, t,
                              sum(cnt.values()), qbin))
        ys.append((cand == true).astype(np.float32))
        trues.append(int(np.flatnonzero(cand == true)[0]) if np.any(cand == true) else -1)
    X1 = np.concatenate(Fs)
    y1 = np.concatenate(ys)
    print(f"[{city}] stage1 rows {len(X1)} pos {y1.mean():.4f}", flush=True)
    w, b, mu, sd = _train_lr(X1, y1, epochs, seed)
    res = dict(feats=FEATS, stage=1, w=w.tolist(), b=b, mu=mu.tolist(), sd=sd.tolist(),
               city=city, rows=int(len(X1)))
    acc1 = np.mean([int(np.argmax(((Fs[j] - mu) / sd) @ w) == trues[j])
                    for j in range(len(Fs)) if trues[j] >= 0])
    print(f"[{city}] stage1 top1-on-sample {acc1:.4f}", flush=True)

    # ---- stage 2: keep true + top-hard_k by stage-1 score, retrain ----
    if hard_k:
        X2, y2 = [], []
        for f, tr in zip(Fs, trues):
            if tr < 0:
                continue
            # Stage-1 scores must use the same standardization as the model.
            # Using raw f @ w silently changes the hard-negative sample.
            sc = ((f - mu) / sd) @ w
            keep = np.argsort(-sc, kind="stable")[:hard_k]
            if tr not in keep:
                keep = np.append(keep, tr)
            X2.append(f[keep])
            yy = np.zeros(len(keep), np.float32)
            yy[np.flatnonzero(keep == tr)[0]] = 1.0
            y2.append(yy)
        X2 = np.concatenate(X2)
        y2 = np.concatenate(y2)
        print(f"[{city}] stage2 rows {len(X2)} pos {y2.mean():.4f}", flush=True)
        w2, b2, mu2, sd2 = _train_lr(X2, y2, epochs, seed + 1)
        res.update(stage=2, w2=w2.tolist(), b2=b2, mu2=mu2.tolist(), sd2=sd2.tolist(),
                   rows2=int(len(X2)), hard_k=int(hard_k))
        acc2 = np.mean([int(np.argmax(((Fs[j] - mu2) / sd2) @ w2) == trues[j])
                        for j in range(len(Fs)) if trues[j] >= 0])
        print(f"[{city}] stage2 top1-on-sample (full cand) {acc2:.4f}", flush=True)
    save_json(res, f"weights_v1_{city}.json")
    print(f"[{city}] saved weights_v1_{city}.json", flush=True)
    return res


def _scores(cand, f, wmu):
    w, mu, sd, b = wmu
    return ((f - mu) / sd) @ w + b


def apply(city: str, splits=("val", "test"), blend_w: float | None = None):
    bw = BLEND_W if blend_w is None else float(blend_w)
    cd = CityData(city)
    venue_id = cd.venue_id
    wj = json.load(open(os.path.join(LOG_DIR, f"weights_v1_{city}.json"), encoding="utf-8"))
    if wj.get("stage") == 2:
        wj = dict(w=wj["w2"], b=wj["b2"], mu=wj["mu2"], sd=wj["sd2"])
    wmu = (np.asarray(wj["w"], np.float32), np.asarray(wj["mu"], np.float32),
           np.asarray(wj["sd"], np.float32), float(wj["b"]))
    for split in splits:
        _, sp = load_split(city, split)
        rows = []
        grid = {g: [] for g in (0.0, 0.5, 1.0, 2.0)} if split == "val" else {}
        for i, t, true, cand, state, cd in iter_instances(city, split, cd):
            cnt, last_ts, trans, bin_cnt, u_bin, last, _, _, qbin = state
            f = cd.features(cand, cnt, last_ts, trans, bin_cnt, u_bin, last, t,
                            sum(cnt.values()), qbin)
            s_lr = _scores(cand, f, wmu)
            s_pop = f[:, 4]
            s_freq = f[:, 0]
            s_rec = f[:, 1]
            s_tf = np.log1p(np.expm1(f[:, 0]) * (0.5 + f[:, 5]))
            pos = int(np.flatnonzero(cand == true)[0]) if np.any(cand == true) else -1
            row = dict(city=city, inst=int(i),
                       user_id=sp.at[i, "user_id"],
                       prediction_time=pd.Timestamp(sp.at[i, "prediction_time"]
                                                    ).strftime("%Y-%m-%dT%H:%M:%SZ"),
                       query_time=pd.Timestamp(sp.at[i, "query_time"]
                                               ).strftime("%Y-%m-%dT%H:%M:%SZ"),
                       true_location=str(venue_id[true]), cand_size=int(len(cand)))
            for name, s in (("POP", s_pop), ("FREQ", s_freq), ("REC", s_rec),
                            ("TF", s_tf), ("LR", s_lr)):
                row[f"rank_{name}"] = _rank_of_true(s, pos) if pos >= 0 else 0
            r1 = np.empty(len(cand), np.int64)
            r2 = np.empty(len(cand), np.int64)
            r1[np.argsort(-s_lr, kind="stable")] = np.arange(1, len(cand) + 1)
            r2[np.argsort(-s_tf, kind="stable")] = np.arange(1, len(cand) + 1)
            blend_final = 1.0 / (RRF_K + r1) + bw / (RRF_K + r2)
            row["rank_V1"] = _rank_of_true(blend_final, pos) if pos >= 0 else 0
            if split == "val":
                for g in (0.0, 0.5, 1.0, 2.0):
                    bl = 1.0 / (RRF_K + r1) + g / (RRF_K + r2)
                    grid[g].append(_rank_of_true(bl, pos) if pos >= 0 else 0)
            top = np.argsort(-blend_final, kind="stable")[:10]
            row["top10"] = " ".join(str(int(x)) for x in cand[top])
            rows.append(row)
        df = pd.DataFrame(rows)
        if split == "val":
            res = {}
            for g, rs in grid.items():
                a = np.asarray(rs)
                hit = a > 0
                res[str(g)] = dict(candidate_recall=round(float(hit.mean()), 4),
                                   recall_at_1=round(float((hit & (a == 1)).mean()), 4),
                                   recall_at_5=round(float((hit & (a <= 5)).mean()), 4),
                                   recall_at_10=round(float((hit & (a <= 10)).mean()), 4),
                                   mrr=round(float(np.where(hit, 1.0 / np.maximum(a, 1), 0.0).mean()), 4),
                                   n=int(len(rs)))
            save_json(res, f"blend_grid_{city}.json")
            print(city, json.dumps(res))
        out = os.path.join(OUT_DIR, f"v1_ranks_{city}_{split}.csv")
        df.to_csv(out, index=False)
        print("saved", out, len(df))


if __name__ == "__main__":
    mode = sys.argv[1]
    cities = (sys.argv[2] if len(sys.argv) > 2 else "NYC,TKY").split(",")
    bw = float(sys.argv[4]) if len(sys.argv) > 4 else BLEND_W
    for city in cities:
        if mode == "fit":
            fit(city, int(sys.argv[3]) if len(sys.argv) > 3 else 20000)
        else:
            splits = tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else ("val", "test")
            apply(city, splits, bw)
