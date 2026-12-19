"""Figures for the report / slides (matplotlib only, Chinese-safe fonts).

The method lists are read from ``outputs/metrics_table.csv`` and
``outputs/metrics_by_bucket.csv`` so that a newly registered method shows up
in the figures without touching this file.
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poi_common import PROC_DIR, OUT_DIR, LOG_DIR, ROOT, epoch_s  # noqa: E402
from method_registry import BASE_METHODS, EXTRA_METHODS, METHODS  # noqa: E402

FIG = os.path.join(ROOT, "docs", "figures")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

C_NYC, C_TKY = "#2E5EAA", "#D1495B"

#: colour cycle for the method bars / lines
PALETTE = ["#8AB17D", "#E9C46A", "#F4A261", "#2A9D8F", "#A78BFA", "#264653",
           "#C1121F", "#457B9D", "#6A994E", "#BC6C25"]

#: bucket figure: at most this many lines are drawn (the figure would become
#: unreadable with 12 methods); the selection is metric ranked, see
#: :func:`select_bucket_methods`.
BUCKET_LIMIT = 6


def ordered_methods(present) -> list:
    """Registered methods that are present, in registry order."""
    present = set(present)
    return [m for m in METHODS if m in present]


def metric_rank() -> dict:
    """Map method -> pooled test MRR (the headline metric), best first.

    The ranking is read from ``outputs/metrics_pooled_test.csv`` (the shared
    table of step 5), so the figure always shows the *actually computed*
    numbers of the current run and never a hard-coded order.  Methods that
    are missing from the table keep the registry order at the end.
    """
    path = os.path.join(OUT_DIR, "metrics_pooled_test.csv")
    if not os.path.exists(path):
        return {}
    t = pd.read_csv(path)
    t = t[(t.city == "ALL") & (t.split == "test")] if len(t) else t
    if not len(t):
        return {}
    return (t.sort_values("mrr", ascending=False)
             .set_index("method")["mrr"].to_dict())


def select_bucket_methods(present, limit: int = BUCKET_LIMIT) -> list:
    """At most ``limit`` lines for the bucket figure.

    The methods are ranked by the pooled test MRR (the headline metric of
    the project) and the best ``limit`` of them are drawn.  The figure caption
    states how many of the available methods are shown, so a truncated figure
    can never be mistaken for the full result set.

    Ranking by the metric (instead of a hand-written priority list) is what
    makes the figure honest: whenever a new method is integrated and becomes
    the strongest one, it enters the figure automatically.
    """
    present = set(present)
    rank = metric_rank()
    reg = {m: i for i, m in enumerate(METHODS)}
    ordered = sorted(present, key=lambda m: (-rank.get(m, float("inf")), reg.get(m, 99)))
    return ordered[:limit]


def load_proc(city):
    d = pd.read_csv(os.path.join(PROC_DIR, f"processed_{city}.csv"), parse_dates=["timestamp"])
    d["ts"] = epoch_s(d["timestamp"])
    return d


def fig_overview():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, city, c in zip(axes, ("NYC", "TKY"), (C_NYC, C_TKY)):
        d = load_proc(city)
        day = pd.to_datetime(d["ts"], unit="s", utc=True).dt.floor("D")
        s = day.value_counts().sort_index()
        ax.plot(s.index, s.values, color=c, lw=0.9)
        ax.set_title(f"{city}：日签到量（{len(d):,} 条）")
        ax.set_xlabel("日期")
        ax.set_ylabel("签到数 / 天")
        ax.tick_params(axis="x", rotation=30, labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_dataset_overview.png"), dpi=200)
    plt.close(fig)


def fig_ccdf():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, city, c in zip(axes, ("NYC", "TKY"), (C_NYC, C_TKY)):
        d = load_proc(city)
        for col, lab, ls in (("user_id", "用户活跃度", "-"), ("venue_index", "地点热度", "--")):
            v = np.sort(d[col].value_counts().to_numpy())[::-1]
            ax.loglog(np.arange(1, len(v) + 1), v, ls, color=c, lw=1.2,
                      label=f"{lab}（max={v[0]}）")
        ax.set_title(f"{city}：长尾分布（CCDF）")
        ax.set_xlabel("排名")
        ax.set_ylabel("签到次数")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_long_tail.png"), dpi=200)
    plt.close(fig)


def fig_metrics():
    p = os.path.join(OUT_DIR, "metrics_table.csv")
    if not os.path.exists(p):
        return
    t = pd.read_csv(p)
    t = t[t.split == "test"]
    methods = ordered_methods(t["method"])
    if not methods:
        return
    metrics = ["recall_at_1", "recall_at_5", "recall_at_10", "mrr"]
    labels = ["Recall@1", "Recall@5", "Recall@10", "MRR"]
    fig, axes = plt.subplots(1, 2, figsize=(max(9.0, 1.7 * len(methods)), 3.8),
                             sharey=True)
    x = np.arange(len(methods))
    w = 0.8 / len(metrics)
    for ax, city in zip(axes, ("NYC", "TKY")):
        sub = t[t.city == city].set_index("method")
        for i, (m, lab) in enumerate(zip(metrics, labels)):
            vals = [sub.loc[x_, m] if x_ in sub.index else 0 for x_ in methods]
            ax.bar(x + (i - (len(metrics) - 1) / 2) * w, vals, w, label=lab,
                   color=PALETTE[i % len(PALETTE)])
        ax.set_xticks(x)
        ax.set_xticklabels(methods)
        ax.set_title(f"{city}（test）")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("指标值")
    axes[0].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_metrics_test.png"), dpi=200)
    plt.close(fig)


def fig_bucket():
    p = os.path.join(OUT_DIR, "metrics_by_bucket.csv")
    if not os.path.exists(p):
        return
    t = pd.read_csv(p)
    present = set(t["method"])
    methods = select_bucket_methods(present, BUCKET_LIMIT)
    if not methods:
        return
    truncated = len(ordered_methods(present)) > len(methods)
    note = f"（展示 {len(methods)}/{len(ordered_methods(present))} 个方法）" if truncated else ""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, city in zip(axes, ("NYC", "TKY")):
        sub = t[(t.city == city) & (t.method.isin(methods))]
        for m, c in zip(methods, PALETTE):
            s = sub[sub.method == m].set_index("bucket").reindex(["cold", "warm", "hot"])
            ax.plot(s.index, s["recall_at_5"], "o-", color=c, label=m)
        ax.set_title(f"{city}：按训练窗口活跃度分桶的 Recall@5{note}")
        ax.set_xlabel("训练窗口活跃度（cold=低频, hot=高频）")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Recall@5")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_bucket_recall5.png"), dpi=200)
    plt.close(fig)


def fig_ablation():
    rows = []
    for city in ("NYC", "TKY"):
        p = os.path.join(LOG_DIR, f"ablation_{city}.json")
        if os.path.exists(p):
            for r in json.load(open(p, encoding="utf-8"))["ablation"]:
                rows.append(dict(city=city, **r))
    if not rows:
        return
    t = pd.DataFrame(rows)
    variants = t.variant.drop_duplicates().tolist()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = np.arange(len(variants))
    for i, city in enumerate(["NYC", "TKY"]):
        s = t[t.city == city].set_index("variant").reindex(variants)
        if s["top1"].notna().any():
            ax.bar(x + (i - 0.5) * 0.36, s["top1"], 0.36, label=city)
    ax.set_xticks(x)
    ax.set_xticklabels([v.replace("+", "+\n") for v in variants], fontsize=8)
    ax.set_ylabel("Top-1（val 抽样，全部实例）")
    ax.set_title("特征组消融：逐步加入特征组的 Top-1")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_ablation.png"), dpi=200)
    plt.close(fig)


def fig_candidate():
    p = os.path.join(LOG_DIR, "candidate_sweep_NYC.json")
    if not os.path.exists(p):
        return
    rows = json.load(open(p, encoding="utf-8"))
    # The K-sweep rows all keep both the spatial and popular parts; strategy
    # ablations (freq-only / freq+spatial / freq+popular) must not leak into
    # this set.
    sweep = [r for r in rows if r["n_repeat"] == r["K"] // 2
             and r.get("radius") == 1.5
             and r["n_spatial"] > 0 and r["pop_n"] > 0]
    strat = [r for r in rows if r not in sweep]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axes[0]
    K = [r["K"] for r in sweep]
    ax.plot(K, [r["candidate_recall"] for r in sweep], "o-", color=C_NYC, label="候选召回")
    ax2 = ax.twinx()
    ax2.plot(K, [r["size_mean"] for r in sweep], "s--", color="#8AB17D", label="平均候选规模")
    ax.axvline(300, color="grey", ls=":", lw=1)
    ax.set_xlabel("候选规模 K")
    ax.set_ylabel("候选召回率")
    ax2.set_ylabel("平均候选数")
    ax.set_title("(a) 候选规模 vs 召回（NYC val）")
    ax.grid(alpha=0.3)

    ax = axes[1]
    names = {"freq only": 0, "freq+spatial": 1, "freq+popular": 2, "full (V1)": 3}
    labels, vals = [], []
    for r in strat:
        if r["n_spatial"] == 0 and r["pop_n"] == 0:
            labels.append("freq only"); vals.append(r["candidate_recall"])
        elif r["pop_n"] == 0 and r["n_spatial"] > 0:
            labels.append("freq+spatial"); vals.append(r["candidate_recall"])
        elif r["n_spatial"] == 0 and r["pop_n"] > 0:
            labels.append("freq+popular"); vals.append(r["candidate_recall"])
    full = [r for r in sweep if r["K"] == 300]
    if full:
        labels.append("full (V1)"); vals.append(full[0]["candidate_recall"])
    order = np.argsort(vals)
    ax.barh([labels[i] for i in order], [vals[i] for i in order],
            color=["#E9C46A", "#F4A261", "#2A9D8F", "#264653"][:len(vals)])
    for i, v in enumerate([vals[i] for i in order]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlim(0.5, 0.78)
    ax.set_xlabel("候选召回率")
    ax.set_title("(b) 候选策略消融（K=300）")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig6_candidate_set.png"), dpi=200)
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    fig_overview()
    fig_ccdf()
    fig_metrics()
    fig_candidate()
    fig_bucket()
    fig_ablation()
    print("figures written to", FIG, os.listdir(FIG))


if __name__ == "__main__":
    main()
