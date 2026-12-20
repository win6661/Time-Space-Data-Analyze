"""Step 11: paired significance tests between the ranked methods.

The course assignment asks for *paired* statistical comparison of the
next-POI recommenders, because every method is evaluated on the **same**
instances (same candidate sets, same ground truth) - the observations are
therefore strongly dependent and an unpaired test would be the wrong tool.

This module implements, for a configurable table of method pairs:

* per-instance metric contributions (MRR contribution ``1/rank``, R@1/R@5/R@10
  indicators) computed with the *all-instance* denominator, i.e. a candidate
  miss (``rank = 0``) is a failure - the exact convention of
  ``src/step5_metrics.py``;
* a **paired bootstrap** (resampling *instances* with replacement, >= 2000
  repetitions) that yields the percentile 95% confidence interval of
  ``delta = metric_a - metric_b``;
* a **Wilcoxon signed-rank test** (``scipy.stats.wilcoxon``) on the same
  per-instance differences, with a defensive wrapper so that the degenerate
  "all differences are zero" case returns a well defined result instead of
  raising / returning NaN;
* effect sizes: paired Cohen's ``d_z`` (mean of the differences over their
  standard deviation) and the Wilcoxon rank-biserial correlation.

The same machinery is repeated on the user-activity buckets (cold / warm / hot)
and on the ground-truth-venue freshness buckets (venue_cold / venue_warm).
The user-activity bucket definition is **not** re-implemented here: it is
imported from ``src/step5_metrics.py`` so that the two files can never drift
apart.

Outputs
-------
outputs/significance_tests.csv     long table, one row per comparison
outputs/significance_summary.md    human readable summary
logs/significance_run.json         run log (config + per-family verdicts)

Usage
-----
    python src/step11_significance.py                       # everything
    python src/step11_significance.py --boot 5000 --seed 7  # more replicates
    python src/step11_significance.py --pairs "V1:FREQ,V1:LR"
    python src/step11_significance.py --methods V1,FREQ,LR --all-pairs
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from poi_common import LOG_DIR, OUT_DIR, PROC_DIR, save_json  # noqa: E402
from method_registry import (CITIES, METHODS, SPLITS, available_methods,  # noqa: E402
                             load_rank_frame, rank_column)
from step5_metrics import _user_activity_buckets  # noqa: E402

# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------

ALPHA_DEFAULT = 0.05
BOOT_DEFAULT = 2000
SEED_DEFAULT = 20261219

#: number of bootstrap resample rows processed per block.  Fixed so that the
#: resampling plan only depends on ``--seed`` (and not on the block size
#: changing between runs).  25 rows x ~80k instances = ~2M draws per call.
BOOT_BLOCK = 25

#: (method_a, method_b, core).  ``core`` marks the pairs the final report has
#: to show; the remaining ones are the "extended" comparisons.  Every pair in
#: this table is *always* reported - there is no cherry picking.  To compare
#: everything that exists, use ``--all-pairs``.
PAIR_TABLE = [
    # --- core pairs (mandatory in the report) --------------------------
    ("V1", "FREQ", True),
    ("V1", "LR", True),
    ("V1", "TF", True),
    ("V1", "GRU", True),
    ("V1", "SEQ2", True),
    ("V1", "TRANSFORMER", True),
    ("GRU", "TRANSFORMER", True),
    ("SEQ2", "TRANSFORMER", True),
    # --- R4: the three newly integrated methods ------------------------
    # HYBRID (GRU user vector + strictly causal candidate features -> MLP
    # reranker), V2 (strictly causal time priors) and STRONG (strictly
    # causal multi-method RRF fusion) are compared against the published
    # baselines and against each other.
    ("V1", "HYBRID", True),
    ("V1", "V2", True),
    ("V1", "STRONG", True),
    ("HYBRID", "V2", True),
    ("HYBRID", "STRONG", True),
    ("V2", "STRONG", True),
    ("FREQ", "HYBRID", True),
    ("TRANSFORMER", "HYBRID", True),
    # --- extended pairs -------------------------------------------------
    ("V1", "POP", False),
    ("V1", "REC", False),
    ("FREQ", "LR", False),
    ("FREQ", "TF", False),
    ("FREQ", "SEQ2", False),
    ("FREQ", "TRANSFORMER", False),
    ("TF", "LR", False),
    ("TF", "TRANSFORMER", False),
    ("LR", "SEQ2", False),
    ("LR", "TRANSFORMER", False),
    ("GRU", "SEQ2", False),
    # --- R4 extended pairs (the new methods against the remaining ones) -
    ("FREQ", "V2", False),
    ("FREQ", "STRONG", False),
    ("TF", "HYBRID", False),
    ("LR", "HYBRID", False),
    ("GRU", "HYBRID", False),
    ("SEQ2", "HYBRID", False),
    ("V2", "TRANSFORMER", False),
    ("V2", "SEQ2", False),
    ("V2", "GRU", False),
    ("STRONG", "TRANSFORMER", False),
    ("STRONG", "SEQ2", False),
    ("STRONG", "GRU", False),
    ("HYBRID", "POP", False),
    ("HYBRID", "REC", False),
]

#: metrics that are tested on the *overall* population (all instances)
OVERALL_METRICS = ("MRR", "recall@1", "recall@5", "recall@10")
#: metrics that are repeated on every bucket (the bucket analysis focuses on
#: the headline metric; the others are available with ``--bucket-metrics``)
BUCKET_METRICS = ("MRR",)

USER_BUCKETS = ("cold", "warm", "hot")
VENUE_BUCKETS = ("venue_cold", "venue_warm")

#: schema of outputs/significance_tests.csv
RESULT_COLUMNS = [
    "city", "split", "bucket_kind", "bucket", "metric",
    "method_a", "method_b", "n",
    "mean_a", "mean_b", "delta",
    "ci_low", "ci_high", "ci_excludes_zero",
    "p_wilcoxon", "p_wilcoxon_holm", "significant_at_05",
    "significant_at_05_holm", "significant_at_05_strict", "tests_agree",
    "effect_size_d", "effect_size_rb",
    "wilcoxon_stat", "n_nonzero_diff",
    "boot_reps", "alpha", "seed",
]


# --------------------------------------------------------------------------
# per-instance metric contributions
# --------------------------------------------------------------------------

def mrr_values(ranks: np.ndarray) -> np.ndarray:
    """MRR contribution of every instance (rank 0 -> 0, i.e. a failure).

    Same convention as ``step5_metrics.metrics_from_ranks``: the denominator
    is *all* instances, a candidate miss counts as a failure.
    """
    ranks = np.asarray(ranks, dtype=np.float64)
    return np.where(ranks > 0, 1.0 / np.maximum(ranks, 1.0), 0.0)


def hit_values(ranks: np.ndarray, k: int) -> np.ndarray:
    """Indicator of "the ground truth is in the top k" (rank 0 -> 0)."""
    ranks = np.asarray(ranks, dtype=np.float64)
    return ((ranks > 0) & (ranks <= k)).astype(np.float64)


METRIC_FUNCS = {
    "MRR": mrr_values,
    "recall@1": lambda r: hit_values(r, 1),
    "recall@5": lambda r: hit_values(r, 5),
    "recall@10": lambda r: hit_values(r, 10),
}


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------

def bootstrap_replicates(diffs: dict, reps: int, rng: np.random.Generator,
                         block: int = BOOT_BLOCK) -> dict:
    """Paired bootstrap of the *mean* of every per-instance difference.

    ``diffs`` maps a metric name to an ``(n, P)`` matrix whose column ``p`` is
    the per-instance difference of pair ``p`` (metric_a - metric_b).  All
    matrices share the same rows (the same instances) and therefore share the
    **same resampling plan**: one index matrix per block is drawn once and
    reused for every metric and every pair, which is what "paired" means and
    also keeps the cost linear in the number of comparisons.

    The implementation is vectorised: a resample is represented by the count
    of how often every instance was drawn (``bincount`` over a flattened
    ``row * n + instance`` index), and the resampled mean is then a single
    matrix product ``counts @ diffs / n`` - no Python loop over replicates.

    Returns ``{metric: (reps, P) array of bootstrap means}``.
    """
    if not diffs:
        return {}
    n, P = next(iter(diffs.values())).shape
    out = {m: np.empty((reps, P), dtype=np.float64) for m in diffs}
    done = 0
    while done < reps:
        b = min(block, reps - done)
        idx = rng.integers(0, n, size=(b, n), dtype=np.int32)
        offs = (np.arange(b, dtype=np.int64) * n)[:, None]
        counts = np.bincount((offs + idx).ravel(), minlength=b * n).reshape(b, n)
        C = counts.astype(np.float64)
        for m, D in diffs.items():
            out[m][done:done + b] = (C @ D) / n
        done += b
    return out


def wilcoxon_safe(diff: np.ndarray):
    """Wilcoxon signed-rank test that never raises.

    Returns ``(statistic, p_value, n_nonzero)``.

    * all differences are zero -> the two methods are indistinguishable on
      this sample; the test is *not* significant and the p value is 1.0
      (instead of scipy raising "x - y is zero for all elements");
    * a single non-zero difference -> also not significant (p = 1.0);
    * scipy raises for any other reason -> fall back to the normal
      approximation, and only then give up (p = NaN).
    """
    diff = np.asarray(diff, dtype=np.float64)
    nz = int(np.count_nonzero(diff))
    if nz == 0:
        return float("nan"), 1.0, 0
    if nz == 1:
        return float("nan"), 1.0, 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = stats.wilcoxon(diff, zero_method="wilcox",
                                 alternative="two-sided", method="auto")
            return float(res.statistic), float(res.pvalue), nz
        except Exception:
            try:
                res = stats.wilcoxon(diff, zero_method="wilcox",
                                     alternative="two-sided", method="approx")
                return float(res.statistic), float(res.pvalue), nz
            except Exception:
                return float("nan"), float("nan"), nz


def cohens_d_z(diff: np.ndarray) -> float:
    """Paired Cohen's d (standardised mean change, ``d_z``).

    ``mean(diff) / sd(diff, ddof=1)``.  ``d_z = 0.2 / 0.5 / 0.8`` is the usual
    small / medium / large rule of thumb.
    """
    diff = np.asarray(diff, dtype=np.float64)
    n = diff.size
    if n < 2:
        return float("nan")
    sd = float(diff.std(ddof=1))
    if sd == 0.0:
        # every difference is the same constant: no variance to standardise by
        return 0.0 if float(diff.mean()) == 0.0 else float("nan")
    return float(diff.mean() / sd)


def rank_biserial(diff: np.ndarray) -> float:
    """Wilcoxon rank-biserial correlation ``r_rb``.

    Algorithm: drop the zero differences, rank the **absolute** differences
    with average ranks for ties, and split the rank sum into the positive
    differences (``W+``) and the negative ones (``W-``):

        r_rb = (W+ - W-) / (W+ + W-)

    ``r_rb > 0`` means method_a wins more often than it loses (the ranking
    effect size, independent of the magnitude of the differences).
    """
    diff = np.asarray(diff, dtype=np.float64)
    nz = diff[diff != 0]
    if nz.size == 0:
        return float("nan")
    r = stats.rankdata(np.abs(nz))
    w_plus = float(r[nz > 0].sum())
    w_minus = float(r[nz < 0].sum())
    total = w_plus + w_minus
    if total == 0:
        return float("nan")
    return (w_plus - w_minus) / total


def holm_adjust(p_values) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p values (monotone, capped at 1)."""
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    if m == 0:
        return p
    # Keep NaN entries as NaN in the output, but let them take part in the
    # family at p=1.0.  Treating NaN as the smallest value (the historical
    # behaviour of argsort) could make another test look more significant.
    finite = np.isfinite(p)
    work = p.copy()
    work[~finite] = 1.0
    order = np.argsort(work, kind="mergesort")
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for i, idx in enumerate(order):
        val = (m - i) * work[idx]
        running = max(running, val)
        adj[idx] = min(running, 1.0)
    adj[~finite] = np.nan
    return adj


# --------------------------------------------------------------------------
# data access
# --------------------------------------------------------------------------

def collect_frames(out_dir: str, cities=CITIES, splits=SPLITS) -> dict:
    """Load the merged rank frame of every (city, split) cell."""
    frames = {}
    for city in cities:
        for split in splits:
            try:
                frames[(city, split)] = load_rank_frame(city, split, out_dir=out_dir)
            except FileNotFoundError as exc:
                print(f"[warn] rank frame missing: {exc}")
            except Exception as exc:  # pragma: no cover - defensive
                print(f"[warn] rank frame unreadable ({city}/{split}): {exc}")
    return frames


def activity_buckets(city: str, df: pd.DataFrame) -> pd.Series:
    """User-activity bucket of every row of ``df`` (cold / warm / hot).

    Thin re-export of the rule implemented in ``src/step5_metrics.py`` -
    the tertiles of the *training window* check-in count.  The rule lives in
    exactly one place, so the bucket analysis and the metric tables can never
    disagree.
    """
    return _user_activity_buckets(city, df)


def venue_freshness_buckets(city: str, df: pd.DataFrame) -> pd.Series:
    """venue_cold / venue_warm split of the ground-truth venue.

    ``venue_cold`` = the ground-truth venue has **no** check-in at all inside
    the training window (the R1 "venue freshness" rule, same definition as
    ``outputs/cold_venue_breakdown.csv``); ``venue_warm`` is the complement.
    """
    proc_path = os.path.join(PROC_DIR, f"processed_{city}.csv")
    proc = pd.read_csv(proc_path, usecols=["venue_id", "split_window"])
    train_venues = set(proc.loc[proc["split_window"] == "train", "venue_id"].unique())
    truth = df["true_location"].astype(str).to_numpy()
    cold = np.array([t not in train_venues for t in truth])
    return pd.Series(np.where(cold, "venue_cold", "venue_warm"), index=df.index)


# --------------------------------------------------------------------------
# the comparison engine
# --------------------------------------------------------------------------

def resolve_pairs(methods_available: list, pair_spec: str | None,
                  all_pairs: bool) -> list:
    """Return the list of ``(method_a, method_b, core)`` to be compared."""
    if pair_spec:
        pairs = []
        for chunk in pair_spec.split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            if ":" not in chunk:
                raise ValueError(f"bad --pairs entry {chunk!r}, expected 'A:B'")
            a, b = (x.strip().upper() for x in chunk.split(":", 1))
            pairs.append((a, b, False))
        return pairs
    if all_pairs:
        out = []
        for i, a in enumerate(methods_available):
            for b in methods_available[i + 1:]:
                out.append((a, b, (a, b) in {(x, y) for x, y, _ in PAIR_TABLE}))
        return out
    return [p for p in PAIR_TABLE]


def _cell_buckets(city: str, split: str, df: pd.DataFrame, use_venue: bool) -> list:
    """``(bucket_kind, bucket_name, boolean mask)`` for one cell."""
    out = [("overall", "overall", np.ones(len(df), dtype=bool))]
    try:
        act = activity_buckets(city, df)
    except Exception as exc:
        print(f"[warn] activity buckets unavailable for {city}/{split}: {exc}")
        act = None
    if act is not None:
        for b in USER_BUCKETS:
            out.append(("user_activity", b, (act == b).to_numpy()))
    if use_venue:
        try:
            ven = venue_freshness_buckets(city, df)
        except Exception as exc:
            print(f"[warn] venue buckets unavailable for {city}/{split}: {exc}")
            ven = None
        if ven is not None:
            for b in VENUE_BUCKETS:
                out.append(("venue_freshness", b, (ven == b).to_numpy()))
    return out


def run_cell(city: str, split: str, df: pd.DataFrame, pairs: list,
             metrics: dict, buckets: list, reps: int, alpha: float,
             rng: np.random.Generator, boot: bool = True) -> list:
    """All comparisons of one (city, split) cell -> list of result dicts."""
    methods_here = [m for m in METHODS if rank_column(m) in df.columns]
    value_cache = {}

    def values(method: str, metric: str) -> np.ndarray:
        key = (method, metric)
        if key not in value_cache:
            value_cache[key] = METRIC_FUNCS[metric](df[rank_column(method)].to_numpy())
        return value_cache[key]

    rows = []
    for bucket_kind, bucket_name, mask in buckets:
        sel = np.flatnonzero(mask)
        n = int(sel.size)
        if n == 0:
            continue
        usable = [(a, b, core) for a, b, core in pairs
                  if a in methods_here and b in methods_here and a != b]
        if not usable:
            continue
        for metric in metrics.get(bucket_kind, ()):
            A = np.column_stack([values(m, metric) for m in methods_here])
            ia = [methods_here.index(a) for a, b, c in usable]
            ib = [methods_here.index(b) for a, b, c in usable]
            A_sel = A[sel]
            D = A_sel[:, ia] - A_sel[:, ib]          # (n, P) paired differences
            if boot and reps > 0:
                reps_mat = bootstrap_replicates({metric: D}, reps, rng)[metric]
                lo = np.percentile(reps_mat, 100 * alpha / 2, axis=0)
                hi = np.percentile(reps_mat, 100 * (1 - alpha / 2), axis=0)
            else:
                lo = np.full(D.shape[1], np.nan)
                hi = np.full(D.shape[1], np.nan)
            for p, (a, b, core) in enumerate(usable):
                d = D[:, p]
                stat, pval, nz = wilcoxon_safe(d)
                mean_a = float(A_sel[:, ia[p]].mean())
                mean_b = float(A_sel[:, ib[p]].mean())
                delta = float(d.mean())
                ci_lo = float(lo[p]) if boot else float("nan")
                ci_hi = float(hi[p]) if boot else float("nan")
                excl = bool(boot and np.isfinite(ci_lo) and np.isfinite(ci_hi)
                            and (ci_lo > 0 or ci_hi < 0))
                rows.append(dict(
                    city=city, split=split, bucket_kind=bucket_kind,
                    bucket=bucket_name, metric=metric,
                    method_a=a, method_b=b, n=n,
                    mean_a=round(mean_a, 6), mean_b=round(mean_b, 6),
                    delta=round(delta, 6),
                    ci_low=round(ci_lo, 6) if np.isfinite(ci_lo) else float("nan"),
                    ci_high=round(ci_hi, 6) if np.isfinite(ci_hi) else float("nan"),
                    ci_excludes_zero=excl,
                    p_wilcoxon=pval, p_wilcoxon_holm=float("nan"),
                    significant_at_05=bool(np.isfinite(pval) and pval < alpha),
                    effect_size_d=round(cohens_d_z(d), 6),
                    effect_size_rb=round(rank_biserial(d), 6),
                    wilcoxon_stat=stat, n_nonzero_diff=nz,
                    boot_reps=int(reps if boot else 0), alpha=alpha,
                    seed=-1, _core=core, _delta=delta,
                    _mean_a=mean_a, _mean_b=mean_b,
                ))
    return rows


def add_holm(df: pd.DataFrame) -> pd.DataFrame:
    """Holm-Bonferroni correction inside every comparison family.

    A family = one (city, split, bucket_kind, bucket, metric) cell, i.e. the
    set of method pairs that are tested against each other under the same
    hypothesis.  This is the multiplicity that has to be controlled.
    """
    if df.empty:
        df["p_wilcoxon_holm"] = []
        return df
    df = df.copy()
    adj = np.full(len(df), np.nan)
    keys = ["city", "split", "bucket_kind", "bucket", "metric"]
    for _, idx in df.groupby(keys, sort=False).groups.items():
        p = df.loc[idx, "p_wilcoxon"].to_numpy(dtype=float)
        adj[np.asarray(idx)] = holm_adjust(p)
    df["p_wilcoxon_holm"] = adj
    return df


def finalize_results(res: pd.DataFrame) -> pd.DataFrame:
    """Multiplicity correction, verdict columns and the final column order.

    Three verdicts are reported side by side, because the two tests answer
    slightly different questions:

    * ``significant_at_05``        - Wilcoxon signed-rank test (primary test,
      it targets the **median** of the paired differences);
    * ``ci_excludes_zero``         - paired bootstrap CI of the **mean** paired
      difference;
    * ``significant_at_05_strict`` - both criteria have to agree (conservative);
    * ``tests_agree``              - flags the cases where the two disagree.
    """
    res = add_holm(res)
    res["significant_at_05"] = ((res.p_wilcoxon < res.alpha)
                                & np.isfinite(res.p_wilcoxon))
    res["significant_at_05_holm"] = ((res.p_wilcoxon_holm < res.alpha)
                                     & np.isfinite(res.p_wilcoxon_holm))
    res["tests_agree"] = (res.significant_at_05 == res.ci_excludes_zero)
    res["significant_at_05_strict"] = res.significant_at_05 & res.ci_excludes_zero
    extras = [c for c in res.columns if c not in RESULT_COLUMNS and not c.startswith("_")]
    return res[RESULT_COLUMNS + extras]


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------

def _fmt(x, nd=4):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.{nd}f}"


def _md_table(rows, cols) -> str:
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join([header, sep] + body)


def write_summary(df: pd.DataFrame, path: str, meta: dict) -> None:
    """Human readable summary of the significance run."""
    lines = []
    lines.append("# 配对显著性检验结果摘要")
    lines.append("")
    lines.append(f"- 生成时间口径：seed={meta['seed']}，bootstrap 重复数={meta['boot']}，"
                 f"显著性水平 alpha={meta['alpha']}")
    lines.append(f"- 比较的方法对数量：{meta['n_pairs']}（核心对 {meta['n_core_pairs']} 个）")
    lines.append(f"- 单元格：{', '.join(meta['cells'])}")
    lines.append(f"- 参与统计的方法：{', '.join(meta['methods'])}")
    lines.append("- 判定规则：`significant_at_05` = **Wilcoxon 符号秩检验 p < alpha**"
                 "（主检验）；`ci_excludes_zero` = **配对 bootstrap 95% CI 不含 0**"
                 "（均值差判据）；两者含义不同（Wilcoxon 针对中位差、bootstrap 针对均值差），"
                 "不一致的用 `tests_agree=False` 标出")
    lines.append("")
    lines.append("> 口径：分母 = 全部实例；真值不在候选集（rank=0）计为失败；"
                 "所有配对比较使用同一批实例。")
    lines.append("")

    # ---- overall MRR --------------------------------------------------
    lines.append("## 1. 总体 MRR（全部实例）")
    lines.append("")
    ov = df[(df.bucket_kind == "overall") & (df.metric == "MRR")].copy()
    ov["sig"] = ov.significant_at_05.map({True: "是", False: "否"})
    ov["ci"] = ov.ci_excludes_zero.map({True: "是", False: "否"})
    ov["agree"] = ov.tests_agree.map({True: "一致", False: "**不一致**"})
    for (city, split), sub in ov.groupby(["city", "split"], sort=False):
        lines.append(f"### {city} / {split}（n={int(sub.n.iloc[0])}）")
        lines.append("")
        rows = []
        for _, r in sub.iterrows():
            rows.append({
                "A": r.method_a, "B": r.method_b,
                "MRR_A": _fmt(r.mean_a), "MRR_B": _fmt(r.mean_b),
                "Δ": _fmt(r.delta, 5),
                "CI95%": f"[{_fmt(r.ci_low, 5)}, {_fmt(r.ci_high, 5)}]",
                "p(Wilcoxon)": _fmt(r.p_wilcoxon, 6),
                "p(Holm)": _fmt(r.p_wilcoxon_holm, 6),
                "d_z": _fmt(r.effect_size_d, 3),
                "r_rb": _fmt(r.effect_size_rb, 3),
                "显著(W)": r.sig,
                "CI不含0": r.ci,
                "两检验": r.agree,
            })
        lines.append(_md_table(rows, ["A", "B", "MRR_A", "MRR_B", "Δ", "CI95%",
                                      "p(Wilcoxon)", "p(Holm)", "d_z", "r_rb",
                                      "显著(W)", "CI不含0", "两检验"]))
        lines.append("")

    # ---- buckets ------------------------------------------------------
    lines.append("## 2. 用户活跃度分桶（cold / warm / hot）的 MRR")
    lines.append("")
    bk = df[(df.bucket_kind == "user_activity") & (df.metric == "MRR")].copy()
    bk["sig"] = bk.significant_at_05.map({True: "是", False: "否"})
    bk["ci"] = bk.ci_excludes_zero.map({True: "是", False: "否"})
    for (city, split, bucket), sub in bk.groupby(["city", "split", "bucket"], sort=False):
        lines.append(f"### {city} / {split} / {bucket}（n={int(sub.n.iloc[0])}）")
        lines.append("")
        rows = []
        for _, r in sub.iterrows():
            rows.append({
                "A": r.method_a, "B": r.method_b,
                "Δ": _fmt(r.delta, 5),
                "CI95%": f"[{_fmt(r.ci_low, 5)}, {_fmt(r.ci_high, 5)}]",
                "p(Wilcoxon)": _fmt(r.p_wilcoxon, 6),
                "p(Holm)": _fmt(r.p_wilcoxon_holm, 6),
                "d_z": _fmt(r.effect_size_d, 3),
                "r_rb": _fmt(r.effect_size_rb, 3),
                "显著(W)": r.sig,
                "CI不含0": r.ci,
            })
        lines.append(_md_table(rows, ["A", "B", "Δ", "CI95%", "p(Wilcoxon)",
                                      "p(Holm)", "d_z", "r_rb", "显著(W)", "CI不含0"]))
        lines.append("")

    # ---- venue freshness ---------------------------------------------
    ven = df[(df.bucket_kind == "venue_freshness") & (df.metric == "MRR")]
    if len(ven):
        lines.append("## 3. 真值地点冷热分桶（venue_cold / venue_warm）的 MRR")
        lines.append("")
        ven = ven.copy()
        ven["sig"] = ven.significant_at_05.map({True: "是", False: "否"})
        ven["ci"] = ven.ci_excludes_zero.map({True: "是", False: "否"})
        for (city, split, bucket), sub in ven.groupby(["city", "split", "bucket"], sort=False):
            lines.append(f"### {city} / {split} / {bucket}（n={int(sub.n.iloc[0])}）")
            lines.append("")
            rows = []
            for _, r in sub.iterrows():
                rows.append({
                    "A": r.method_a, "B": r.method_b,
                    "Δ": _fmt(r.delta, 5),
                    "CI95%": f"[{_fmt(r.ci_low, 5)}, {_fmt(r.ci_high, 5)}]",
                    "p(Wilcoxon)": _fmt(r.p_wilcoxon, 6),
                    "d_z": _fmt(r.effect_size_d, 3),
                    "显著(W)": r.sig,
                    "CI不含0": r.ci,
                })
            lines.append(_md_table(rows, ["A", "B", "Δ", "CI95%", "p(Wilcoxon)",
                                          "d_z", "显著(W)", "CI不含0"]))
            lines.append("")

    # ---- verdict counts ------------------------------------------------
    lines.append("## 4. 判定汇总")
    lines.append("")
    ov_all = df[(df.bucket_kind == "overall")]
    if len(ov_all):
        counts = ov_all.groupby(["city", "split"]).agg(
            wilcoxon_sig=("significant_at_05", "sum"),
            boot_sig=("ci_excludes_zero", "sum"),
            disagree=("tests_agree", lambda s: int((~s).sum())),
            total=("significant_at_05", "count")).reset_index()
        rows = [{"city": r.city, "split": r.split,
                 "Wilcoxon显著": int(r.wilcoxon_sig),
                 "CI不含0": int(r.boot_sig),
                 "两检验不一致": int(r.disagree),
                 "比较总数": int(r.total),
                 "Wilcoxon不显著": int(r.total - r.wilcoxon_sig)} for _, r in counts.iterrows()]
        lines.append(_md_table(rows, ["city", "split", "Wilcoxon显著", "CI不含0",
                                      "两检验不一致", "比较总数", "Wilcoxon不显著"]))
        lines.append("")
        lines.append("以上为 **总体**（overall）桶上的统计（每个格子内每个指标都算一次比较）；"
                     "分桶结果见第 2、3 节。")
        lines.append("")
        dis = df[~df.tests_agree]
        if len(dis):
            lines.append("### 两检验结论不一致的比较（需在报告中单独说明）")
            lines.append("")
            rows = []
            for _, r in dis.iterrows():
                rows.append({
                    "city": r.city, "split": r.split, "bucket": r.bucket,
                    "metric": r.metric, "A": r.method_a, "B": r.method_b,
                    "Δ": _fmt(r.delta, 5),
                    "CI95%": f"[{_fmt(r.ci_low, 5)}, {_fmt(r.ci_high, 5)}]",
                    "p(Wilcoxon)": _fmt(r.p_wilcoxon, 6),
                    "Wilcoxon": "显著" if r.significant_at_05 else "不显著",
                    "CI": "不含0" if r.ci_excludes_zero else "含0",
                })
            lines.append(_md_table(rows, ["city", "split", "bucket", "metric", "A", "B",
                                          "Δ", "CI95%", "p(Wilcoxon)", "Wilcoxon", "CI"]))
            lines.append("")

    lines.append("## 5. 局限")
    lines.append("")
    lines.append("- 单一时间切分（train/val/test），未做跨时间折的重复实验；"
                 "bootstrap 只刻画**实例抽样**的不确定性，不包含切分/训练随机性。")
    lines.append("- 多重比较：同一 family 内做了 Holm-Bonferroni 校正，"
                 "但跨 family 的比较数量仍然较多，未做全局校正。")
    lines.append("- Wilcoxon 假设差值分布近似对称；本数据的差值高度离散（大量 0 与 ±1），"
                 "因此以 bootstrap CI 作为主要判据，Wilcoxon 作为佐证。")
    lines.append("- 效应量 d_z 在配对样本上容易被样本量放大，"
                 "请与 r_rb（次序信息，不受样本量影响）一起读。")
    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="配对显著性检验（配对 bootstrap + Wilcoxon + 效应量）")
    p.add_argument("--methods", default=None,
                   help="逗号分隔的方法子集，例如 V1,FREQ,LR（默认：注册表中所有可用方法）")
    p.add_argument("--pairs", default=None,
                   help='逗号分隔的方法对，例如 "V1:FREQ,V1:LR"（覆盖默认配对表）')
    p.add_argument("--all-pairs", action="store_true",
                   help="比较所有可用方法的所有组合（默认只用 PAIR_TABLE）")
    p.add_argument("--boot", type=int, default=BOOT_DEFAULT,
                   help=f"bootstrap 重复次数（默认 {BOOT_DEFAULT}）")
    p.add_argument("--alpha", type=float, default=ALPHA_DEFAULT,
                   help=f"显著性水平（默认 {ALPHA_DEFAULT}）")
    p.add_argument("--seed", type=int, default=SEED_DEFAULT, help="随机种子")
    p.add_argument("--cities", default=None, help="逗号分隔的城市，默认 NYC,TKY")
    p.add_argument("--splits", default=None, help="逗号分隔的 split，默认 val,test")
    p.add_argument("--out", default=None, help="结果 CSV 路径")
    p.add_argument("--summary", default=None, help="摘要 Markdown 路径")
    p.add_argument("--bucket-metrics", default=None,
                   help="分桶上要检验的指标，默认 MRR")
    p.add_argument("--no-venue-buckets", action="store_true",
                   help="关闭真值地点冷热分桶")
    p.add_argument("--no-pooled", action="store_true",
                   help="不生成两城合并（ALL/test）的总体比较")
    p.add_argument("--no-bootstrap", action="store_true",
                   help="只跑 Wilcoxon（调试用，不用于正式结果）")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    out_dir = OUT_DIR
    out_csv = args.out or os.path.join(out_dir, "significance_tests.csv")
    out_md = args.summary or os.path.join(out_dir, "significance_summary.md")
    cities = tuple(c.strip().upper() for c in args.cities.split(",")) if args.cities else CITIES
    splits = tuple(s.strip().lower() for s in args.splits.split(",")) if args.splits else SPLITS
    bucket_metrics = tuple(m.strip() for m in args.bucket_metrics.split(",")) \
        if args.bucket_metrics else BUCKET_METRICS
    reps = 0 if args.no_bootstrap else max(0, int(args.boot))

    frames = collect_frames(out_dir, cities, splits)
    if not frames:
        raise SystemExit("no rank frames found - run step3/step4/... first")

    expected = [(c, s) for c in cities for s in splits]
    avail = available_methods(frames, expected_pairs=expected)
    methods = [m for m in METHODS if m in avail]
    if args.methods:
        wanted = {m.strip().upper() for m in args.methods.split(",")}
        methods = [m for m in methods if m in wanted]
    if not methods:
        raise SystemExit("no available methods")
    print(f"[info] methods available everywhere: {', '.join(methods)}")

    pairs = resolve_pairs(methods, args.pairs, args.all_pairs)
    # a pair may only be compared if both methods exist everywhere
    pairs = [(a, b, c) for a, b, c in pairs if a in methods and b in methods]
    print(f"[info] {len(pairs)} method pairs will be compared")

    metrics = {"overall": OVERALL_METRICS, "user_activity": bucket_metrics,
               "venue_freshness": bucket_metrics}

    all_rows = []
    for cell in expected:
        df = frames.get(cell)
        if df is None:
            continue
        city, split = cell
        rng = np.random.default_rng(args.seed + 1000 * cities.index(city)
                                    + 10 * splits.index(split))
        buckets = _cell_buckets(city, split, df, use_venue=not args.no_venue_buckets)
        rows = run_cell(city, split, df, pairs, metrics, buckets, reps, args.alpha,
                        rng, boot=not args.no_bootstrap)
        for r in rows:
            r["seed"] = args.seed
        all_rows.extend(rows)
        print(f"[info] {city}/{split}: {len(rows)} comparisons")

    # ---- pooled test over both cities (headline number of the report) ----
    if not args.no_pooled and len([c for c in cities]) > 1:
        test_frames = [(c, "test") for c in cities if (c, "test") in frames]
        if len(test_frames) == len(cities):
            stacked = pd.concat([frames[(c, "test")] for c in cities], ignore_index=True)
            rng = np.random.default_rng(args.seed + 999983)
            rows = run_cell("ALL", "test", stacked, pairs,
                             {"overall": OVERALL_METRICS}, [("overall", "overall",
                                                           np.ones(len(stacked), dtype=bool))],
                             reps, args.alpha, rng, boot=not args.no_bootstrap)
            for r in rows:
                r["seed"] = args.seed
            all_rows.extend(rows)
            print(f"[info] ALL/test (pooled): {len(rows)} comparisons")

    res = pd.DataFrame(all_rows)
    if res.empty:
        raise SystemExit("no comparisons were produced")
    res = finalize_results(res)
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    res.to_csv(out_csv, index=False)
    print(f"[info] wrote {out_csv} ({len(res)} rows)")

    meta = dict(seed=args.seed, boot=reps, alpha=args.alpha,
                n_pairs=len(pairs),
                n_core_pairs=sum(1 for p in pairs if p[2]),
                cells=[f"{c}/{s}" for c, s in expected],
                methods=methods,
                rows=len(res),
                csv=out_csv)
    write_summary(res, out_md, meta)
    print(f"[info] wrote {out_md}")

    verdict = (res.groupby(["city", "split", "bucket_kind", "metric"])
               .significant_at_05.agg(["sum", "count"]).reset_index()
               .to_dict("records")) if len(res) else []
    log = dict(meta=meta,
               n_rows=len(res),
               verdict_counts=verdict,
               per_pair=res[(res.bucket_kind == "overall") & (res.metric == "MRR")]
               .to_dict("records"))
    try:
        save_json(log, "significance_run.json")
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[warn] could not write the run log: {exc}")
    return meta


if __name__ == "__main__":
    main()
