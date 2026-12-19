"""Single source of truth for the evaluated method list (added in R1).

Before this module every consumer (metrics tables, interface check, figures)
hard-coded its own method list, which meant that adding a method had to touch
four different files and that a missing rank column crashed the pipeline with
a bare ``KeyError`` / ``IndexError``.

With the registry the rule is:

* a new method is registered once, in ``EXTRA_METHODS``;
* it writes its own rank file ``outputs/v1_ranks_<method>_<city>_<split>.csv``
  (the ``v1_ranks_*.csv`` ignore rule keeps it out of git);
* :func:`load_rank_frame` merges that file back into the main table by ``inst``;
* :func:`available_methods` decides *per method* whether the method is
  complete on every (city, split) combination, so a method is either present
  in full in all three metric tables or absent from all of them - never half a
  row set.
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poi_common import OUT_DIR  # noqa: E402

#: methods that already existed in v1.3 (member 1)
BASE_METHODS = ["POP", "FREQ", "REC", "TF", "LR", "V1"]

#: methods added by the later members.  R1 adds "GRU"; R2 adds "SEQ2"
#: (sequence route 2: GRU + cold-venue fallback fusion) and "TRANSFORMER"
#: (the R2-B pure sequence route: a self-attention encoder); R3 appends "V2"
#: (strictly causal time priors) and the cross-track methods "STRONG"
#: (strictly causal multi-method RRF fusion) and "HYBRID" (GRU user vector +
#: strictly causal candidate features -> MLP reranker).
#:
#: The method token is the *file name* token of the side rank file
#: (``outputs/v1_ranks_<method>_<city>_<split>.csv``), lower case on disk and
#: upper case here.  It must not contain an underscore - the side file regex
#: ``_SIDE_FILE_RE`` only accepts ``[A-Za-z0-9]+`` for the method token.
EXTRA_METHODS = ["GRU", "SEQ2", "TRANSFORMER", "V2", "STRONG", "HYBRID"]

METHODS = BASE_METHODS + EXTRA_METHODS

CITIES = ("NYC", "TKY")
SPLITS = ("val", "test")

#: outputs/v1_ranks_<method>_<city>_<split>.csv  (method token is lower case)
_SIDE_FILE_RE = re.compile(
    r"^v1_ranks_(?P<method>[A-Za-z0-9]+)_(?P<city>[A-Za-z]+)_(?P<split>[a-z]+)\.csv$"
)


def rank_column(method: str) -> str:
    """Name of the rank column that carries ``method``."""
    return f"rank_{method}"


def _same_values(a, b) -> bool:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return False
    try:
        if a.dtype.kind in "fc" and b.dtype.kind in "fc":
            return bool(np.allclose(a, b, equal_nan=True))
        return bool(pd.Series(a).equals(pd.Series(b)))
    except Exception:  # pragma: no cover - defensive
        return False


def side_rank_files(city: str, split: str, out_dir: str) -> list:
    """Independent per-method rank files that belong to (city, split)."""
    found = []
    if not os.path.isdir(out_dir):
        return found
    for name in sorted(os.listdir(out_dir)):
        m = _SIDE_FILE_RE.match(name)
        if not m:
            continue
        if m.group("city") != city or m.group("split") != split:
            continue
        found.append((m.group("method").upper(), os.path.join(out_dir, name)))
    return found


def load_rank_frame(city: str, split: str, out_dir: str | None = None) -> "pd.DataFrame":
    """Return the evaluation frame of one (city, split).

    The base table is ``outputs/v1_ranks_<city>_<split>.csv``.  Every
    independent ``outputs/v1_ranks_<method>_<city>_<split>.csv`` is merged
    back in by ``inst`` so that a method which was not written into the main
    table still reaches the metrics.

    A side file is merged only when its ``inst`` column is unique, has the
    same number of rows as the main table and covers the same instances;
    otherwise it is skipped with a ``[warn]`` line (never an exception).
    """
    out_dir = out_dir if out_dir is not None else OUT_DIR
    main_path = os.path.join(out_dir, f"v1_ranks_{city}_{split}.csv")
    if not os.path.exists(main_path):
        raise FileNotFoundError(main_path)
    base = pd.read_csv(main_path)
    if "inst" not in base.columns:
        raise ValueError(f"{main_path}: no 'inst' column")
    if base["inst"].duplicated().any():
        raise ValueError(f"{main_path}: duplicated 'inst' values")
    base_inst = base["inst"].to_numpy()

    for method, path in side_rank_files(city, split, out_dir):
        col = rank_column(method)
        try:
            extra = pd.read_csv(path)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[warn] side rank file unreadable, skipped: {path} ({exc})")
            continue
        if "inst" not in extra.columns:
            print(f"[warn] side rank file has no 'inst' column, skipped: {path}")
            continue
        if extra["inst"].duplicated().any():
            print(f"[warn] side rank file has duplicated 'inst', skipped: {path}")
            continue
        if len(extra) != len(base):
            print(f"[warn] side rank file has {len(extra)} rows != {len(base)}, "
                  f"skipped: {path}")
            continue
        if col not in extra.columns:
            print(f"[warn] side rank file has no {col} column, skipped: {path}")
            continue
        extra_idx = extra.set_index("inst")
        missing = np.setdiff1d(base_inst, extra_idx.index.to_numpy())
        if missing.size:
            print(f"[warn] side rank file inst mismatch ({missing.size} instances), "
                  f"skipped: {path}")
            continue
        aligned = extra_idx.reindex(base_inst)
        for c in extra.columns:
            if c == "inst":
                continue
            if not (c.startswith("rank_") or c.startswith("top10_")):
                continue
            new = aligned[c].to_numpy()
            if c in base.columns and not _same_values(base[c].to_numpy(), new):
                print(f"[warn] {c} differs between {os.path.basename(main_path)} and "
                      f"{os.path.basename(path)}; the side file wins")
            base[c] = new
    return base


def available_methods(frames: dict, expected_pairs=None) -> set:
    """Method level availability.

    A method counts as available only when its ``rank_<method>`` column exists
    on *every* (city, split) combination of ``expected_pairs``.  The three
    metric tables filter on the returned set, so a method is either complete
    in all three tables or absent from all of them.  Per-cell skipping would
    leave half a row set in ``metrics_table.csv`` and nothing in the pooled and
    bucket tables, which breaks the "all or nothing" contract.
    """
    if expected_pairs is None:
        expected_pairs = sorted(frames.keys())
    avail = set()
    for m in METHODS:
        missing = []
        for city, split in expected_pairs:
            df = frames.get((city, split))
            if df is None or rank_column(m) not in df.columns:
                missing.append(f"{city}/{split}")
        if missing:
            print(f"[warn] method {m} unavailable (missing: {', '.join(missing)}) "
                  f"— excluded from all metric tables")
        else:
            avail.add(m)
    return avail
