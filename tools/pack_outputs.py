"""Compress the derived CSV deliverables that are tracked as .csv.gz files.

The pipeline writes plain CSV files locally (easy to inspect).  The repository
tracks a small set of compressed copies so a fresh clone can use them without
needing Git LFS.  Re-run this after the pipeline so the tracked copies stay in
sync with the fresh outputs.
"""
from __future__ import annotations

import gzip
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (source CSV, tracked gzip file)
FILES = (
    (os.path.join("data", "final", "venues.csv"),
     os.path.join("data", "final", "venues.csv.gz")),
    (os.path.join("outputs", "v1_predictions.csv"),
     os.path.join("outputs", "v1_predictions.csv.gz")),
    (os.path.join("outputs", "v1_predictions_val.csv"),
     os.path.join("outputs", "v1_predictions_val.csv.gz")),
    (os.path.join("outputs", "hybrid_predictions.csv"),
     os.path.join("outputs", "hybrid_predictions.csv.gz")),
    (os.path.join("outputs", "hybrid_predictions_val.csv"),
     os.path.join("outputs", "hybrid_predictions_val.csv.gz")),
)


def gzip_deterministic(src: str, dst: str) -> None:
    tmp = dst + ".tmp"
    with open(src, "rb") as fin, open(tmp, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0,
                           compresslevel=6) as gz:
            while True:
                chunk = fin.read(1 << 20)
                if not chunk:
                    break
                gz.write(chunk)
    os.replace(tmp, dst)


def main() -> int:
    missing = []
    for src_rel, dst_rel in FILES:
        src = os.path.join(ROOT, src_rel)
        dst = os.path.join(ROOT, dst_rel)
        if not os.path.exists(src):
            missing.append(src_rel)
            continue
        gzip_deterministic(src, dst)
        print(f"packed {dst_rel} ({os.path.getsize(dst):,} bytes)")
    if missing:
        print("missing sources (run the pipeline first): " + ", ".join(missing),
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
