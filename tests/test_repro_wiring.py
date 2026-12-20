"""Regression tests for the clean-clone wiring of the STRONG / HYBRID / V2 routes.

The expensive model runs are not exercised here; these checks lock the
command-line parameters that were found to diverge from the published
experiments, and the small code-level guards that prevent the old bugs from
coming back.
"""
from __future__ import annotations

# --- OpenMP runtime guard (must precede numpy / torch / scipy) -------------
try:  # package layout (``tests.test_*``)
    from ._openmp_env import enable_duplicate_openmp_ok  # type: ignore
except ImportError:  # flat layout (``unittest discover -s tests``)
    from _openmp_env import enable_duplicate_openmp_ok  # type: ignore

enable_duplicate_openmp_ok()
# ---------------------------------------------------------------------------

import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(rel_path: str) -> str:
    with open(os.path.join(ROOT, rel_path), encoding="utf-8") as fh:
        return fh.read()


class RunFinalWiringTests(unittest.TestCase):
    def test_snapshot_and_train_features_are_wired_before_hybrid(self):
        for name in ("run_final.sh", "run_final.ps1"):
            # PowerShell needs quotes around comma-separated values; the
            # semantic check below is independent of that quoting.
            text = _read(name).replace("'", "")
            self.assertIn("snapshot --force", text, name)
            self.assertIn("features --split train,val,test", text, name)
            self.assertLess(text.index("snapshot --force"),
                            text.index("ensemble --city NYC"), name)

    def test_strong_uses_the_published_grid_and_refinement(self):
        for name in ("run_final.sh", "run_final.ps1"):
            text = _read(name).replace("'", "")
            self.assertIn(
                "ensemble --city NYC --weights 0.25,0.5,1,2,4 --ks 10,30,60 --refine",
                text, name)
            self.assertIn(
                "ensemble --city TKY --weights 0.25,0.5,1,2,4 --ks 10,30,60 --refine",
                text, name)

    def test_tky_hybrid_keeps_the_published_subsample(self):
        for name in ("run_final.sh", "run_final.ps1"):
            self.assertIn("hybrid --city TKY --max-train 100000", _read(name), name)
        # Final HYBRID is an RRF of a base and an FGM branch.  The branches
        # are trained internally, so run_final must not pass a single-model
        # --fgm-eps switch.
        src = _read(os.path.join("src", "step9_strong.py"))
        self.assertIn("fgm_eps=0.0", src)
        self.assertIn("HYBRID_FGM_EPS = 0.2", src)
        self.assertIn("HYBRID_RRF_K = 10.0", src)
        self.assertIn("--fgm-eps", src)
        self.assertIn("register_forward_hook(capture)", src)
        self.assertIn("hybrid_fgm_{city}.pt", src)
        self.assertIn("predict_hybrid_rrf_split", src)
        for name in ("run_final.sh", "run_final.ps1"):
            self.assertNotIn("--fgm-eps", _read(name), name)

    def test_ensemble_grid_preserves_the_other_city(self):
        src = _read(os.path.join("src", "step9_strong.py"))
        self.assertIn(
            'grid_rows = [r for r in grid_rows if r.get("city") != city]', src)

    def test_v2_final_choice_excludes_the_old_tbin(self):
        src = _read(os.path.join("src", "step10_causal_time.py"))
        self.assertIn("strict_rows = [r for r in ab_rows", src)
        self.assertIn('if "tbin" in feats:', src)


if __name__ == "__main__":
    unittest.main()
