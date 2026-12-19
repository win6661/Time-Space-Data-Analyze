#!/usr/bin/env bash
# Reproduce the complete local pipeline from the distributed compressed data.
#
#   bash run_final.sh                  # core pipeline
#   RUN_ABLATION=1 bash run_final.sh   # + candidate sweep / feature ablation
#
# Raw Foursquare CSVs are not required: step0 rebuilds processed/split inputs
# from the checked-in data/final/*.csv.gz interface files.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python}"
mkdir -p logs
if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "Python executable not found: $PYTHON" >&2
    echo "On Windows, use Git Bash or run_final.ps1 (do not use WSL bash without Python)." >&2
    exit 127
fi

# ---- prepare working data from the shipped compressed interface ------------
"$PYTHON" src/step0_bootstrap.py --force

# ---- frozen candidate sets (all three splits, both cities) ----------------
"$PYTHON" src/step3_candidates.py NYC
"$PYTHON" src/step3_candidates.py TKY

# ---- member 2: GRU sequence model (fits on the train split only) ---------
# fit only needs outputs/candidates/<CITY>_train.npz + data/splits/, so it
# can run right after the candidate sets are built.
"$PYTHON" src/step7_gru.py fit NYC > logs/s7_gru_fit_NYC.log 2>&1
"$PYTHON" src/step7_gru.py fit TKY > logs/s7_gru_fit_TKY.log 2>&1

# ---- member 2: sequence route 2 (GRU + cold-venue fallback fusion) -------
# "fit" selects (lambda, scope) on the VAL split only and writes
# logs/seq2_config_<CITY>.json.  The GRU weights are NOT retrained.
"$PYTHON" src/step8_seq2.py fit NYC > logs/s8_seq2_fit_NYC.log 2>&1
"$PYTHON" src/step8_seq2.py fit TKY > logs/s8_seq2_fit_TKY.log 2>&1

# ---- member 2: R2-B pure sequence route (self-attention encoder) ----------
# trained once on the train split (idempotent: the checkpoint is cached in
# outputs/cache/seq2/), evaluated on val before it is registered as a method.
"$PYTHON" src/step8_seq2.py fit-transformer NYC > logs/s8_tr_fit_NYC.log 2>&1
"$PYTHON" src/step8_seq2.py fit-transformer TKY > logs/s8_tr_fit_TKY.log 2>&1

# ---- train both cities, then rank val/test with the selected fusion weight -
"$PYTHON" src/step4_methods.py fit NYC 20000 > logs/s4_fit_NYC.log 2>&1
"$PYTHON" src/step4_methods.py fit TKY 20000 > logs/s4_fit_TKY.log 2>&1
"$PYTHON" src/step4_methods.py apply NYC val,test 1.0 > logs/s4_NYC.log 2>&1
"$PYTHON" src/step4_methods.py apply TKY val,test 1.0 > logs/s4_TKY.log 2>&1

# ---- the GRU apply must come *after* step4 apply (step4 rewrites the rank
#      table from scratch and would drop the rank_GRU column) ---------------
"$PYTHON" src/step7_gru.py apply NYC val,test > logs/s7_gru_apply_NYC.log 2>&1
"$PYTHON" src/step7_gru.py apply TKY val,test > logs/s7_gru_apply_TKY.log 2>&1

# ---- the SEQ2 apply comes after the GRU apply (it appends rank_SEQ2 to the
#      same main rank table) and before step5 (the metric tables) ------------
"$PYTHON" src/step8_seq2.py apply NYC val,test > logs/s8_seq2_apply_NYC.log 2>&1
"$PYTHON" src/step8_seq2.py apply TKY val,test > logs/s8_seq2_apply_TKY.log 2>&1

# ---- the R2-B apply writes rank_TRANSFORMER into the same main table ------
"$PYTHON" src/step8_seq2.py apply-transformer NYC val,test > logs/s8_tr_apply_NYC.log 2>&1
"$PYTHON" src/step8_seq2.py apply-transformer TKY val,test > logs/s8_tr_apply_TKY.log 2>&1

# ---- evaluation, merged interfaces, tracked compressed copies --------------
"$PYTHON" src/step5_metrics.py > logs/s5_metrics.log 2>&1
# step8_seq2.py breakdown writes BOTH the frozen R1 table (with the R1 method
# set only, byte identical to the R1 delivery) and the new table with the
# fallback applied.  step7_gru.py breakdown is not used any more: the method
# registry now contains SEQ2, so it would append SEQ2 rows to the frozen R1
# file.
"$PYTHON" src/step8_seq2.py breakdown > logs/s8_seq2_breakdown.log 2>&1
"$PYTHON" src/step7_gru.py paired > logs/s7_gru_paired.log 2>&1
"$PYTHON" src/step8_seq2.py paired > logs/s8_seq2_paired.log 2>&1
"$PYTHON" src/step7_gru.py counterfactual > logs/s7_gru_counterfactual.log 2>&1
"$PYTHON" src/merge_final.py > logs/merge.log 2>&1
"$PYTHON" tools/pack_outputs.py > logs/pack.log 2>&1

# ---- optional, expensive analyses used by figures 4-6 ----------------------
if [ "${RUN_ABLATION:-0}" = "1" ]; then
    "$PYTHON" src/step3b_sweep.py NYC > logs/s3b_NYC.log 2>&1
    "$PYTHON" src/step6_ablation.py NYC > logs/s6_NYC.log 2>&1
    "$PYTHON" src/step6_ablation.py TKY > logs/s6_TKY.log 2>&1
    "$PYTHON" src/step7_gru.py ablate > logs/s7_gru_ablate.log 2>&1
    "$PYTHON" src/step8_seq2.py ablate > logs/s8_seq2_ablate.log 2>&1
fi

"$PYTHON" src/plot_figures.py > logs/plot.log 2>&1

# ---- the compliance check is the last step: its verdict is the last line ---
"$PYTHON" tools/check_interface.py 2>&1 | tee logs/interface_check.log
