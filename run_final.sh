#!/usr/bin/env bash
# Reproduce the complete local pipeline from the distributed compressed data.
#
#   bash run_final.sh                  # core pipeline
#   RUN_ABLATION=1 bash run_final.sh   # + candidate sweep / feature ablation
#
# Raw Foursquare CSVs are not required: step0 rebuilds processed/split inputs
# from the checked-in data/final/*.csv.gz interface files.
#
# The pipeline order is fixed by the data dependencies:
#   step0 -> step3 -> step7/step8 (fit) -> step4 (fit/apply)
#         -> step7/step8 (apply) -> step9 (STRONG + HYBRID)
#         -> step10 (V2) -> step5 (metrics) -> step11 (significance)
#         -> merge -> pack -> check_interface -> plot
# step5 MUST come after every step that writes a rank file, otherwise the
# method level gate of the registry drops the methods that are not there yet.
#
# Unit tests: `python -m unittest discover -s tests` needs no environment
# variable - the OpenMP runtime guard lives in tests/_openmp_env.py and is
# imported by every test module before numpy / scipy / torch.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python}"
mkdir -p logs
if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "Python executable not found: $PYTHON" >&2
    echo "On Windows, use Git Bash or run_final.ps1 (do not use WSL bash without Python)." >&2
    exit 127
fi

# ---- idempotent step helper -------------------------------------------------
# run_if_missing <artefact> <log> <command...>
#
# The expensive training routes of step 9 (the STRONG fusion and the HYBRID
# reranker) and of step 10 (the V2 model) are *guarded*: they only run when
# their rank file does not exist yet.  This makes a re-run of run_final.sh
# idempotent - it never overwrites an artefact that is already correct, and a
# fresh checkout (no artefacts) reproduces everything from scratch.
run_if_missing() {
    local artefact="$1"; shift
    local log="$1"; shift
    if [ -e "$artefact" ]; then
        echo "[skip] $artefact already exists - not re-running: $*" | tee -a "$log"
        return 0
    fi
    "$@" > "$log" 2>&1
}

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

# ---- R4 track: the strictly causal fusion (STRONG) and the sequence x
#      feature reranker (HYBRID) --------------------------------------------
# "features" is the causal feature cache (idempotent: it is rebuilt only
# when the cache version changes), "ensemble" does the val-only weight
# search and writes the STRONG rank files, "hybrid" trains the MLP reranker
# and writes the HYBRID rank files.
# Both training routes are guarded by the existence of their rank file, so a
# re-run never retrains a model whose artefacts are already on disk.
"$PYTHON" src/step9_strong.py snapshot --force > logs/s9_snapshot.log 2>&1
"$PYTHON" src/step9_strong.py features --split train,val,test > logs/s9_features.log 2>&1
run_if_missing outputs/v1_ranks_strong_NYC_test.csv logs/s9_ensemble_NYC.log \
    "$PYTHON" src/step9_strong.py ensemble --city NYC --weights 0.25,0.5,1,2,4 --ks 10,30,60 --refine
run_if_missing outputs/v1_ranks_strong_TKY_test.csv logs/s9_ensemble_TKY.log \
    "$PYTHON" src/step9_strong.py ensemble --city TKY --weights 0.25,0.5,1,2,4 --ks 10,30,60 --refine
run_if_missing outputs/v1_ranks_hybrid_NYC_test.csv logs/s9_hybrid_NYC.log \
    "$PYTHON" src/step9_strong.py hybrid --city NYC
run_if_missing outputs/v1_ranks_hybrid_TKY_test.csv logs/s9_hybrid_TKY.log \
    "$PYTHON" src/step9_strong.py hybrid --city TKY --max-train 100000
# Top-10 predictions of the final HYBRID model (the main evaluation method)
"$PYTHON" src/step9_strong.py export-hybrid > logs/s9_predictions.log 2>&1
# "report" collects the routes into outputs/strong_*.csv
"$PYTHON" src/step9_strong.py report > logs/s9_report.log 2>&1

# ---- R3 track: V2 (strictly causal time priors) ---------------------------
# "cache" builds the strictly causal feature cache (idempotent), "ablate"
# runs the feature-group ablation on val and writes the V2 rank files,
# "metrics" rebuilds outputs/v2_metrics.csv from the rank files.
"$PYTHON" src/step10_causal_time.py cache --city NYC,TKY > logs/s10_cache.log 2>&1
run_if_missing outputs/v1_ranks_v2_NYC_test.csv logs/s10_ablate_NYC.log \
    "$PYTHON" src/step10_causal_time.py ablate --city NYC
run_if_missing outputs/v1_ranks_v2_TKY_test.csv logs/s10_ablate_TKY.log \
    "$PYTHON" src/step10_causal_time.py ablate --city TKY
"$PYTHON" src/step10_causal_time.py metrics > logs/s10_metrics.log 2>&1

# ---- evaluation, merged interfaces, tracked compressed copies --------------
# step5 must come AFTER every step that writes a rank file (step4/7/8/9/10),
# otherwise the method level gate would drop the methods whose rank column
# is not there yet.
"$PYTHON" src/step5_metrics.py > logs/s5_metrics.log 2>&1

# ---- paired significance tests (V2 / HYBRID / STRONG included) ------------
"$PYTHON" src/step11_significance.py > logs/s11_significance.log 2>&1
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
