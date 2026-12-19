# Reproduce the complete local pipeline from the distributed compressed data.
#
#   .\run_final.ps1                  # core pipeline
#   $env:RUN_ABLATION="1"; .\run_final.ps1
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
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

$Python = if ($env:PYTHON) { $env:PYTHON } else { "python" }
New-Item -ItemType Directory -Force -Path "logs" | Out-Null

function Invoke-Python {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$PyArgs)
    & $Python @PyArgs
    if ($LASTEXITCODE -ne 0) {
        throw "python $($PyArgs -join ' ') failed with exit code $LASTEXITCODE"
    }
}

function Invoke-PythonLogged {
    param([string]$Log, [Parameter(ValueFromRemainingArguments = $true)][string[]]$PyArgs)
    & $Python @PyArgs *> $Log
    if ($LASTEXITCODE -ne 0) {
        throw "python $($PyArgs -join ' ') failed with exit code $LASTEXITCODE (see $Log)"
    }
}

function Invoke-PythonLoggedEcho {
    # writes the log *and* echoes to the console (used for the final verdict)
    param([string]$Log, [Parameter(ValueFromRemainingArguments = $true)][string[]]$PyArgs)
    & $Python @PyArgs 2>&1 | Tee-Object -FilePath $Log
    if ($LASTEXITCODE -ne 0) {
        throw "python $($PyArgs -join ' ') failed with exit code $LASTEXITCODE (see $Log)"
    }
}

function Invoke-PythonIfMissing {
    # Idempotent step helper: the command runs only when its artefact does
    # not exist yet.  The expensive training routes of step 9 (the STRONG
    # fusion and the HYBRID reranker) and of step 10 (the V2 model) are
    # guarded this way, so a re-run of run_final.ps1 never retrains a model
    # whose artefacts are already on disk.
    param([string]$Artefact, [string]$Log, [Parameter(ValueFromRemainingArguments = $true)][string[]]$PyArgs)
    if (Test-Path -LiteralPath $Artefact) {
        Write-Host "[skip] $Artefact already exists - not re-running: $($PyArgs -join ' ')"
        Add-Content -Path $Log -Value "[skip] $Artefact already exists - not re-running: $($PyArgs -join ' ')"
        return
    }
    & $Python @PyArgs *> $Log
    if ($LASTEXITCODE -ne 0) {
        throw "python $($PyArgs -join ' ') failed with exit code $LASTEXITCODE (see $Log)"
    }
}

# ---- prepare working data from the shipped compressed interface ------------
Invoke-Python src/step0_bootstrap.py --force

# ---- frozen candidate sets (all three splits, both cities) ----------------
Invoke-Python src/step3_candidates.py NYC
Invoke-Python src/step3_candidates.py TKY

# ---- member 2: GRU sequence model (fits on the train split only) ---------
Invoke-PythonLogged logs/s7_gru_fit_NYC.log src/step7_gru.py fit NYC
Invoke-PythonLogged logs/s7_gru_fit_TKY.log src/step7_gru.py fit TKY

# ---- member 2: sequence route 2 (GRU + cold-venue fallback fusion) -------
# "fit" selects (lambda, scope) on the VAL split only and writes
# logs/seq2_config_<CITY>.json.  The GRU weights are NOT retrained.
Invoke-PythonLogged logs/s8_seq2_fit_NYC.log src/step8_seq2.py fit NYC
Invoke-PythonLogged logs/s8_seq2_fit_TKY.log src/step8_seq2.py fit TKY

# ---- member 2: R2-B pure sequence route (self-attention encoder) ---------
# trained once on the train split (idempotent: the checkpoint is cached in
# outputs/cache/seq2/), evaluated on val before it is registered as a method.
Invoke-PythonLogged logs/s8_tr_fit_NYC.log src/step8_seq2.py fit-transformer NYC
Invoke-PythonLogged logs/s8_tr_fit_TKY.log src/step8_seq2.py fit-transformer TKY

# ---- train both cities, then rank val/test with the selected fusion weight -
Invoke-PythonLogged logs/s4_fit_NYC.log src/step4_methods.py fit NYC 20000
Invoke-PythonLogged logs/s4_fit_TKY.log src/step4_methods.py fit TKY 20000
Invoke-PythonLogged logs/s4_NYC.log src/step4_methods.py apply NYC 'val,test' 1.0
Invoke-PythonLogged logs/s4_TKY.log src/step4_methods.py apply TKY 'val,test' 1.0

# ---- the GRU apply must come *after* step4 apply (step4 rewrites the rank
#      table from scratch and would drop the rank_GRU column) ---------------
Invoke-PythonLogged logs/s7_gru_apply_NYC.log src/step7_gru.py apply NYC 'val,test'
Invoke-PythonLogged logs/s7_gru_apply_TKY.log src/step7_gru.py apply TKY 'val,test'

# ---- the SEQ2 apply comes after the GRU apply (it appends rank_SEQ2 to the
#      same main rank table) and before step5 (the metric tables) ------------
Invoke-PythonLogged logs/s8_seq2_apply_NYC.log src/step8_seq2.py apply NYC 'val,test'
Invoke-PythonLogged logs/s8_seq2_apply_TKY.log src/step8_seq2.py apply TKY 'val,test'

# ---- the R2-B apply writes rank_TRANSFORMER into the same main table ------
Invoke-PythonLogged logs/s8_tr_apply_NYC.log src/step8_seq2.py apply-transformer NYC 'val,test'
Invoke-PythonLogged logs/s8_tr_apply_TKY.log src/step8_seq2.py apply-transformer TKY 'val,test'

# ---- R4 track: the strictly causal fusion (STRONG) and the sequence x
#      feature reranker (HYBRID) --------------------------------------------
# "features" is the causal feature cache (idempotent: it is rebuilt only
# when the cache version changes), "ensemble" does the val-only weight
# search and writes the STRONG rank files, "hybrid" trains the MLP reranker
# and writes the HYBRID rank files.
# Both training routes are guarded by the existence of their rank file, so a
# re-run never retrains a model whose artefacts are already on disk.
# Snapshot the published baseline ranks/checkpoints before the fusion routes
# read them (a clean clone has no snapshot directory; force keeps it current).
Invoke-PythonLogged logs/s9_snapshot.log src/step9_strong.py snapshot --force
Invoke-PythonLogged logs/s9_features.log src/step9_strong.py features --split 'train,val,test'
Invoke-PythonIfMissing -Artefact 'outputs/v1_ranks_strong_NYC_test.csv' -Log logs/s9_ensemble_NYC.log src/step9_strong.py ensemble --city NYC --weights '0.25,0.5,1,2,4' --ks '10,30,60' --refine
Invoke-PythonIfMissing -Artefact 'outputs/v1_ranks_strong_TKY_test.csv' -Log logs/s9_ensemble_TKY.log src/step9_strong.py ensemble --city TKY --weights '0.25,0.5,1,2,4' --ks '10,30,60' --refine
Invoke-PythonIfMissing -Artefact 'outputs/v1_ranks_hybrid_NYC_test.csv' -Log logs/s9_hybrid_NYC.log src/step9_strong.py hybrid --city NYC
Invoke-PythonIfMissing -Artefact 'outputs/v1_ranks_hybrid_TKY_test.csv' -Log logs/s9_hybrid_TKY.log src/step9_strong.py hybrid --city TKY --max-train 100000
# Top-10 predictions of the final HYBRID model (the main evaluation method)
Invoke-PythonLogged logs/s9_predictions.log src/step9_strong.py export-hybrid
# "report" collects the routes into outputs/strong_*.csv
Invoke-PythonLogged logs/s9_report.log src/step9_strong.py report

# ---- R3 track: V2 (strictly causal time priors) ---------------------------
# "cache" builds the strictly causal feature cache (idempotent), "ablate"
# runs the feature-group ablation on val and writes the V2 rank files,
# "metrics" rebuilds outputs/v2_metrics.csv from the rank files.
Invoke-PythonLogged logs/s10_cache.log src/step10_causal_time.py cache --city 'NYC,TKY'
Invoke-PythonIfMissing -Artefact 'outputs/v1_ranks_v2_NYC_test.csv' -Log logs/s10_ablate_NYC.log src/step10_causal_time.py ablate --city NYC
Invoke-PythonIfMissing -Artefact 'outputs/v1_ranks_v2_TKY_test.csv' -Log logs/s10_ablate_TKY.log src/step10_causal_time.py ablate --city TKY
Invoke-PythonLogged logs/s10_metrics.log src/step10_causal_time.py metrics

# ---- evaluation, merged interfaces, tracked compressed copies --------------
# step5 must come AFTER every step that writes a rank file (step4/7/8/9/10),
# otherwise the method level gate would drop the methods whose rank column
# is not there yet.
Invoke-PythonLogged logs/s5_metrics.log src/step5_metrics.py

# ---- paired significance tests (V2 / HYBRID / STRONG included) ------------
Invoke-PythonLogged logs/s11_significance.log src/step11_significance.py
# step8_seq2.py breakdown writes BOTH the frozen R1 table (with the R1 method
# set only, byte identical to the R1 delivery) and the new table with the
# fallback applied.  step7_gru.py breakdown is not used any more: the method
# registry now contains SEQ2, so it would append SEQ2 rows to the frozen R1
# file.
Invoke-PythonLogged logs/s8_seq2_breakdown.log src/step8_seq2.py breakdown
Invoke-PythonLogged logs/s7_gru_paired.log src/step7_gru.py paired
Invoke-PythonLogged logs/s8_seq2_paired.log src/step8_seq2.py paired
Invoke-PythonLogged logs/s7_gru_counterfactual.log src/step7_gru.py counterfactual
Invoke-PythonLogged logs/merge.log src/merge_final.py
Invoke-PythonLogged logs/pack.log tools/pack_outputs.py

# ---- optional, expensive analyses used by figures 4-6 ----------------------
if ($env:RUN_ABLATION -eq "1") {
    Invoke-PythonLogged logs/s3b_NYC.log src/step3b_sweep.py NYC
    Invoke-PythonLogged logs/s6_NYC.log src/step6_ablation.py NYC
    Invoke-PythonLogged logs/s6_TKY.log src/step6_ablation.py TKY
    Invoke-PythonLogged logs/s7_gru_ablate.log src/step7_gru.py ablate
    Invoke-PythonLogged logs/s8_seq2_ablate.log src/step8_seq2.py ablate
}

Invoke-PythonLogged logs/plot.log src/plot_figures.py

# ---- the compliance check is the last step: its verdict is the last line ---
Invoke-PythonLoggedEcho logs/interface_check.log tools/check_interface.py
