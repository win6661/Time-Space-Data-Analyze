# Reproduce the complete local pipeline from the distributed compressed data.
#
#   .\run_final.ps1                  # core pipeline
#   $env:RUN_ABLATION="1"; .\run_final.ps1
#
# Raw Foursquare CSVs are not required: step0 rebuilds processed/split inputs
# from the checked-in data/final/*.csv.gz interface files.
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

# ---- evaluation, merged interfaces, tracked compressed copies --------------
Invoke-PythonLogged logs/s5_metrics.log src/step5_metrics.py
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
