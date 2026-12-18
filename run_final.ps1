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

# ---- train both cities, then rank val/test with the selected fusion weight -
Invoke-PythonLogged logs/s4_fit_NYC.log src/step4_methods.py fit NYC 20000
Invoke-PythonLogged logs/s4_fit_TKY.log src/step4_methods.py fit TKY 20000
Invoke-PythonLogged logs/s4_NYC.log src/step4_methods.py apply NYC 'val,test' 1.0
Invoke-PythonLogged logs/s4_TKY.log src/step4_methods.py apply TKY 'val,test' 1.0

# ---- the GRU apply must come *after* step4 apply (step4 rewrites the rank
#      table from scratch and would drop the rank_GRU column) ---------------
Invoke-PythonLogged logs/s7_gru_apply_NYC.log src/step7_gru.py apply NYC 'val,test'
Invoke-PythonLogged logs/s7_gru_apply_TKY.log src/step7_gru.py apply TKY 'val,test'

# ---- evaluation, merged interfaces, tracked compressed copies --------------
Invoke-PythonLogged logs/s5_metrics.log src/step5_metrics.py
Invoke-PythonLogged logs/s7_gru_breakdown.log src/step7_gru.py breakdown
Invoke-PythonLogged logs/s7_gru_paired.log src/step7_gru.py paired
Invoke-PythonLogged logs/s7_gru_counterfactual.log src/step7_gru.py counterfactual
Invoke-PythonLogged logs/merge.log src/merge_final.py
Invoke-PythonLogged logs/pack.log tools/pack_outputs.py

# ---- optional, expensive analyses used by figures 4-6 ----------------------
if ($env:RUN_ABLATION -eq "1") {
    Invoke-PythonLogged logs/s3b_NYC.log src/step3b_sweep.py NYC
    Invoke-PythonLogged logs/s6_NYC.log src/step6_ablation.py NYC
    Invoke-PythonLogged logs/s6_TKY.log src/step6_ablation.py TKY
    Invoke-PythonLogged logs/s7_gru_ablate.log src/step7_gru.py ablate
}

Invoke-PythonLogged logs/plot.log src/plot_figures.py

# ---- the compliance check is the last step: its verdict is the last line ---
Invoke-PythonLoggedEcho logs/interface_check.log tools/check_interface.py
