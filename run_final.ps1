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

# ---- prepare working data from the shipped compressed interface ------------
Invoke-Python src/step0_bootstrap.py --force

# ---- frozen candidate sets (all three splits, both cities) ----------------
Invoke-Python src/step3_candidates.py NYC
Invoke-Python src/step3_candidates.py TKY

# ---- train both cities, then rank val/test with the selected fusion weight -
Invoke-PythonLogged logs/s4_fit_NYC.log src/step4_methods.py fit NYC 20000
Invoke-PythonLogged logs/s4_fit_TKY.log src/step4_methods.py fit TKY 20000
Invoke-PythonLogged logs/s4_NYC.log src/step4_methods.py apply NYC 'val,test' 1.0
Invoke-PythonLogged logs/s4_TKY.log src/step4_methods.py apply TKY 'val,test' 1.0

# ---- evaluation, merged interfaces, tracked compressed copies --------------
Invoke-PythonLogged logs/s5_metrics.log src/step5_metrics.py
Invoke-PythonLogged logs/merge.log src/merge_final.py
Invoke-PythonLogged logs/pack.log tools/pack_outputs.py
Invoke-PythonLogged logs/interface_check.log tools/check_interface.py

# ---- optional, expensive analyses used by figures 4-6 ----------------------
if ($env:RUN_ABLATION -eq "1") {
    Invoke-PythonLogged logs/s3b_NYC.log src/step3b_sweep.py NYC
    Invoke-PythonLogged logs/s6_NYC.log src/step6_ablation.py NYC
    Invoke-PythonLogged logs/s6_TKY.log src/step6_ablation.py TKY
}

Invoke-PythonLogged logs/plot.log src/plot_figures.py
Write-Output "DONE"
