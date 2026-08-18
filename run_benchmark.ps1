<#
.SYNOPSIS
    Run the benchmark on both arms and print the comparison.

.DESCRIPTION
    Evaluates the QLoRA fine-tuned model and the un-adapted base model on the
    same tasks, then runs the statistical comparison.

    Every command uses the virtual environment's own python. Activating first is
    not required, and plain "python" would be the system interpreter, which does
    not have the dependencies and fails with ModuleNotFoundError.

    Paths are resolved from the script's own location, so it can be started from
    any working directory.

.EXAMPLE
    .\run_benchmark.ps1

.EXAMPLE
    .\run_benchmark.ps1 -Limit 20          # more tasks, more statistical power

.EXAMPLE
    .\run_benchmark.ps1 -Benchmark humaneval
#>

[CmdletBinding()]
param(
    # Number of benchmark tasks. Ten samples are drawn per task.
    [int]$Limit = 5,

    [ValidateSet("mbpp_subset", "humaneval", "humaneval_cpp")]
    [string]$Benchmark = "mbpp_subset",

    [string]$OutputDir = "results_v3",

    [string]$Adapter = "qlora_deepseek_coder_1.3b_v3"
)

# Deliberately not "Stop". PowerShell 5.1 wraps every stderr line from a native
# command in a NativeCommandError, and under "Stop" that kills the script even
# when the command succeeds. The python here writes ordinary progress and
# warnings to stderr, so exit codes are checked explicitly instead.
$ErrorActionPreference = "Continue"

$ProjectDir = Join-Path $PSScriptRoot "codeprobe"
$VenvPython = Join-Path $ProjectDir ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "No virtual environment found at:" -ForegroundColor Red
    Write-Host "  $VenvPython"
    Write-Host ""
    Write-Host "Run setup first:  .\setup.bat"
    exit 1
}

$env:CODEPROBE_ADAPTER = $Adapter

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " CodeProbe benchmark" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " benchmark : $Benchmark"
Write-Host " tasks     : $Limit  (10 samples each, so $($Limit * 10) generations per arm)"
Write-Host " adapter   : $Adapter"
Write-Host " output    : $OutputDir"
Write-Host ""
Write-Host " Two arms run in sequence. Expect a few minutes each on a GPU," -ForegroundColor DarkGray
Write-Host " considerably longer on CPU. The model loads once per arm." -ForegroundColor DarkGray

Push-Location $ProjectDir
try {
    foreach ($strategy in @("finetune", "base_local")) {
        Write-Host ""
        Write-Host "------------------------------------------------------------"
        Write-Host " $strategy" -ForegroundColor Cyan
        Write-Host "------------------------------------------------------------"

        & $VenvPython pipelines/run_baseline.py `
            --strategy $strategy `
            --benchmark $Benchmark `
            --limit $Limit `
            --output-dir $OutputDir

        if ($LASTEXITCODE -ne 0) {
            Write-Host ""
            Write-Host "The $strategy run failed. Check the error above." -ForegroundColor Red
            exit 1
        }
    }

    Write-Host ""
    Write-Host "------------------------------------------------------------"
    Write-Host " comparison" -ForegroundColor Cyan
    Write-Host "------------------------------------------------------------"

    & $VenvPython analysis/statistical_analysis.py --dir $OutputDir
}
finally {
    Pop-Location
}

Write-Host ""
Write-Host "============================================================" -ForegroundColor Green
Write-Host " Done" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
Write-Host " Per-sample detail is in codeprobe\$OutputDir\*_detailed.csv"
Write-Host ""
