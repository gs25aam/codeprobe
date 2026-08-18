<#
.SYNOPSIS
    Start the CodeProbe demo: API server, web server, and the browser.

.DESCRIPTION
    Launches the FastAPI backend and a static file server in their own windows,
    waits for the API to finish loading the model, then opens the comparison
    page.

    Both use the virtual environment's own python, so nothing needs activating
    beforehand. Paths are resolved from the script's own location.

    Close the two spawned windows to stop the demo.

.EXAMPLE
    .\run_demo.ps1

.EXAMPLE
    .\run_demo.ps1 -NoBrowser
#>

[CmdletBinding()]
param(
    [int]$ApiPort = 8000,
    [int]$WebPort = 8080,

    # Do not open a browser window automatically.
    [switch]$NoBrowser,

    [string]$Adapter = "qlora_deepseek_coder_1.3b_v3"
)

# See run_benchmark.ps1: "Stop" turns harmless stderr output from a native
# command into a terminating error on PowerShell 5.1.
$ErrorActionPreference = "Continue"

$ProjectDir  = Join-Path $PSScriptRoot "codeprobe"
$FrontendDir = Join-Path $ProjectDir "frontend"
$VenvPython  = Join-Path $ProjectDir ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "No virtual environment found at:" -ForegroundColor Red
    Write-Host "  $VenvPython"
    Write-Host ""
    Write-Host "Run setup first:  .\setup.bat"
    exit 1
}

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " CodeProbe demo" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

Write-Host " starting the API on port $ApiPort"
Start-Process -FilePath $VenvPython `
    -ArgumentList @("-m", "uvicorn", "backend.app:app", "--port", "$ApiPort") `
    -WorkingDirectory $ProjectDir `
    -Environment @{ CODEPROBE_ADAPTER = $Adapter }

Write-Host " starting the web server on port $WebPort"
Start-Process -FilePath $VenvPython `
    -ArgumentList @("-m", "http.server", "$WebPort", "--bind", "127.0.0.1") `
    -WorkingDirectory $FrontendDir

# The API loads a 1.3B model before it answers anything, which takes about a
# minute and a half from cold. Polling avoids opening the page onto an error.
Write-Host ""
Write-Host " waiting for the model to load, usually 60 to 90 seconds..." -ForegroundColor DarkGray

$ready = $false
foreach ($attempt in 1..60) {
    Start-Sleep -Seconds 3
    try {
        $response = Invoke-RestMethod -Uri "http://127.0.0.1:$ApiPort/" -TimeoutSec 3
        if ($response.status -eq "online") {
            $ready = $true
            Write-Host ""
            Write-Host "    API ready on $($response.device), adapter $($response.adapter)" -ForegroundColor Green
            break
        }
    }
    catch {
        Write-Host "." -NoNewline -ForegroundColor DarkGray
    }
}

if (-not $ready) {
    Write-Host ""
    Write-Host " The API did not come up. Check the uvicorn window for the error." -ForegroundColor Red
    exit 1
}

$url = "http://127.0.0.1:$WebPort/compare.html"

if (-not $NoBrowser) {
    Start-Process $url
}

Write-Host ""
Write-Host "============================================================" -ForegroundColor Green
Write-Host " Demo running" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
Write-Host " comparison view : $url"
Write-Host " single view     : http://127.0.0.1:$WebPort/index.html"
Write-Host " API             : http://127.0.0.1:$ApiPort/"
Write-Host ""
Write-Host " Close the two spawned windows to stop the demo."
Write-Host ""
