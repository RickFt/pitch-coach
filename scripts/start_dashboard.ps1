# Launch Project X dashboard with local DB sync.
# Usage: .\scripts\start_dashboard.ps1 [-Port 5050] [-NoBrowser] [-SkipDbSync]
param(
    [int]$Port = 5050,
    [switch]$NoBrowser,
    [switch]$SkipDbSync
)

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$pythonExe = $null
$pythonArgsPrefix = @()

$venvCandidates = @(
    (Join-Path $root ".venv\Scripts\python.exe"),
    (Join-Path $root ".venv311\Scripts\python.exe")
)

foreach ($candidate in $venvCandidates) {
    if (Test-Path $candidate) {
        $pythonExe = $candidate
        break
    }
}

if (-not $pythonExe) {
    try {
        & python --version | Out-Null
        $pythonExe = "python"
    } catch {}
}

if (-not $pythonExe) {
    try {
        & py -3 --version | Out-Null
        $pythonExe = "py"
        $pythonArgsPrefix = @("-3")
    } catch {}
}

if (-not $pythonExe) {
    Write-Host "Python not found. Create .venv or install Python." -ForegroundColor Red
    exit 1
}

$env:DASHBOARD_PORT = $Port

Write-Host ""
Write-Host "Project X dashboard"
Write-Host "URL: http://127.0.0.1:$Port"
Write-Host "Python: $pythonExe $($pythonArgsPrefix -join ' ')"
Write-Host "Press Ctrl+C to stop."
Write-Host ""

if (-not $SkipDbSync) {
    Write-Host "[1/2] Sync local SQLite DB..." -ForegroundColor Yellow
    $syncCode = 'from src.dashboard.db import sync_samples_to_db; print(sync_samples_to_db())'
    & $pythonExe @pythonArgsPrefix -c $syncCode
    if ($LASTEXITCODE -ne 0) {
        Write-Host "DB sync failed. Use -SkipDbSync to start anyway." -ForegroundColor Red
        exit $LASTEXITCODE
    }
    Write-Host "[OK] Local DB ready." -ForegroundColor Green
}

if (-not $NoBrowser) {
    Start-Process "http://127.0.0.1:$Port"
}

Write-Host "[2/2] Starting backend..." -ForegroundColor Yellow
& $pythonExe @pythonArgsPrefix -m src.dashboard.app
