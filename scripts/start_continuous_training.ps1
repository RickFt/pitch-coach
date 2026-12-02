#!/usr/bin/env pwsh
<#
.SYNOPSIS
Launch continuous training loop in background with logging and control.

.PARAMETER Action
Action to perform: start, stop, status, logs

.PARAMETER ConfigPath
Path to training config (relative to PROJECT_ROOT)

.PARAMETER MaxPasses
Maximum number of training passes (0 = infinite)

.PARAMETER LogDir
Directory for training logs

.PARAMETER RestSec
Rest time between passes (seconds)

.EXAMPLE
# Start continuous training
.\start_continuous_training.ps1 -Action start -ConfigPath configs/train.yaml -MaxPasses 0

# Check status
.\start_continuous_training.ps1 -Action status

# View logs (last 20 lines)
.\start_continuous_training.ps1 -Action logs
#>

param(
    [ValidateSet("start", "stop", "status", "logs")]
    [string]$Action = "status",
    
    [string]$ConfigPath = "configs/train.yaml",
    [int]$MaxPasses = 0,
    [int]$RestSec = 30,
    [string]$LogDir = "data/training_logs",
    [string]$PythonCmd = "c:/python313/python.exe"
)

$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$PidFile = Join-Path $ProjectRoot "data" "training_loop.pid"
$LogFile = Join-Path $ProjectRoot $LogDir "continuous_training.jsonl"
$OutputLog = Join-Path $ProjectRoot $LogDir "loop_output.log"

function Start-TrainingLoop {
    param([string]$Config, [int]$MaxP, [int]$Rest)
    
    # Kill any existing process
    if (Test-Path $PidFile) {
        $OldPid = Get-Content $PidFile -Raw
        try {
            $proc = Get-Process -Id $OldPid -ErrorAction SilentlyContinue
            if ($proc) {
                Write-Host "Killing existing training process (PID $OldPid)..."
                Stop-Process -Id $OldPid -Force -ErrorAction SilentlyContinue
                Start-Sleep -Milliseconds 500
            }
        } catch { }
    }
    
    # Start new process in background
    $procArgs = @(
        "-m", "src.scripts.continuous_training_loop",
        "--config", $Config,
        "--log-dir", $LogDir,
        "--max-passes", $MaxP,
        "--rest-between-passes-sec", $Rest,
        "--python-cmd", $PythonCmd
    )
    
    Write-Host "Starting continuous training loop..."
    Write-Host "  Config: $Config"
    Write-Host "  Logs: $LogFile"
    Write-Host "  Max passes: $(if ($MaxP -le 0) { '∞' } else { $MaxP })"
    
    $proc = Start-Process -FilePath $PythonCmd `
        -ArgumentList $procArgs `
        -WorkingDirectory $ProjectRoot `
        -RedirectStandardOutput $OutputLog `
        -RedirectStandardError $OutputLog `
        -PassThru `
        -NoNewWindow
    
    $proc.Id | Out-File $PidFile -Encoding UTF8
    Write-Host "✓ Started training process (PID $($proc.Id))"
    Write-Host "✓ Output will be logged to: $OutputLog"
}

function Stop-TrainingLoop {
    if (-not (Test-Path $PidFile)) {
        Write-Host "No training process found (no PID file)."
        return
    }
    
    $Pid = Get-Content $PidFile -Raw
    try {
        $proc = Get-Process -Id $Pid -ErrorAction Stop
        Write-Host "Stopping training process (PID $Pid)..."
        Stop-Process -Id $Pid -Force
        Remove-Item $PidFile -Force
        Write-Host "✓ Training process stopped."
    } catch {
        Write-Host "Process not found or already stopped."
        Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
    }
}

function Get-TrainingStatus {
    if (-not (Test-Path $PidFile)) {
        Write-Host "Status: STOPPED (no PID file)"
        return
    }
    
    $Pid = Get-Content $PidFile -Raw
    $proc = Get-Process -Id $Pid -ErrorAction SilentlyContinue
    
    if ($proc) {
        $uptime = [datetime]::Now - $proc.StartTime
        Write-Host "Status: RUNNING"
        Write-Host "  PID: $Pid"
        Write-Host "  Started: $($proc.StartTime)"
        Write-Host "  Uptime: $($uptime.ToString('hh\:mm\:ss'))"
        Write-Host "  Memory: $([math]::Round($proc.WorkingSet / 1MB)) MB"
    } else {
        Write-Host "Status: STOPPED (process not found, stale PID file)"
        Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
    }
}

function Show-TrainingLogs {
    if (-not (Test-Path $LogFile)) {
        Write-Host "No logs found at: $LogFile"
        return
    }
    
    Write-Host "Recent training log entries:"
    Write-Host "================================"
    Get-Content $LogFile -Tail 20 | ForEach-Object {
        $entry = $_ | ConvertFrom-Json
        $status = $entry.status
        $pass = $entry.pass_number
        $elapsed = $entry.elapsed_sec
        Write-Host "  Pass #$pass: $status (${elapsed}s)"
    }
}

# Main
switch ($Action) {
    "start"  { Start-TrainingLoop -Config $ConfigPath -MaxP $MaxPasses -Rest $RestSec }
    "stop"   { Stop-TrainingLoop }
    "status" { Get-TrainingStatus }
    "logs"   { Show-TrainingLogs }
}
