param(
    [switch]$EnableExternalKnowledgeGate,
    [switch]$FailOnHighRisk,
    [switch]$EnableParityHarness,
    [ValidateSet('read-only', 'workspace-write', 'danger-full-access')][string]$PermissionMode = 'workspace-write',
    [int]$RetryCount = 1,
    [string]$RunLogPath = 'data/telemetry/pipeline_runs.jsonl',
    [string]$ExternalTarget = 'claw-code'
)

$ErrorActionPreference = 'Stop'
$PipelineName = 'quality_cycle'
$RunId = [Guid]::NewGuid().ToString()
$ProjectRoot = Split-Path -Parent $PSScriptRoot

function Write-RunEvent {
    param(
        [Parameter(Mandatory = $true)][string]$Step,
        [Parameter(Mandatory = $true)][string]$Status,
        [int]$DurationMs = 0,
        [string]$Detail = ''
    )

    c:/python313/python.exe scripts/pipeline_event_logger.py --out $RunLogPath --run-id $RunId --pipeline $PipelineName --step $Step --status $Status --duration-ms $DurationMs --detail $Detail | Out-Null
}

function Assert-ActionAllowed {
    param(
        [Parameter(Mandatory = $true)][string]$Action,
        [string]$TargetPath = ''
    )

    if ($PermissionMode -eq 'danger-full-access') {
        return
    }

    if ($Action -eq 'write-artifacts' -and $PermissionMode -eq 'read-only') {
        throw "Permission mode '$PermissionMode' blocks write operations."
    }

    if ($Action -eq 'external-target' -and $TargetPath) {
        $resolved = (Resolve-Path $TargetPath).Path
        if ($PermissionMode -ne 'danger-full-access' -and -not $resolved.StartsWith($ProjectRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "Permission mode '$PermissionMode' blocks external target outside workspace: $resolved"
        }
    }
}

function Invoke-Step {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][scriptblock]$Action
    )

    $maxAttempts = [Math]::Max(1, $RetryCount + 1)
    for ($attempt = 1; $attempt -le $maxAttempts; $attempt++) {
        Write-Host "`n=== $Name (attempt $attempt/$maxAttempts) ==="
        $started = Get-Date
        try {
            & $Action
            if ($LASTEXITCODE -eq 0 -or $null -eq $LASTEXITCODE) {
                $duration = [int]((Get-Date) - $started).TotalMilliseconds
                Write-RunEvent -Step $Name -Status 'ok' -DurationMs $duration -Detail "attempt=$attempt"
                return
            }
            throw "exit code $LASTEXITCODE"
        }
        catch {
            $duration = [int]((Get-Date) - $started).TotalMilliseconds
            $isLastAttempt = $attempt -eq $maxAttempts
            $status = if ($isLastAttempt) { 'fail' } else { 'retry' }
            Write-RunEvent -Step $Name -Status $status -DurationMs $duration -Detail $_.Exception.Message

            if ($isLastAttempt) {
                throw "Step failed ($Name): $($_.Exception.Message)"
            }
            Write-Warning "Step '$Name' failed on attempt $attempt. Retrying..."
        }
    }
}

Set-Location $ProjectRoot
Write-RunEvent -Step 'run_start' -Status 'ok' -Detail "permission_mode=$PermissionMode"

try {
    Invoke-Step -Name "Doctor preflight" -Action {
        c:/python313/python.exe -m src.scripts.doctor_project_x
    }

    if ($EnableParityHarness) {
        Invoke-Step -Name "Deterministic parity harness" -Action {
            c:/python313/python.exe scripts/run_projectx_parity.py --out results/parity/projectx_parity_latest.json
        }
    }

    if ($EnableExternalKnowledgeGate) {
        if (Test-Path $ExternalTarget) {
            Assert-ActionAllowed -Action 'external-target' -TargetPath $ExternalTarget
            Write-Host "`n=== External knowledge gate ==="
            c:/python313/python.exe scripts/external_code_safety_scan.py --target $ExternalTarget --out data/security/claw_code_scan_code_only.json
            $scanExit = $LASTEXITCODE

            c:/python313/python.exe scripts/external_knowledge_intake.py --scan-report data/security/claw_code_scan_code_only.json --out data/knowledge/external_intake_plan.json

            if ($scanExit -ne 0) {
                $msg = "External scan reported high risk. Extraction-only mode remains enforced."
                if ($FailOnHighRisk) {
                    throw $msg
                } else {
                    Write-Warning $msg
                }
            }
        } else {
            Write-Warning "External target '$ExternalTarget' not found; skipping knowledge gate."
        }
    }

    Invoke-Step -Name "Pytest" -Action {
        c:/python313/python.exe -m pytest tests -q
    }

    $outDir = "data/manifests/smoke_run"
    Invoke-Step -Name "Build manifests" -Action {
        Assert-ActionAllowed -Action 'write-artifacts'
        if (Test-Path $outDir) { Remove-Item $outDir -Recurse -Force }
        c:/python313/python.exe -m src.scripts.build_manifests --raw-root data/raw_tune_run2 --out-dir $outDir --train-ratio 0.8 --val-ratio 0.1 --seed 42
    }

    Invoke-Step -Name "QA train manifest" -Action {
        c:/python313/python.exe -m src.scripts.qa_manifests --manifest "$outDir/train_manifest.jsonl" --sample-rate 16000 --min-audio-seconds 3 --min-video-frames 30
    }

    Invoke-Step -Name "Lipsync quality gate" -Action {
        c:/python313/python.exe scripts/quality_gate.py --summary results/eval_run1_vs_run2.json --min-confidence 0.3 --max-abs-offset 8 --max-min-dist 13.5 --best-source-must-contain raw_tune_run2
    }

    Write-RunEvent -Step 'run_complete' -Status 'ok'
    Write-Host "`nQuality cycle complete."
}
catch {
    Write-RunEvent -Step 'run_failed' -Status 'fail' -Detail $_.Exception.Message
    throw
}
