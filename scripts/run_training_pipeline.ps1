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
$PipelineName = 'training_pipeline'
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

    Invoke-Step -Name "Build and QA manifests" -Action {
        Assert-ActionAllowed -Action 'write-artifacts'
        ./scripts/run_data_pipeline.ps1
    }

    Invoke-Step -Name "SSL pretraining" -Action {
        Assert-ActionAllowed -Action 'write-artifacts'
        c:/python313/python.exe -m src.scripts.pretrain_ssl --config configs/pretrain_ssl.yaml
    }

    Invoke-Step -Name "Supervised training" -Action {
        Assert-ActionAllowed -Action 'write-artifacts'
        c:/python313/python.exe -m src.scripts.train --config configs/train.yaml
    }

    Invoke-Step -Name "Evaluate best checkpoint" -Action {
        Assert-ActionAllowed -Action 'write-artifacts'
        c:/python313/python.exe -m src.scripts.eval --config configs/train.yaml --checkpoint checkpoints/best.pt
    }

    Write-RunEvent -Step 'run_complete' -Status 'ok'
    Write-Host "`nTraining pipeline complete."
}
catch {
    Write-RunEvent -Step 'run_failed' -Status 'fail' -Detail $_.Exception.Message
    throw
}
