param(
    [string]$Target = 'claw-code',
    [switch]$IncludeDocs,
    [switch]$IncludeTests
)

$ErrorActionPreference = 'Stop'

Set-Location (Split-Path -Parent $PSScriptRoot)

if (!(Test-Path $Target)) {
    throw "Target '$Target' not found."
}

Write-Host "`n=== Scan external code safety ==="
$scanArgs = @('scripts/external_code_safety_scan.py', '--target', $Target, '--out', 'data/security/claw_code_scan_code_only.json')
if ($IncludeDocs) { $scanArgs += '--include-docs' }
if ($IncludeTests) { $scanArgs += '--include-tests' }

c:/python313/python.exe @scanArgs
$scanExit = $LASTEXITCODE

Write-Host "`n=== Build intake plan ==="
c:/python313/python.exe scripts/external_knowledge_intake.py --scan-report data/security/claw_code_scan_code_only.json --out data/knowledge/external_intake_plan.json --backlog-out data/knowledge/claw_action_backlog.md --external-root $Target --project-root .

if ($scanExit -ne 0) {
    Write-Warning "High-risk patterns detected. Runtime import remains blocked; only knowledge extraction is allowed."
}

Write-Host "`nArtifacts:"
Write-Host "- data/security/claw_code_scan_code_only.json"
Write-Host "- data/knowledge/external_intake_plan.json"
Write-Host "- data/knowledge/claw_action_backlog.md"
Write-Host "`nDone."
