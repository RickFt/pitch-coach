param(
    [switch]$SkipPytest,
    [string]$EnvFile = ".env",
    [string[]]$PytestTargets = @(
        "tests/test_coach_live_summary.py",
        "tests/test_dashboard_api.py",
        "tests/test_domain_layer.py"
    )
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

function Write-Check {
    param(
        [Parameter(Mandatory = $true)][bool]$Ok,
        [Parameter(Mandatory = $true)][string]$Message
    )

    if ($Ok) {
        Write-Host "[OK]  $Message" -ForegroundColor Green
    }
    else {
        Write-Host "[FAIL] $Message" -ForegroundColor Red
    }
}

function Normalize-EnvValue {
    param([string]$Raw)

    if ($null -eq $Raw) { return "" }
    $v = $Raw.Trim()

    if (($v.StartsWith('"') -and $v.EndsWith('"')) -or ($v.StartsWith("'") -and $v.EndsWith("'"))) {
        $v = $v.Substring(1, $v.Length - 2).Trim()
    }

    # Remove inline comments for unquoted values.
    if ($v -match '^(?<value>[^#]+?)\s+#') {
        $v = $Matches['value'].Trim()
    }

    return $v
}

function Get-EnvMap {
    param([Parameter(Mandatory = $true)][string]$Path)

    $map = @{}
    $lines = Get-Content -Path $Path
    foreach ($line in $lines) {
        $trim = $line.Trim()
        if (-not $trim -or $trim.StartsWith('#')) { continue }
        if ($trim -notmatch '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$') { continue }

        $key = $Matches[1]
        $raw = $Matches[2]
        $map[$key] = Normalize-EnvValue $raw
    }
    return $map
}

function LooksLikePlaceholder {
    param([string]$Value)

    if ([string]::IsNullOrWhiteSpace($Value)) { return $true }
    $v = $Value.Trim().ToLowerInvariant()

    $placeholderTokens = @(
        'change-me',
        'your-',
        'example',
        'replace',
        'xxx',
        'todo',
        'placeholder',
        'sk-...'
    )

    foreach ($token in $placeholderTokens) {
        if ($v.Contains($token)) { return $true }
    }

    return $false
}

$failCount = 0

Write-Host "== Project X pre-test check ==" -ForegroundColor Cyan

# 1) Files and git hygiene
$envPath = Join-Path $ProjectRoot $EnvFile
$envExists = Test-Path $envPath
Write-Check -Ok $envExists -Message "$EnvFile file exists"
if (-not $envExists) { $failCount++ }

$envIgnored = ((git check-ignore .env) -ne $null)
Write-Check -Ok $envIgnored -Message ".env is ignored by git"
if (-not $envIgnored) { $failCount++ }

# 2) Required environment variables
if ($envExists) {
    $envMap = Get-EnvMap -Path $envPath

    $required = @(
        'OPENAI_API_KEY',
        'FLASK_SECRET_KEY',
        'PROJECTX_API_TOKEN',
        'SUPABASE_URL',
        'SUPABASE_KEY',
        'SMTP_PASS',
        'APP_URL'
    )

    foreach ($key in $required) {
        $present = $envMap.ContainsKey($key)
        $value = if ($present) { [string]$envMap[$key] } else { '' }
        $looksPlaceholder = LooksLikePlaceholder $value
        $ok = $present -and -not $looksPlaceholder
        Write-Check -Ok $ok -Message "$key is set and not placeholder"
        if (-not $ok) { $failCount++ }
    }

    $originsPresent = $envMap.ContainsKey('PROJECTX_ALLOWED_ORIGINS') -and -not [string]::IsNullOrWhiteSpace([string]$envMap['PROJECTX_ALLOWED_ORIGINS'])
    Write-Check -Ok $originsPresent -Message "PROJECTX_ALLOWED_ORIGINS is configured"
    if (-not $originsPresent) {
        Write-Host "[WARN] Missing allowed origins increases API exposure during tests." -ForegroundColor Yellow
    }
}

# 3) Smoke tests for live-coach critical paths
if (-not $SkipPytest) {
    try {
        $targetsText = ($PytestTargets -join ' ')
        Write-Host "Running pytest smoke targets: $targetsText" -ForegroundColor Cyan
        python -m pytest @PytestTargets -q
        if ($LASTEXITCODE -ne 0) {
            Write-Check -Ok $false -Message "pytest smoke targets passed"
            $failCount++
        }
        else {
            Write-Check -Ok $true -Message "pytest smoke targets passed"
        }
    }
    catch {
        Write-Check -Ok $false -Message "pytest execution failed: $($_.Exception.Message)"
        $failCount++
    }
}
else {
    Write-Host "[SKIP] pytest smoke checks skipped" -ForegroundColor DarkYellow
}

# 4) Final verdict
if ($failCount -gt 0) {
    Write-Host "`nPre-test check FAILED with $failCount issue(s)." -ForegroundColor Red
    exit 1
}

Write-Host "`nPre-test check PASSED. Ready for tester rollout." -ForegroundColor Green
exit 0
