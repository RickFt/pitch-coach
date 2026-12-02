Param(
  [string]$ModelName = "fr_FR-siwis-medium",
  [string]$PiperVersion = "latest"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$piperRoot = Join-Path $root "data/models/piper"
$modelDir = Join-Path $piperRoot $ModelName
New-Item -ItemType Directory -Force -Path $piperRoot | Out-Null
New-Item -ItemType Directory -Force -Path $modelDir | Out-Null

$zipPath = Join-Path $piperRoot "piper_windows_amd64.zip"
$piperExe = Join-Path $piperRoot "piper\piper.exe"
$modelPath = Join-Path $modelDir "$ModelName.onnx"
$modelCfg = "$modelPath.json"

$modelBase = "https://huggingface.co/rhasspy/piper-voices/resolve/main/fr/fr_FR/siwis/medium"

Write-Host "[piper] downloading piper binary..."
$assetUrl = $null
$releaseApi = if ($PiperVersion -eq "latest") {
  "https://api.github.com/repos/rhasspy/piper/releases/latest"
} else {
  "https://api.github.com/repos/rhasspy/piper/releases/tags/$PiperVersion"
}

try {
  $release = Invoke-RestMethod -Uri $releaseApi -Headers @{ "User-Agent" = "ProjectX-PiperSetup" }
  $asset = $release.assets | Where-Object { $_.name -match "windows.*amd64.*\.zip$" } | Select-Object -First 1
  if ($asset) { $assetUrl = $asset.browser_download_url }
} catch {
  Write-Host "[piper] github api lookup failed, trying fallback URL..."
}

if (-not $assetUrl) {
  $fallbackTag = if ($PiperVersion -eq "latest") { "v1.2.0" } else { $PiperVersion }
  $assetUrl = "https://github.com/rhasspy/piper/releases/download/$fallbackTag/piper_windows_amd64.zip"
}

if (-not (Test-Path $zipPath)) {
  Invoke-WebRequest -Uri $assetUrl -OutFile $zipPath
} else {
  Write-Host "[piper] zip already present, reusing cached archive"
}

Write-Host "[piper] extracting binary..."
Expand-Archive -Path $zipPath -DestinationPath $piperRoot -Force
if (-not (Test-Path $piperExe)) {
  throw "piper executable not found at $piperExe after extraction"
}

Write-Host "[piper] downloading model + config..."
if (-not (Test-Path $modelPath) -or (Get-Item $modelPath).Length -lt 1000000) {
  Invoke-WebRequest -Uri "$modelBase/$ModelName.onnx?download=true" -OutFile $modelPath
} else {
  Write-Host "[piper] model already present"
}

if (-not (Test-Path $modelCfg) -or (Get-Item $modelCfg).Length -lt 1000) {
  Invoke-WebRequest -Uri "$modelBase/$ModelName.onnx.json?download=true" -OutFile $modelCfg
} else {
  Write-Host "[piper] model config already present"
}

Write-Host "[piper] smoke test..."
$testWav = Join-Path $piperRoot "piper_smoke.wav"
"Bonjour, ceci est un test de voix locale." | & $piperExe --model $modelPath --config $modelCfg --output_file $testWav
if (-not (Test-Path $testWav)) { throw "Piper smoke test failed" }

Write-Host "[piper] ready"
Write-Host "  exe   : $piperExe"
Write-Host "  model : $modelPath"
Write-Host "  test  : $testWav"
