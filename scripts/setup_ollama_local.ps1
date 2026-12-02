Param(
  [string]$Model = "llama3.1:8b",
  [switch]$SkipPull
)

$ErrorActionPreference = "Stop"

Write-Host "[ollama] checking ollama availability..."
$ollama = Get-Command ollama -ErrorAction SilentlyContinue
$ollamaExe = if ($ollama) { $ollama.Source } else { "C:\Users\$env:USERNAME\AppData\Local\Programs\Ollama\ollama.exe" }

if (-not (Test-Path $ollamaExe)) {
  throw "Ollama CLI not found. Install Ollama first: https://ollama.com/download"
}

if (-not $SkipPull) {
  Write-Host "[ollama] pulling model $Model ..."
  & $ollamaExe pull $Model
}

Write-Host "[ollama] smoke test..."
$prompt = '{"ping":"ok"}'
$resp = & $ollamaExe run $Model $prompt
if (-not $resp) { throw "ollama run returned empty output" }

Write-Host "[ollama] ready"
Write-Host "  exe   : $ollamaExe"
Write-Host "  model : $Model"
