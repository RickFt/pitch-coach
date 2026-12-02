$ErrorActionPreference = 'Stop'

$python = if (Get-Command python -ErrorAction SilentlyContinue) { "python" } else { "c:/python313/python.exe" }

Write-Host "[1/3] Build manifests (balanced split, strict local media)..."
# Collect all data/raw_* directories to include recovered audio samples
$extraRoots = Get-ChildItem -Directory "data" | Where-Object { $_.Name -match "^raw" -and $_.Name -ne "raw" }
$extraArgs  = @($extraRoots | ForEach-Object { "--extra-raw-roots"; $_.FullName })

Write-Host "[1/3] Build manifests (balanced split, audio-only media check, all raw dirs)..."
& $python -m src.scripts.build_manifests `
	--raw-root data/raw `
	@extraArgs `
	--out-dir data/manifests `
	--train-ratio 0.8 --val-ratio 0.1 --seed 42 `
	--speaker-split-strategy balanced `
	--require-local-media --require-audio-only

Write-Host "[2/3] QA train manifest..."
& $python -m src.scripts.qa_manifests --manifest data/manifests/train_manifest.jsonl --sample-rate 16000 --min-audio-seconds 3 --min-video-frames 30

Write-Host "[3/3] QA val manifest..."
& $python -m src.scripts.qa_manifests --manifest data/manifests/val_manifest.jsonl --sample-rate 16000 --min-audio-seconds 3 --min-video-frames 30

Write-Host "Data pipeline complete."
