$ErrorActionPreference = 'Stop'

if (-not (Test-Path .venv)) {
    Write-Host "[1/6] Create virtual environment..."
    python -m venv .venv
}

Write-Host "[2/6] Activate virtual environment..."
. .\.venv\Scripts\Activate.ps1

Write-Host "[3/6] Install dependencies..."
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

Write-Host "[4/6] Build manifests..."
python -m src.scripts.build_manifests --raw-root data/raw --out-dir data/manifests --train-ratio 0.8 --val-ratio 0.1 --seed 42

Write-Host "[5/6] Run QA on train/val manifests..."
python -m src.scripts.qa_manifests --manifest data/manifests/train_manifest.jsonl --sample-rate 16000 --min-audio-seconds 3 --min-video-frames 30
python -m src.scripts.qa_manifests --manifest data/manifests/val_manifest.jsonl --sample-rate 16000 --min-audio-seconds 3 --min-video-frames 30

Write-Host "[6/6] Start training stack..."
python -m src.scripts.pretrain_ssl --config configs/pretrain_ssl.yaml
python -m src.scripts.train --config configs/train.yaml
python -m src.scripts.eval --config configs/train.yaml --checkpoint checkpoints/best.pt

Write-Host "All done: training pipeline completed."
