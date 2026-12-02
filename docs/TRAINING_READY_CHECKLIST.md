# Training Ready Checklist

## 1) Data package ready
- [ ] Every sample has one metadata file `*.sample.json`
- [ ] `speaker_id` set correctly (anti-leak split)
- [ ] Labels lengths are correct (`general_scores=4`, `general_tags=4`, `vertical_tags=3`)

## 2) Files physically available
- [ ] All `audio_path` exist (`.wav`, 16kHz recommended)
- [ ] All `video_path` exist (`.mp4`)
- [ ] Minimum durations respected (audio >= 3s, video >= 30 frames)

## 3) Build manifests
```powershell
python -m src.scripts.build_manifests --raw-root data/raw --out-dir data/manifests --train-ratio 0.8 --val-ratio 0.1 --seed 42
```

## 4) QA manifests
```powershell
python -m src.scripts.qa_manifests --manifest data/manifests/train_manifest.jsonl --sample-rate 16000 --min-audio-seconds 3 --min-video-frames 30
python -m src.scripts.qa_manifests --manifest data/manifests/val_manifest.jsonl --sample-rate 16000 --min-audio-seconds 3 --min-video-frames 30
```

## 5) Train
```powershell
python -m src.scripts.pretrain_ssl --config configs/pretrain_ssl.yaml
python -m src.scripts.train --config configs/train.yaml
python -m src.scripts.eval --config configs/train.yaml --checkpoint checkpoints/best.pt
```

## 6) One-command mode
```powershell
./scripts/bootstrap_training.ps1
```
