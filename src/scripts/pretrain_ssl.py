from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.av_model.config import load_config
from src.av_model.model import MultimodalAVModel
from src.av_model.ssl_losses import info_nce, masked_mse, random_mask_2d, random_mask_tokens
from src.av_model.train_utils import RunningAverage, configure_compute_limits_from_env, seed_everything


class UnlabeledAVDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        sample_rate: int,
        audio_seconds: int,
        video_fps: int,
        video_seconds: int,
        video_size: int,
        n_mels: int,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")

        self.rows = []
        with self.manifest_path.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if line:
                    self.rows.append(json.loads(line))

        if len(self.rows) == 0:
            raise ValueError(f"Empty manifest: {self.manifest_path}")

        self.sample_rate = sample_rate
        self.audio_num_samples = sample_rate * audio_seconds
        self.video_num_frames = video_fps * video_seconds
        self.video_size = video_size
        self.audio_only_mode = str(os.getenv("PX_AUDIO_ONLY", "")).strip().lower() in {"1", "true", "yes", "on"}

        self.mel = torchaudio.transforms.MelSpectrogram(sample_rate=sample_rate, n_mels=n_mels)
        self.db = torchaudio.transforms.AmplitudeToDB()

    def _load_audio_wave(self, path: str) -> torch.Tensor:
        wav, sr = torchaudio.load(path)
        if wav.size(0) > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=self.sample_rate)

        wav = wav.squeeze(0)
        if wav.size(0) < self.audio_num_samples:
            wav = torch.nn.functional.pad(wav, (0, self.audio_num_samples - wav.size(0)))
        else:
            wav = wav[: self.audio_num_samples]
        return wav

    def _wave_to_mel(self, wav: torch.Tensor) -> torch.Tensor:
        mel = self.mel(wav)
        mel = self.db(mel).transpose(0, 1)
        mel = (mel - mel.mean()) / (mel.std() + 1e-6)
        return mel

    def _load_video(self, path: str) -> torch.Tensor:
        """Load video frames, return zeros if video unavailable or OOM. Shape: [C, T, H, W]"""
        if self.audio_only_mode:
            return torch.zeros((3, self.video_num_frames, self.video_size, self.video_size), dtype=torch.float32)
        try:
            capture = cv2.VideoCapture(path)
            if not capture.isOpened():
                # Fallback: return zero tensor in correct shape [C, T, H, W]
                return torch.zeros((3, self.video_num_frames, self.video_size, self.video_size), dtype=torch.float32)

            frames = []
            frame_count = 0
            max_frames_to_load = 500  # Limit frames to prevent OOM
            
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
                frame_count += 1
                if frame_count >= max_frames_to_load:
                    break
                    
            capture.release()

            if len(frames) == 0:
                # Fallback: return zero tensor in correct shape [C, T, H, W]
                return torch.zeros((3, self.video_num_frames, self.video_size, self.video_size), dtype=torch.float32)

            video = torch.from_numpy(np.stack(frames, axis=0)).float() / 255.0

            t = video.shape[0]
            idx = torch.linspace(0, t - 1, self.video_num_frames).long()
            video = video[idx].permute(0, 3, 1, 2)
            video = torch.nn.functional.interpolate(video, size=(self.video_size, self.video_size), mode="bilinear", align_corners=False)
            video = video.permute(1, 0, 2, 3)
            return video
        except (MemoryError, np._core._exceptions._ArrayMemoryError, RuntimeError) as e:
            # OOM or other memory errors - return zero tensor
            return torch.zeros((3, self.video_num_frames, self.video_size, self.video_size), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        wav = self._load_audio_wave(row["audio_path"])
        return {
            "audio": wav,
            "audio_mel": self._wave_to_mel(wav),
            "video": self._load_video(row["video_path"]),
        }


class SSLHead(nn.Module):
    def __init__(self, hidden_dim: int, proj_dim: int, n_mels: int) -> None:
        super().__init__()
        self.audio_recon = nn.Linear(hidden_dim, n_mels)
        self.video_recon = nn.Linear(hidden_dim, hidden_dim)
        self.audio_proj = nn.Linear(hidden_dim, proj_dim)
        self.video_proj = nn.Linear(hidden_dim, proj_dim)

    def forward(self, audio_tokens: torch.Tensor, video_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        audio_pooled = audio_tokens.mean(dim=1)
        video_pooled = video_tokens.mean(dim=1)
        return {
            "audio_recon": self.audio_recon(audio_tokens),
            "video_recon": self.video_recon(video_tokens),
            "audio_proj": self.audio_proj(audio_pooled),
            "video_proj": self.video_proj(video_pooled),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-supervised AV pretraining")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoints_dir/last.pt if available",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    compute_limits = configure_compute_limits_from_env()
    if compute_limits:
        print(f"Applied compute limits: {compute_limits}")
    seed_everything(cfg["seed"])

    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")

    ds = UnlabeledAVDataset(
        manifest_path=cfg["paths"]["unlabeled_manifest"],
        sample_rate=cfg["modalities"]["sample_rate"],
        audio_seconds=cfg["modalities"]["audio_seconds"],
        video_fps=cfg["modalities"]["video_fps"],
        video_seconds=cfg["modalities"]["video_seconds"],
        video_size=cfg["modalities"]["video_size"],
        n_mels=cfg["modalities"]["n_mels"],
    )

    loader = DataLoader(
        ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )

    model = MultimodalAVModel(
        {
            "model": cfg["model"],
            "modalities": cfg["modalities"],
            "labels": {
                "general_score_names": ["dummy"],
                "general_tag_names": ["dummy"],
                "verticals": ["investor_pitch"],
                "vertical_tag_names": ["dummy"],
            },
        }
    ).to(device)

    head = SSLHead(
        hidden_dim=cfg["model"]["fusion_hidden"],
        proj_dim=cfg["ssl"]["proj_dim"],
        n_mels=cfg["modalities"]["n_mels"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(head.parameters()),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    start_epoch = 1

    if args.resume:
        resume_path = ckpt_dir / "last.pt"
        if resume_path.exists():
            state = torch.load(resume_path, map_location=device)
            model.load_state_dict(state["model"])
            head.load_state_dict(state["head"])
            last_epoch = int(state.get("epoch", 0))
            start_epoch = max(1, last_epoch + 1)
            print(f"Resumed SSL from {resume_path} at epoch={last_epoch}")

    for epoch in range(start_epoch, cfg["training"]["epochs"] + 1):
        meter = RunningAverage()
        pbar = tqdm(loader, desc=f"ssl epoch {epoch:03d}")

        model.train()
        head.train()

        for batch in pbar:
            audio_wave = batch["audio"].to(device)
            audio_mel = batch["audio_mel"].to(device)
            video = batch["video"].to(device)

            audio_tokens = model.audio_proj(model.audio_encoder(audio_wave))
            video_tokens = model.video_proj(model.video_encoder(video))

            audio_tokens_masked, audio_mask = random_mask_tokens(audio_tokens, cfg["training"]["mask_ratio_audio"])
            video_tokens_masked, video_mask = random_mask_tokens(video_tokens, cfg["training"]["mask_ratio_video"])

            ssl_out = head(audio_tokens_masked, video_tokens_masked)

            target_audio = F.interpolate(
                audio_mel.transpose(1, 2),
                size=audio_tokens.shape[1],
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)

            loss_audio = masked_mse(ssl_out["audio_recon"], target_audio, audio_mask)
            loss_video = masked_mse(ssl_out["video_recon"], video_tokens.detach(), video_mask)
            loss_contrast = info_nce(ssl_out["audio_proj"], ssl_out["video_proj"], cfg["ssl"]["temperature"])

            loss = (
                cfg["ssl"]["audio_recon_weight"] * loss_audio
                + cfg["ssl"]["video_recon_weight"] * loss_video
                + cfg["ssl"]["av_contrastive_weight"] * loss_contrast
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            clip_grad_norm_(list(model.parameters()) + list(head.parameters()), cfg["training"]["grad_clip_norm"])
            optimizer.step()

            meter.update(float(loss.item()), audio_wave.size(0))
            pbar.set_postfix(loss=f"{meter.avg:.4f}")

        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "head": head.state_dict(),
            "config": cfg,
            "loss": meter.avg,
        }
        torch.save(state, ckpt_dir / "last.pt")
        print(f"Epoch {epoch:03d} ssl_loss={meter.avg:.4f}")

    print("SSL pretraining done")


if __name__ == "__main__":
    main()
