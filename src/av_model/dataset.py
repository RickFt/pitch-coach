from __future__ import annotations

import json
import os
import wave
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.av_model.cloud_storage import S3CacheFetcher, S3ClientConfig, resolve_media_path

try:
    from scipy.io import wavfile as _wavfile
    from scipy.signal import resample_poly as _resample_poly
    import math as _math
    SCIPY_AUDIO = True
except Exception:
    SCIPY_AUDIO = False


class MultimodalPitchDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        sample_rate: int,
        audio_seconds: int,
        video_fps: int,
        video_seconds: int,
        video_size: int,
        num_chunks: int,
        vertical_names: list[str],
        cloud_enabled: bool = False,
        cloud_cache_dir: str | Path | None = None,
        cloud_s3_endpoint_url: str | None = None,
        cloud_s3_region: str | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")

        self.entries = self._read_manifest(self.manifest_path)
        if len(self.entries) == 0:
            raise ValueError(f"Manifest is empty: {self.manifest_path}")

        self.sample_rate = sample_rate
        self.audio_num_samples = sample_rate * audio_seconds  # samples per chunk
        self.video_num_frames = video_fps * video_seconds      # frames per chunk
        self.video_size = video_size
        self.num_chunks = num_chunks

        self.vertical_to_idx = {name: idx for idx, name in enumerate(vertical_names)}

        self.cloud_fetcher: S3CacheFetcher | None = None
        if cloud_enabled:
            cache_dir = Path(cloud_cache_dir or os.environ.get("PX_CLOUD_CACHE_DIR") or "data/cache/cloud_media")
            self.cloud_fetcher = S3CacheFetcher(
                cache_dir=cache_dir,
                config=S3ClientConfig(
                    endpoint_url=cloud_s3_endpoint_url or os.environ.get("PX_S3_ENDPOINT_URL"),
                    region_name=cloud_s3_region or os.environ.get("PX_S3_REGION", "eu-west-1"),
                    access_key_id=os.environ.get("PX_S3_ACCESS_KEY_ID"),
                    secret_access_key=os.environ.get("PX_S3_SECRET_ACCESS_KEY"),
                    session_token=os.environ.get("PX_S3_SESSION_TOKEN"),
                ),
            )

        audio_only_raw = str(os.environ.get("PX_AUDIO_ONLY", "")).strip().lower()
        self.force_audio_only = audio_only_raw in {"1", "true", "yes", "on"}

    @staticmethod
    def _read_manifest(path: Path) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        return rows

    def _load_audio_chunks(self, audio_path: str) -> torch.Tensor:
        """Load full audio and return [num_chunks, audio_num_samples] — VRAM stays bounded.

        Uses scipy.io.wavfile exclusively (no torchaudio / torchcodec dependency).
        Ensures all chunks have exactly the same size for stacking.
        """
        if not SCIPY_AUDIO:
            raise RuntimeError(
                "scipy is required for audio loading. Run: pip install scipy"
            )

        # Read metadata first to avoid loading very long WAVs entirely in RAM.
        sr_read, _ = _wavfile.read(audio_path, mmap=True)
        sr = int(sr_read)

        # Estimate sample count from file size to derive chunk start offsets.
        # For PCM WAV this is robust enough and avoids a full array allocation.
        file_size = os.path.getsize(audio_path)
        bytes_per_sample = 2  # default int16
        n_channels = 1
        try:
            with wave.open(audio_path, "rb") as wf:
                n_channels = max(1, int(wf.getnchannels()))
                sampwidth = max(1, int(wf.getsampwidth()))
                bytes_per_sample = sampwidth
                total_native_samples = int(wf.getnframes())
        except Exception:
            # Fallback approximation if wave header can't be parsed.
            total_native_samples = max(1, int(file_size // max(1, bytes_per_sample * n_channels)))

        # Convert desired output chunk length to native sample count (before resample).
        if sr != self.sample_rate:
            native_chunk_samples = int(round(self.audio_num_samples * sr / self.sample_rate))
        else:
            native_chunk_samples = int(self.audio_num_samples)
        native_chunk_samples = max(1, native_chunk_samples)

        min_native_len = native_chunk_samples * self.num_chunks
        total_native = max(total_native_samples, min_native_len)
        max_start_native = max(0, total_native - native_chunk_samples)
        starts_native = torch.linspace(0, max_start_native, self.num_chunks).long().tolist()

        # Load audio ONCE from disk, not multiple times inside the loop
        sr_read2, full_audio_arr = _wavfile.read(audio_path, mmap=False)
        sr = int(sr_read2)

        # Normalize integer PCM to float32 [-1, 1] once
        if full_audio_arr.dtype == np.int16:
            full_audio_arr = full_audio_arr.astype(np.float32) / 32768.0
        elif full_audio_arr.dtype == np.int32:
            full_audio_arr = full_audio_arr.astype(np.float32) / 2_147_483_648.0
        elif full_audio_arr.dtype == np.uint8:
            full_audio_arr = (full_audio_arr.astype(np.float32) - 128.0) / 128.0
        else:
            full_audio_arr = full_audio_arr.astype(np.float32)

        # Mix stereo/multi-channel to mono once
        if full_audio_arr.ndim > 1:
            full_audio_arr = full_audio_arr.mean(axis=1)

        # Resample if necessary (scipy.signal.resample_poly — no torch dependency)
        if sr != self.sample_rate:
            gcd = _math.gcd(sr, self.sample_rate)
            full_audio_arr = _resample_poly(full_audio_arr, self.sample_rate // gcd, sr // gcd).astype(np.float32)

        chunks: list[torch.Tensor] = []
        for s_native in starts_native:
            # Extract chunk from already-loaded audio array
            e_native = int(s_native) + native_chunk_samples
            audio_arr = full_audio_arr[int(s_native):e_native]

            chunk = torch.from_numpy(audio_arr.copy())
            if chunk.size(0) < self.audio_num_samples:
                chunk = F.pad(chunk, (0, self.audio_num_samples - chunk.size(0)))
            elif chunk.size(0) > self.audio_num_samples:
                chunk = chunk[: self.audio_num_samples]

            chunks.append(chunk)
        
        return torch.stack(chunks, dim=0)  # [num_chunks, audio_num_samples]

    def _load_video_chunks(self, video_path: str) -> torch.Tensor:
        """Load full video and return [num_chunks, C, T, H, W] — memory-efficient.
        
        Uses frame-by-frame reading to avoid loading entire video into memory.
        Uniformly samples num_chunks temporal windows from the video.
        """
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        # Get total frame count
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            capture.release()
            raise ValueError(f"Cannot determine frame count for: {video_path}")

        if total_frames == 0:
            capture.release()
            raise ValueError(f"Video has no frames: {video_path}")

        # Compute window start positions for num_chunks temporal windows
        max_start = max(0, total_frames - self.video_num_frames)
        if max_start > 0:
            window_starts = torch.linspace(0, max_start, self.num_chunks).long().tolist()
        else:
            # Video shorter than desired window
            window_starts = [0] * self.num_chunks

        chunk_tensors: list[torch.Tensor] = []

        for window_start in window_starts:
            # Seek to window start
            capture.set(cv2.CAP_PROP_POS_FRAMES, window_start)
            
            window_frames = []
            for frame_idx in range(self.video_num_frames):
                ok, frame = capture.read()
                if not ok:
                    # If we can't read more frames, repeat the last frame or use a placeholder
                    if window_frames:
                        frame = window_frames[-1]
                    else:
                        frame = np.zeros((self.video_size, self.video_size, 3), dtype=np.uint8)
                
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                # Resize early to keep memory bounded on high-resolution videos.
                if frame_rgb.shape[0] != self.video_size or frame_rgb.shape[1] != self.video_size:
                    frame_rgb = cv2.resize(
                        frame_rgb,
                        (self.video_size, self.video_size),
                        interpolation=cv2.INTER_AREA,
                    )
                window_frames.append(frame_rgb)
            
            # Stack frames and convert to tensor
            clip = torch.from_numpy(np.stack(window_frames, axis=0)).float() / 255.0  # [T, H, W, C]
            
            # IMPORTANT: ensure the size is compatible first
            H, W = clip.shape[1], clip.shape[2]
            if H == 0 or W == 0:
                # Handle degenerate case
                clip = torch.zeros((self.video_num_frames, self.video_size, self.video_size, 3), dtype=torch.float32)
            
            clip = clip.permute(0, 3, 1, 2)  # [T, C, H, W]
            clip = F.interpolate(clip, size=(self.video_size, self.video_size), mode="bilinear", align_corners=False)
            clip = clip.permute(1, 0, 2, 3)  # [C, T, H, W]
            chunk_tensors.append(clip)

        capture.release()
        return torch.stack(chunk_tensors, dim=0)  # [num_chunks, C, T, H, W]

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> dict[str, Any]:
        entry = self.entries[index]

        vertical = entry["vertical"]
        if vertical not in self.vertical_to_idx:
            raise ValueError(f"Unknown vertical '{vertical}' in manifest {self.manifest_path}")

        audio_path = resolve_media_path(
            entry,
            local_field="audio_path",
            cloud_field="audio_cloud_uri",
            fetcher=self.cloud_fetcher,
        )
        if self.force_audio_only:
            video_path = ""
        else:
            try:
                video_path = resolve_media_path(
                    entry,
                    local_field="video_path",
                    cloud_field="video_cloud_uri",
                    fetcher=self.cloud_fetcher,
                )
            except FileNotFoundError:
                video_path = ""

        if video_path and os.path.exists(str(video_path)):
            video_tensor = self._load_video_chunks(video_path)
        else:
            # Audio-only sample: substitute zero video tensor (video encoder sees silence).
            # The cross-attention will learn to rely on audio when video is unavailable.
            video_tensor = torch.zeros(
                self.num_chunks, 3, self.video_num_frames, self.video_size, self.video_size,
                dtype=torch.float32,
            )
        sample = {
            "audio": self._load_audio_chunks(audio_path),
            "video": video_tensor,
            "general_scores": torch.tensor(entry["general_scores"], dtype=torch.float32),
            "general_tags": torch.tensor(entry["general_tags"], dtype=torch.float32),
            "vertical_score": torch.tensor(entry["vertical_score"], dtype=torch.float32),
            "vertical_tags": torch.tensor(entry["vertical_tags"], dtype=torch.float32),
            "vertical_idx": torch.tensor(self.vertical_to_idx[vertical], dtype=torch.long),
        }
        return sample


def collate_fn(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    return {
        "audio": torch.stack([row["audio"] for row in batch], dim=0),
        "video": torch.stack([row["video"] for row in batch], dim=0),
        "general_scores": torch.stack([row["general_scores"] for row in batch], dim=0),
        "general_tags": torch.stack([row["general_tags"] for row in batch], dim=0),
        "vertical_score": torch.stack([row["vertical_score"] for row in batch], dim=0),
        "vertical_tags": torch.stack([row["vertical_tags"] for row in batch], dim=0),
        "vertical_idx": torch.stack([row["vertical_idx"] for row in batch], dim=0),
    }
