from __future__ import annotations

from typing import Any

try:
    import torch
    import torch.nn as nn
    import torchaudio
except ImportError as _e:
    raise ImportError(
        "torchaudio/torch not installed — av_model requires them. "
        "Add torch, torchaudio to requirements.txt or use cloud-only mode."
    ) from _e


class AudioEncoder(nn.Module):
    def __init__(self, sample_rate: int, n_mels: int, hidden_dim: int, num_layers: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(sample_rate=sample_rate, n_mels=n_mels)
        self.db = torchaudio.transforms.AmplitudeToDB()

        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=(2, 1), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, hidden_dim, kernel_size=3, stride=(2, 1), padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, audio_waveform: torch.Tensor) -> torch.Tensor:
        spec = self.mel(audio_waveform)
        spec = self.db(spec)
        spec = (spec - spec.mean(dim=(-2, -1), keepdim=True)) / (spec.std(dim=(-2, -1), keepdim=True) + 1e-6)
        spec = spec.unsqueeze(1)

        features = self.conv(spec)
        features = features.mean(dim=2)
        tokens = features.transpose(1, 2)
        tokens = self.transformer(tokens)
        return tokens


class VideoEncoder(nn.Module):
    def __init__(self, hidden_dim: int, num_layers: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.conv3d = nn.Sequential(
            nn.Conv3d(3, 32, kernel_size=(3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2)),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 64, kernel_size=3, stride=(1, 2, 2), padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm3d(hidden_dim),
            nn.ReLU(inplace=True),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, video_tensor: torch.Tensor) -> torch.Tensor:
        features = self.conv3d(video_tensor)
        features = features.mean(dim=(-1, -2))
        tokens = features.transpose(1, 2)
        tokens = self.transformer(tokens)
        return tokens


class SegmentAggregator(nn.Module):
    """Aggregates chunk-level representations [B, num_chunks, D] -> [B, D].

    Using a small Transformer keeps VRAM bounded: num_chunks (e.g. 5-25) is
    tiny compared to raw token sequences (375+120 per chunk).
    """

    def __init__(self, hidden_dim: int, num_heads: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, chunk_repr: torch.Tensor) -> torch.Tensor:
        # chunk_repr: [B, num_chunks, D]
        out = self.transformer(chunk_repr)  # [B, num_chunks, D]
        return out.mean(dim=1)              # [B, D]


class MultimodalAVModel(nn.Module):
    def __init__(
        self,
        cfg: dict[str, Any],
    ) -> None:
        super().__init__()
        model_cfg = cfg["model"]
        mod_cfg = cfg["modalities"]
        labels_cfg = cfg["labels"]

        audio_hidden = model_cfg["audio_hidden"]
        video_hidden = model_cfg["video_hidden"]
        fusion_hidden = model_cfg["fusion_hidden"]

        self.audio_encoder = AudioEncoder(
            sample_rate=mod_cfg["sample_rate"],
            n_mels=mod_cfg["n_mels"],
            hidden_dim=audio_hidden,
            num_layers=model_cfg["num_layers_audio"],
            num_heads=model_cfg["num_heads"],
            dropout=model_cfg["dropout"],
        )
        self.video_encoder = VideoEncoder(
            hidden_dim=video_hidden,
            num_layers=model_cfg["num_layers_video"],
            num_heads=model_cfg["num_heads"],
            dropout=model_cfg["dropout"],
        )

        self.audio_proj = nn.Linear(audio_hidden, fusion_hidden)
        self.video_proj = nn.Linear(video_hidden, fusion_hidden)

        self.cross_attn_audio_to_video = nn.MultiheadAttention(
            embed_dim=fusion_hidden,
            num_heads=model_cfg["num_heads"],
            dropout=model_cfg["dropout"],
            batch_first=True,
        )
        self.cross_attn_video_to_audio = nn.MultiheadAttention(
            embed_dim=fusion_hidden,
            num_heads=model_cfg["num_heads"],
            dropout=model_cfg["dropout"],
            batch_first=True,
        )

        fusion_layer = nn.TransformerEncoderLayer(
            d_model=fusion_hidden,
            nhead=model_cfg["num_heads"],
            dim_feedforward=fusion_hidden * 4,
            dropout=model_cfg["dropout"],
            batch_first=True,
        )
        self.fusion_transformer = nn.TransformerEncoder(fusion_layer, num_layers=model_cfg["num_layers_fusion"])

        self.segment_aggregator = SegmentAggregator(
            hidden_dim=fusion_hidden,
            num_heads=model_cfg["num_heads"],
            num_layers=model_cfg.get("num_layers_segment", 2),
            dropout=model_cfg["dropout"],
        )

        self.dropout = nn.Dropout(model_cfg["dropout"])

        self.general_reg_head = nn.Linear(fusion_hidden, len(labels_cfg["general_score_names"]))
        self.general_cls_head = nn.Linear(fusion_hidden, len(labels_cfg["general_tag_names"]))

        self.vertical_reg_heads = nn.ModuleDict(
            {name: nn.Linear(fusion_hidden, 1) for name in labels_cfg["verticals"]}
        )
        self.vertical_cls_heads = nn.ModuleDict(
            {name: nn.Linear(fusion_hidden, len(labels_cfg["vertical_tag_names"])) for name in labels_cfg["verticals"]}
        )

    def forward(self, audio: torch.Tensor, video: torch.Tensor) -> dict[str, Any]:
        # audio: [B, num_chunks, audio_num_samples]
        # video: [B, num_chunks, C, T, H, W]
        B, N = audio.shape[:2]

        # --- Flatten chunks into batch dim for parallel encoding ---
        audio_flat = audio.reshape(B * N, audio.shape[2])          # [B*N, samples]
        video_flat = video.reshape(B * N, *video.shape[2:])         # [B*N, C, T, H, W]

        audio_tokens = self.audio_encoder(audio_flat)               # [B*N, T_a, D_a]
        video_tokens = self.video_encoder(video_flat)               # [B*N, T_v, D_v]

        audio_tokens = self.audio_proj(audio_tokens)                # [B*N, T_a, fusion]
        video_tokens = self.video_proj(video_tokens)                # [B*N, T_v, fusion]

        a2v, _ = self.cross_attn_audio_to_video(query=audio_tokens, key=video_tokens, value=video_tokens)
        v2a, _ = self.cross_attn_video_to_audio(query=video_tokens, key=audio_tokens, value=audio_tokens)

        fused_tokens = torch.cat([a2v, v2a], dim=1)                 # [B*N, T_a+T_v, fusion]
        fused_tokens = self.fusion_transformer(fused_tokens)        # [B*N, T_a+T_v, fusion]
        chunk_pooled = fused_tokens.mean(dim=1)                     # [B*N, fusion]

        # --- Restore chunk dim and aggregate across the full video ---
        chunk_pooled = chunk_pooled.reshape(B, N, -1)               # [B, num_chunks, fusion]
        pooled = self.segment_aggregator(chunk_pooled)              # [B, fusion]
        pooled = self.dropout(pooled)

        outputs: dict[str, Any] = {
            "general_scores": self.general_reg_head(pooled),
            "general_logits": self.general_cls_head(pooled),
            "vertical_scores": {},
            "vertical_logits": {},
        }

        for vertical_name, reg_head in self.vertical_reg_heads.items():
            outputs["vertical_scores"][vertical_name] = reg_head(pooled)
            outputs["vertical_logits"][vertical_name] = self.vertical_cls_heads[vertical_name](pooled)

        return outputs
