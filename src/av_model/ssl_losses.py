from __future__ import annotations

import torch
import torch.nn.functional as F


def random_mask_2d(x: torch.Tensor, mask_ratio: float) -> tuple[torch.Tensor, torch.Tensor]:
    b, t, f = x.shape
    keep = int(t * (1.0 - mask_ratio))
    noise = torch.rand(b, t, device=x.device)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_keep = ids_shuffle[:, :keep]

    mask = torch.ones((b, t), device=x.device)
    mask.scatter_(1, ids_keep, 0.0)
    masked = x.clone()
    masked[mask.bool()] = 0.0
    return masked, mask


def random_mask_tokens(x: torch.Tensor, mask_ratio: float) -> tuple[torch.Tensor, torch.Tensor]:
    b, t, d = x.shape
    keep = int(t * (1.0 - mask_ratio))
    noise = torch.rand(b, t, device=x.device)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_keep = ids_shuffle[:, :keep]

    mask = torch.ones((b, t), device=x.device)
    mask.scatter_(1, ids_keep, 0.0)
    masked = x.clone()
    masked[mask.bool()] = 0.0
    return masked, mask


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    loss = (pred - target) ** 2
    if loss.dim() == 3:
        loss = loss.mean(dim=-1)
    denom = mask.sum().clamp_min(1.0)
    return (loss * mask).sum() / denom


def info_nce(audio_emb: torch.Tensor, video_emb: torch.Tensor, temperature: float) -> torch.Tensor:
    audio_emb = F.normalize(audio_emb, dim=-1)
    video_emb = F.normalize(video_emb, dim=-1)

    logits = (audio_emb @ video_emb.t()) / temperature
    targets = torch.arange(logits.size(0), device=logits.device)

    loss_a2v = F.cross_entropy(logits, targets)
    loss_v2a = F.cross_entropy(logits.t(), targets)
    return 0.5 * (loss_a2v + loss_v2a)
