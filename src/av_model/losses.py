from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def compute_total_loss(
    outputs: dict[str, Any],
    batch: dict[str, torch.Tensor],
    vertical_names: list[str],
    loss_weights: dict[str, float],
    loss_cfg: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    cfg = loss_cfg or {}
    regression_loss_name = str(cfg.get("regression", "mse")).strip().lower()
    huber_delta = float(cfg.get("huber_delta", 1.0))
    label_smoothing = max(0.0, min(0.2, float(cfg.get("label_smoothing", 0.0))))

    def _reg_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if regression_loss_name == "huber":
            return F.huber_loss(pred, target, delta=huber_delta)
        return F.mse_loss(pred, target)

    def _smooth_labels(target: torch.Tensor) -> torch.Tensor:
        if label_smoothing <= 0.0:
            return target
        return target * (1.0 - label_smoothing) + 0.5 * label_smoothing

    # pos_weight: scalar or per-class tensor to upweight positive labels (address class imbalance).
    # Configured as loss.pos_weight in train.yaml (e.g. 10.0 for 8% positive rate → ratio ~11:1).
    raw_pos_weight = cfg.get("pos_weight", None)

    def _cls_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        smoothed = _smooth_labels(target)
        if raw_pos_weight is not None:
            n_classes = logits.shape[-1]
            if isinstance(raw_pos_weight, (int, float)):
                pw = torch.full((n_classes,), float(raw_pos_weight), dtype=torch.float32, device=logits.device)
            else:
                pw = torch.tensor(list(raw_pos_weight), dtype=torch.float32, device=logits.device)
            return F.binary_cross_entropy_with_logits(logits, smoothed, pos_weight=pw)
        return F.binary_cross_entropy_with_logits(logits, smoothed)

    general_reg_loss = _reg_loss(outputs["general_scores"], batch["general_scores"])
    general_cls_loss = _cls_loss(outputs["general_logits"], batch["general_tags"])

    vertical_reg_loss = torch.tensor(0.0, device=batch["general_scores"].device)
    vertical_cls_loss = torch.tensor(0.0, device=batch["general_scores"].device)
    active_verticals = 0

    for vertical_idx, vertical_name in enumerate(vertical_names):
        mask = batch["vertical_idx"] == vertical_idx
        if not torch.any(mask):
            continue

        pred_score = outputs["vertical_scores"][vertical_name][mask].squeeze(-1)
        target_score = batch["vertical_score"][mask]
        pred_tags = outputs["vertical_logits"][vertical_name][mask]
        target_tags = batch["vertical_tags"][mask]

        vertical_reg_loss = vertical_reg_loss + _reg_loss(pred_score, target_score)
        vertical_cls_loss = vertical_cls_loss + _cls_loss(pred_tags, target_tags)
        active_verticals += 1

    if active_verticals > 0:
        vertical_reg_loss = vertical_reg_loss / active_verticals
        vertical_cls_loss = vertical_cls_loss / active_verticals

    total_loss = (
        loss_weights["general_reg"] * general_reg_loss
        + loss_weights["general_cls"] * general_cls_loss
        + loss_weights["vertical_reg"] * vertical_reg_loss
        + loss_weights["vertical_cls"] * vertical_cls_loss
    )

    metrics = {
        "total": float(total_loss.detach().cpu()),
        "general_reg": float(general_reg_loss.detach().cpu()),
        "general_cls": float(general_cls_loss.detach().cpu()),
        "vertical_reg": float(vertical_reg_loss.detach().cpu()),
        "vertical_cls": float(vertical_cls_loss.detach().cpu()),
    }

    return total_loss, metrics
