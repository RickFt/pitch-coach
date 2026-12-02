from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class _RegressionAccumulator:
    abs_sum: float = 0.0
    sq_sum: float = 0.0
    pred_sum: float = 0.0
    target_sum: float = 0.0
    pred_sq_sum: float = 0.0
    target_sq_sum: float = 0.0
    dot_sum: float = 0.0
    count: int = 0

    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        if pred.numel() == 0:
            return
        diff = (pred.detach() - target.detach()).reshape(-1)
        p = pred.detach().reshape(-1).to(torch.float64)
        t = target.detach().reshape(-1).to(torch.float64)
        self.abs_sum += float(diff.abs().sum().cpu())
        self.sq_sum += float((diff * diff).sum().cpu())
        self.pred_sum += float(p.sum().cpu())
        self.target_sum += float(t.sum().cpu())
        self.pred_sq_sum += float((p * p).sum().cpu())
        self.target_sq_sum += float((t * t).sum().cpu())
        self.dot_sum += float((p * t).sum().cpu())
        self.count += int(diff.numel())

    def compute(self, prefix: str) -> dict[str, float]:
        if self.count == 0:
            return {f"{prefix}_mae": 0.0, f"{prefix}_rmse": 0.0, f"{prefix}_pearson": 0.0}
        mae = self.abs_sum / self.count
        rmse = (self.sq_sum / self.count) ** 0.5
        n = float(self.count)
        cov = self.dot_sum - (self.pred_sum * self.target_sum / n)
        var_p = self.pred_sq_sum - (self.pred_sum * self.pred_sum / n)
        var_t = self.target_sq_sum - (self.target_sum * self.target_sum / n)
        den = (max(var_p, 0.0) * max(var_t, 0.0)) ** 0.5
        pearson = (cov / den) if den > 1e-12 else 0.0
        return {
            f"{prefix}_mae": mae,
            f"{prefix}_rmse": rmse,
            f"{prefix}_pearson": float(pearson),
        }


@dataclass
class _MultiLabelAccumulator:
    tp: torch.Tensor
    fp: torch.Tensor
    fn: torch.Tensor
    brier_sum: float
    brier_count: int

    @classmethod
    def create(cls, num_labels: int) -> "_MultiLabelAccumulator":
        z = torch.zeros(num_labels, dtype=torch.float64)
        return cls(tp=z.clone(), fp=z.clone(), fn=z.clone(), brier_sum=0.0, brier_count=0)

    def update(self, logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> None:
        if logits.numel() == 0:
            return
        pred = (torch.sigmoid(logits.detach()) >= threshold).to(torch.int32)
        tgt = (target.detach() >= 0.5).to(torch.int32)
        pred = pred.reshape(-1, pred.shape[-1]).to(torch.float64)
        tgt = tgt.reshape(-1, tgt.shape[-1]).to(torch.float64)
        probs = torch.sigmoid(logits.detach()).reshape(-1, logits.shape[-1]).to(torch.float64)

        self.tp += (pred * tgt).sum(dim=0).cpu()
        self.fp += (pred * (1.0 - tgt)).sum(dim=0).cpu()
        self.fn += ((1.0 - pred) * tgt).sum(dim=0).cpu()
        sq = (probs - tgt) * (probs - tgt)
        self.brier_sum += float(sq.sum().cpu())
        self.brier_count += int(sq.numel())

    def compute(self, prefix: str) -> dict[str, float]:
        eps = 1e-12
        precision = self.tp / (self.tp + self.fp + eps)
        recall = self.tp / (self.tp + self.fn + eps)
        f1_per_label = 2.0 * precision * recall / (precision + recall + eps)

        tp = float(self.tp.sum())
        fp = float(self.fp.sum())
        fn = float(self.fn.sum())
        micro_p = tp / (tp + fp + eps)
        micro_r = tp / (tp + fn + eps)
        micro_f1 = 2.0 * micro_p * micro_r / (micro_p + micro_r + eps)

        return {
            f"{prefix}_f1_macro": float(f1_per_label.mean().item()),
            f"{prefix}_f1_micro": float(micro_f1),
            f"{prefix}_brier": float(self.brier_sum / max(self.brier_count, 1)),
        }


class EpochMetricsAccumulator:
    """Accumulates regression + multilabel metrics over a full epoch."""

    def __init__(self, vertical_names: list[str], general_tag_count: int, vertical_tag_count: int, *, threshold: float = 0.5) -> None:
        self.vertical_names = vertical_names
        self.threshold = threshold
        self.general_reg = _RegressionAccumulator()
        self.vertical_reg = _RegressionAccumulator()
        self.general_cls = _MultiLabelAccumulator.create(general_tag_count)
        self.vertical_cls = _MultiLabelAccumulator.create(vertical_tag_count)

    def update(self, outputs: dict, batch: dict[str, torch.Tensor]) -> None:
        self.general_reg.update(outputs["general_scores"], batch["general_scores"])
        self.general_cls.update(outputs["general_logits"], batch["general_tags"], threshold=self.threshold)

        for vertical_idx, vertical_name in enumerate(self.vertical_names):
            mask = batch["vertical_idx"] == vertical_idx
            if not torch.any(mask):
                continue
            pred_score = outputs["vertical_scores"][vertical_name][mask].squeeze(-1)
            target_score = batch["vertical_score"][mask]
            pred_tags = outputs["vertical_logits"][vertical_name][mask]
            target_tags = batch["vertical_tags"][mask]
            self.vertical_reg.update(pred_score, target_score)
            self.vertical_cls.update(pred_tags, target_tags, threshold=self.threshold)

    def compute(self) -> dict[str, float]:
        result = {}
        result.update(self.general_reg.compute("general"))
        result.update(self.vertical_reg.compute("vertical"))
        result.update(self.general_cls.compute("general"))
        result.update(self.vertical_cls.compute("vertical"))
        return result
