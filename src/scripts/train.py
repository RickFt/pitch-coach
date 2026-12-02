from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.av_model.config import load_config
from src.av_model.dataset import MultimodalPitchDataset, collate_fn
from src.av_model.losses import compute_total_loss
from src.av_model.metrics import EpochMetricsAccumulator
from src.av_model.model import MultimodalAVModel
from src.av_model.train_utils import RunningAverage, configure_compute_limits_from_env, seed_everything


def _selection_score(metrics: dict[str, float], cfg: dict) -> float:
    ev = cfg.get("evaluation") or {}
    weights = ev.get("selection_weights") or {}
    w_g_mae = float(weights.get("general_mae", 0.4))
    w_v_mae = float(weights.get("vertical_mae", 0.4))
    w_g_f1 = float(weights.get("general_f1", 0.1))
    w_v_f1 = float(weights.get("vertical_f1", 0.1))
    w_g_pearson = float(weights.get("general_pearson", 0.0))
    w_v_pearson = float(weights.get("vertical_pearson", 0.0))

    g_pearson_penalty = (1.0 - max(-1.0, min(1.0, float(metrics.get("general_pearson", 0.0))))) / 2.0
    v_pearson_penalty = (1.0 - max(-1.0, min(1.0, float(metrics.get("vertical_pearson", 0.0))))) / 2.0

    score = (
        w_g_mae * float(metrics.get("general_mae", 0.0))
        + w_v_mae * float(metrics.get("vertical_mae", 0.0))
        + w_g_f1 * (1.0 - float(metrics.get("general_f1_macro", 0.0)))
        + w_v_f1 * (1.0 - float(metrics.get("vertical_f1_macro", 0.0)))
        + w_g_pearson * g_pearson_penalty
        + w_v_pearson * v_pearson_penalty
    )
    return float(score)


def run_epoch(model, loader, optimizer, device, cfg, train: bool):
    model.train(mode=train)

    meter_total = RunningAverage()
    meter_greg = RunningAverage()
    meter_gcls = RunningAverage()
    meter_vreg = RunningAverage()
    meter_vcls = RunningAverage()
    eval_cfg = cfg.get("evaluation") or {}
    metrics_acc = EpochMetricsAccumulator(
        vertical_names=cfg["labels"]["verticals"],
        general_tag_count=len(cfg["labels"]["general_tag_names"]),
        vertical_tag_count=len(cfg["labels"]["vertical_tag_names"]),
        threshold=float(eval_cfg.get("classification_threshold", 0.5)),
    )

    desc = "train" if train else "val"
    pbar = tqdm(loader, desc=desc)

    for batch in pbar:
        batch = {key: value.to(device) for key, value in batch.items()}

        with torch.set_grad_enabled(train):
            outputs = model(batch["audio"], batch["video"])
            loss, metrics = compute_total_loss(
                outputs=outputs,
                batch=batch,
                vertical_names=cfg["labels"]["verticals"],
                loss_weights=cfg["loss_weights"],
                loss_cfg=(cfg.get("loss") or {}),
            )

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip_norm"])
                optimizer.step()

        batch_size = batch["audio"].shape[0]
        meter_total.update(metrics["total"], batch_size)
        meter_greg.update(metrics["general_reg"], batch_size)
        meter_gcls.update(metrics["general_cls"], batch_size)
        meter_vreg.update(metrics["vertical_reg"], batch_size)
        meter_vcls.update(metrics["vertical_cls"], batch_size)
        metrics_acc.update(outputs, batch)

        pbar.set_postfix(loss=f"{meter_total.avg:.4f}")

    epoch_metrics = {
        "total": meter_total.avg,
        "general_reg": meter_greg.avg,
        "general_cls": meter_gcls.avg,
        "vertical_reg": meter_vreg.avg,
        "vertical_cls": meter_vcls.avg,
    }
    epoch_metrics.update(metrics_acc.compute())
    return epoch_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AV model from scratch")
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    compute_limits = configure_compute_limits_from_env()
    if compute_limits:
        print(f"Applied compute limits: {compute_limits}")
    reproducibility = cfg.get("reproducibility") or {}
    seed_everything(cfg["seed"], deterministic=bool(reproducibility.get("deterministic", True)))

    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")

    train_manifest = Path(cfg["paths"]["train_manifest"])
    val_manifest = Path(cfg["paths"]["val_manifest"])
    if not train_manifest.exists() or not val_manifest.exists():
        raise FileNotFoundError(
            f"Missing manifests. Expected: {train_manifest} and {val_manifest}. See README for JSONL format."
        )

    dataset_kwargs = {
        "sample_rate": cfg["modalities"]["sample_rate"],
        "audio_seconds": cfg["modalities"]["audio_seconds"],
        "video_fps": cfg["modalities"]["video_fps"],
        "video_seconds": cfg["modalities"]["video_seconds"],
        "video_size": cfg["modalities"]["video_size"],
        "num_chunks": cfg["modalities"]["num_chunks"],
        "vertical_names": cfg["labels"]["verticals"],
        "cloud_enabled": bool((cfg.get("cloud") or {}).get("enabled", False)),
        "cloud_cache_dir": (cfg.get("cloud") or {}).get("cache_dir"),
        "cloud_s3_endpoint_url": (cfg.get("cloud") or {}).get("s3_endpoint_url"),
        "cloud_s3_region": (cfg.get("cloud") or {}).get("s3_region"),
    }

    train_ds = MultimodalPitchDataset(train_manifest, **dataset_kwargs)
    val_ds = MultimodalPitchDataset(val_manifest, **dataset_kwargs)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
    )

    model = MultimodalAVModel(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float((cfg.get("training") or {}).get("lr_decay_factor", 0.5)),
        patience=int((cfg.get("training") or {}).get("lr_decay_patience", 2)),
        min_lr=float((cfg.get("training") or {}).get("min_lr", 1e-6)),
    )

    checkpoints_dir = Path(cfg["paths"]["checkpoints_dir"])
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    report_path = checkpoints_dir / "training_report.jsonl"

    best_val = float("inf")
    best_sel = float("inf")
    no_improve_epochs = 0
    early_stop_patience = int((cfg.get("training") or {}).get("early_stopping_patience", 0))

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, device, cfg, train=True)
        val_metrics = run_epoch(model, val_loader, optimizer, device, cfg, train=False)
        scheduler.step(val_metrics["total"])

        selection_metric = _selection_score(val_metrics, cfg)

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_metrics['total']:.4f} | "
            f"val_loss={val_metrics['total']:.4f} | "
            f"val_g_mae={val_metrics['general_mae']:.4f} | "
            f"val_v_mae={val_metrics['vertical_mae']:.4f} | "
            f"val_g_f1={val_metrics['general_f1_macro']:.4f} | "
            f"val_v_f1={val_metrics['vertical_f1_macro']:.4f} | "
            f"val_g_r={val_metrics['general_pearson']:.4f} | "
            f"val_v_r={val_metrics['vertical_pearson']:.4f}"
        )

        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": cfg,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "selection_metric": selection_metric,
        }

        torch.save(state, checkpoints_dir / "last.pt")
        if val_metrics["total"] < best_val:
            best_val = val_metrics["total"]
            torch.save(state, checkpoints_dir / "best.pt")
        if selection_metric < best_sel:
            best_sel = selection_metric
            no_improve_epochs = 0
            torch.save(state, checkpoints_dir / "best_research.pt")
        else:
            no_improve_epochs += 1

        with report_path.open("a", encoding="utf-8") as report_file:
            report_file.write(
                json.dumps(
                    {
                        "epoch": epoch,
                        "lr": float(optimizer.param_groups[0]["lr"]),
                        "selection_metric": selection_metric,
                        "train": train_metrics,
                        "val": val_metrics,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

        if early_stop_patience > 0 and no_improve_epochs >= early_stop_patience:
            print(f"Early stopping at epoch {epoch} (no improvement for {no_improve_epochs} epochs)")
            break

    print(f"Training done. Best val loss: {best_val:.4f} | Best research metric: {best_sel:.4f}")


if __name__ == "__main__":
    main()
