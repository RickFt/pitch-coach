from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.av_model.config import load_config
from src.av_model.dataset import MultimodalPitchDataset, collate_fn
from src.av_model.losses import compute_total_loss
from src.av_model.metrics import EpochMetricsAccumulator
from src.av_model.model import MultimodalAVModel
from src.av_model.train_utils import configure_compute_limits_from_env


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _clamped_logit(p: float) -> float:
    q = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return float(np.log(q / (1.0 - q)))


def _compute_train_baseline(train_manifest: Path, vertical_names: list[str]) -> dict[str, Any]:
    rows = _read_jsonl(train_manifest)
    if not rows:
        raise ValueError(f"Empty train manifest: {train_manifest}")

    g_scores = []
    g_tags = []

    per_v_scores: dict[str, list[float]] = {v: [] for v in vertical_names}
    per_v_tags: dict[str, list[list[float]]] = {v: [] for v in vertical_names}

    for row in rows:
        vertical = str(row.get("vertical") or "")
        if vertical not in per_v_scores:
            continue
        g_scores.append([float(x) for x in row["general_scores"]])
        g_tags.append([float(x) for x in row["general_tags"]])
        per_v_scores[vertical].append(float(row["vertical_score"]))
        per_v_tags[vertical].append([float(x) for x in row["vertical_tags"]])

    if not g_scores:
        raise ValueError("Train manifest has no valid rows for baseline computation")

    general_score_mean = np.asarray(g_scores, dtype=np.float64).mean(axis=0)
    general_tag_prev = np.asarray(g_tags, dtype=np.float64).mean(axis=0)

    vertical_score_mean: dict[str, float] = {}
    vertical_tag_prev: dict[str, np.ndarray] = {}
    global_v_score_mean = float(np.asarray([float(x) for v in per_v_scores.values() for x in v]).mean())
    global_v_tag_prev = np.asarray([x for v in per_v_tags.values() for x in v], dtype=np.float64).mean(axis=0)

    for v in vertical_names:
        if per_v_scores[v]:
            vertical_score_mean[v] = float(np.asarray(per_v_scores[v], dtype=np.float64).mean())
            vertical_tag_prev[v] = np.asarray(per_v_tags[v], dtype=np.float64).mean(axis=0)
        else:
            vertical_score_mean[v] = global_v_score_mean
            vertical_tag_prev[v] = global_v_tag_prev.copy()

    return {
        "general_score_mean": general_score_mean,
        "general_tag_prev": general_tag_prev,
        "vertical_score_mean": vertical_score_mean,
        "vertical_tag_prev": vertical_tag_prev,
    }


def _build_baseline_outputs(batch: dict[str, torch.Tensor], vertical_names: list[str], baseline: dict[str, Any], device: torch.device) -> dict[str, Any]:
    bsz = batch["audio"].shape[0]
    general_score = torch.tensor(baseline["general_score_mean"], dtype=torch.float32, device=device).unsqueeze(0).repeat(bsz, 1)
    general_logits = torch.tensor([_clamped_logit(p) for p in baseline["general_tag_prev"]], dtype=torch.float32, device=device).unsqueeze(0).repeat(bsz, 1)

    vertical_scores: dict[str, torch.Tensor] = {}
    vertical_logits: dict[str, torch.Tensor] = {}
    for v in vertical_names:
        s = float(baseline["vertical_score_mean"][v])
        tags_prev = baseline["vertical_tag_prev"][v]
        vertical_scores[v] = torch.full((bsz, 1), s, dtype=torch.float32, device=device)
        vertical_logits[v] = torch.tensor([_clamped_logit(p) for p in tags_prev], dtype=torch.float32, device=device).unsqueeze(0).repeat(bsz, 1)

    return {
        "general_scores": general_score,
        "general_logits": general_logits,
        "vertical_scores": vertical_scores,
        "vertical_logits": vertical_logits,
    }


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size == 0 or y.size == 0:
        return 0.0
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    x_mean = float(x.mean())
    y_mean = float(y.mean())
    xv = x - x_mean
    yv = y - y_mean
    den = float(np.sqrt((xv * xv).sum() * (yv * yv).sum()))
    if den < 1e-12:
        return 0.0
    return float((xv * yv).sum() / den)


def _bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, *, iters: int = 500, seed: int = 42) -> dict[str, float]:
    if y_true.size == 0 or y_pred.size == 0:
        return {"mae_mean": 0.0, "mae_ci_low": 0.0, "mae_ci_high": 0.0, "pearson_mean": 0.0, "pearson_ci_low": 0.0, "pearson_ci_high": 0.0}
    rng = np.random.default_rng(seed)
    n = y_true.shape[0]
    maes = []
    pears = []
    for _ in range(max(1, iters)):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        maes.append(float(np.mean(np.abs(yp - yt))))
        pears.append(_pearson(yt, yp))

    def _q(arr: list[float], q: float) -> float:
        return float(np.quantile(np.asarray(arr, dtype=np.float64), q))

    return {
        "mae_mean": float(np.mean(maes)),
        "mae_ci_low": _q(maes, 0.025),
        "mae_ci_high": _q(maes, 0.975),
        "pearson_mean": float(np.mean(pears)),
        "pearson_ci_low": _q(pears, 0.025),
        "pearson_ci_high": _q(pears, 0.975),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AV model checkpoint")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--bootstrap-iters", type=int, default=500)
    args = parser.parse_args()

    cfg = load_config(args.config)
    compute_limits = configure_compute_limits_from_env()
    if compute_limits:
        print(f"Applied compute limits: {compute_limits}")
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")

    train_manifest = Path(cfg["paths"]["train_manifest"])
    if not train_manifest.exists():
        raise FileNotFoundError(f"Train manifest not found: {train_manifest}")
    baseline = _compute_train_baseline(train_manifest, cfg["labels"]["verticals"])

    val_ds = MultimodalPitchDataset(
        manifest_path=cfg["paths"]["val_manifest"],
        sample_rate=cfg["modalities"]["sample_rate"],
        audio_seconds=cfg["modalities"]["audio_seconds"],
        video_fps=cfg["modalities"]["video_fps"],
        video_seconds=cfg["modalities"]["video_seconds"],
        video_size=cfg["modalities"]["video_size"],
        num_chunks=cfg["modalities"]["num_chunks"],
        vertical_names=cfg["labels"]["verticals"],
        cloud_enabled=bool((cfg.get("cloud") or {}).get("enabled", False)),
        cloud_cache_dir=(cfg.get("cloud") or {}).get("cache_dir"),
        cloud_s3_endpoint_url=(cfg.get("cloud") or {}).get("s3_endpoint_url"),
        cloud_s3_region=(cfg.get("cloud") or {}).get("s3_region"),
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
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state["model"])
    model.eval()

    model_total_loss = 0.0
    baseline_total_loss = 0.0
    n = 0
    model_metrics = EpochMetricsAccumulator(
        vertical_names=cfg["labels"]["verticals"],
        general_tag_count=len(cfg["labels"]["general_tag_names"]),
        vertical_tag_count=len(cfg["labels"]["vertical_tag_names"]),
        threshold=float((cfg.get("evaluation") or {}).get("classification_threshold", 0.5)),
    )
    baseline_metrics = EpochMetricsAccumulator(
        vertical_names=cfg["labels"]["verticals"],
        general_tag_count=len(cfg["labels"]["general_tag_names"]),
        vertical_tag_count=len(cfg["labels"]["vertical_tag_names"]),
        threshold=float((cfg.get("evaluation") or {}).get("classification_threshold", 0.5)),
    )

    all_vertical_pred = []
    all_vertical_true = []

    with torch.no_grad():
        for batch in val_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(batch["audio"], batch["video"])
            loss, _ = compute_total_loss(
                outputs=outputs,
                batch=batch,
                vertical_names=cfg["labels"]["verticals"],
                loss_weights=cfg["loss_weights"],
                loss_cfg=(cfg.get("loss") or {}),
            )
            model_total_loss += float(loss.item()) * batch["audio"].shape[0]

            base_outputs = _build_baseline_outputs(batch, cfg["labels"]["verticals"], baseline, device)
            base_loss, _ = compute_total_loss(
                outputs=base_outputs,
                batch=batch,
                vertical_names=cfg["labels"]["verticals"],
                loss_weights=cfg["loss_weights"],
                loss_cfg=(cfg.get("loss") or {}),
            )
            baseline_total_loss += float(base_loss.item()) * batch["audio"].shape[0]

            model_metrics.update(outputs, batch)
            baseline_metrics.update(base_outputs, batch)

            for vertical_idx, vertical_name in enumerate(cfg["labels"]["verticals"]):
                mask = batch["vertical_idx"] == vertical_idx
                if not torch.any(mask):
                    continue
                p = outputs["vertical_scores"][vertical_name][mask].squeeze(-1).detach().cpu().numpy()
                t = batch["vertical_score"][mask].detach().cpu().numpy()
                all_vertical_pred.append(p)
                all_vertical_true.append(t)

            n += batch["audio"].shape[0]

    model_mean_loss = model_total_loss / max(1, n)
    baseline_mean_loss = baseline_total_loss / max(1, n)
    model_stats = model_metrics.compute()
    baseline_stats = baseline_metrics.compute()

    if all_vertical_pred and all_vertical_true:
        vp = np.concatenate(all_vertical_pred).astype(np.float64)
        vt = np.concatenate(all_vertical_true).astype(np.float64)
    else:
        vp = np.asarray([], dtype=np.float64)
        vt = np.asarray([], dtype=np.float64)

    ci = _bootstrap_ci(vt, vp, iters=max(100, int(args.bootstrap_iters)))

    report = {
        "n_val": int(n),
        "checkpoint": str(checkpoint_path),
        "model": {
            "mean_loss": float(model_mean_loss),
            "metrics": model_stats,
            "vertical_score_bootstrap": ci,
        },
        "baseline": {
            "mean_loss": float(baseline_mean_loss),
            "metrics": baseline_stats,
        },
        "delta_vs_baseline": {
            "loss_improvement": float(baseline_mean_loss - model_mean_loss),
            "general_mae_improvement": float(baseline_stats.get("general_mae", 0.0) - model_stats.get("general_mae", 0.0)),
            "vertical_mae_improvement": float(baseline_stats.get("vertical_mae", 0.0) - model_stats.get("vertical_mae", 0.0)),
            "general_f1_macro_gain": float(model_stats.get("general_f1_macro", 0.0) - baseline_stats.get("general_f1_macro", 0.0)),
            "vertical_f1_macro_gain": float(model_stats.get("vertical_f1_macro", 0.0) - baseline_stats.get("vertical_f1_macro", 0.0)),
            "vertical_pearson_gain": float(model_stats.get("vertical_pearson", 0.0) - baseline_stats.get("vertical_pearson", 0.0)),
        },
    }

    print("=== Evaluation report ===")
    print(f"n_val={report['n_val']}")
    print(f"model_loss={report['model']['mean_loss']:.4f} | baseline_loss={report['baseline']['mean_loss']:.4f}")
    print(
        f"vertical_mae(model/baseline)={report['model']['metrics'].get('vertical_mae', 0.0):.4f}/"
        f"{report['baseline']['metrics'].get('vertical_mae', 0.0):.4f} | "
        f"vertical_f1(model/baseline)={report['model']['metrics'].get('vertical_f1_macro', 0.0):.4f}/"
        f"{report['baseline']['metrics'].get('vertical_f1_macro', 0.0):.4f}"
    )
    print(
        "vertical_score bootstrap: "
        f"MAE={ci['mae_mean']:.4f} [{ci['mae_ci_low']:.4f}, {ci['mae_ci_high']:.4f}], "
        f"r={ci['pearson_mean']:.4f} [{ci['pearson_ci_low']:.4f}, {ci['pearson_ci_high']:.4f}]"
    )

    if args.output:
        out_path = Path(args.output)
    else:
        out_path = checkpoint_path.with_name(checkpoint_path.stem + "_eval_research.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved_report={out_path}")


if __name__ == "__main__":
    main()
