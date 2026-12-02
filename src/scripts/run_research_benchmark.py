from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")


def _run_with_result(cmd: list[str]) -> tuple[bool, int, str | None]:
    """Run a command and return (ok, return_code, error_message)."""
    proc = subprocess.run(cmd)
    if proc.returncode == 0:
        return True, 0, None
    return False, int(proc.returncode), f"Command failed ({proc.returncode}): {' '.join(cmd)}"


def _mean_std_ci(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    ci_half = 1.96 * std / np.sqrt(max(1, arr.size))
    return {
        "mean": mean,
        "std": std,
        "ci95_low": float(mean - ci_half),
        "ci95_high": float(mean + ci_half),
    }


def _extract_metrics(eval_payload: dict[str, Any]) -> dict[str, float]:
    model = eval_payload.get("model") or {}
    metrics = model.get("metrics") or {}
    delta = eval_payload.get("delta_vs_baseline") or {}
    return {
        "model_loss": float(model.get("mean_loss", 0.0)),
        "general_mae": float(metrics.get("general_mae", 0.0)),
        "vertical_mae": float(metrics.get("vertical_mae", 0.0)),
        "general_f1_macro": float(metrics.get("general_f1_macro", 0.0)),
        "vertical_f1_macro": float(metrics.get("vertical_f1_macro", 0.0)),
        "general_pearson": float(metrics.get("general_pearson", 0.0)),
        "vertical_pearson": float(metrics.get("vertical_pearson", 0.0)),
        "vertical_brier": float(metrics.get("vertical_brier", 0.0)),
        "loss_improvement": float(delta.get("loss_improvement", 0.0)),
        "vertical_mae_improvement": float(delta.get("vertical_mae_improvement", 0.0)),
        "vertical_f1_macro_gain": float(delta.get("vertical_f1_macro_gain", 0.0)),
        "vertical_pearson_gain": float(delta.get("vertical_pearson_gain", 0.0)),
    }


def _aggregate(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = sorted(rows[0].keys()) if rows else []
    agg: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [float(r[k]) for r in rows]
        agg[k] = _mean_std_ci(vals)
    return agg


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-seed research benchmark (train+eval) and aggregate results")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--seeds", type=str, default="11,17,23")
    parser.add_argument("--output-dir", type=str, default="results/research_benchmark")
    parser.add_argument("--bootstrap-iters", type=int, default=500)
    parser.add_argument("--train-module", type=str, default="src.scripts.train")
    parser.add_argument("--eval-module", type=str, default="src.scripts.eval")
    parser.add_argument(
        "--skip-completed",
        action="store_true",
        help="Skip a seed when eval output already exists in output-dir",
    )
    parser.add_argument(
        "--continue-on-seed-error",
        action="store_true",
        help="Continue with remaining seeds if one seed train/eval fails",
    )
    args = parser.parse_args()

    base_cfg_path = Path(args.config)
    if not base_cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {base_cfg_path}")

    with base_cfg_path.open("r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    if not isinstance(base_cfg, dict):
        raise ValueError("Config must be a dictionary")

    seeds = [int(x.strip()) for x in str(args.seeds).split(",") if x.strip()]
    if not seeds:
        raise ValueError("No seeds provided")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_seed_rows: list[dict[str, Any]] = []
    failed_seeds: list[dict[str, Any]] = []

    for seed in seeds:
        run_dir = out_dir / f"seed_{seed}"
        ckpt_dir = run_dir / "checkpoints"
        eval_out = run_dir / "eval_research.json"
        run_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        if args.skip_completed and eval_out.exists():
            best_ckpt = ckpt_dir / "best_research.pt"
            if not best_ckpt.exists():
                best_ckpt = ckpt_dir / "best.pt"
            if best_ckpt.exists():
                print(f"=== Seed {seed} | skip (existing eval) ===")
                payload = json.loads(eval_out.read_text(encoding="utf-8"))
                row = {"seed": seed, "checkpoint": str(best_ckpt), **_extract_metrics(payload)}
                per_seed_rows.append(row)
                continue

        cfg = json.loads(json.dumps(base_cfg))
        cfg["seed"] = seed
        cfg.setdefault("paths", {})["checkpoints_dir"] = str(ckpt_dir)

        tmp_cfg = tempfile.NamedTemporaryFile(prefix=f"px_seed_{seed}_", suffix=".yaml", delete=False)
        tmp_cfg_path = Path(tmp_cfg.name)
        tmp_cfg.close()
        tmp_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

        print(f"=== Seed {seed} | train ===")
        ok, rc, err = _run_with_result([sys.executable, "-m", args.train_module, "--config", str(tmp_cfg_path)])
        if not ok:
            failed_seeds.append({"seed": seed, "stage": "train", "return_code": rc, "error": err})
            print(f"[WARN] Seed {seed} train failed (rc={rc}).")
            if args.continue_on_seed_error:
                continue
            raise RuntimeError(err or f"Seed {seed} train failed")

        best_ckpt = ckpt_dir / "best_research.pt"
        if not best_ckpt.exists():
            best_ckpt = ckpt_dir / "best.pt"
        if not best_ckpt.exists():
            raise FileNotFoundError(f"No best checkpoint produced for seed {seed}")

        print(f"=== Seed {seed} | eval ===")
        ok, rc, err = _run_with_result(
            [
                sys.executable,
                "-m",
                args.eval_module,
                "--config",
                str(tmp_cfg_path),
                "--checkpoint",
                str(best_ckpt),
                "--bootstrap-iters",
                str(args.bootstrap_iters),
                "--output",
                str(eval_out),
            ]
        )
        if not ok:
            failed_seeds.append({"seed": seed, "stage": "eval", "return_code": rc, "error": err})
            print(f"[WARN] Seed {seed} eval failed (rc={rc}).")
            if args.continue_on_seed_error:
                continue
            raise RuntimeError(err or f"Seed {seed} eval failed")

        payload = json.loads(eval_out.read_text(encoding="utf-8"))
        row = {"seed": seed, "checkpoint": str(best_ckpt), **_extract_metrics(payload)}
        per_seed_rows.append(row)

    if not per_seed_rows:
        raise RuntimeError("All seeds failed; no benchmark results were produced")

    agg = _aggregate([{k: v for k, v in r.items() if k not in {"seed", "checkpoint"}} for r in per_seed_rows])

    report = {
        "config": str(base_cfg_path),
        "seeds": seeds,
        "succeeded_seeds": [int(r["seed"]) for r in per_seed_rows],
        "failed_seeds": failed_seeds,
        "per_seed": per_seed_rows,
        "aggregate": agg,
    }

    (out_dir / "leaderboard.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = out_dir / "leaderboard.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "mean", "std", "ci95_low", "ci95_high"])
        for metric, stats in sorted(agg.items()):
            writer.writerow([metric, stats["mean"], stats["std"], stats["ci95_low"], stats["ci95_high"]])

    print(f"Benchmark done. JSON={out_dir / 'leaderboard.json'}")
    print(f"Benchmark done. CSV={csv_path}")


if __name__ == "__main__":
    main()
