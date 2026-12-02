from __future__ import annotations

import argparse
import json
from pathlib import Path


def _count_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def _check_required_paths(root: Path) -> list[str]:
    required = [
        root / "configs" / "train.yaml",
        root / "src" / "scripts" / "train.py",
        root / "src" / "av_model" / "dataset.py",
        root / "src" / "dashboard" / "app.py",
    ]
    errors: list[str] = []
    for p in required:
        if not p.exists():
            errors.append(f"missing required path: {p}")
    return errors


def run_doctor(root: Path) -> tuple[bool, dict]:
    report: dict = {"checks": [], "ok": True}

    for err in _check_required_paths(root):
        report["checks"].append({"name": "required_paths", "ok": False, "detail": err})
        report["ok"] = False

    try:
        from src.av_model.config import load_config

        cfg = load_config(root / "configs" / "train.yaml")
        report["checks"].append({"name": "config_load", "ok": True, "detail": "configs/train.yaml loaded"})
    except Exception as exc:  # noqa: BLE001
        report["checks"].append({"name": "config_load", "ok": False, "detail": str(exc)})
        report["ok"] = False
        return report["ok"], report

    try:
        train_manifest = root / cfg["paths"]["train_manifest"]
        val_manifest = root / cfg["paths"]["val_manifest"]
        train_lines = _count_lines(train_manifest)
        val_lines = _count_lines(val_manifest)
        ok = train_lines > 0 and val_lines > 0
        report["checks"].append(
            {
                "name": "manifests",
                "ok": ok,
                "detail": f"train={train_lines}, val={val_lines}",
            }
        )
        report["ok"] = report["ok"] and ok
    except Exception as exc:  # noqa: BLE001
        report["checks"].append({"name": "manifests", "ok": False, "detail": str(exc)})
        report["ok"] = False

    try:
        import src.dashboard.app as dashboard

        client = dashboard.app.test_client()
        health = client.get("/api/health")
        samples = client.get("/api/samples")
        status = client.get("/api/training/status")
        ok = health.status_code == 200 and samples.status_code == 200 and status.status_code == 200
        report["checks"].append(
            {
                "name": "dashboard_api",
                "ok": ok,
                "detail": f"health={health.status_code}, samples={samples.status_code}, training_status={status.status_code}",
            }
        )
        report["ok"] = report["ok"] and ok
    except Exception as exc:  # noqa: BLE001
        report["checks"].append({"name": "dashboard_api", "ok": False, "detail": str(exc)})
        report["ok"] = False

    try:
        from src.av_model.dataset import MultimodalPitchDataset

        dataset_kwargs = {
            "sample_rate": cfg["modalities"]["sample_rate"],
            "audio_seconds": cfg["modalities"]["audio_seconds"],
            "video_fps": cfg["modalities"]["video_fps"],
            "video_seconds": cfg["modalities"]["video_seconds"],
            "video_size": cfg["modalities"]["video_size"],
            "num_chunks": cfg["modalities"]["num_chunks"],
            "vertical_names": cfg["labels"]["verticals"],
        }
        train_manifest = root / cfg["paths"]["train_manifest"]
        ds = MultimodalPitchDataset(train_manifest, **dataset_kwargs)
        row = ds[0]
        ok = "audio" in row and "video" in row
        report["checks"].append(
            {
                "name": "dataset_sample",
                "ok": ok,
                "detail": f"audio_shape={tuple(row['audio'].shape)}, video_shape={tuple(row['video'].shape)}",
            }
        )
        report["ok"] = report["ok"] and ok
    except Exception as exc:  # noqa: BLE001
        report["checks"].append({"name": "dataset_sample", "ok": False, "detail": str(exc)})
        report["ok"] = False

    return report["ok"], report


def main() -> int:
    parser = argparse.ArgumentParser(description="Project X doctor preflight")
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--out", type=str, default="data/doctor/doctor_report.json")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    ok, report = run_doctor(root)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"[doctor] ok={ok}")
    for check in report["checks"]:
        status = "OK" if check["ok"] else "FAIL"
        print(f"- {status} {check['name']}: {check['detail']}")
    print(f"[doctor] report: {out}")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
