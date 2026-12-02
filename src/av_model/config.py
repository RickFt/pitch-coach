from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def _validate_config(cfg: dict[str, Any]) -> None:
    required_top = ["paths", "training", "modalities", "model", "labels", "loss_weights"]
    missing = [key for key in required_top if key not in cfg]
    if missing:
        raise ValueError(f"Missing required config sections: {missing}")

    for key in ["train_manifest", "val_manifest", "checkpoints_dir"]:
        if key not in cfg["paths"]:
            raise ValueError(f"Missing paths.{key} in config")


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    if not isinstance(cfg, dict):
        raise ValueError("Config content must be a dictionary")

    _validate_config(cfg)
    return cfg
