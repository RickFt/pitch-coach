from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.av_model.config import load_config


def test_load_config_accepts_project_train_yaml():
    cfg = load_config(Path("configs/train.yaml"))
    assert cfg["paths"]["train_manifest"].endswith("train_manifest.jsonl")
    assert cfg["training"]["epochs"] > 0
    assert cfg["modalities"]["audio_seconds"] > 0


def test_load_config_rejects_missing_sections(tmp_path: Path):
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text(yaml.safe_dump({"paths": {"train_manifest": "a", "val_manifest": "b", "checkpoints_dir": "c"}}), encoding="utf-8")

    with pytest.raises(ValueError, match="Missing required config sections"):
        load_config(bad_cfg)


def test_load_config_rejects_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")
