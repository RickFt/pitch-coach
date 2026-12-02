from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import quality_gate


def _write_summary(path: Path, confidence: float, offset: int, min_dist: float, source: str) -> None:
    payload = {
        "results": [],
        "best": {
            "confidence": confidence,
            "offset": offset,
            "min_dist": min_dist,
            "source_video": source,
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_quality_gate_passes_on_good_metrics(tmp_path: Path, monkeypatch):
    summary = tmp_path / "ok.json"
    _write_summary(summary, confidence=0.47, offset=0, min_dist=11.7, source="data/raw_tune_run2/coach_response.mp4")

    argv = [
        "quality_gate.py",
        "--summary",
        str(summary),
        "--min-confidence",
        "0.3",
        "--max-abs-offset",
        "8",
        "--max-min-dist",
        "13.5",
        "--best-source-must-contain",
        "raw_tune_run2",
    ]
    monkeypatch.setattr("sys.argv", argv)
    assert quality_gate.main() == 0


def test_quality_gate_fails_on_low_confidence(tmp_path: Path, monkeypatch):
    summary = tmp_path / "bad.json"
    _write_summary(summary, confidence=0.12, offset=-3, min_dist=12.9, source="data/raw_tune_run/coach_response.mp4")

    argv = ["quality_gate.py", "--summary", str(summary), "--min-confidence", "0.3"]
    monkeypatch.setattr("sys.argv", argv)
    assert quality_gate.main() == 2


def test_quality_gate_errors_on_missing_file(tmp_path: Path, monkeypatch):
    argv = ["quality_gate.py", "--summary", str(tmp_path / "missing.json")]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(FileNotFoundError):
        quality_gate.main()
