from __future__ import annotations

from pathlib import Path

import scripts.evaluate_lipsync as lipsync


class _Proc:
    def __init__(self, stdout: str = "", stderr: str = "", returncode: int = 0):
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


def test_evaluate_with_syncnet_parses_metrics(monkeypatch, tmp_path: Path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"ok")

    def fake_run_cmd(cmd, cwd=None):
        return _Proc(stdout="AV offset: -3\nMin dist: 11.765\nConfidence: 0.449\n")

    monkeypatch.setattr(lipsync, "run_cmd", fake_run_cmd)

    result = lipsync.evaluate_with_syncnet(video, "eval_x")
    assert result["reference"] == "eval_x"
    assert result["offset"] == -3
    assert result["min_dist"] == 11.765
    assert result["confidence"] == 0.449
    assert result["returncode"] == 0


def test_crop_face_with_audio_raises_on_failed_ffmpeg(monkeypatch, tmp_path: Path):
    src = tmp_path / "src.mp4"
    dst = tmp_path / "crop.mp4"
    src.write_bytes(b"demo")

    def fake_run_cmd(cmd, cwd=None):
        return _Proc(stderr="ffmpeg failed", returncode=1)

    monkeypatch.setattr(lipsync, "run_cmd", fake_run_cmd)

    try:
        lipsync.crop_face_with_audio(src, dst, (440, 500, 140, 120))
        assert False, "expected RuntimeError"
    except RuntimeError as exc:
        assert "Crop failed" in str(exc)
