from __future__ import annotations

import wave
from pathlib import Path

from src.scripts.build_manifests import _speaker_split
from src.scripts.qa_manifests import _check_audio


def _row(sample_id: str, speaker_id: str) -> dict:
    return {
        "sample_id": sample_id,
        "speaker_id": speaker_id,
        "vertical": "investor_pitch",
        "audio_path": f"audio/{sample_id}.wav",
        "video_path": f"video/{sample_id}.mp4",
        "general_scores": [1, 2, 3, 4],
        "general_tags": [0, 1, 0, 1],
        "vertical_score": 50.0,
        "vertical_tags": [0, 0, 1],
    }


def test_speaker_split_single_speaker_keeps_train_non_empty():
    rows = [_row("s1", "only_speaker")]
    train_rows, val_rows, test_rows = _speaker_split(rows, train_ratio=0.8, val_ratio=0.1, seed=42)
    assert len(train_rows) == 1
    assert len(val_rows) == 0
    assert len(test_rows) == 0


def test_check_audio_falls_back_to_wave_when_torchaudio_fails(tmp_path: Path, monkeypatch):
    wav_path = tmp_path / "demo.wav"
    with wave.open(str(wav_path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes(b"\x00\x00" * 16000 * 4)

    import src.scripts.qa_manifests as qa

    def fail_load(path):
        raise RuntimeError("TorchCodec unavailable")

    monkeypatch.setattr(qa.torchaudio, "load", fail_load)
    ok, message = _check_audio(str(wav_path), min_seconds=3.0, sample_rate_expected=16000)
    assert ok is True
    assert message == "ok"
