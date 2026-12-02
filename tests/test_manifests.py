from __future__ import annotations

from src.scripts.build_manifests import _speaker_split, _to_train_manifest_row


def _row(sample_id: str, speaker_id: str) -> dict:
    return {
        "sample_id": sample_id,
        "speaker_id": speaker_id,
        "vertical": "investor_pitch",
        "audio_path": f"audio/{sample_id}.wav",
        "video_path": f"video/{sample_id}.mp4",
        "general_scores": [1, 2, 3, 4],
        "general_tags": [0, 1, 0, 1],
        "vertical_score": 55.0,
        "vertical_tags": [0, 0, 1],
    }


def test_speaker_split_keeps_speakers_disjoint():
    rows = [
        _row("a1", "spk_a"),
        _row("a2", "spk_a"),
        _row("b1", "spk_b"),
        _row("c1", "spk_c"),
        _row("d1", "spk_d"),
    ]

    train_rows, val_rows, test_rows = _speaker_split(rows, train_ratio=0.5, val_ratio=0.25, seed=42)

    train_speakers = {r["speaker_id"] for r in train_rows}
    val_speakers = {r["speaker_id"] for r in val_rows}
    test_speakers = {r["speaker_id"] for r in test_rows}

    assert train_speakers.isdisjoint(val_speakers)
    assert train_speakers.isdisjoint(test_speakers)
    assert val_speakers.isdisjoint(test_speakers)
    assert train_rows and test_rows


def test_to_train_manifest_row_preserves_supervised_fields():
    row = _row("x1", "spk_x")
    manifest_row = _to_train_manifest_row(row)

    assert manifest_row["sample_id"] == "x1"
    assert manifest_row["speaker_id"] == "spk_x"
    assert manifest_row["general_scores"] == [1, 2, 3, 4]
    assert manifest_row["vertical_tags"] == [0, 0, 1]
