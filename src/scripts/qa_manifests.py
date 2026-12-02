from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import cv2
import torch
import torchaudio


def _is_s3_uri(value: str | None) -> bool:
    return str(value or "").strip().startswith("s3://")


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _check_audio(audio_path: str, min_seconds: float, sample_rate_expected: int) -> tuple[bool, str]:
    try:
        waveform, sample_rate = torchaudio.load(audio_path)
        duration = waveform.shape[-1] / max(sample_rate, 1)
    except Exception as exc:
        try:
            with wave.open(audio_path, "rb") as wav_file:
                sample_rate = wav_file.getframerate()
                n_frames = wav_file.getnframes()
                duration = n_frames / max(sample_rate, 1)
        except Exception:
            return False, f"audio read error: {exc}"

    if duration < min_seconds:
        return False, f"audio too short ({duration:.2f}s < {min_seconds}s)"
    if sample_rate != sample_rate_expected:
        return False, f"sample rate mismatch ({sample_rate} != {sample_rate_expected})"
    return True, "ok"


def _check_video(video_path: str, min_frames: int) -> tuple[bool, str]:
    try:
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            return False, "cannot open video"
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.release()

        if frame_count <= 0:
            return False, "video empty"
        if frame_count < min_frames:
            return False, f"video too short ({frame_count} frames < {min_frames})"
        return True, "ok"
    except Exception as exc:
        return False, f"video read error: {exc}"


def _validate_row(row: dict, *, require_video: bool) -> tuple[bool, list[str]]:
    errors = []

    audio_path = row.get("audio_path")
    video_path = row.get("video_path")
    audio_cloud_uri = row.get("audio_cloud_uri")
    video_cloud_uri = row.get("video_cloud_uri")

    audio_local_ok = bool(audio_path and not _is_s3_uri(audio_path) and Path(audio_path).exists())
    audio_cloud_ok = _is_s3_uri(audio_path) or _is_s3_uri(audio_cloud_uri)
    video_local_ok = bool(video_path and not _is_s3_uri(video_path) and Path(video_path).exists())
    video_cloud_ok = _is_s3_uri(video_path) or _is_s3_uri(video_cloud_uri)

    if not audio_local_ok and not audio_cloud_ok:
        errors.append("audio_path missing or file does not exist")
    if require_video and not video_local_ok and not video_cloud_ok:
        errors.append("video_path missing or file does not exist")

    if "general_scores" in row and len(row["general_scores"]) != 4:
        errors.append("general_scores must have length 4")
    if "general_tags" in row and len(row["general_tags"]) != 4:
        errors.append("general_tags must have length 4")
    if "vertical_tags" in row and len(row["vertical_tags"]) != 3:
        errors.append("vertical_tags must have length 3")

    return len(errors) == 0, errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Quality checks for manifests")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--min-audio-seconds", type=float, default=3.0)
    parser.add_argument("--min-video-frames", type=int, default=30)
    parser.add_argument("--max-checks", type=int, default=0, help="0 means all")
    parser.add_argument(
        "--require-video",
        action="store_true",
        help="Fail validation if video path is missing/unreadable (default: video optional)",
    )
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    rows = _read_jsonl(manifest_path)
    if not rows:
        raise ValueError(f"Manifest empty: {manifest_path}")

    max_checks = args.max_checks if args.max_checks > 0 else len(rows)
    rows = rows[:max_checks]

    failed = 0
    for i, row in enumerate(rows, start=1):
        ok, row_errors = _validate_row(row, require_video=bool(args.require_video))
        if not ok:
            failed += 1
            print(f"[FAIL {i}] schema -> {'; '.join(row_errors)}")
            continue

        audio_ok, audio_msg = _check_audio(row["audio_path"], args.min_audio_seconds, args.sample_rate)
        video_path = str(row.get("video_path") or "").strip()
        if args.require_video:
            video_ok, video_msg = _check_video(video_path, args.min_video_frames)
        else:
            if video_path and Path(video_path).exists():
                video_ok, video_msg = _check_video(video_path, args.min_video_frames)
            else:
                video_ok, video_msg = True, "skipped (video optional)"

        if not audio_ok or not video_ok:
            failed += 1
            print(f"[FAIL {i}] audio={audio_msg} | video={video_msg} | sample_id={row.get('sample_id', 'n/a')}")

    total = len(rows)
    passed = total - failed
    print(f"QA done: {passed}/{total} passed, {failed} failed")

    if failed > 0:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
