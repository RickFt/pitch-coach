from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path


def _normalize_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _convert_to_22k_mono(src_wav: Path, dst_wav: Path, ffmpeg_exe: str) -> bool:
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(src_wav),
        "-ar",
        "22050",
        "-ac",
        "1",
        str(dst_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode == 0 and dst_wav.exists() and dst_wav.stat().st_size > 0


def build_dataset(raw_root: Path, out_root: Path, ffmpeg_exe: str) -> int:
    wavs_dir = out_root / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = out_root / "metadata.csv"

    rows: list[str] = []
    idx = 0

    sample_jsons = list(raw_root.rglob("*.sample.json"))
    for sample_json in sample_jsons:
        sample_dir = sample_json.parent
        transcript_path = sample_dir / "transcript.txt"
        audio_path = sample_dir / "audio.wav"

        if not transcript_path.exists() or not audio_path.exists():
            continue

        text = _normalize_text(transcript_path.read_text(encoding="utf-8", errors="ignore"))
        if len(text.split()) < 8:
            continue

        clip_id = f"clip_{idx:06d}"
        out_wav = wavs_dir / f"{clip_id}.wav"

        if not _convert_to_22k_mono(audio_path, out_wav, ffmpeg_exe):
            continue

        rows.append(f"{clip_id}|{text}|{text}")
        idx += 1

    metadata_path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare TTS fine-tune dataset (LJSpeech-like)")
    parser.add_argument("--raw-root", default="data/raw_voice_adaptive", help="Input raw dataset root")
    parser.add_argument("--out-root", default="data/tts_finetune", help="Output fine-tune dataset root")
    parser.add_argument("--ffmpeg-exe", default="ffmpeg", help="ffmpeg executable")
    args = parser.parse_args()

    total = build_dataset(Path(args.raw_root), Path(args.out_root), args.ffmpeg_exe)
    print(f"Prepared {total} clips in {args.out_root}")


if __name__ == "__main__":
    main()
