"""Recover missing audio (and optionally video) for samples in a manifest JSONL.

For each sample in the manifest whose audio_path does not exist on disk,
this script looks up the corresponding .sample.json file in the same directory,
reads source.url, and re-downloads audio (and optionally video) via yt-dlp.

Usage:
    python -m src.scripts.recover_audio_from_manifests \
        --manifest data/manifests/train.jsonl \
        --audio-only          # skip video download (much faster)
        --workers 4           # parallel downloads
        --dry-run             # print what would be downloaded, do nothing
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def _find_sample_json(dirpath: str) -> dict | None:
    cands = glob.glob(os.path.join(dirpath, "*.sample.json"))
    for c in cands:
        try:
            with open(c, encoding="utf-8", errors="replace") as f:
                data = json.load(f)
            if not data.get("is_template", False):
                return data
        except Exception:
            pass
    return None


def _download_audio(yt_url: str, out_dir: str, audio_path: str, dry_run: bool) -> tuple[bool, str]:
    """Download audio-only via yt-dlp. Returns (success, message)."""
    if dry_run:
        return True, f"[DRY-RUN] would download audio from {yt_url}"

    os.makedirs(out_dir, exist_ok=True)
    # Download best audio, convert to 16kHz mono WAV
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--no-playlist",
        "--format", "bestaudio/best",
        "--extract-audio",
        "--audio-format", "wav",
        "--audio-quality", "0",
        "--postprocessor-args", "ffmpeg:-ar 16000 -ac 1",
        "--output", os.path.join(out_dir, "%(id)s.%(ext)s"),
        "--no-progress",
        "--quiet",
        yt_url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        return False, f"yt-dlp failed: {result.stderr[:300]}"

    # yt-dlp names it <video_id>.wav — rename to audio.wav
    downloaded = glob.glob(os.path.join(out_dir, "*.wav"))
    if not downloaded:
        return False, "No WAV file found after download"

    target = audio_path
    if not os.path.exists(target):
        os.rename(downloaded[0], target)
    elif downloaded[0] != target:
        os.remove(downloaded[0])  # already exists (race condition)

    return True, f"Downloaded audio -> {target}"


def _download_video(yt_url: str, out_dir: str, video_path: str, dry_run: bool) -> tuple[bool, str]:
    """Download video (720p or best) via yt-dlp."""
    if dry_run:
        return True, f"[DRY-RUN] would download video from {yt_url}"

    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--no-playlist",
        "--format", "bestvideo[height<=720]+bestaudio/best[height<=720]/best",
        "--merge-output-format", "mp4",
        "--output", os.path.join(out_dir, "video.%(ext)s"),
        "--no-progress",
        "--quiet",
        yt_url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        return False, f"yt-dlp video failed: {result.stderr[:300]}"

    downloaded = glob.glob(os.path.join(out_dir, "video.*"))
    if not downloaded:
        return False, "No video file found after download"

    if downloaded[0] != video_path and not os.path.exists(video_path):
        os.rename(downloaded[0], video_path)

    return True, f"Downloaded video -> {video_path}"


def _process_sample(row: dict, audio_only: bool, dry_run: bool) -> dict:
    sid = row["sample_id"]
    audio_path = row["audio_path"]
    out_dir = os.path.dirname(audio_path)

    # Skip if audio already exists
    if os.path.exists(audio_path):
        return {"sample_id": sid, "status": "skipped", "reason": "audio already exists"}

    sample_data = _find_sample_json(out_dir)
    if sample_data is None:
        return {"sample_id": sid, "status": "error", "reason": "no .sample.json found"}

    yt_url = sample_data.get("source", {}).get("url", "")
    if not yt_url:
        return {"sample_id": sid, "status": "error", "reason": "no source.url in sample.json"}

    ok, msg = _download_audio(yt_url, out_dir, audio_path, dry_run)
    if not ok:
        return {"sample_id": sid, "status": "error", "reason": msg}

    if not audio_only:
        video_path = row.get("video_path") or os.path.join(out_dir, "video.mp4")
        if not os.path.exists(video_path):
            vok, vmsg = _download_video(yt_url, out_dir, video_path, dry_run)
            if not vok:
                return {"sample_id": sid, "status": "partial", "reason": f"audio ok, video failed: {vmsg}"}

    return {"sample_id": sid, "status": "ok", "reason": msg}


def main() -> None:
    parser = argparse.ArgumentParser(description="Recover missing audio/video for manifest samples")
    parser.add_argument("--manifest", default="data/manifests/train.jsonl",
                        help="Path to the JSONL manifest (default: data/manifests/train.jsonl)")
    parser.add_argument("--audio-only", action="store_true",
                        help="Download audio only (skip video), much faster")
    parser.add_argument("--workers", type=int, default=2,
                        help="Number of parallel download workers (default: 2)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print what would be done without downloading")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        print(f"[ERROR] Manifest not found: {manifest_path}", file=sys.stderr)
        sys.exit(1)

    with manifest_path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    missing = [r for r in rows if not os.path.exists(r["audio_path"])]
    present = len(rows) - len(missing)

    print(f"[recover] manifest={manifest_path.name}  total={len(rows)}  present={present}  missing={len(missing)}")
    if not missing:
        print("[recover] Nothing to do.")
        return

    counts = {"ok": 0, "skipped": 0, "error": 0, "partial": 0}
    errors = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(_process_sample, row, args.audio_only, args.dry_run): row["sample_id"]
            for row in missing
        }
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            status = result["status"]
            counts[status] = counts.get(status, 0) + 1
            icon = "OK" if status in ("ok", "skipped") else ("~~" if status == "partial" else "FAIL")
            print(f"  [{i:3d}/{len(missing)}] {icon} {result['sample_id']}  {result['reason']}")
            if status == "error":
                errors.append(result)

    print(f"\n[recover] Done: ok={counts['ok']}  skipped={counts['skipped']}  partial={counts.get('partial', 0)}  error={counts['error']}")
    if errors:
        print("[recover] Failed samples:")
        for e in errors:
            print(f"  - {e['sample_id']}: {e['reason']}")


if __name__ == "__main__":
    main()
