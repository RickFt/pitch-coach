from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SYNCNET_ROOT = PROJECT_ROOT / "syncnet_python"
SYNCNET_PYTHON = SYNCNET_ROOT / "venv" / "Scripts" / "python.exe"
SYNCNET_MODEL = SYNCNET_ROOT / "data" / "syncnet_v2.model"


def run_cmd(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True)


def crop_face_with_audio(video_path: Path, out_path: Path, crop_box: tuple[int, int, int, int]) -> Path:
    width, height, x, y = crop_box
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vf", f"crop={width}:{height}:{x}:{y},scale=224:224",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "18",
        "-c:a", "copy",
        str(out_path),
    ]
    proc = run_cmd(cmd)
    if proc.returncode != 0 or not out_path.exists():
        raise RuntimeError(f"Crop failed: {proc.stderr[-1000:]}")
    return out_path


def evaluate_with_syncnet(video_path: Path, reference: str) -> dict[str, float | int | str | None]:
    tmp_dir = SYNCNET_ROOT / "tmp_eval"
    cmd = [
        str(SYNCNET_PYTHON),
        "demo_syncnet.py",
        "--videofile", str(video_path),
        "--tmp_dir", str(tmp_dir),
        "--reference", reference,
        "--initial_model", str(SYNCNET_MODEL),
    ]
    proc = run_cmd(cmd, cwd=SYNCNET_ROOT)
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")

    offset_match = re.search(r"AV offset:\s*([-0-9]+)", output)
    dist_match = re.search(r"Min dist:\s*([0-9.]+)", output)
    conf_match = re.search(r"Confidence:\s*([0-9.\-]+)", output)

    result = {
        "reference": reference,
        "video": str(video_path),
        "offset": int(offset_match.group(1)) if offset_match else None,
        "min_dist": float(dist_match.group(1)) if dist_match else None,
        "confidence": float(conf_match.group(1)) if conf_match else None,
        "returncode": proc.returncode,
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate lip-sync quality on generated videos using local SyncNet")
    parser.add_argument("videos", nargs="+", help="Generated MP4 videos to evaluate")
    parser.add_argument("--crop-box", default="440,500,140,120", help="Crop box as width,height,x,y")
    parser.add_argument("--out-json", default=None, help="Optional path to save evaluation results as JSON")
    args = parser.parse_args()

    crop_box = tuple(int(v) for v in args.crop_box.split(","))
    if len(crop_box) != 4:
        raise SystemExit("--crop-box must be width,height,x,y")

    all_results: list[dict[str, float | int | str | None]] = []
    work_dir = Path(tempfile.mkdtemp(prefix="projectx_lipsync_eval_"))
    try:
        for idx, raw_video in enumerate(args.videos, start=1):
            video_path = Path(raw_video).resolve()
            cropped = work_dir / f"crop_{idx}.mp4"
            crop_face_with_audio(video_path, cropped, crop_box)
            result = evaluate_with_syncnet(cropped, f"eval_{idx}")
            result["source_video"] = str(video_path)
            all_results.append(result)
            print(json.dumps(result, ensure_ascii=False))

        def rank_key(item: dict[str, float | int | str | None]) -> tuple[float, float]:
            conf = float(item.get("confidence") or -9999.0)
            min_dist = float(item.get("min_dist") or 9999.0)
            return (conf, -min_dist)

        best = max(all_results, key=rank_key) if all_results else None
        summary = {"results": all_results, "best": best}
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        if best:
            print("BEST", json.dumps(best, ensure_ascii=False))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
