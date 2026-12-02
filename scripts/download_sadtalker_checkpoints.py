"""
Download all required SadTalker model checkpoints.
Saves them into SadTalker/checkpoints/ relative to Project Root.
Run from project root: python scripts/download_sadtalker_checkpoints.py
"""
import urllib.request
import ssl
import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SADTALKER_DIR = PROJECT_ROOT / "SadTalker"
CHECKPOINTS_DIR = SADTALKER_DIR / "checkpoints"
GFPGAN_DIR = SADTALKER_DIR / "gfpgan" / "weights"

CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
GFPGAN_DIR.mkdir(parents=True, exist_ok=True)

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

DOWNLOADS = [
    # (destination_path, url, description)
    (
        CHECKPOINTS_DIR / "auido2exp_00300-model.pth",
        "https://huggingface.co/vinthony/SadTalker/resolve/main/auido2exp_00300-model.pth",
        "Audio→Expression model (32 MB)",
    ),
    (
        CHECKPOINTS_DIR / "auido2pose_00140-model.pth",
        "https://huggingface.co/vinthony/SadTalker/resolve/main/auido2pose_00140-model.pth",
        "Audio→Pose model (91 MB)",
    ),
    (
        CHECKPOINTS_DIR / "epoch_20.pth",
        "https://huggingface.co/vinthony/SadTalker/resolve/main/epoch_20.pth",
        "BFM net_recon model (275 MB)",
    ),
    (
        CHECKPOINTS_DIR / "mapping_00109-model.pth.tar",
        "https://huggingface.co/vinthony/SadTalker/resolve/main/mapping_00109-model.pth.tar",
        "Mapping network 109 (148 MB)",
    ),
    (
        CHECKPOINTS_DIR / "mapping_00229-model.pth.tar",
        "https://huggingface.co/vinthony/SadTalker/resolve/main/mapping_00229-model.pth.tar",
        "Mapping network 229 (148 MB)",
    ),
    (
        CHECKPOINTS_DIR / "SadTalker_V0.0.2_256.safetensors",
        "https://huggingface.co/camenduru/SadTalker/resolve/main/new/checkpoints/SadTalker_V0.0.2_256.safetensors",
        "SadTalker face-render model 256px (691 MB)",
    ),
    (
        GFPGAN_DIR / "GFPGANv1.4.pth",
        "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
        "GFPGAN face enhancer (333 MB)",
    ),
]


def _download(url: str, dest: Path, label: str) -> bool:
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"  SKIP  {label} (already present: {dest.stat().st_size // 1024 // 1024} MB)")
        return True
    print(f"  DL    {label} …")
    tmp = dest.with_suffix(".tmp")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, context=ctx, timeout=600) as resp:
            total = int(resp.headers.get("content-length") or 0)
            downloaded = 0
            chunk_size = 1024 * 512  # 512 KB
            with open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = downloaded * 100 // total
                        bar = "#" * (pct // 5) + "-" * (20 - pct // 5)
                        print(f"\r    [{bar}] {pct:3d}%  {downloaded//1024//1024}/{total//1024//1024} MB", end="", flush=True)
        print()
        tmp.rename(dest)
        print(f"  OK    {dest.name} ({dest.stat().st_size // 1024 // 1024} MB)")
        return True
    except Exception as e:
        print(f"\n  FAIL  {label}: {e}")
        if tmp.exists():
            tmp.unlink()
        return False


def main() -> None:
    print("\n=== SadTalker checkpoint downloader ===")
    print(f"Target: {SADTALKER_DIR}\n")
    errors = 0
    for dest, url, label in DOWNLOADS:
        ok = _download(url, dest, label)
        if not ok:
            errors += 1
    if errors:
        print(f"\n{errors} download(s) failed — check the URLs or your connection.")
        sys.exit(1)
    else:
        print("\nAll checkpoints ready!")


if __name__ == "__main__":
    main()
