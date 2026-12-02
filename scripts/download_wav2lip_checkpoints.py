from __future__ import annotations

import ssl
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = PROJECT_ROOT / "Wav2Lip" / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

DOWNLOADS = [
    (
        CKPT_DIR / "wav2lip_gan.pth",
        "https://huggingface.co/camenduru/Wav2Lip/resolve/main/wav2lip_gan.pth",
        "Wav2Lip GAN checkpoint",
    ),
]

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE


def _download(dest: Path, url: str, label: str) -> bool:
    if dest.exists() and dest.stat().st_size > 100_000_000:
        print(f"[skip] {label} already present ({dest.stat().st_size // (1024*1024)} MB)")
        return True

    tmp = dest.with_suffix(".tmp")
    try:
        print(f"[dl] {label}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, context=ctx, timeout=900) as resp, open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1024 * 512)
                if not chunk:
                    break
                f.write(chunk)
        tmp.replace(dest)
        print(f"[ok] {dest.name} ({dest.stat().st_size // (1024*1024)} MB)")
        return True
    except Exception as exc:
        print(f"[err] {label}: {exc}")
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        return False


def main() -> None:
    failures = 0
    for dest, url, label in DOWNLOADS:
        if not _download(dest, url, label):
            failures += 1
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
