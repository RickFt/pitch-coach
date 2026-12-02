from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Wav2Lip fine-tuning using an existing free pretrained model")
    parser.add_argument("--repo", required=True, help="Path to local Wav2Lip repo")
    parser.add_argument("--dataset-root", required=True, help="Prepared dataset root for Wav2Lip")
    parser.add_argument("--checkpoint", required=True, help="Path to pretrained wav2lip checkpoint")
    parser.add_argument("--python-cmd", default="python", help="Python command")
    parser.add_argument("--dry-run", action="store_true", help="Print command only")
    args = parser.parse_args()

    repo = Path(args.repo)
    train_script = repo / "wav2lip_train.py"
    if not train_script.exists():
        train_script = repo / "train.py"
    if not train_script.exists():
        raise SystemExit(f"No training script found in {repo}. Expected wav2lip_train.py or train.py")

    cmd = [
        args.python_cmd,
        str(train_script),
        "--data_root",
        str(Path(args.dataset_root)),
        "--checkpoint_path",
        str(Path(args.checkpoint)),
    ]

    print("Command:")
    print(" ".join(cmd))

    if args.dry_run:
        return

    proc = subprocess.run(cmd, cwd=str(repo))
    raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
