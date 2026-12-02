from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Coqui XTTS fine-tuning on prepared dataset")
    parser.add_argument("--dataset-root", default="data/tts_finetune", help="Path containing wavs/ and metadata.csv")
    parser.add_argument("--output-dir", default="models/coqui_xtts_finetuned", help="Where checkpoints are saved")
    parser.add_argument("--config", default="", help="Optional custom config json path")
    parser.add_argument("--dry-run", action="store_true", help="Print command only")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    metadata = dataset_root / "metadata.csv"
    wavs_dir = dataset_root / "wavs"

    if not metadata.exists() or not wavs_dir.exists():
        raise SystemExit(
            f"Dataset not ready: expected {metadata} and {wavs_dir}. "
            "Run prepare_tts_finetune_dataset.py first."
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Coqui training CLI can evolve by version; this wrapper keeps one editable command point.
    cmd = [
        "python",
        "-m",
        "TTS.bin.train_tts",
        "--continue_path",
        "tts_models/multilingual/multi-dataset/xtts_v2",
        "--coqpit.datasets.0.formatter",
        "ljspeech",
        "--coqpit.datasets.0.path",
        str(dataset_root),
        "--coqpit.output_path",
        str(output_dir),
    ]

    if args.config:
        cmd.extend(["--config_path", args.config])

    print("Command:")
    print(" ".join(cmd))

    if args.dry_run:
        return

    proc = subprocess.run(cmd)
    raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
