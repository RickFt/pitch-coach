"""
Continuous training loop wrapper.
Runs training repeatedly (epoch by epoch or full passes), with logging and error resilience.

Usage:
  python -m src.scripts.continuous_training_loop --config configs/train.yaml --log-dir data/training_logs

Logs all epochs/runs to: data/training_logs/continuous_training.jsonl
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _log_entry(log_path: Path, entry: dict[str, Any]) -> None:
    """Append one JSONL entry to training log."""
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as exc:
        print(f"[warn] could not write log: {exc}")


def _run_training_pass(
    config_path: Path,
    python_cmd: str,
    pass_number: int,
    max_consecutive_errors: int = 3,
) -> dict[str, Any]:
    """Run one complete training pass. Returns status dict."""
    start_ts = time.time()
    result = {
        "pass_number": pass_number,
        "config": str(config_path.relative_to(PROJECT_ROOT).as_posix()),
        "start_ts": datetime.fromtimestamp(start_ts).isoformat(),
        "status": "error",
        "reason": "",
        "elapsed_sec": 0.0,
    }

    print(f"\n{'='*70}")
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Training pass #{pass_number}")
    print(f"{'='*70}")

    try:
        cmd = [
            python_cmd,
            "-m",
            "src.scripts.train",
            "--config",
            str(config_path.absolute()),
        ]
        print(f"[cmd] {' '.join(cmd)}")
        proc = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            capture_output=False,
            timeout=3600,  # 1 hour per pass
        )
        elapsed = time.time() - start_ts
        result["elapsed_sec"] = round(elapsed, 2)

        if proc.returncode == 0:
            result["status"] = "ok"
            result["reason"] = "Training pass completed successfully"
            print(f"[ok] Pass #{pass_number} completed in {elapsed:.1f}s")
        else:
            result["status"] = "error"
            result["reason"] = f"subprocess exited with code {proc.returncode}"
            print(f"[err] Pass #{pass_number} failed with code {proc.returncode}")
    except subprocess.TimeoutExpired:
        elapsed = time.time() - start_ts
        result["elapsed_sec"] = round(elapsed, 2)
        result["status"] = "timeout"
        result["reason"] = f"Pass exceeded 1-hour timeout after {elapsed:.1f}s"
        print(f"[timeout] Pass #{pass_number} exceeded timeout")
    except Exception as exc:
        elapsed = time.time() - start_ts
        result["elapsed_sec"] = round(elapsed, 2)
        result["status"] = "exception"
        result["reason"] = str(exc)
        print(f"[exception] Pass #{pass_number}: {exc}")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Continuous training loop with logging and error resilience."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train.yaml",
        help="Path to training config (relative to PROJECT_ROOT).",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="data/training_logs",
        help="Directory for training logs (relative to PROJECT_ROOT).",
    )
    parser.add_argument(
        "--max-passes",
        type=int,
        default=0,
        help="Max number of passes (0 = infinite). Default: 0 (infinite loop).",
    )
    parser.add_argument(
        "--rest-between-passes-sec",
        type=int,
        default=30,
        help="Rest time between passes in seconds. Default: 30.",
    )
    parser.add_argument(
        "--python-cmd",
        type=str,
        default="c:/python313/python.exe",
        help="Python executable path.",
    )

    args = parser.parse_args()

    config_path = PROJECT_ROOT / args.config
    if not config_path.exists():
        print(f"[error] Config not found: {config_path}")
        return 1

    log_dir = PROJECT_ROOT / args.log_dir
    log_path = log_dir / "continuous_training.jsonl"

    print(f"\n{'='*70}")
    print(f"Continuous Training Loop")
    print(f"{'='*70}")
    print(f"Config: {config_path.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Log:    {log_path.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Max passes: {'∞' if args.max_passes <= 0 else args.max_passes}")
    print(f"Rest between passes: {args.rest_between_passes_sec}s")
    print(f"Python: {args.python_cmd}")
    print(f"Started: {datetime.now().isoformat()}")
    print(f"{'='*70}\n")

    pass_number = 0
    consecutive_errors = 0
    max_consecutive_errors = 5

    try:
        while True:
            pass_number += 1

            if args.max_passes > 0 and pass_number > args.max_passes:
                print(f"\n[info] Reached max passes ({args.max_passes}). Exiting.")
                break

            result = _run_training_pass(config_path, args.python_cmd, pass_number)
            _log_entry(log_path, result)

            if result["status"] == "ok":
                consecutive_errors = 0
            else:
                consecutive_errors += 1
                print(f"[warn] Consecutive errors: {consecutive_errors}/{max_consecutive_errors}")

            if consecutive_errors >= max_consecutive_errors:
                print(
                    f"\n[error] {consecutive_errors} consecutive errors. "
                    f"Stopping to prevent infinite loop."
                )
                break

            if args.max_passes <= 0 or pass_number < args.max_passes:
                print(
                    f"\n[info] Resting {args.rest_between_passes_sec}s "
                    f"before next pass..."
                )
                time.sleep(args.rest_between_passes_sec)

    except KeyboardInterrupt:
        print(f"\n[info] Training loop interrupted by user.")
        _log_entry(log_path, {
            "pass_number": pass_number,
            "status": "interrupted",
            "reason": "User pressed Ctrl+C",
            "ts": datetime.now().isoformat(),
        })
        return 0
    except Exception as exc:
        print(f"\n[fatal] Unexpected error: {exc}")
        _log_entry(log_path, {
            "pass_number": pass_number,
            "status": "fatal",
            "reason": str(exc),
            "ts": datetime.now().isoformat(),
        })
        return 1

    print(f"\n[info] Training loop finished. Total passes: {pass_number}")
    print(f"[info] Logs saved to: {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
