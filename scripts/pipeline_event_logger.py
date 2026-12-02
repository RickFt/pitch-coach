from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def main() -> int:
    parser = argparse.ArgumentParser(description="Append one pipeline event to a JSONL log")
    parser.add_argument("--out", type=str, default="data/telemetry/pipeline_runs.jsonl")
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--pipeline", type=str, required=True)
    parser.add_argument("--step", type=str, required=True)
    parser.add_argument("--status", type=str, required=True)
    parser.add_argument("--duration-ms", type=int, default=0)
    parser.add_argument("--detail", type=str, default="")
    args = parser.parse_args()

    event = {
        "timestamp_utc": utc_now(),
        "run_id": args.run_id,
        "pipeline": args.pipeline,
        "step": args.step,
        "status": args.status,
        "duration_ms": args.duration_ms,
        "detail": args.detail,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
