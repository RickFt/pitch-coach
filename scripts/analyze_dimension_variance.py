from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DIMS = [
    "problem",
    "solution",
    "market",
    "traction",
    "business_model",
    "team",
    "ask",
    "unique_insight",
]


def _extract(sample: dict[str, Any], dim: str) -> float | None:
    content = (sample.get("content_analysis") or {}).get("dimensions") or {}
    if not isinstance(content, dict):
        return None
    v = content.get(dim)
    if v is None:
        return None
    return float(v)


def main() -> None:
    parser = argparse.ArgumentParser(description="Find low-variance YC dimensions")
    parser.add_argument("--raw-root", default="data/raw_training_10000_20260411")
    parser.add_argument("--out", default="data/assets/active_yc_dimensions.json")
    parser.add_argument("--min-variance", type=float, default=60.0)
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    if not raw_root.is_absolute():
        raw_root = ROOT / raw_root

    buckets: dict[str, list[float]] = {d: [] for d in DIMS}
    for sample_file in raw_root.rglob("*.sample.json"):
        try:
            sample = json.loads(sample_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        for d in DIMS:
            v = _extract(sample, d)
            if v is not None:
                buckets[d].append(v)

    stats = {}
    active = []
    for d in DIMS:
        arr = np.asarray(buckets[d], dtype=np.float32)
        if arr.size == 0:
            var = 0.0
            mean = 0.0
        else:
            var = float(np.var(arr))
            mean = float(np.mean(arr))
        stats[d] = {"mean": round(mean, 3), "variance": round(var, 3), "count": int(arr.size)}
        if var >= args.min_variance:
            active.append(d)

    payload = {
        "min_variance": args.min_variance,
        "active_dimensions": active,
        "dropped_dimensions": [d for d in DIMS if d not in active],
        "stats": stats,
    }

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
