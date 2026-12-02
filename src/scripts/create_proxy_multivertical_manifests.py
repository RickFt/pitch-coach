from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _det_hash(value: str) -> int:
    return int(hashlib.sha1(value.encode("utf-8")).hexdigest(), 16)


def _heuristic_vertical(speaker_id: str, sample_id: str) -> str | None:
    spk = (speaker_id or "").lower()
    sid = (sample_id or "").lower()

    job_tokens = ["interview", "career", "recruit", "job", "hr"]
    oral_tokens = ["ted", "talk", "lecture", "university", "school", "student", "speech", "public"]

    if any(t in spk or t in sid for t in job_tokens):
        return "job_interview"
    if any(t in spk or t in sid for t in oral_tokens):
        return "student_oral"
    return None


def _assign_verticals(rows: list[dict], target_ratios: dict[str, float]) -> list[dict]:
    n = len(rows)
    targets = {k: int(round(v * n)) for k, v in target_ratios.items()}
    # Fix rounding drift.
    drift = n - sum(targets.values())
    if drift != 0:
        targets["investor_pitch"] += drift

    assigned: list[dict] = []
    counts = Counter()

    # 1) Heuristic assignments first.
    for row in rows:
        row2 = dict(row)
        candidate = _heuristic_vertical(str(row.get("speaker_id", "")), str(row.get("sample_id", "")))
        if candidate and counts[candidate] < targets[candidate]:
            row2["vertical"] = candidate
            counts[candidate] += 1
        else:
            row2["vertical"] = "investor_pitch"
            counts["investor_pitch"] += 1
        assigned.append(row2)

    # 2) Rebalance deterministically toward targets.
    need_job = max(0, targets["job_interview"] - counts["job_interview"])
    need_oral = max(0, targets["student_oral"] - counts["student_oral"])

    if need_job + need_oral > 0:
        investor_idxs = [i for i, r in enumerate(assigned) if r.get("vertical") == "investor_pitch"]
        investor_idxs.sort(key=lambda i: _det_hash(str(assigned[i].get("sample_id", ""))))

        for i in investor_idxs:
            if need_job <= 0 and need_oral <= 0:
                break
            sid_hash = _det_hash(str(assigned[i].get("sample_id", "")))
            prefer_job = (sid_hash % 2 == 0)
            if prefer_job and need_job > 0:
                assigned[i]["vertical"] = "job_interview"
                need_job -= 1
            elif need_oral > 0:
                assigned[i]["vertical"] = "student_oral"
                need_oral -= 1
            elif need_job > 0:
                assigned[i]["vertical"] = "job_interview"
                need_job -= 1

    return assigned


def _process(input_path: Path, output_path: Path, ratios: dict[str, float]) -> Counter:
    rows = _read_jsonl(input_path)
    out_rows = _assign_verticals(rows, ratios)
    _write_jsonl(output_path, out_rows)
    return Counter(str(r.get("vertical", "")) for r in out_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create proxy multi-vertical manifests from investor_pitch-only manifests")
    parser.add_argument("--in-train", type=str, default="data/manifests/train_manifest.jsonl")
    parser.add_argument("--in-val", type=str, default="data/manifests/val_manifest.jsonl")
    parser.add_argument("--out-train", type=str, default="data/manifests/train_manifest_multivertical_proxy.jsonl")
    parser.add_argument("--out-val", type=str, default="data/manifests/val_manifest_multivertical_proxy.jsonl")
    parser.add_argument("--ratio-investor", type=float, default=0.6)
    parser.add_argument("--ratio-job", type=float, default=0.2)
    parser.add_argument("--ratio-student", type=float, default=0.2)
    args = parser.parse_args()

    ratios = {
        "investor_pitch": float(args.ratio_investor),
        "job_interview": float(args.ratio_job),
        "student_oral": float(args.ratio_student),
    }
    s = sum(ratios.values())
    if s <= 0:
        raise ValueError("Ratios must sum to a positive value")
    ratios = {k: v / s for k, v in ratios.items()}

    train_counts = _process(Path(args.in_train), Path(args.out_train), ratios)
    val_counts = _process(Path(args.in_val), Path(args.out_val), ratios)

    print("Proxy multi-vertical manifests created")
    print(f"train counts: {dict(train_counts)}")
    print(f"val counts: {dict(val_counts)}")


if __name__ == "__main__":
    main()
