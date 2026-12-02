from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any


REQUIRED_KEYS = {
    "sample_id",
    "speaker_id",
    "vertical",
    "general_scores",
    "general_tags",
    "vertical_score",
    "vertical_tags",
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{i}: {exc}") from exc
    return rows


def _safe_ratio(num: int, den: int) -> float:
    return float(num) / float(den) if den > 0 else 0.0


def _is_cloud_uri(value: Any) -> bool:
    return str(value or "").strip().startswith("s3://")


def _local_path_exists(value: Any) -> bool:
    p = str(value or "").strip()
    if not p or _is_cloud_uri(p):
        return False
    return Path(p).exists()


def _collect_issues(rows: list[dict[str, Any]], split_name: str) -> dict[str, Any]:
    missing_required = 0
    bad_general_scores = 0
    bad_general_tags = 0
    bad_vertical_tags = 0
    missing_media = 0
    missing_audio = 0
    missing_video = 0

    score_values: list[float] = []
    vertical_scores: list[float] = []
    vertical_counter = Counter()
    speaker_counter = Counter()

    general_tag_ones = [0, 0, 0, 0]
    vertical_tag_ones = [0, 0, 0]

    for row in rows:
        keys = set(row.keys())
        if not REQUIRED_KEYS.issubset(keys):
            missing_required += 1

        gs = row.get("general_scores")
        gt = row.get("general_tags")
        vt = row.get("vertical_tags")

        if not isinstance(gs, list) or len(gs) != 4:
            bad_general_scores += 1
        else:
            for x in gs:
                try:
                    score_values.append(float(x))
                except Exception:
                    bad_general_scores += 1
                    break

        if not isinstance(gt, list) or len(gt) != 4:
            bad_general_tags += 1
        else:
            for i in range(4):
                general_tag_ones[i] += 1 if float(gt[i]) >= 0.5 else 0

        if not isinstance(vt, list) or len(vt) != 3:
            bad_vertical_tags += 1
        else:
            for i in range(3):
                vertical_tag_ones[i] += 1 if float(vt[i]) >= 0.5 else 0

        try:
            vertical_scores.append(float(row.get("vertical_score")))
        except Exception:
            pass

        vertical_counter[str(row.get("vertical") or "unknown")] += 1
        speaker_counter[str(row.get("speaker_id") or "unknown")] += 1

        audio_local = _local_path_exists(row.get("audio_path"))
        audio_cloud = _is_cloud_uri(row.get("audio_path")) or _is_cloud_uri(row.get("audio_cloud_uri"))
        video_local = _local_path_exists(row.get("video_path"))
        video_cloud = _is_cloud_uri(row.get("video_path")) or _is_cloud_uri(row.get("video_cloud_uri"))

        if not audio_local and not audio_cloud:
            missing_audio += 1
        if not video_local and not video_cloud:
            missing_video += 1
        if (not audio_local and not audio_cloud) or (not video_local and not video_cloud):
            missing_media += 1

    n = len(rows)
    return {
        "split": split_name,
        "rows": n,
        "distinct_speakers": len(speaker_counter),
        "vertical_distribution": dict(vertical_counter),
        "schema_issues": {
            "missing_required_fields": missing_required,
            "bad_general_scores": bad_general_scores,
            "bad_general_tags": bad_general_tags,
            "bad_vertical_tags": bad_vertical_tags,
            "missing_audio": missing_audio,
            "missing_video": missing_video,
            "missing_media_any": missing_media,
        },
        "score_stats": {
            "general_scores_min": min(score_values) if score_values else None,
            "general_scores_max": max(score_values) if score_values else None,
            "general_scores_mean": mean(score_values) if score_values else None,
            "vertical_score_min": min(vertical_scores) if vertical_scores else None,
            "vertical_score_max": max(vertical_scores) if vertical_scores else None,
            "vertical_score_mean": mean(vertical_scores) if vertical_scores else None,
        },
        "tag_prevalence": {
            "general": [round(_safe_ratio(v, n), 4) for v in general_tag_ones],
            "vertical": [round(_safe_ratio(v, n), 4) for v in vertical_tag_ones],
        },
    }


def _extract_set(rows: list[dict[str, Any]], key: str) -> set[str]:
    values = set()
    for row in rows:
        value = str(row.get(key) or "").strip()
        if value:
            values.add(value)
    return values


def _quality_index(train_issues: dict[str, Any], val_issues: dict[str, Any], leakage: dict[str, Any]) -> float:
    total_rows = int(train_issues["rows"]) + int(val_issues["rows"])
    total_schema_issues = sum(train_issues["schema_issues"].values()) + sum(val_issues["schema_issues"].values())
    issue_ratio = _safe_ratio(total_schema_issues, max(total_rows, 1))

    leakage_counts = (
        int(leakage["shared_speaker_count"])
        + int(leakage["shared_sample_count"])
        + int(leakage["shared_audio_path_count"])
        + int(leakage["shared_video_path_count"])
    )
    leakage_ratio = _safe_ratio(leakage_counts, max(total_rows, 1))

    # 100 -> excellent, 0 -> unusable
    score = 100.0 - 65.0 * issue_ratio - 300.0 * leakage_ratio
    return max(0.0, min(100.0, score))


def main() -> None:
    parser = argparse.ArgumentParser(description="Research-grade audit for train/val manifests")
    parser.add_argument("--train-manifest", type=str, required=True)
    parser.add_argument("--val-manifest", type=str, required=True)
    parser.add_argument("--output", type=str, default="data/manifests/research_audit_report.json")
    args = parser.parse_args()

    train_path = Path(args.train_manifest)
    val_path = Path(args.val_manifest)
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(f"Missing manifest(s): train={train_path.exists()} val={val_path.exists()}")

    train_rows = _read_jsonl(train_path)
    val_rows = _read_jsonl(val_path)
    if not train_rows or not val_rows:
        raise ValueError("Train/val manifests must both be non-empty")

    train_report = _collect_issues(train_rows, "train")
    val_report = _collect_issues(val_rows, "val")

    train_speakers = _extract_set(train_rows, "speaker_id")
    val_speakers = _extract_set(val_rows, "speaker_id")
    train_samples = _extract_set(train_rows, "sample_id")
    val_samples = _extract_set(val_rows, "sample_id")
    train_audio = _extract_set(train_rows, "audio_path")
    val_audio = _extract_set(val_rows, "audio_path")
    train_video = _extract_set(train_rows, "video_path")
    val_video = _extract_set(val_rows, "video_path")

    leakage = {
        "shared_speaker_count": len(train_speakers & val_speakers),
        "shared_sample_count": len(train_samples & val_samples),
        "shared_audio_path_count": len(train_audio & val_audio),
        "shared_video_path_count": len(train_video & val_video),
        "shared_speakers_preview": sorted(list(train_speakers & val_speakers))[:20],
        "shared_samples_preview": sorted(list(train_samples & val_samples))[:20],
    }

    warnings: list[str] = []
    if leakage["shared_speaker_count"] > 0:
        warnings.append("speaker leakage detected between train/val")
    if leakage["shared_sample_count"] > 0:
        warnings.append("sample_id overlap detected between train/val")
    if leakage["shared_audio_path_count"] > 0 or leakage["shared_video_path_count"] > 0:
        warnings.append("media path overlap detected between train/val")

    for split_name, report in (("train", train_report), ("val", val_report)):
        missing_media = int(report["schema_issues"]["missing_media_any"])
        if missing_media > 0:
            warnings.append(f"{split_name}: {missing_media} rows with missing audio/video references")

    quality_index = _quality_index(train_report, val_report, leakage)
    grade = "A" if quality_index >= 90 else "B" if quality_index >= 80 else "C" if quality_index >= 70 else "D"

    payload = {
        "train_manifest": str(train_path),
        "val_manifest": str(val_path),
        "quality_index": round(quality_index, 2),
        "quality_grade": grade,
        "warnings": warnings,
        "train": train_report,
        "val": val_report,
        "leakage": leakage,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Research audit done: grade={grade}, quality_index={payload['quality_index']}")
    print(f"Output: {out_path}")
    if warnings:
        print("Warnings:")
        for w in warnings:
            print(f" - {w}")


if __name__ == "__main__":
    main()
