from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Iterable

ALLOWED_VERTICALS = {
    "investor_pitch",
    "job_interview",
    "student_oral",
    "recrutement",
    "sales_training",
    "presentation",
}


def _validate_row(row: dict) -> None:
    required = [
        "sample_id",
        "speaker_id",
        "vertical",
        "audio_path",
        "video_path",
        "general_scores",
        "general_tags",
        "vertical_score",
        "vertical_tags",
    ]
    missing = [k for k in required if k not in row]
    if missing:
        raise ValueError(f"Missing keys: {missing} in sample {row.get('sample_id', 'unknown')}")

    if row["vertical"] not in ALLOWED_VERTICALS:
        raise ValueError(f"Invalid vertical '{row['vertical']}' for sample {row['sample_id']}")

    if len(row["general_scores"]) != 4:
        raise ValueError(f"general_scores must have length 4 for sample {row['sample_id']}")
    if len(row["general_tags"]) != 4:
        raise ValueError(f"general_tags must have length 4 for sample {row['sample_id']}")
    if len(row["vertical_tags"]) != 3:
        raise ValueError(f"vertical_tags must have length 3 for sample {row['sample_id']}")


def _iter_metadata(raw_root: Path) -> list[dict]:
    return _iter_metadata_checked(raw_root, require_local_media=False)


def _iter_metadata_checked(
    raw_root: Path,
    *,
    require_local_media: bool,
    require_video: bool = True,
) -> list[dict]:
    rows: list[dict] = []
    skipped_missing_media = 0

    for file_path in raw_root.rglob("*.sample.json"):
        with file_path.open("r", encoding="utf-8") as file:
            row = json.load(file)
        if row.get("is_template", False):
            continue
        _validate_row(row)

        if require_local_media:
            audio_ok = os.path.exists(str(row.get("audio_path") or ""))
            video_ok = (not require_video) or os.path.exists(str(row.get("video_path") or ""))
            if not (audio_ok and video_ok):
                skipped_missing_media += 1
                continue

        rows.append(row)

    if require_local_media and skipped_missing_media > 0:
        print(f"[build_manifests] skipped_missing_media={skipped_missing_media}")

    return rows


def _speaker_split(
    rows: list[dict],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> tuple[list[dict], list[dict], list[dict]]:
    speaker_to_rows: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        speaker_to_rows[row["speaker_id"]].append(row)

    speakers = list(speaker_to_rows.keys())
    random.Random(seed).shuffle(speakers)

    n = len(speakers)
    if n == 1:
        train_speakers = set(speakers)
        val_speakers = set()
        test_speakers = set()
    else:
        n_train = max(1, int(n * train_ratio))
        n_val = max(1, int(n * val_ratio)) if n >= 3 else 0

        train_speakers = set(speakers[:n_train])
        val_speakers = set(speakers[n_train:n_train + n_val])
        test_speakers = set(speakers[n_train + n_val:])

        if not test_speakers and len(train_speakers) > 1:
            # fallback: move one speaker from train to test while keeping train non-empty
            moved = next(iter(train_speakers))
            train_speakers.remove(moved)
            test_speakers.add(moved)

    train_rows, val_rows, test_rows = [], [], []
    for spk, items in speaker_to_rows.items():
        if spk in train_speakers:
            train_rows.extend(items)
        elif spk in val_speakers:
            val_rows.extend(items)
        else:
            test_rows.extend(items)

    return train_rows, val_rows, test_rows


def _speaker_split_balanced(
    rows: list[dict],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Greedy speaker split with vertical-balance objective.

    Keeps strict anti-leakage at speaker level while reducing vertical drift
    compared to a pure random speaker split.
    """

    if not rows:
        return [], [], []

    speaker_to_rows: dict[str, list[dict]] = defaultdict(list)
    speaker_to_vertical_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    total_vertical_counts: dict[str, int] = defaultdict(int)

    for row in rows:
        spk = str(row["speaker_id"])
        v = str(row["vertical"])
        speaker_to_rows[spk].append(row)
        speaker_to_vertical_counts[spk][v] += 1
        total_vertical_counts[v] += 1

    speakers = list(speaker_to_rows.keys())
    rng = random.Random(seed)
    rng.shuffle(speakers)
    # Place biggest speakers first for more stable balancing.
    speakers.sort(key=lambda s: len(speaker_to_rows[s]), reverse=True)

    targets = {
        "train": {v: c * train_ratio for v, c in total_vertical_counts.items()},
        "val": {v: c * val_ratio for v, c in total_vertical_counts.items()},
        "test": {v: c * max(0.0, 1.0 - train_ratio - val_ratio) for v, c in total_vertical_counts.items()},
    }
    split_counts = {
        "train": defaultdict(int),
        "val": defaultdict(int),
        "test": defaultdict(int),
    }
    split_speakers = {"train": set(), "val": set(), "test": set()}
    n_speakers = len(speakers)

    target_train = max(1, int(round(n_speakers * train_ratio)))
    target_val = max(1, int(round(n_speakers * val_ratio))) if n_speakers >= 3 else 0
    # Keep at least one speaker for test when possible.
    if target_train + target_val >= n_speakers and n_speakers > 1:
        if target_val > 0:
            target_val -= 1
        else:
            target_train = max(1, target_train - 1)

    def _score(split_name: str, spk: str) -> float:
        score = 0.0
        for v, add in speaker_to_vertical_counts[spk].items():
            cur = split_counts[split_name][v]
            tgt = targets[split_name].get(v, 0.0)
            score += abs((cur + add) - tgt)
        # soft penalty to avoid all speakers collapsing to one split
        score += 0.75 * len(split_speakers[split_name])
        return score

    for spk in speakers:
        best_split = min(("train", "val", "test"), key=lambda s: _score(s, spk))
        split_speakers[best_split].add(spk)
        for v, add in speaker_to_vertical_counts[spk].items():
            split_counts[best_split][v] += add

    def _move_one(source: str, target: str) -> bool:
        if not split_speakers[source]:
            return False
        # Move smallest source speaker to minimize distribution perturbation.
        cand = min(split_speakers[source], key=lambda s: len(speaker_to_rows[s]))
        split_speakers[source].remove(cand)
        split_speakers[target].add(cand)
        return True

    while len(split_speakers["train"]) < target_train:
        if not (_move_one("test", "train") or _move_one("val", "train")):
            break

    while len(split_speakers["val"]) < target_val:
        if not (_move_one("test", "val") or _move_one("train", "val")):
            break

    if n_speakers > 2 and len(split_speakers["test"]) == 0:
        if len(split_speakers["train"]) > max(1, target_train):
            _move_one("train", "test")
        elif len(split_speakers["val"]) > max(0, target_val):
            _move_one("val", "test")

    # Ensure train has at least one speaker when possible.
    if not split_speakers["train"] and speakers:
        moved = next(iter(split_speakers["test"] or split_speakers["val"] or {speakers[0]}))
        split_speakers["train"].add(moved)
        split_speakers["val"].discard(moved)
        split_speakers["test"].discard(moved)

    def _rows_for(speakers_subset: Iterable[str]) -> list[dict]:
        out: list[dict] = []
        for s in speakers_subset:
            out.extend(speaker_to_rows[s])
        return out

    return _rows_for(split_speakers["train"]), _rows_for(split_speakers["val"]), _rows_for(split_speakers["test"])


def _to_train_manifest_row(row: dict) -> dict:
    payload = {
        "audio_path": row["audio_path"],
        "video_path": row["video_path"],
        "vertical": row["vertical"],
        "general_scores": row["general_scores"],
        "general_tags": row["general_tags"],
        "vertical_score": row["vertical_score"],
        "vertical_tags": row["vertical_tags"],
        "speaker_id": row["speaker_id"],
        "sample_id": row["sample_id"],
    }
    if row.get("audio_cloud_uri"):
        payload["audio_cloud_uri"] = row["audio_cloud_uri"]
    if row.get("video_cloud_uri"):
        payload["video_cloud_uri"] = row["video_cloud_uri"]
    return payload


def _to_unlabeled_manifest_row(row: dict) -> dict:
    payload = {
        "audio_path": row["audio_path"],
        "video_path": row["video_path"],
        "speaker_id": row["speaker_id"],
        "sample_id": row["sample_id"],
        "vertical": row["vertical"],
    }
    if row.get("audio_cloud_uri"):
        payload["audio_cloud_uri"] = row["audio_cloud_uri"]
    if row.get("video_cloud_uri"):
        payload["video_cloud_uri"] = row["video_cloud_uri"]
    return payload


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build train/val/test manifests with speaker split")
    parser.add_argument("--raw-root", type=str, default="data/raw")
    parser.add_argument(
        "--extra-raw-roots",
        type=str,
        action="append",
        default=[],
        metavar="DIR",
        help="Additional raw root directory to scan (can be repeated)",
    )
    parser.add_argument("--out-dir", type=str, default="data/manifests")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--speaker-split-strategy",
        type=str,
        default="balanced",
        choices=["balanced", "random"],
        help="balanced: speaker anti-leak split with vertical balancing objective; random: plain shuffled speaker split",
    )
    parser.add_argument(
        "--require-local-media",
        action="store_true",
        help="Skip rows whose audio_path/video_path are not present on local disk",
    )
    parser.add_argument(
        "--require-audio-only",
        action="store_true",
        help="When --require-local-media is set, only check audio_path (allow missing video)",
    )
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    out_dir = Path(args.out_dir)

    if not raw_root.exists():
        raise FileNotFoundError(f"Raw root not found: {raw_root}")

    require_video = not bool(getattr(args, "require_audio_only", False))
    rows = _iter_metadata_checked(
        raw_root,
        require_local_media=bool(args.require_local_media),
        require_video=require_video,
    )
    for extra in getattr(args, "extra_raw_roots", []):
        extra_path = Path(extra)
        if extra_path.exists():
            extra_rows = _iter_metadata_checked(
                extra_path,
                require_local_media=bool(args.require_local_media),
                require_video=require_video,
            )
            rows.extend(extra_rows)
        else:
            print(f"[build_manifests] WARNING: extra-raw-root not found: {extra_path}")

    if len(rows) == 0:
        raise ValueError(
            f"No usable metadata files found under {raw_root}. Expected '*.sample.json' files."
        )

    if args.speaker_split_strategy == "random":
        train_rows, val_rows, test_rows = _speaker_split(
            rows,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
    else:
        train_rows, val_rows, test_rows = _speaker_split_balanced(
            rows,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )

    train_manifest = [_to_train_manifest_row(x) for x in train_rows]
    val_manifest = [_to_train_manifest_row(x) for x in val_rows]
    test_manifest = [_to_train_manifest_row(x) for x in test_rows]
    unlabeled_manifest = [_to_unlabeled_manifest_row(x) for x in rows]

    _write_jsonl(out_dir / "train_manifest.jsonl", train_manifest)
    _write_jsonl(out_dir / "val_manifest.jsonl", val_manifest)
    _write_jsonl(out_dir / "test_manifest.jsonl", test_manifest)
    _write_jsonl(out_dir / "unlabeled_manifest.jsonl", unlabeled_manifest)

    print(
        "Manifests generated:\n"
        f"- strategy: {args.speaker_split_strategy}\n"
        f"- require_local_media: {bool(args.require_local_media)}\n"
        f"- require_video: {require_video}\n"
        f"- total_sources_scanned: {len(rows)}\n"
        f"- train: {len(train_manifest)}\n"
        f"- val: {len(val_manifest)}\n"
        f"- test: {len(test_manifest)}\n"
        f"- unlabeled: {len(unlabeled_manifest)}"
    )


if __name__ == "__main__":
    main()
