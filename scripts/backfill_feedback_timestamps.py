from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-zA-Z0-9']+", text.lower()) if len(t) >= 3}


def _resolve(path_value: str | None, sample_file: Path) -> Path | None:
    if not path_value:
        return None
    p = Path(path_value)
    if p.is_absolute():
        return p if p.exists() else None
    cands = [ROOT / p, sample_file.parent / p, ROOT / "data" / p]
    for c in cands:
        if c.exists():
            return c
    return None


def _best_segment_time(text: str, segments: list[dict[str, Any]]) -> float | None:
    target = _tokenize(text)
    if not target:
        return None
    best = None
    best_score = 0.0
    for seg in segments:
        seg_text = str(seg.get("text") or "")
        seg_tokens = _tokenize(seg_text)
        if not seg_tokens:
            continue
        inter = len(target & seg_tokens)
        score = inter / float(len(target))
        if score > best_score:
            best_score = score
            best = float(seg.get("start") or 0.0)
    if best_score < 0.10:
        return None
    return round(best or 0.0, 2)


def _rel(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path).replace("\\", "/")


def _process(sample_file: Path) -> tuple[bool, str]:
    sample = json.loads(sample_file.read_text(encoding="utf-8"))
    af = sample.get("agent_feedback") or {}

    fb_json = _resolve(af.get("feedback_json_path"), sample_file)
    tx_json = _resolve(sample.get("transcript_json_path"), sample_file)
    if not fb_json or not tx_json:
        return False, "missing_feedback_or_transcript_json"

    feedback = json.loads(fb_json.read_text(encoding="utf-8"))
    transcript = json.loads(tx_json.read_text(encoding="utf-8"))
    segments = transcript.get("segments") or []
    if not isinstance(segments, list) or not segments:
        return False, "no_segments"

    timeline: list[dict[str, Any]] = []
    for key in ("critical_points", "concrete_advice", "highlights", "next_steps"):
        items = feedback.get(key) or []
        if not isinstance(items, list):
            continue
        for item in items:
            txt = str(item).strip()
            if not txt:
                continue
            t0 = _best_segment_time(txt, segments)
            timeline.append({"type": key, "text": txt, "start_sec": t0})

    feedback["timeline"] = timeline
    fb_json.write_text(json.dumps(feedback, ensure_ascii=False, indent=2), encoding="utf-8")

    af["feedback_timeline"] = timeline
    af["feedback_json_path"] = _rel(fb_json)
    sample["agent_feedback"] = af
    sample_file.write_text(json.dumps(sample, ensure_ascii=False, indent=2), encoding="utf-8")
    return True, "ok"


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill feedback timeline timestamps from ASR segments")
    parser.add_argument("--raw-root", default="data/raw_training_10000_20260411")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    if not raw_root.is_absolute():
        raw_root = ROOT / raw_root

    files = sorted(raw_root.rglob("*.sample.json"))
    if args.limit > 0:
        files = files[: args.limit]

    ok = 0
    err = 0
    for f in files:
        success, msg = _process(f)
        if success:
            ok += 1
        else:
            err += 1
            print(f"[warn] {f.name}: {msg}")

    print(f"[timeline] done ok={ok} err={err}")


if __name__ == "__main__":
    main()
