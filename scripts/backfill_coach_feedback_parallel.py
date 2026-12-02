from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from src.scripts.populate_raw_from_youtube import (
    _build_feedback_script,
    _content_analysis,
    _generate_structured_feedback,
)

ROOT = Path(__file__).resolve().parents[1]


def _has_feedback(agent_feedback: dict[str, Any]) -> bool:
    preview = agent_feedback.get("feedback_preview") or {}
    if not isinstance(preview, dict):
        return False
    return bool(
        preview.get("critical_points")
        or preview.get("concrete_advice")
        or preview.get("highlights")
        or preview.get("next_steps")
    )


def _resolve_path(sample_file: Path, rel_or_abs: str | None) -> Path | None:
    if not rel_or_abs:
        return None
    p = Path(str(rel_or_abs).replace("\\", "/"))
    if p.is_absolute():
        return p
    c1 = ROOT / p
    if c1.exists():
        return c1
    c2 = sample_file.parent / p
    if c2.exists():
        return c2
    c3 = ROOT / "data" / p
    if c3.exists():
        return c3
    return c1


def _rel_to_root(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path).replace("\\", "/")


def _process_one(sample_file: Path, llm_engine: str, ollama_model: str, llm_timeout_sec: int) -> tuple[str, str]:
    try:
        sample = json.loads(sample_file.read_text(encoding="utf-8"))
    except Exception as exc:
        return ("error", f"{sample_file.name}: json_read_failed ({exc})")

    agent_feedback = sample.get("agent_feedback") or {}
    if _has_feedback(agent_feedback):
        return ("skip", f"{sample_file.name}: already_has_feedback")

    tx_path = _resolve_path(sample_file, sample.get("transcript_text_path"))
    if not tx_path or not tx_path.exists():
        return ("skip", f"{sample_file.name}: missing_transcript")

    transcript = tx_path.read_text(encoding="utf-8").strip()
    if not transcript:
        return ("skip", f"{sample_file.name}: empty_transcript")

    detected_lang = str(sample.get("detected_language") or "").strip().lower() or None
    content = _content_analysis(transcript, lang=detected_lang)
    feedback = _generate_structured_feedback(
        transcript_text=transcript,
        engine=llm_engine,
        ollama_model=ollama_model,
        llm_timeout_sec=llm_timeout_sec,
        content=content,
    )

    congruence = ((sample.get("auto_labeling") or {}).get("congruence") or {})
    nonverbal = ((sample.get("auto_labeling") or {}).get("nonverbal") or {})
    readiness_gate = ((sample.get("auto_labeling") or {}).get("readiness_gate") or {})

    feedback_script = _build_feedback_script(
        feedback=feedback,
        congruence=congruence,
        prosody_profile=None,
        nonverbal_profile=nonverbal,
        readiness_gate=readiness_gate,
    )

    sample_dir = sample_file.parent
    feedback_txt_path = sample_dir / "coach_feedback.txt"
    feedback_json_path = sample_dir / "coach_feedback.json"

    feedback_txt_path.write_text(feedback_script.strip() + "\n", encoding="utf-8")
    feedback_json_path.write_text(json.dumps(feedback, ensure_ascii=False, indent=2), encoding="utf-8")

    merged = dict(agent_feedback)
    merged.update(
        {
            "status": merged.get("status") or "analyse",
            "llm_engine": feedback.get("engine", llm_engine),
            "feedback_text_path": _rel_to_root(feedback_txt_path),
            "feedback_json_path": _rel_to_root(feedback_json_path),
            "feedback_preview": feedback,
        }
    )

    sample["agent_feedback"] = merged
    sample_file.write_text(json.dumps(sample, ensure_ascii=False, indent=2), encoding="utf-8")
    return ("ok", f"{sample.get('sample_id', sample_file.stem)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill missing coach feedback in parallel")
    parser.add_argument("--raw-root", required=True, help="Path to raw training directory")
    parser.add_argument("--workers", type=int, default=6, help="Parallel workers")
    parser.add_argument("--limit", type=int, default=0, help="Max samples to process (0 = all)")
    parser.add_argument("--llm-engine", default="fallback", choices=["fallback", "ollama"])
    parser.add_argument("--ollama-model", default="llama3")
    parser.add_argument("--llm-timeout-sec", type=int, default=45)
    args = parser.parse_args()

    if args.llm_engine == "ollama" and args.workers > 2:
        print("[backfill] ollama mode detected; forcing workers=2 to avoid local model overload")
        args.workers = 2

    raw_root = Path(args.raw_root)
    if not raw_root.is_absolute():
        raw_root = ROOT / raw_root

    files = sorted(raw_root.rglob("*.sample.json"))
    if args.limit > 0:
        files = files[: args.limit]

    print(f"[backfill] candidates={len(files)} workers={args.workers} root={raw_root}")

    ok = 0
    skip = 0
    err = 0

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [
            ex.submit(
                _process_one,
                f,
                args.llm_engine,
                args.ollama_model,
                args.llm_timeout_sec,
            )
            for f in files
        ]
        for i, fut in enumerate(as_completed(futs), start=1):
            status, msg = fut.result()
            if status == "ok":
                ok += 1
                print(f"[{i}/{len(futs)}] OK {msg}")
            elif status == "skip":
                skip += 1
            else:
                err += 1
                print(f"[{i}/{len(futs)}] ERR {msg}")

    print(f"[backfill] done ok={ok} skip={skip} err={err}")


if __name__ == "__main__":
    main()
