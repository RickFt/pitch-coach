from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from src.scripts import populate_raw_from_youtube as pipeline


def _load_feedback_text(sample: dict[str, Any], sample_dir: Path) -> str:
    af = sample.get("agent_feedback") or {}
    feedback_text_path = af.get("feedback_text_path")
    if feedback_text_path:
        p = Path(feedback_text_path)
        if not p.is_absolute():
            p = Path.cwd() / p
        if p.exists():
            txt = p.read_text(encoding="utf-8").strip()
            if txt:
                return txt

    fb = af.get("feedback_preview") or {}
    parts: list[str] = []
    critical = fb.get("critical_points") or []
    advice = fb.get("concrete_advice") or []
    highs = fb.get("highlights") or []
    nxt = fb.get("next_steps") or []

    if highs:
        parts.append("Points forts:\n- " + "\n- ".join(str(x) for x in highs))
    if critical:
        parts.append("Points critiques:\n- " + "\n- ".join(str(x) for x in critical))
    if advice:
        parts.append("Conseils concrets:\n- " + "\n- ".join(str(x) for x in advice))
    if nxt:
        parts.append("Prochaines etapes:\n- " + "\n- ".join(str(x) for x in nxt))

    text = "\n\n".join(parts).strip()
    return text


def _safe_rel(path: Path) -> str:
    return str(path.resolve().relative_to(Path.cwd().resolve())).replace("\\", "/")


def _process_one(sample_path: Path, args: argparse.Namespace) -> tuple[str, bool, str]:
    try:
        sample = json.loads(sample_path.read_text(encoding="utf-8"))
        sample_dir = sample_path.parent
        af = sample.get("agent_feedback") or {}

        feedback_script = _load_feedback_text(sample, sample_dir)
        if not feedback_script:
            return sample.get("sample_id", sample_path.stem), False, "missing_feedback_text"

        coach_audio_path = sample_dir / "coach_audio.wav"
        coach_video_path = sample_dir / "coach_response.mp4"

        # Always overwrite placeholders with regenerated real outputs.
        if coach_audio_path.exists():
            coach_audio_path.unlink(missing_ok=True)
        if coach_video_path.exists():
            coach_video_path.unlink(missing_ok=True)

        # Prefer sample source audio as cloning reference when available.
        source_audio = sample.get("audio_path")
        if source_audio:
            source_audio_p = Path(source_audio)
            if not source_audio_p.is_absolute():
                source_audio_p = Path.cwd() / source_audio_p
            coqui_speaker_wav = str(source_audio_p) if source_audio_p.exists() else None
        else:
            coqui_speaker_wav = None

        audio_ok, tts_used = pipeline._synthesize_tts_audio(
            text=feedback_script,
            out_wav=coach_audio_path,
            tts_engine=args.tts_engine,
            tts_voice_name=args.tts_voice_name,
            tts_gender=args.tts_gender,
            tts_locale=args.tts_locale,
            piper_model_path=args.piper_model_path,
            piper_exe=args.piper_exe,
            coqui_python_cmd=args.coqui_python_cmd,
            coqui_model_name=args.coqui_model_name,
            coqui_speaker_wav=coqui_speaker_wav,
            coqui_language=args.coqui_language,
            sample_rate=args.sample_rate,
            prosody_profile=None,
        )
        if not audio_ok or not coach_audio_path.exists() or coach_audio_path.stat().st_size <= 4096:
            return sample.get("sample_id", sample_path.stem), False, f"tts_failed:{tts_used}"

        contextual_video = sample.get("video_path")
        contextual_video_path = None
        if contextual_video:
            p = Path(contextual_video)
            if not p.is_absolute():
                p = Path.cwd() / p
            if p.exists():
                contextual_video_path = p

        video_ok, video_engine = pipeline._render_coach_video(
            avatar_path=Path(args.avatar_path),
            contextual_video_path=contextual_video_path,
            audio_path=coach_audio_path,
            out_mp4=coach_video_path,
            lipsync_engine=args.lipsync_engine,
            wav2lip_python_cmd=args.wav2lip_python_cmd,
            wav2lip_inference_path=args.wav2lip_inference_path,
            wav2lip_checkpoint_path=args.wav2lip_checkpoint_path,
            sadtalker_python_cmd=args.sadtalker_python_cmd,
            sadtalker_inference_path=args.sadtalker_inference_path,
            ffmpeg_exe=args.ffmpeg_exe,
        )

        af["enabled"] = True
        af["status"] = "ok" if video_ok else "partial"
        af["tts_engine"] = tts_used
        af["video_engine"] = video_engine
        af["coach_audio_path"] = _safe_rel(coach_audio_path)
        af["coach_response_path"] = _safe_rel(coach_video_path) if coach_video_path.exists() else None
        sample["agent_feedback"] = af

        sample_path.write_text(json.dumps(sample, ensure_ascii=False, indent=2), encoding="utf-8")

        return sample.get("sample_id", sample_path.stem), True, f"{tts_used}|{video_engine}"
    except Exception as exc:
        return sample_path.stem, False, f"exception:{exc}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate real coach audio/video for existing samples")
    parser.add_argument("--raw-root", default="data/raw_training_10000_20260411")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="0 = all samples")

    parser.add_argument("--tts-engine", default="piper", choices=["piper", "coqui", "edge", "fallback"])
    parser.add_argument("--tts-voice-name", default=None)
    parser.add_argument("--tts-gender", default="female", choices=["male", "female"])
    parser.add_argument("--tts-locale", default="fr-FR")
    parser.add_argument("--piper-model-path", default="data/models/piper/fr_FR-siwis-medium.onnx")
    parser.add_argument("--piper-exe", default="data/models/piper/piper/piper.exe")
    parser.add_argument("--coqui-python-cmd", default="python")
    parser.add_argument("--coqui-model-name", default="tts_models/multilingual/multi-dataset/xtts_v2")
    parser.add_argument("--coqui-language", default="fr")
    parser.add_argument("--sample-rate", type=int, default=16000)

    parser.add_argument("--lipsync-engine", default="ffmpeg", choices=["wav2lip", "sadtalker", "ffmpeg", "auto"])
    parser.add_argument("--avatar-path", default="data/assets/coach_base_video.mp4")
    parser.add_argument("--ffmpeg-exe", default="ffmpeg")
    parser.add_argument("--wav2lip-python-cmd", default="python")
    parser.add_argument("--wav2lip-inference-path", default=None)
    parser.add_argument("--wav2lip-checkpoint-path", default=None)
    parser.add_argument("--sadtalker-python-cmd", default="python")
    parser.add_argument("--sadtalker-inference-path", default=None)

    args = parser.parse_args()

    edge_sequential_mode = args.tts_engine == "edge"
    if edge_sequential_mode:
        print("[regen] edge_tts requested; running sequential mode outside ThreadPoolExecutor")

    raw_root = Path(args.raw_root)
    samples = sorted(raw_root.rglob("*.sample.json"))
    if args.limit and args.limit > 0:
        samples = samples[: args.limit]

    print(f"[regen] samples={len(samples)} raw_root={raw_root} workers={args.workers}")

    ok = 0
    err = 0
    if edge_sequential_mode:
        for idx, sample in enumerate(samples, 1):
            sample_id, success, msg = _process_one(sample, args)
            if success:
                ok += 1
                if idx <= 10 or idx % 50 == 0:
                    print(f"[{idx}/{len(samples)}] OK  {sample_id}  {msg}")
            else:
                err += 1
                print(f"[{idx}/{len(samples)}] ERR {sample_id}  {msg}")
    else:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = {ex.submit(_process_one, s, args): s for s in samples}
            for idx, fut in enumerate(as_completed(futs), 1):
                sample_id, success, msg = fut.result()
                if success:
                    ok += 1
                    if idx <= 10 or idx % 50 == 0:
                        print(f"[{idx}/{len(samples)}] OK  {sample_id}  {msg}")
                else:
                    err += 1
                    print(f"[{idx}/{len(samples)}] ERR {sample_id}  {msg}")

    print(f"[regen] done ok={ok} err={err}")


if __name__ == "__main__":
    main()
