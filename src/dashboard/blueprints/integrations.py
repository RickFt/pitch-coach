"""Integration registry, /api/analyze, and /api/history routes."""
from __future__ import annotations

import json
import logging
import re
import time
import uuid
from pathlib import Path

from flask import Blueprint, abort, jsonify, request

import src.api_clients as _api
from src.dashboard.ai_helpers import (
    _transcribe_media_for_analysis,
    _transcript_quality_report,
    _whisper_error_response,
)
from src.dashboard.history_db import _hist_init, _hist_lock, _hist_save_async
from src.dashboard.state import DATA, ROOT


integrations_bp = Blueprint("integrations", __name__)


# ── Integration registry ───────────────────────────────────────────────────────

INTEGRATION_REGISTRY: dict[str, dict] = {
    "asr_openai_whisper": {
        "name": "asr_openai_whisper", "category": "asr", "is_critical": True,
        "description": "OpenAI Whisper API transcription (cloud)",
        "status": "unknown", "last_probed_at": None, "probe_result": {},
    },
    "llm_openai_chat": {
        "name": "llm_openai_chat", "category": "llm", "is_critical": True,
        "description": "OpenAI Chat API (GPT-4o-mini) for coaching & scoring",
        "status": "unknown", "last_probed_at": None, "probe_result": {},
    },
    "tts_openai": {
        "name": "tts_openai", "category": "tts", "is_critical": False,
        "description": "OpenAI TTS API voice synthesis (cloud)",
        "status": "unknown", "last_probed_at": None, "probe_result": {},
    },
    "nonverbal_mediapipe": {
        "name": "nonverbal_mediapipe", "category": "nonverbal", "is_critical": False,
        "description": "MediaPipe pose+face_mesh nonverbal analysis (local CPU)",
        "status": "unknown", "last_probed_at": None, "probe_result": {},
    },
    "nonverbal_opencv": {
        "name": "nonverbal_opencv", "category": "nonverbal", "is_critical": False,
        "description": "OpenCV proxy nonverbal analysis (local CPU fallback)",
        "status": "unknown", "last_probed_at": None, "probe_result": {},
    },
    "pipeline_ffmpeg": {
        "name": "pipeline_ffmpeg", "category": "pipeline", "is_critical": False,
        "description": "FFmpeg video/audio processing",
        "status": "unknown", "last_probed_at": None, "probe_result": {},
    },
}


def _probe_mediapipe() -> dict:
    try:
        import mediapipe
        return {"status": "healthy", "version": getattr(mediapipe, "__version__", "?")}
    except ImportError:
        return {"status": "unavailable", "detail": "mediapipe not installed"}


def _probe_opencv() -> dict:
    try:
        import cv2
        return {"status": "healthy", "version": cv2.__version__}
    except ImportError:
        return {"status": "unavailable", "detail": "cv2 not installed"}


def _probe_ffmpeg() -> dict:
    import shutil, subprocess
    if not shutil.which("ffmpeg"):
        return {"status": "unavailable", "detail": "ffmpeg binary not in PATH"}
    try:
        res = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, timeout=5)
        first_line = (res.stdout or "").splitlines()[0] if res.stdout else "?"
        return {"status": "healthy", "version_line": first_line}
    except Exception as exc:
        return {"status": "degraded", "detail": str(exc)}


_PROBERS = {
    "asr_openai_whisper": _api.probe_openai,
    "llm_openai_chat": _api.probe_openai,
    "tts_openai": _api.probe_openai,
    "nonverbal_mediapipe": _probe_mediapipe,
    "nonverbal_opencv": _probe_opencv,
    "pipeline_ffmpeg": _probe_ffmpeg,
}


def _probe_integration(name: str) -> dict:
    if name not in INTEGRATION_REGISTRY:
        return {"status": "error", "detail": f"Unknown integration: {name}"}
    prober = _PROBERS.get(name)
    try:
        result = prober() if prober else {"status": "unknown", "detail": "no prober"}
    except Exception as exc:
        result = {"status": "unavailable", "detail": str(exc)}
    INTEGRATION_REGISTRY[name]["status"] = result.get("status", "unknown")
    INTEGRATION_REGISTRY[name]["last_probed_at"] = int(time.time())
    INTEGRATION_REGISTRY[name]["probe_result"] = result
    return result


def _refresh_integration_registry() -> None:
    for name in list(INTEGRATION_REGISTRY.keys()):
        _probe_integration(name)


# ── Routes: integrations ───────────────────────────────────────────────────────

@integrations_bp.route("/api/integrations")
def api_integrations_registry():
    _refresh_integration_registry()
    items = sorted(INTEGRATION_REGISTRY.values(), key=lambda x: (x["category"], x["name"]))
    healthy = sum(1 for i in items if i["status"] == "healthy")
    critical_down = [i["name"] for i in items if i["is_critical"] and i["status"] != "healthy"]
    return jsonify({
        "integrations": items, "total": len(items), "healthy_count": healthy,
        "critical_down": critical_down,
        "overall_status": "ok" if not critical_down else "degraded",
        "probed_at": int(time.time()),
    })


@integrations_bp.route("/api/integrations/<integration_name>/probe", methods=["POST"])
def api_integration_probe(integration_name: str):
    name = str(integration_name).strip()
    if name not in INTEGRATION_REGISTRY:
        abort(404, f"Integration {name!r} not in registry")
    result = _probe_integration(name)
    return jsonify({"name": name, "probe_result": result, "registry_entry": INTEGRATION_REGISTRY[name]})


# ── Route: /api/analyze ────────────────────────────────────────────────────────

@integrations_bp.route("/api/analyze", methods=["POST"])
def api_analyze_pitch():
    """Analyze a pitch from a video/audio file upload, a raw transcript, or a YouTube URL."""
    import shutil, tempfile

    transcript: str = ""
    source_label: str = "unknown"
    nonverbal_from_file: dict | None = None

    # 1. Raw transcript text
    text_input = (request.form.get("transcript") or "").strip()
    if text_input:
        transcript = text_input
        source_label = "text"

    # 2. Video / audio file upload
    video_file = request.files.get("video")
    if not transcript and video_file is not None:
        ext = Path(video_file.filename or "upload.mp4").suffix or ".mp4"
        tmp_dir = Path(tempfile.mkdtemp(prefix="pitchx_analyze_"))
        try:
            tmp_path = tmp_dir / f"upload{ext}"
            video_file.save(str(tmp_path))
            try:
                transcript = _transcribe_media_for_analysis(tmp_path)
            except RuntimeError as exc:
                resp, code = _whisper_error_response(exc, "file")
                return jsonify(resp), code
            except Exception as exc:
                return jsonify({"error": f"Transcription échouée : {exc}"}), 500
            if not transcript:
                return jsonify({
                    "source": "file", "transcript_empty": True,
                    "quality_warning": "Aucun discours détecté dans le fichier audio/vidéo.",
                    "vertical_score": None, "substance_score": None,
                    "dimensions": {}, "feedback": {},
                    "transcript_stats": {"total_words": 0, "lexical_diversity_pct": 0, "filler_ratio_pct": 0},
                }), 200
            source_label = "file"
            try:
                from src.dashboard.coach_live import analyze_nonverbal_video
                nonverbal_from_file = analyze_nonverbal_video(tmp_path)
            except Exception:
                pass
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # 3. YouTube / remote URL
    body = request.get_json(silent=True) or {}
    url_input = str(request.form.get("url") or body.get("url") or "").strip()
    if not transcript and url_input:
        tmp_dir = Path(tempfile.mkdtemp(prefix="pitchx_analyze_"))
        try:
            import subprocess, shutil as _shutil, sys
            yt_dlp_bin = _shutil.which("yt-dlp")
            ytdlp_cmd = [yt_dlp_bin] if yt_dlp_bin else [sys.executable, "-m", "yt_dlp"]

            video_out = str(tmp_dir / "video.%(ext)s")
            dl_result = subprocess.run(
                ytdlp_cmd + [
                    "-f", "best[ext=mp4][height<=720]/best[ext=mp4]/best[height<=720]/best",
                    "--no-playlist", "--max-filesize", "300m",
                    "--extractor-args", "youtube:player_client=android,web",
                    "-o", video_out, url_input,
                ],
                capture_output=True, text=True, timeout=300,
            )
            video_files = list(tmp_dir.glob("video.*"))
            video_path: Path | None = video_files[0] if video_files else None

            if dl_result.returncode != 0 or video_path is None:
                logging.warning("[yt-dlp] video download failed, retrying audio-only")
                audio_out = str(tmp_dir / "audio.%(ext)s")
                audio_result = subprocess.run(
                    ytdlp_cmd + ["-x", "--audio-format", "mp3", "--no-playlist",
                                 "--max-filesize", "150m",
                                 "--extractor-args", "youtube:player_client=android,web",
                                 "-o", audio_out, url_input],
                    capture_output=True, text=True, timeout=120,
                )
                if audio_result.returncode != 0:
                    stderr_detail = (audio_result.stderr or "").strip()[:400]
                    return jsonify({
                        "source": "url", "transcript_empty": True,
                        "quality_warning": f"Impossible de télécharger cette vidéo (yt-dlp). Cause : {stderr_detail[:200]}. Colle la transcription texte dans le champ ci-dessous.",
                        "vertical_score": None, "substance_score": None,
                        "dimensions": {}, "feedback": {},
                        "transcript_stats": {"total_words": 0, "lexical_diversity_pct": 0, "filler_ratio_pct": 0},
                    }), 200
                audio_files = list(tmp_dir.glob("audio.*"))
                if not audio_files:
                    return jsonify({
                        "source": "url", "transcript_empty": True,
                        "quality_warning": "yt-dlp n'a produit aucun fichier audio.",
                        "vertical_score": None, "substance_score": None,
                        "dimensions": {}, "feedback": {},
                        "transcript_stats": {"total_words": 0, "lexical_diversity_pct": 0, "filler_ratio_pct": 0},
                    }), 200
                transcribe_path = audio_files[0]
                video_path = None
            else:
                transcribe_path = video_path

            try:
                transcript = _transcribe_media_for_analysis(transcribe_path)
            except RuntimeError as exc:
                resp, code = _whisper_error_response(exc, "url")
                return jsonify(resp), code
            except Exception as exc:
                return jsonify({"error": f"Transcription échouée : {exc}"}), 500
            if not transcript:
                return jsonify({
                    "source": "url", "transcript_empty": True,
                    "quality_warning": "Aucun discours détecté dans la vidéo.",
                    "vertical_score": None, "substance_score": None,
                    "dimensions": {}, "feedback": {},
                    "transcript_stats": {"total_words": 0, "lexical_diversity_pct": 0, "filler_ratio_pct": 0},
                }), 200

            if video_path is not None:
                try:
                    from src.dashboard.coach_live import analyze_nonverbal_video
                    nonverbal_from_file = analyze_nonverbal_video(video_path)
                except Exception:
                    pass

            source_label = "url"
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    if not transcript:
        return jsonify({"error": "Aucune entrée fournie : envoyer 'video' (fichier), 'transcript' (texte) ou 'url'."}), 400

    quality = _transcript_quality_report(transcript)
    quality_warning: str | None = None
    if source_label in {"url", "file"} and quality.get("is_suspicious"):
        reasons = quality.get("reasons", [])
        if "too_few_words" in reasons:
            quality_warning = f"Transcription courte ({quality['word_count']} mots) — le scoring est approximatif."
        else:
            quality_warning = "Qualité audio limitée — le scoring peut être imprécis."

    # Content analysis + feedback
    try:
        from src.scripts.populate_raw_from_youtube import _content_analysis, _llm_feedback_fallback
        content = _content_analysis(transcript)
        feedback = _llm_feedback_fallback(transcript, content)
        dimensions = {
            "problem": content.problem, "solution": content.solution, "market": content.market,
            "traction": content.traction, "business_model": content.business_model,
            "team": content.team, "ask": content.ask, "unique_insight": content.unique_insight,
        }
        substance_score = content.substance_score
        evidence = getattr(content, "evidence", {}) or {}
    except Exception:
        words = re.findall(r"\b\w+\b", transcript.lower())
        unique_words = len(set(words))
        dimensions = {k: 50.0 for k in
                      ["problem", "solution", "market", "traction", "business_model", "team", "ask", "unique_insight"]}
        substance_score = min(100.0, 20.0 + unique_words * 0.8)
        feedback = {
            "critical_points": ["Analyse LLM indisponible – résultats approchés."],
            "concrete_advice": ["Ajoute des chiffres et un cas client concret."],
            "highlights": ["Transcription obtenue avec succès."],
            "next_steps": ["Réessaie avec un modèle LLM configuré pour un scoring précis."],
        }
        evidence = {}

    vertical_score = round(substance_score, 1)
    words = re.findall(r"\b\w+\b", transcript.lower())
    fillers = sum(1 for w in words if w in {"euh", "hum", "ben", "donc", "genre", "voila"})
    transcript_stats = {
        "total_words": len(words),
        "lexical_diversity_pct": round((len(set(words)) / len(words)) * 100.0, 1) if words else 0.0,
        "filler_ratio_pct": round((fillers / len(words)) * 100.0, 1) if words else 0.0,
    }

    try:
        from src.dashboard.coach_live import build_improvement_loop_payload
        plan = build_improvement_loop_payload(
            dimensions=dimensions,
            substance_score=float(substance_score or 0.0),
            transcript_stats=transcript_stats,
            persona="investor_pitch",
        )
    except Exception:
        plan = {}

    _ts = int(time.time())
    result = {
        "source": source_label,
        "transcript": transcript[:2000],
        "vertical_score": vertical_score,
        "substance_score": round(substance_score, 1),
        "dimensions": {k: round(float(v or 0), 1) for k, v in dimensions.items()},
        "evidence": evidence,
        "feedback": feedback,
        "transcript_stats": transcript_stats,
        "plan": plan,
        "nonverbal": nonverbal_from_file,
        "quality_warning": quality_warning,
        "analyzed_at": _ts,
    }

    _type_map = {"url": "link", "file": "video", "text": "text"}
    _user = str(request.args.get("user_id") or request.form.get("user_id") or "")
    _title_preview = (transcript[:60] + "…") if len(transcript) > 60 else transcript
    _hist_save_async({
        "id": "analyze_" + str(uuid.uuid4()),
        "user_id": _user,
        "type": _type_map.get(source_label, source_label),
        "title": _title_preview or source_label,
        "source": request.form.get("url") or (video_file.filename if video_file else "") or source_label,
        "score": vertical_score,
        "substance_score": round(substance_score, 1),
        "transcript_preview": transcript[:400],
        "feedback": feedback,
        "nonverbal": nonverbal_from_file,
        "dimensions": {k: round(float(v or 0), 1) for k, v in dimensions.items()},
        "created_at": _ts,
    })

    return jsonify(result)


# ── Routes: analysis history ───────────────────────────────────────────────────

@integrations_bp.route("/api/history", methods=["GET"])
def api_history_list():
    import sqlite3 as _sqlite3
    _HIST_DB_PATH = DATA / "analyses_history.db"

    user_id = str(request.args.get("user_id") or "")
    ana_type = str(request.args.get("type") or "")
    page = max(1, int(request.args.get("page") or 1))
    limit = min(50, max(1, int(request.args.get("limit") or 10)))
    from_ts = request.args.get("from_ts")
    to_ts = request.args.get("to_ts")
    q = str(request.args.get("q") or "").strip().lower()
    offset = (page - 1) * limit

    conditions = []
    params: list = []
    if user_id:
        conditions.append("user_id = ?")
        params.append(user_id)
    if ana_type and ana_type != "all":
        conditions.append("type = ?")
        params.append(ana_type)
    if from_ts:
        try:
            conditions.append("created_at >= ?")
            params.append(int(from_ts))
        except ValueError:
            pass
    if to_ts:
        try:
            conditions.append("created_at <= ?")
            params.append(int(to_ts))
        except ValueError:
            pass
    if q:
        conditions.append("(LOWER(title) LIKE ? OR LOWER(transcript_preview) LIKE ?)")
        params.extend([f"%{q}%", f"%{q}%"])

    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    try:
        _hist_init()
        with _sqlite3.connect(str(_HIST_DB_PATH)) as conn:
            conn.row_factory = _sqlite3.Row
            total = conn.execute(f"SELECT COUNT(*) FROM analyses {where}", params).fetchone()[0]
            rows = conn.execute(
                f"SELECT * FROM analyses {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                params + [limit, offset]
            ).fetchall()
            items = []
            for row in rows:
                items.append({
                    "id": row["id"], "type": row["type"], "title": row["title"],
                    "source": row["source"], "score": row["score"],
                    "substance_score": row["substance_score"],
                    "transcript_preview": row["transcript_preview"],
                    "feedback": json.loads(row["feedback_json"] or "{}"),
                    "nonverbal": json.loads(row["nonverbal_json"] or "{}"),
                    "dimensions": json.loads(row["dimensions_json"] or "{}"),
                    "duration_s": row["duration_s"], "created_at": row["created_at"],
                })
        return jsonify({
            "items": items, "total": total, "page": page, "limit": limit,
            "pages": max(1, -(-total // limit)),
        })
    except Exception as exc:
        logging.exception("api_history_list error: %s", exc)
        return jsonify({"error": str(exc), "items": [], "total": 0,
                        "page": 1, "limit": limit, "pages": 0}), 500


@integrations_bp.route("/api/history/<entry_id>", methods=["DELETE"])
def api_history_delete(entry_id: str):
    import sqlite3 as _sqlite3
    _HIST_DB_PATH = DATA / "analyses_history.db"
    try:
        with _hist_lock:
            with _sqlite3.connect(str(_HIST_DB_PATH)) as conn:
                conn.execute("DELETE FROM analyses WHERE id = ?", (entry_id,))
                conn.commit()
        return jsonify({"deleted": True, "id": entry_id})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

# NOTE: /api/outcomes GET+POST are served by data_bp to avoid duplicate route conflicts.
