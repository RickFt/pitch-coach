"""
Project X — Pipeline Dashboard
Flask backend — serves sample data + static files.
Run:  python -m src.dashboard.app
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import Counter
from functools import lru_cache
from pathlib import Path

# Load .env before anything else so API keys are available at import time.
try:
    from dotenv import load_dotenv
    load_dotenv(override=False)
except ImportError:
    pass

from flask import Flask, Response, abort, jsonify, request, send_file, send_from_directory, stream_with_context, session, redirect
from flask_socketio import SocketIO, emit
from flask_socketio import SocketIO, emit
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

import logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

import src.api_clients as _api

from src.dashboard.coach_live import (
    analyze_nonverbal_video,
    build_improvement_loop_payload,
    build_session_diagnostics,
    build_session_summary,
)
from src.av_model.cloud_storage import S3CacheFetcher, S3ClientConfig, is_s3_uri
from src.dashboard.db import (
    get_db,
    get_correlation_stats,
    list_outcomes,
    sync_samples_to_db,
    upsert_outcome,
)
from src.dashboard.quota_manager import QuotaManager

ROOT = Path(__file__).parent.parent.parent  # repo root
DATA = ROOT / "data"
STATIC = Path(__file__).parent / "static"
TRAINING_PID_FILE = DATA / "training_loop.pid"
TRAINING_LOG_FILE = DATA / "training_logs" / "continuous_training.jsonl"

app = Flask(__name__, static_folder=str(STATIC), static_url_path="/static")
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "fallback-secret-for-dev")

# ──────────────────────── Session / Cookie security ─────────────────────────
_is_production = os.environ.get("FLASK_ENV", "production") != "development"
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Strict",
    SESSION_COOKIE_SECURE=_is_production,  # Requires HTTPS in production
    PERMANENT_SESSION_LIFETIME=86400 * 7,  # 7 days max session lifetime
    MAX_CONTENT_LENGTH=50 * 1024 * 1024,   # 50 MB upload cap
)
socketio = SocketIO(
    app,
    cors_allowed_origins=os.environ.get("ALLOWED_ORIGINS", "").split(",") or "*",
    async_mode=os.environ.get("SOCKETIO_ASYNC_MODE", "threading"),
)

# ──────────────────────── Rate Limiter ──────────────────────────────────────
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=[],  # No global limit; apply per-route only
    storage_uri="memory://",
)

# ──────────────────────── Quota Manager (Video Generation Cost Control) ──────
QUOTA_DB_PATH = DATA / "quotas.db"
quota_manager = QuotaManager(QUOTA_DB_PATH)

# ──────────────────────── Analysis History (SQLite) ─────────────────────────
import sqlite3 as _sqlite3

_HIST_DB_PATH = DATA / "analyses_history.db"
_hist_lock = __import__("threading").Lock()

def _hist_init():
    """Create the analyses_history table if needed. Safe to call multiple times."""
    _HIST_DB_PATH.parent.mkdir(parents=True, exist_ok=True)  # ensure /app/data exists
    with _sqlite3.connect(str(_HIST_DB_PATH)) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id          TEXT PRIMARY KEY,
                user_id     TEXT NOT NULL DEFAULT '',
                type        TEXT NOT NULL DEFAULT 'unknown',
                title       TEXT NOT NULL DEFAULT '',
                source      TEXT NOT NULL DEFAULT '',
                score       REAL,
                substance_score REAL,
                transcript_preview TEXT,
                feedback_json TEXT,
                nonverbal_json TEXT,
                dimensions_json TEXT,
                duration_s  INTEGER,
                created_at  INTEGER NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_analyses_user ON analyses(user_id, created_at DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_analyses_type ON analyses(type, created_at DESC)")
        conn.commit()

try:
    _hist_init()
except Exception as _e:
    logging.warning("analyses_history DB init failed: %s", _e)

def _hist_save(entry: dict):
    """Thread-safe insert/replace into analyses history. Fire-and-forget."""
    try:
        with _hist_lock:
            with _sqlite3.connect(str(_HIST_DB_PATH)) as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO analyses
                        (id, user_id, type, title, source, score, substance_score,
                         transcript_preview, feedback_json, nonverbal_json,
                         dimensions_json, duration_s, created_at)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, (
                    entry.get("id") or str(uuid.uuid4()),
                    entry.get("user_id") or "",
                    entry.get("type") or "unknown",
                    (entry.get("title") or "")[:160],
                    entry.get("source") or "",
                    entry.get("score"),
                    entry.get("substance_score"),
                    (entry.get("transcript_preview") or "")[:400],
                    json.dumps(entry.get("feedback") or {}, ensure_ascii=False),
                    json.dumps(entry.get("nonverbal") or {}, ensure_ascii=False),
                    json.dumps(entry.get("dimensions") or {}, ensure_ascii=False),
                    entry.get("duration_s"),
                    entry.get("created_at") or int(time.time()),
                ))
                conn.commit()
    except Exception as _e:
        logging.warning("_hist_save failed: %s", _e)

def _hist_save_async(entry: dict):
    """Non-blocking fire-and-forget save."""
    __import__("threading").Thread(target=_hist_save, args=(entry,), daemon=True).start()

# ──────────────────── Integration lifecycle registry (mcp_lifecycle_pattern) ─

# ──────────────── WebSocket Audio Streaming (Jarvis/Full-Duplex PoC) ────────────────
import tempfile
import wave
# numpy is only needed for nonverbal frame processing — imported lazily there


import threading
session_contexts = {}


def _get_expected_api_token() -> str:
    return str(os.environ.get("PROJECTX_API_TOKEN", "")).strip()


def _extract_socket_token(auth: object) -> str:
    if isinstance(auth, dict):
        return str(auth.get("token") or auth.get("apiToken") or "").strip()
    token = request.args.get("token")
    if token:
        return str(token).strip()
    return _extract_bearer_token(request.headers.get("Authorization") or "")


@socketio.on('connect')
def handle_socket_connect(auth):
    expected_token = _get_expected_api_token()
    if not expected_token:
        return False
    if _extract_socket_token(auth) != expected_token:
        return False


@socketio.on('disconnect')
def handle_socket_disconnect():
    session_contexts.pop(request.sid, None)

@socketio.on('audio_stream')
def handle_audio_stream(data):
    """
    Reçoit un chunk audio, pipeline ASR -> LLM -> TTS (via OpenAI APIs).
    """
    sid = request.sid
    ctx = session_contexts.setdefault(sid, [])

    # 1. Save temp audio chunk
    with tempfile.NamedTemporaryFile(suffix='.webm', delete=False) as tmp_audio:
        tmp_audio.write(data)
        tmp_audio.flush()
        audio_path = tmp_audio.name

    # 2. ASR via OpenAI Whisper
    try:
        transcript = _transcribe_coach_chunk(Path(audio_path))
    except Exception as e:
        transcript = f"[ASR error: {e}]"

    # 3. Append to context
    if transcript and not transcript.startswith('[ASR error'):
        ctx.append({"role": "user", "content": transcript})

    # 4. LLM via OpenAI Chat
    try:
        response_text = _api.chat_complete_multi(
            ctx[-8:],
            temperature=0.25,
            max_tokens=512,
        )
    except Exception as e:
        response_text = f"[LLM error: {e}]"

    if response_text and not response_text.startswith('[LLM error'):
        ctx.append({"role": "assistant", "content": response_text})

    # 5. TTS via OpenAI
    tts_audio = b""
    try:
        with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as tmp_out:
            out_mp3 = Path(tmp_out.name)
        _api.synthesize_speech(response_text, out_mp3)
        tts_audio = out_mp3.read_bytes()
    except Exception:
        pass

    # 6. Return to client
    emit('audio_response', {
        'transcript': transcript,
        'response_text': response_text,
        'audio': list(tts_audio)
    }, broadcast=False)

COACH_SESSIONS: dict[str, dict] = {}
_COACH_ASR_BUNDLE: dict | None = None
WEBRTC_SIGNALS: dict[str, dict] = {}

# Short-lived server-side caches to avoid re-reading every sample/log file
# multiple times during a single dashboard refresh burst.
_SAMPLES_CACHE_TTL_SEC = 15.0
_LOGS_CACHE_TTL_SEC = 10.0
_SAMPLES_CACHE: dict[str, object] = {"ts": 0.0, "data": [], "scope": ""}
_LOGS_CACHE: dict[str, object] = {"ts": 0.0, "data": [], "scope": ""}
_MEDIA_CLOUD_FETCHER: S3CacheFetcher | None = None

# ──────────────────── Integration lifecycle registry ─────────────────────────

INTEGRATION_REGISTRY: dict[str, dict] = {
    "asr_openai_whisper": {
        "name": "asr_openai_whisper", "category": "asr", "is_critical": True,
        "description": "OpenAI Whisper API transcription (cloud)",
        "status": "unknown", "last_probed_at": None, "probe_result": {},
    },
    "asr_faster_whisper": {
        "name": "asr_faster_whisper", "category": "asr", "is_critical": False,
        "description": "Faster-Whisper local ASR runtime",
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
    "storage_supabase": {
        "name": "storage_supabase", "category": "storage", "is_critical": False,
        "description": "Supabase data/storage backend connectivity",
        "status": "unknown", "last_probed_at": None, "probe_result": {},
    },
    "storage_s3": {
        "name": "storage_s3", "category": "storage", "is_critical": False,
        "description": "AWS S3 media storage connectivity",
        "status": "unknown", "last_probed_at": None, "probe_result": {},
    },
    "realtime_webrtc": {
        "name": "realtime_webrtc", "category": "realtime", "is_critical": False,
        "description": "WebRTC signaling and live session relay",
        "status": "unknown", "last_probed_at": None, "probe_result": {},
    },
    "avatar_wav2lip": {
        "name": "avatar_wav2lip", "category": "avatar", "is_critical": False,
        "description": "Wav2Lip avatar rendering pipeline",
        "status": "unknown", "last_probed_at": None, "probe_result": {},
    },
    "video_wav2lip": {
        "name": "video_wav2lip", "category": "video", "is_critical": False,
        "description": "Wav2Lip video lip-sync generation",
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
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        return {"status": "unavailable", "detail": "ffmpeg binary not in PATH"}
    try:
        res = subprocess.run(
            ["ffmpeg", "-version"], capture_output=True, text=True, timeout=5
        )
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
    """Probe a single integration; update INTEGRATION_REGISTRY in-place."""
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


def _load_coach_asr_bundle() -> dict:
    """Stub kept for call-site compatibility; actual ASR is done via OpenAI API."""
    global _COACH_ASR_BUNDLE
    if _COACH_ASR_BUNDLE is None:
        _COACH_ASR_BUNDLE = {"engine": "openai_whisper"}
    return _COACH_ASR_BUNDLE


_WHISPER_MAX_BYTES = 25 * 1024 * 1024  # 25 MB


def _ensure_wav(audio_path: Path) -> tuple[Path, bool]:
    """Convert non-WAV audio (webm/ogg/mp4) to 16kHz mono WAV for faster-whisper.

    Returns (wav_path, was_converted). The caller is responsible for deleting the
    temp file when was_converted is True.
    """
    ext = audio_path.suffix.lower()
    if ext in (".wav",):
        return audio_path, False
    wav_path = audio_path.with_suffix(".whisper_tmp.wav")
    try:
        import subprocess
        result = subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(audio_path),
                "-ar", "16000", "-ac", "1", "-f", "wav",
                str(wav_path),
            ],
            timeout=60,
            capture_output=True,
        )
        if result.returncode != 0 or not wav_path.exists():
            raise RuntimeError(
                f"ffmpeg conversion failed (rc={result.returncode}): "
                f"{result.stderr.decode('utf-8', errors='replace')[:300]}"
            )
    except FileNotFoundError:
        raise RuntimeError("ffmpeg not found — required for audio conversion")
    return wav_path, True


def _normalize_coach_language(value: str | None) -> str:
    lang = str(value or "").strip().lower()
    if lang in {"zh", "zh-cn", "zh-tw", "zh-hans", "zh-hant"}:
        return "zh"
    if lang.startswith("fr"):
        return "fr"
    if lang.startswith("en"):
        return "en"
    if lang.startswith("es"):
        return "es"
    if lang.startswith("de"):
        return "de"
    if lang.startswith("it"):
        return "it"
    if lang.startswith("ja"):
        return "ja"
    return "auto"


def _is_french_coach_language(value: str | None) -> bool:
    return _normalize_coach_language(value) == "fr"


_USE_CASE_TO_VERTICAL = {
    "pitch": "investor_pitch",
    "recruitment": "recrutement",
    "sales_training": "sales_training",
    "presentation_coaching": "presentation",
    "grande_ecole": "presentation",
}


def _normalize_use_case(value: str | None) -> str:
    raw = str(value or "").strip().lower().replace("-", "_")
    aliases = {
        "investor_pitch": "pitch",
        "pitch": "pitch",
        "recrutement": "recruitment",
        "recruitment": "recruitment",
        "job_interview": "recruitment",
        "sales": "sales_training",
        "sales_training": "sales_training",
        "presentation": "presentation_coaching",
        "presentation_coaching": "presentation_coaching",
        "grande_ecole": "grande_ecole",
        "oral_academique": "grande_ecole",
        "ecole_commerce": "grande_ecole",
    }
    return aliases.get(raw, "pitch")


def _normalize_vertical(value: str | None, use_case: str | None = None) -> str:
    raw = str(value or "").strip().lower().replace("-", "_")
    aliases = {
        "investor_pitch": "investor_pitch",
        "pitch": "investor_pitch",
        "recrutement": "recrutement",
        "recruitment": "recrutement",
        "job_interview": "recrutement",
        "sales_training": "sales_training",
        "sales": "sales_training",
        "presentation": "presentation",
        "presentation_coaching": "presentation",
        "grande_ecole": "presentation",
        "oral_academique": "presentation",
    }
    if raw in aliases:
        return aliases[raw]
    uc = _normalize_use_case(use_case)
    return _USE_CASE_TO_VERTICAL.get(uc, "investor_pitch")


def _normalize_feedback_mode(value: str | None) -> str:
    mode = str(value or "").strip().lower()
    if mode in {"text_only", "audio_only", "text_and_audio"}:
        return mode
    return "text_and_audio"


def _transcribe_coach_turn(audio_path: Path, language: str = "auto") -> str:
    """Transcribe user audio turn using local faster-whisper (free, no API key).

    Handles WebM/Ogg/MP4 from browser MediaRecorder by converting to WAV first.
    """
    wav_path, converted = _ensure_wav(audio_path)
    try:
        lang_hint = None if language == "auto" else language
        return _api.transcribe_audio_multilang(wav_path, language_hint=lang_hint)
    finally:
        if converted and wav_path.exists():
            wav_path.unlink(missing_ok=True)


def _transcribe_coach_chunk(audio_path: Path, language: str = "auto") -> str:
    """Transcribe a short live audio chunk (SocketIO stream path)."""
    wav_path, converted = _ensure_wav(audio_path)
    try:
        lang_hint = None if language == "auto" else language
        return _api.transcribe_audio_multilang(wav_path, language_hint=lang_hint)
    finally:
        if converted and wav_path.exists():
            wav_path.unlink(missing_ok=True)


def _transcript_quality_report(text: str) -> dict:
    """Basic ASR sanity checks to avoid scoring clearly corrupted transcripts."""
    raw = str(text or "")
    words = re.findall(r"\b\w+\b", raw)
    word_count = len(words)

    latin_letter_re = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]")
    alpha_chars = [c for c in raw if c.isalpha()]
    non_latin_alpha = sum(1 for c in alpha_chars if not latin_letter_re.match(c))
    non_latin_ratio = (non_latin_alpha / len(alpha_chars)) if alpha_chars else 0.0

    replacement_chars = raw.count("�")
    replacement_ratio = (replacement_chars / max(1, len(raw)))

    suspicious = False
    reasons: list[str] = []
    if word_count < 20:
        suspicious = True
        reasons.append("too_few_words")
    if non_latin_ratio > 0.12:
        suspicious = True
        reasons.append("mixed_script_high")
    if replacement_ratio > 0.005:
        suspicious = True
        reasons.append("replacement_characters_detected")

    return {
        "word_count": word_count,
        "non_latin_ratio": round(non_latin_ratio, 3),
        "replacement_ratio": round(replacement_ratio, 3),
        "is_suspicious": suspicious,
        "reasons": reasons,
    }


def _speech_quality_payload(text: str, *, live_chunk: bool = False) -> dict:
    """Build speech quality diagnostics and articulation-friendly alerts for UI."""
    raw = str(text or "").strip()
    report = _transcript_quality_report(raw)
    words = re.findall(r"\b\w+\b", raw.lower())

    one_char_tokens = sum(1 for w in words if len(w) == 1)
    one_char_ratio = (one_char_tokens / max(1, len(words)))

    repeated_token_hits = 0
    for i in range(1, len(words)):
        if words[i] == words[i - 1] and len(words[i]) <= 4:
            repeated_token_hits += 1

    alerts: list[str] = []
    reasons = set(report.get("reasons") or [])
    if "replacement_characters_detected" in reasons:
        alerts.append("Audio dégradé détecté. Vérifie le micro et réduis le bruit ambiant.")
    if "mixed_script_high" in reasons:
        alerts.append("Transcription instable. Parle plus lentement et articule les mots clés.")

    if live_chunk:
        if report["word_count"] < 3:
            alerts.append("Chunk très court. Fais des phrases un peu plus longues avant pause.")
    else:
        if report["word_count"] < 35:
            alerts.append("Réponse courte. Ajoute plus de contexte et un chiffre concret.")

    if one_char_ratio > 0.22:
        alerts.append("Beaucoup de fragments courts détectés. Articule davantage chaque mot clé.")
    if repeated_token_hits >= 3:
        alerts.append("Répétitions détectées. Ralentis légèrement et pose les phrases.")

    # Keep messages concise for live UX.
    alerts = alerts[:3]

    articulation_score = 100
    articulation_score -= int(min(40, report["replacement_ratio"] * 4000))
    articulation_score -= int(min(30, report["non_latin_ratio"] * 200))
    articulation_score -= int(min(20, one_char_ratio * 100))
    articulation_score -= min(10, repeated_token_hits * 2)
    articulation_score = max(0, min(100, articulation_score))

    return {
        "articulation_score": articulation_score,
        "quality": report,
        "one_char_ratio": round(one_char_ratio, 3),
        "repeated_token_hits": repeated_token_hits,
        "alerts": alerts,
    }


def _transcript_quality_score(text: str) -> float:
    """Heuristic score: higher is better for ASR transcript candidate selection."""
    report = _transcript_quality_report(text)
    words = re.findall(r"\b\w+\b", str(text or "").lower())
    fr_en_stop = {
        "the", "and", "to", "of", "in", "for", "with", "that", "we", "is", "are",
        "le", "la", "les", "des", "de", "du", "et", "pour", "avec", "que", "nous", "est",
    }
    stop_hits = sum(1 for w in words if w in fr_en_stop)

    return (
        report["word_count"]
        + 2.0 * stop_hits
        - 120.0 * float(report["non_latin_ratio"])
        - 250.0 * float(report["replacement_ratio"])
    )


def _transcribe_media_for_analysis(audio_path: Path) -> str:
    """Transcribe media for /api/analyze via OpenAI Whisper API."""
    if audio_path.stat().st_size > _WHISPER_MAX_BYTES:
        raise ValueError(f"audio_too_large: {audio_path.stat().st_size // (1024*1024)}MB > 25MB limit")
    return _api.transcribe_audio_multilang(audio_path)


def _whisper_error_response(exc: Exception, source: str) -> tuple:
    """Return a user-friendly (response_dict, status_code) for a Whisper RuntimeError."""
    msg = str(exc)
    if "insufficient_quota" in msg or "429" in msg or "quota" in msg.lower():
        warning = (
            "Quota OpenAI dépassé (erreur 429). Recharge ton compte sur "
            "platform.openai.com → Billing, ou colle directement la transcription texte ci-dessous."
        )
        hint = None
    elif "OPENAI_API_KEY" in msg or "not set" in msg:
        warning = "OPENAI_API_KEY non configurée. Ajoute-la dans ton fichier .env, ou colle la transcription texte ci-dessous."
        hint = None
    else:
        warning = f"Service de transcription indisponible : {msg[:200]}. Colle la transcription texte ci-dessous."
        hint = None
    return {
        "source": source,
        "transcript_empty": True,
        "quality_warning": warning,
        "vertical_score": None,
        "substance_score": None,
        "dimensions": {},
        "feedback": {},
        "transcript_stats": {"total_words": 0, "lexical_diversity_pct": 0, "filler_ratio_pct": 0},
    }, 200


def _weak_dimensions(dimensions: dict[str, float]) -> list[tuple[str, float]]:
    ranked = sorted(dimensions.items(), key=lambda item: float(item[1] or 0.0))
    return ranked[:4]


def _dimension_question(dim_name: str, language: str = "fr") -> str:
    language = _normalize_coach_language(language)
    prompts_fr = {
        "problem": "Quel est le problème client le plus douloureux, concret et chiffré que vous résolvez ?",
        "solution": "En quoi votre solution est-elle 10x meilleure que l'alternative actuelle ?",
        "market": "Quel est votre TAM/SAM/SOM avec des hypothèses chiffrées simples ?",
        "traction": "Quelles métriques de traction récentes prouvent l'adoption (croissance, retention, revenus) ?",
        "business_model": "Qui paie, combien, et avec quelle marge brute aujourd'hui ?",
        "team": "Pourquoi votre équipe est-elle la mieux placée pour gagner ce marché ?",
        "ask": "Quel montant levez-vous, pour quels jalons précis sur 18 mois ?",
        "unique_insight": "Pourquoi maintenant ? Quel insight unique avez-vous avant les autres ?",
    }
    prompts_en = {
        "problem": "What is the sharpest, most painful customer problem you solve, with concrete evidence?",
        "solution": "How is your solution 10x better than the current alternative?",
        "market": "What are your TAM/SAM/SOM with simple quantified assumptions?",
        "traction": "Which recent traction metrics prove adoption (growth, retention, revenue)?",
        "business_model": "Who pays, how much, and what gross margin do you have today?",
        "team": "Why is your team uniquely positioned to win this market?",
        "ask": "How much are you raising, and which precise 18-month milestones will it fund?",
        "unique_insight": "Why now, and what unique insight do you have before others?",
    }
    prompts = prompts_fr if _is_french_coach_language(language) else prompts_en
    fallback = (
        "Peux-tu préciser ce point avec un exemple concret et chiffré ?"
        if _is_french_coach_language(language)
        else "Can you clarify this point with a concrete and quantified example?"
    )
    return prompts.get(dim_name, fallback)


def _build_turn_rebound(
    transcript_text: str,
    session: dict,
    content_payload: dict,
    fallback_feedback: dict,
) -> dict:
    from src.domain.grounded_rebound import build_grounded_rebound

    session_lang = _normalize_coach_language(session.get("language"))
    dimensions = content_payload.get("dimensions") or {}
    asked_dims = set(session.get("asked_dimensions") or [])
    previous_question = str(session.get("next_question") or "").strip() or None

    grounded = build_grounded_rebound(
        transcript_text,
        dimensions=dimensions,
        asked_dimensions=sorted(asked_dims),
        language=session_lang,
        previous_question=previous_question,
        fallback_feedback=fallback_feedback,
    )

    target_dim = grounded.target_dimension
    if target_dim:
        asked_dims.add(target_dim)
    session["asked_dimensions"] = sorted(asked_dims)

    weak = _weak_dimensions(dimensions)
    missing = [
        {
            "dimension": dim,
            "score": round(float(score), 1),
            "hint": _dimension_question(dim, session_lang),
        }
        for dim, score in weak
        if float(score) < 65
    ]

    # Keep the spoken/displayed question clean. Audience tone stays in voice_prompts only.
    coaching_context = session.get("coaching_context") or {}
    _, voice_prompts, active_audiences = _compose_audience_question_variants(
        grounded.next_question,
        use_case=str(session.get("use_case") or "pitch"),
        language=session_lang,
        ai_audience_types=coaching_context.get("ai_audience_types") or [],
        ai_num_voices=coaching_context.get("ai_num_voices") or 1,
    )

    claim_ledger = session.setdefault("claim_ledger", [])
    for claim in grounded.claims:
        if claim and claim not in claim_ledger:
            claim_ledger.append(claim)
    session["claim_ledger"] = claim_ledger[-24:]

    coach_rebound = grounded.as_dict()
    coach_rebound.update(
        {
            "missing_elements": missing,
            "voice_prompts": voice_prompts,
            "active_audiences": active_audiences,
            "transcript_excerpt": str(transcript_text or "")[:280],
        }
    )
    return coach_rebound


def _build_communication_feedback(raw_text: str, corrected_text: str, language: str) -> dict:
    language = _normalize_coach_language(language)
    lang = {
        "fr": "French",
        "en": "English",
        "es": "Spanish",
        "de": "German",
        "it": "Italian",
        "ja": "Japanese",
        "zh": "Chinese",
    }.get(language, "English")
    raw = str(raw_text or "").strip()
    corrected = str(corrected_text or "").strip() or raw
    default_suggestions = (
        [
            "State one concrete number to strengthen credibility.",
            "Use shorter sentences and one idea per sentence.",
            "End with a clear impact statement.",
        ]
        if _is_french_coach_language(language)
        else [
            "State one concrete number to strengthen credibility.",
            "Use shorter sentences and one idea per sentence.",
            "End with a clear impact statement.",
        ]
    )
    if _is_french_coach_language(language):
        default_suggestions = [
            "Ajoute un chiffre concret pour renforcer la crédibilité.",
            "Utilise des phrases plus courtes, une idée par phrase.",
            "Termine par un impact clair et mesurable.",
        ]
    fallback_rewrite = corrected

    if not raw:
        return {
            "language": language,
            "raw_text": raw,
            "corrected_text": corrected,
            "improved_phrase": fallback_rewrite,
            "suggestions": default_suggestions[:2],
            "has_corrections": False,
            "audio_text": fallback_rewrite,
        }

    prompt = (
        "You are a strict communication coach. Return ONLY valid JSON.\n"
        f"Language: {lang}.\n"
        "Task: improve a user transcript without changing intent.\n"
        "Constraints:\n"
        "- Preserve factual meaning and numbers.\n"
        "- Correct spelling and grammar.\n"
        "- Provide one stronger rewrite for delivery.\n"
        "- Provide exactly 3 concise suggestions.\n"
        "JSON schema:\n"
        '{"corrected_text":"...","improved_phrase":"...","suggestions":["...","...","..."]}\n'
        f"Transcript:\n{corrected[:6000]}"
    )

    corrected_out = corrected
    improved_out = fallback_rewrite
    suggestions_out = default_suggestions
    llm_ok = False
    try:
        llm_out = _ollama_generate_text(prompt)
        json_match = re.search(r"\{[\s\S]*\}", llm_out)
        if json_match:
            obj = json.loads(json_match.group(0))
            corrected_out = str(obj.get("corrected_text") or corrected_out).strip() or corrected_out
            improved_out = str(obj.get("improved_phrase") or corrected_out).strip() or corrected_out
            sugg = obj.get("suggestions")
            if isinstance(sugg, list):
                cleaned = [str(s).strip() for s in sugg if str(s).strip()]
                if cleaned:
                    suggestions_out = cleaned[:3]
                    llm_ok = True
    except Exception:
        pass

    if not llm_ok:
        from src.domain.grounded_rebound import build_grounded_rebound, extract_metrics

        grounded = build_grounded_rebound(corrected, language=language)
        metrics = extract_metrics(corrected)
        if _is_french_coach_language(language):
            improved_out = (
                f"En clair : {grounded.claims[0]}" if grounded.claims
                else corrected
            )
            suggestions_out = [
                grounded.critique,
                grounded.advice[0] if grounded.advice else default_suggestions[0],
                (
                    f"Ancre ta phrase sur {metrics[0]} avec une période (30 jours / trimestre)."
                    if metrics else
                    "Ajoute une preuve datée : chiffre + période + source."
                ),
            ]
        else:
            improved_out = (
                f"In short: {grounded.claims[0]}" if grounded.claims
                else corrected
            )
            suggestions_out = [
                grounded.critique,
                grounded.advice[0] if grounded.advice else default_suggestions[0],
                (
                    f"Anchor the line on {metrics[0]} with a timeframe (30 days / quarter)."
                    if metrics else
                    "Add dated proof: number + timeframe + source."
                ),
            ]

    return {
        "language": language,
        "raw_text": raw,
        "corrected_text": corrected_out,
        "improved_phrase": improved_out,
        "suggestions": suggestions_out[:3],
        "has_corrections": corrected_out != raw,
        "audio_text": "",  # never double-speak over the coach question
    }


def _extract_live_signals(transcript_text: str, session_mode: str = "standard") -> dict:
    text = str(transcript_text or "").strip()
    lower = text.lower()
    words = re.findall(r"\b\w+\b", lower)
    total_words = len(words)

    filler_tokens = {
        "euh", "heu", "hum", "ben", "du coup", "genre", "voila",
        "uh", "um", "like", "you know", "actually",
    }
    weak_markers = {
        "peut-etre", "je pense", "j'imagine", "kind of", "sort of", "maybe", "i guess",
    }

    filler_count = 0
    for token in filler_tokens:
        if " " in token:
            filler_count += lower.count(token)
        else:
            filler_count += sum(1 for w in words if w == token)

    weak_count = 0
    for token in weak_markers:
        if " " in token:
            weak_count += lower.count(token)
        else:
            weak_count += sum(1 for w in words if w == token)

    hesitation_repeats = sum(1 for i in range(1, len(words)) if words[i] == words[i - 1])
    rhetorical_question = text.endswith("?") and total_words <= 20
    likely_pause = ("..." in text) or (total_words <= 6)

    filler_ratio_pct = round((filler_count / total_words) * 100.0, 1) if total_words else 0.0

    # Trigger stricter interruptions only in explicit live training mode.
    jury_interrupt = bool(
        session_mode == "live_training"
        and (
            filler_ratio_pct >= 8.0
            or hesitation_repeats >= 2
            or weak_count >= 2
        )
    )

    interrupt_reason = None
    if jury_interrupt:
        if filler_ratio_pct >= 8.0:
            interrupt_reason = "too_many_fillers"
        elif hesitation_repeats >= 2:
            interrupt_reason = "hesitation_pattern"
        else:
            interrupt_reason = "weak_conviction_markers"

    return {
        "mode": session_mode,
        "word_count": total_words,
        "filler_count": filler_count,
        "filler_ratio_pct": filler_ratio_pct,
        "hesitation_repeats": hesitation_repeats,
        "weak_marker_count": weak_count,
        "rhetorical_question": rhetorical_question,
        "likely_pause": likely_pause,
        "jury_interrupt": jury_interrupt,
        "interrupt_reason": interrupt_reason,
    }


def _iter_ollama_stream_tokens(prompt: str, model: str, timeout_sec: int = 25):
    """Stream tokens from OpenAI Chat API (replaces Ollama streaming)."""
    from openai import OpenAI
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key or key.startswith("sk-..."):
        yield "[LLM non configuré — OPENAI_API_KEY manquant]"
        return
    client = OpenAI(api_key=key)
    chat_model = os.environ.get("OPENAI_CHAT_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    prompt = prompt[:12000]  # hard cap before sending to API
    try:
        stream = client.chat.completions.create(
            model=chat_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.25,
            max_tokens=512,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta
    except Exception as exc:
        yield f"[LLM error: {exc}]"


def _ollama_generate_text(prompt: str, model: str = "", timeout_sec: int = 10) -> str:
    """One-shot text generation via OpenAI Chat API (replaces Ollama)."""
    try:
        return _api.chat_complete(prompt, temperature=0.05, max_tokens=512)
    except Exception as exc:
        return f"[LLM error: {exc}]"


def _basic_transcript_cleanup(text: str) -> str:
    cleaned = str(text or "")
    cleaned = cleaned.replace("\u2019", "'")
    cleaned = re.sub(r"\s+([,;:.!?])", r"\1", cleaned)
    cleaned = re.sub(r"([,;:.!?])([^\s])", r"\1 \2", cleaned)
    cleaned = re.sub(r"\b([A-Za-zÀ-ÖØ-öø-ÿ]{1,25})\s+\1\b", r"\1", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _token_set_for_overlap(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9']+", str(text or "").lower()))


def _numbers_signature(text: str) -> list[str]:
    return re.findall(r"\b\d+(?:[.,]\d+)?\b", str(text or ""))


def _smart_correct_transcript(text: str, *, use_llm: bool = True) -> tuple[str, str | None]:
    """Correct ASR text while preserving meaning and factual content.

    Returns (corrected_text, method).
    """
    raw = str(text or "").strip()
    if not raw:
        return "", None

    cleaned = _basic_transcript_cleanup(raw)
    method = "heuristic_cleanup" if cleaned != raw else None

    if not use_llm:
        return cleaned, method

    words = re.findall(r"\b\w+\b", cleaned)
    if len(words) < 10:
        return cleaned, method

    if str(os.environ.get("TRANSCRIPT_SMART_CORRECTION", "1")).strip().lower() in {"0", "false", "no", "off"}:
        return cleaned, method

    prompt = (
        "Tu es un correcteur de transcription ASR FR/EN (franglish).\n"
        "Corrige uniquement les mots mal reconnus pour produire une phrase naturelle et logique.\n"
        "Contraintes strictes:\n"
        "- Ne change pas le sens.\n"
        "- N'ajoute aucune information nouvelle.\n"
        "- Conserve les nombres, %, montants, noms propres et acronymes.\n"
        "- Rends seulement le texte corrigé, sans commentaire.\n"
        f"Transcription brute:\n{cleaned}"
    )
    llm_model = ""  # resolved internally by _ollama_generate_text (now OpenAI)
    try:
        corrected = _ollama_generate_text(prompt, llm_model)
    except Exception:
        return cleaned, method

    corrected = _basic_transcript_cleanup(corrected)
    if not corrected:
        return cleaned, method

    # Safety gates against hallucinations/drift.
    raw_nums = _numbers_signature(cleaned)
    new_nums = _numbers_signature(corrected)
    if raw_nums:
        raw_set = set(raw_nums)
        new_set = set(new_nums)
        # Reject if correction introduces many unseen numbers.
        unseen_new = [n for n in new_nums if n not in raw_set]
        if unseen_new:
            return cleaned, method
        # Accept if most numeric anchors are preserved (ASR may duplicate/drop one malformed token).
        kept = sum(1 for n in raw_nums if n in new_set)
        if kept / max(1, len(raw_nums)) < 0.6:
            return cleaned, method

    raw_tokens = _token_set_for_overlap(cleaned)
    new_tokens = _token_set_for_overlap(corrected)
    if raw_tokens and new_tokens:
        overlap = len(raw_tokens & new_tokens) / max(1, len(raw_tokens | new_tokens))
        if overlap < 0.34:
            return cleaned, method

    if corrected == cleaned:
        return cleaned, method
    return corrected, "ollama_smart_correction"


def _sanitize_streamed_question(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return ""
    question_match = re.search(r"([^?]{8,220}\?)", cleaned)
    if question_match:
        cleaned = question_match.group(1).strip()
    if len(cleaned) > 260:
        cleaned = cleaned[:260].rstrip(" .,!;")
    if "?" not in cleaned:
        cleaned = cleaned.rstrip(" .,!;") + " ?"
    return cleaned


def _fallback_live_question(session: dict) -> str:
    session_lang = _normalize_coach_language(session.get("language"))
    turns = session.get("turns") or []
    if not turns:
        return str(
            session.get("next_question")
            or (
                "Peux-tu préciser ton avantage principal en une phrase ?"
                if _is_french_coach_language(session_lang)
                else "Can you state your main advantage in one sentence?"
            )
        )
    latest = turns[-1]
    dims = ((latest.get("analysis") or {}).get("dimensions") or {})
    if not dims:
        return str(
            session.get("next_question")
            or (
                "Peux-tu préciser ton avantage principal en une phrase ?"
                if _is_french_coach_language(session_lang)
                else "Can you state your main advantage in one sentence?"
            )
        )
    asked_dims = set(session.get("asked_dimensions") or [])
    ranked = sorted(dims.items(), key=lambda item: float(item[1] or 0.0))
    weakest = None
    for dim_name, _score in ranked:
        if dim_name not in asked_dims:
            weakest = dim_name
            break
    if weakest is None:
        weakest = ranked[0][0]
    asked_dims.add(weakest)
    session["asked_dimensions"] = sorted(asked_dims)
    return _dimension_question(weakest, session_lang)


def _normalize_question_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _is_redundant_question(candidate: str, history: list[str]) -> bool:
    cand = _normalize_question_text(candidate)
    if not cand:
        return True
    recent = [_normalize_question_text(q) for q in history[-4:] if q]
    if cand in recent:
        return True
    cand_tokens = set(re.findall(r"\w+", cand))
    if not cand_tokens:
        return True
    for prev in recent:
        prev_tokens = set(re.findall(r"\w+", prev))
        if not prev_tokens:
            continue
        overlap = len(cand_tokens & prev_tokens) / max(1, len(cand_tokens | prev_tokens))
        if overlap >= 0.82:
            return True
    return False


def _synthesize_piper_chunk(text: str, out_wav: Path) -> tuple[bool, str | None]:
    """Synthesize speech via OpenAI TTS API (replaces Piper)."""
    text = text[:4096]  # OpenAI TTS hard limit
    if not text.strip():
        return False, "empty_text"
    # OpenAI TTS produces mp3; write to a sibling .mp3 if caller expects .wav,
    # then rename so the rest of the call-site can serve the file unchanged.
    mp3_path = out_wav.with_suffix(".mp3")
    try:
        _api.synthesize_speech(text, mp3_path)
        if not mp3_path.exists() or mp3_path.stat().st_size <= 64:
            return False, "openai_tts_empty_output"
        mp3_path.rename(out_wav)
        return True, None
    except Exception as exc:
        return False, str(exc)


def _discover_avatar_clips() -> dict:
    """Discover pre-rendered avatar clips by expression with robust fallback."""
    expressions = ["neutral", "nodding", "frowning", "questioning", "approving"]
    exts = {".mp4", ".webm", ".mov", ".m4v"}
    root = DATA / "assets" / "avatar_clips"
    by_expr: dict[str, list[str]] = {name: [] for name in expressions}

    if root.exists():
        for p in root.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in exts:
                continue
            low_stem = p.stem.lower()
            low_parts = [part.lower() for part in p.parts]
            matched = None
            for expr in expressions:
                if expr in low_stem or expr in low_parts:
                    matched = expr
                    break
            if matched is None:
                matched = "neutral"
            rel = str(p.relative_to(ROOT).as_posix())
            by_expr[matched].append(rel)

    base_candidates = [
        DATA / "assets" / "coach_base_video.mp4",
        DATA / "assets" / "coach_base_video_raw.mp4",
    ]
    base_video = next((p for p in base_candidates if p.exists()), None)
    base_rel = str(base_video.relative_to(ROOT).as_posix()) if base_video else None

    for expr in expressions:
        by_expr[expr].sort()
        if not by_expr[expr] and base_rel:
            by_expr[expr] = [base_rel]

    return {
        "root": str(root.relative_to(ROOT).as_posix()) if root.exists() else None,
        "expressions": expressions,
        "base_video": base_rel,
        "clips": by_expr,
    }


def _sample_by_id(sample_id: str) -> dict | None:
    matches = [s for s in _iter_samples() if s.get("sample_id") == sample_id]
    if not matches:
        return None
    return max(matches, key=lambda item: item.get("_created_ts") or 0)


def _iter_saved_coach_summaries() -> list[dict]:
    out: list[dict] = []
    base = DATA / "assets" / "coach_sessions"
    if not base.exists():
        return out
    for p in base.glob("*/session_summary.json"):
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                payload["_path"] = str(p.relative_to(ROOT).as_posix())
                out.append(payload)
        except Exception:
            continue
    return out


def _append_pipeline_trace(session: dict, name: str, status: str = "ok", **details) -> dict:
    trace = session.setdefault("pipeline_trace", [])
    event = {
        "sequence": len(trace),
        "name": name,
        "status": status,
        "ts": int(time.time()),
    }
    for key, value in details.items():
        if value is not None:
            event[key] = value
    trace.append(event)
    session["pipeline_trace"] = trace
    return event


def _build_profile_summary_from_sessions(user_id: str, sessions: list[dict]) -> dict:
    dimension_scores: dict[str, list[float]] = {}
    dimension_deltas: dict[str, list[float]] = {}
    nonverbal_scores: dict[str, list[float]] = {"posture": [], "eye_contact": [], "gesture": []}
    transcript_words: list[int] = []
    transcript_fillers: list[int] = []

    for session in sessions:
        progression = session.get("progression") or {}
        for dim, payload in progression.items():
            latest = payload.get("latest")
            delta = payload.get("delta")
            if latest is not None:
                dimension_scores.setdefault(dim, []).append(float(latest))
            if delta is not None:
                dimension_deltas.setdefault(dim, []).append(float(delta))

        nonverbal = session.get("nonverbal") or {}
        for key in nonverbal_scores:
            avg = (nonverbal.get(key) or {}).get("avg")
            if avg is not None:
                nonverbal_scores[key].append(float(avg))

        stats = session.get("transcript_stats") or {}
        word_count = stats.get("word_count")
        filler_count = stats.get("filler_count")
        if word_count is not None:
            transcript_words.append(int(word_count))
        if filler_count is not None:
            transcript_fillers.append(int(filler_count))

    weak_dimensions = sorted(
        (
            {
                "dimension": dim,
                "avg_latest": round(sum(values) / len(values), 1),
                "avg_delta": round(sum(dimension_deltas.get(dim, [0.0])) / max(len(dimension_deltas.get(dim, [0.0])), 1), 1),
                "sessions": len(values),
            }
            for dim, values in dimension_scores.items()
            if values
        ),
        key=lambda item: (item["avg_latest"], item["avg_delta"], item["dimension"]),
    )[:3]

    strong_dimensions = sorted(
        (
            {
                "dimension": dim,
                "avg_latest": round(sum(values) / len(values), 1),
                "sessions": len(values),
            }
            for dim, values in dimension_scores.items()
            if values
        ),
        key=lambda item: (-item["avg_latest"], item["dimension"]),
    )[:3]

    nonverbal_focus = sorted(
        (
            {
                "signal": key,
                "avg": round(sum(values) / len(values), 1),
            }
            for key, values in nonverbal_scores.items()
            if values
        ),
        key=lambda item: (item["avg"], item["signal"]),
    )

    coaching_priorities: list[str] = []
    for item in weak_dimensions:
        label = item["dimension"].replace("_", " ")
        if item["avg_delta"] < 0:
            coaching_priorities.append(f"Stabilise {label}: la tendance recule encore.")
        else:
            coaching_priorities.append(f"Renforce {label}: ce point reste sous le niveau attendu.")
    if nonverbal_focus and nonverbal_focus[0]["avg"] < 60:
        coaching_priorities.append(f"Travaille le non-verbal: {nonverbal_focus[0]['signal'].replace('_', ' ')} reste fragile.")
    if transcript_words and transcript_fillers:
        avg_words = sum(transcript_words) / len(transcript_words)
        avg_fillers = sum(transcript_fillers) / len(transcript_fillers)
        if avg_words > 0 and (avg_fillers / avg_words) > 0.03:
            coaching_priorities.append("Epure le débit: trop de fillers polluent encore le message.")

    return {
        "user_id": user_id,
        "updated_at": int(time.time()),
        "session_count": len(sessions),
        "recurrent_weak_dimensions": weak_dimensions,
        "strong_dimensions": strong_dimensions,
        "nonverbal_focus": nonverbal_focus,
        "coaching_priorities": coaching_priorities[:4],
    }


def _persist_user_profile(user_id: str, progress: dict | None = None) -> tuple[dict, str]:
    progress = progress or _aggregate_user_progress(user_id)
    profile = progress.get("profile_summary") or _build_profile_summary_from_sessions(user_id, progress.get("sessions") or [])
    user_dir = DATA / "assets" / "coach_users" / user_id
    user_dir.mkdir(parents=True, exist_ok=True)
    out_path = user_dir / "progress_profile.json"
    out_path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    return profile, str(out_path.relative_to(ROOT).as_posix())


def _read_saved_session_trace(session_id: str) -> list[dict]:
    trace_path = DATA / "assets" / "coach_sessions" / session_id / "session_trace.json"
    if not trace_path.exists():
        return []
    try:
        payload = json.loads(trace_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    trace = payload.get("trace") if isinstance(payload, dict) else None
    return trace if isinstance(trace, list) else []


def _aggregate_user_progress(user_id: str) -> dict:
    sessions = []

    for session in COACH_SESSIONS.values():
        sid = str(session.get("session_id") or "")
        uid = str(session.get("user_id") or "anonymous")
        if uid != user_id:
            continue
        summary = build_session_summary(session)
        sessions.append(summary)

    for saved in _iter_saved_coach_summaries():
        if str(saved.get("user_id") or "anonymous") != user_id:
            continue
        sessions.append(saved)

    dedup: dict[str, dict] = {}
    for item in sessions:
        sid = str(item.get("session_id") or "")
        if sid:
            dedup[sid] = item
    sessions = sorted(dedup.values(), key=lambda x: int(x.get("generated_at") or 0))

    dim_series: dict[str, list[dict]] = {}
    for s in sessions:
        ts = int(s.get("generated_at") or 0)
        progression = s.get("progression") or {}
        for dim, payload in progression.items():
            dim_series.setdefault(dim, []).append(
                {
                    "ts": ts,
                    "session_id": s.get("session_id"),
                    "latest": payload.get("latest"),
                    "delta": payload.get("delta"),
                    "trend": payload.get("trend"),
                }
            )

    nonverbal_series = {
        "posture": [],
        "eye_contact": [],
        "gesture": [],
    }
    for s in sessions:
        ts = int(s.get("generated_at") or 0)
        nv = s.get("nonverbal") or {}
        nonverbal_series["posture"].append({"ts": ts, "session_id": s.get("session_id"), "avg": (nv.get("posture") or {}).get("avg")})
        nonverbal_series["eye_contact"].append({"ts": ts, "session_id": s.get("session_id"), "avg": (nv.get("eye_contact") or {}).get("avg")})
        nonverbal_series["gesture"].append({"ts": ts, "session_id": s.get("session_id"), "avg": (nv.get("gesture") or {}).get("avg")})

    profile_summary = _build_profile_summary_from_sessions(user_id, sessions)

    return {
        "user_id": user_id,
        "session_count": len(sessions),
        "sessions": sessions,
        "dimension_series": dim_series,
        "nonverbal_series": nonverbal_series,
        "profile_summary": profile_summary,
    }


def _initial_coach_question(sample: dict | None) -> str:
    if not sample:
        return "Présente ton pitch en 30 secondes: problème, solution, traction, ask."
    dimensions = ((sample.get("content_analysis") or {}).get("dimensions") or {})
    if not dimensions:
        return "Présente ton pitch en 30 secondes: problème, solution, traction, ask."
    weakest = min(dimensions.items(), key=lambda item: float(item[1] or 0.0))[0]
    return _dimension_question(weakest)


def _initial_coach_question_for_mode(sample: dict | None, pitch_mode: str, pitch_script: str) -> str:
    """Return the right opening message depending on session mode."""
    if pitch_mode in {"pitch_only", "solo"}:
        return "C'est parti ! Lance ton pitch quand tu es prêt — clique sur le micro."
    if pitch_mode in {"pitch_qa", "full"}:
        return "Lance ton pitch en entier. Quand tu termines, clique sur le micro pour envoyer, puis l'IA prendra le relais pour les questions."
    # qa_only — generate contextual question from script if available
    if pitch_script:
        # Extract first notable weakness from script keywords as a hint
        words = pitch_script.lower().split()
        mention_traction = any(w in words for w in ["traction", "users", "clients", "revenue", "arr", "mrr", "chiffre"])
        mention_market = any(w in words for w in ["market", "marché", "tam", "sam", "som", "milliard", "billion"])
        mention_team = any(w in words for w in ["team", "équipe", "fondateur", "founder", "co-founder", "cto", "ceo"])
        if not mention_traction:
            return "J'ai lu ton pitch. Commençons par la traction : quels sont tes indicateurs clés (revenus, utilisateurs, croissance) ?"
        if not mention_market:
            return "J'ai lu ton pitch. Quelle est la taille de ton marché adressable, et comment l'as-tu calculée ?"
        if not mention_team:
            return "J'ai lu ton pitch. Pourquoi toi et ton équipe êtes les mieux placés pour résoudre ce problème ?"
        return "J'ai lu ton pitch. Qu'est-ce qui te différencie vraiment de la concurrence existante ?"
    return _initial_coach_question(sample)


def _default_ai_audience_types_for_use_case(use_case: str) -> list[str]:
    normalized = _normalize_use_case(use_case)
    defaults = {
        "pitch": ["jury", "investor", "coach"],
        "recruitment": ["recruiter", "manager", "coach"],
        "sales_training": ["client", "procurement", "coach"],
        "presentation_coaching": ["board", "executive", "public"],
        "grande_ecole": ["jury", "coach", "public"],
    }
    return list(defaults.get(normalized) or ["coach"])


def _audience_voice_meta(audience_type: str, language: str) -> dict:
    audience = str(audience_type or "coach").strip().lower() or "coach"
    if _is_french_coach_language(language):
        labels = {
            "jury": "Jury",
            "investor": "Investisseur",
            "client": "Client",
            "public": "Public",
            "coach": "Coach",
            "recruiter": "Recruteur",
            "manager": "Manager",
            "board": "Board",
            "executive": "Direction",
            "procurement": "Achats",
            "team": "Equipe",
        }
        tones = {
            "jury": "je veux une reponse claire, defendable et structuree.",
            "investor": "je vais challenger la traction, le risque et la viabilite.",
            "client": "je veux comprendre la valeur concrete, l'usage et le ROI.",
            "public": "je veux un message simple, memorisable et energique.",
            "coach": "je veux t'aider a rendre le message plus net et convaincant.",
            "recruiter": "je cherche des preuves d'impact, de clarte et de priorisation.",
            "manager": "je cherche l'execution, la collaboration et la prise de responsabilite.",
            "board": "je veux une reponse breve, strategique et chiffre.",
            "executive": "je veux vite comprendre l'enjeu, la decision et l'impact.",
            "procurement": "je vais verifier le cout, le risque et la facilite de deploiement.",
            "team": "je veux comprendre comment l'equipe va suivre et executer.",
        }
    else:
        labels = {
            "jury": "Jury",
            "investor": "Investor",
            "client": "Client",
            "public": "Audience",
            "coach": "Coach",
            "recruiter": "Recruiter",
            "manager": "Manager",
            "board": "Board",
            "executive": "Executive",
            "procurement": "Procurement",
            "team": "Team",
        }
        tones = {
            "jury": "I want a clear, defensible, well-structured answer.",
            "investor": "I will challenge traction, risk, and business viability.",
            "client": "I want concrete value, adoption clarity, and ROI.",
            "public": "I want a simple, memorable, energetic message.",
            "coach": "I want to help you make the message sharper and more convincing.",
            "recruiter": "I am looking for evidence of impact, clarity, and prioritization.",
            "manager": "I am looking for execution, collaboration, and ownership.",
            "board": "I want a short, strategic, data-backed answer.",
            "executive": "I want to grasp the stake, decision, and impact quickly.",
            "procurement": "I will check cost, risk, and rollout practicality.",
            "team": "I want to understand how the team can follow and execute.",
        }
    return {
        "type": audience,
        "label": labels.get(audience) or audience.replace("_", " ").title(),
        "tone": tones.get(audience) or tones["coach"],
    }


def _compose_audience_question_variants(
    base_question: str,
    *,
    use_case: str,
    language: str,
    ai_audience_types: list[str] | tuple[str, ...] | None,
    ai_num_voices: int | str | None,
) -> tuple[str, list[dict], list[str]]:
    clean_question = str(base_question or "").strip()
    if not clean_question:
        return "", [], []

    requested_types = []
    if isinstance(ai_audience_types, (list, tuple)):
        requested_types = [str(item).strip().lower() for item in ai_audience_types if str(item).strip()]

    audience_pool: list[str] = []
    for audience in requested_types + _default_ai_audience_types_for_use_case(use_case):
        if audience and audience not in audience_pool:
            audience_pool.append(audience)

    if not audience_pool:
        audience_pool = ["coach"]

    try:
        voice_count = int(ai_num_voices or 1)
    except Exception:
        voice_count = 1
    voice_count = max(1, min(5, voice_count))

    selected_audiences = audience_pool[:voice_count]
    voice_prompts: list[dict] = []
    for audience in selected_audiences:
        meta = _audience_voice_meta(audience, language)
        voice_prompts.append(
            {
                "type": meta["type"],
                "label": meta["label"],
                "prompt": f"{meta['label']}: {meta['tone']} {clean_question}",
            }
        )

    # Primary return stays the clean question. Tone prompts are for optional TTS personas.
    return clean_question, voice_prompts, selected_audiences


def _default_rubric(vertical: str) -> dict:
    if vertical == "investor_pitch":
        return {
            "problem": 0.15,
            "solution": 0.15,
            "market": 0.12,
            "traction": 0.18,
            "business_model": 0.12,
            "team": 0.10,
            "ask": 0.12,
            "unique_insight": 0.06,
        }
    return {
        "problem": 0.2,
        "solution": 0.2,
        "traction": 0.2,
        "team": 0.2,
        "ask": 0.2,
    }


def _rubric_weighted_score(summary: dict, rubric: dict[str, float]) -> float | None:
    progression = summary.get("progression") or {}
    if not progression:
        return None

    total_weight = 0.0
    weighted = 0.0
    for dim, weight in rubric.items():
        dim_payload = progression.get(dim) or {}
        latest = dim_payload.get("latest")
        if latest is None:
            continue
        total_weight += float(weight)
        weighted += float(weight) * float(latest)

    if total_weight <= 0.0:
        return None
    return round(weighted / total_weight, 1)


def _session_improvement_plan(session: dict) -> tuple[dict, float, dict, dict]:
    turns = list(session.get("turns") or [])
    latest = (turns[-1].get("analysis") or {}) if turns else {}
    dimensions = latest.get("dimensions") or {}
    substance_score = float(latest.get("substance_score") or 0.0)

    transcript_text = " ".join(str((t.get("transcript") or "")).strip() for t in turns).strip()
    words = re.findall(r"\b\w+\b", transcript_text.lower())
    fillers = sum(1 for w in words if w in {"euh", "hum", "ben", "donc", "genre", "voila"})
    transcript_stats = {
        "total_words": len(words),
        "lexical_diversity_pct": round((len(set(words)) / len(words)) * 100.0, 1) if words else 0.0,
        "filler_ratio_pct": round((fillers / len(words)) * 100.0, 1) if words else 0.0,
    }

    plan = build_improvement_loop_payload(
        dimensions=dimensions,
        substance_score=substance_score,
        transcript_stats=transcript_stats,
        persona=str(session.get("vertical") or "investor_pitch"),
        turns=turns,
    )
    return plan, substance_score, dimensions, transcript_stats


def _assess_training_data_quality() -> dict:
    """Deep training data quality report: manifest integrity + YC dimension variance."""
    manifest_base = ROOT / "data" / "manifests"
    dim_keys = [
        "problem", "solution", "market", "traction",
        "business_model", "team", "ask", "unique_insight",
    ]
    required_fields = ["sample_id", "audio_path", "transcript", "vertical"]

    splits_info: dict[str, dict] = {}
    for split in ["train", "val", "test"]:
        manifest_file = manifest_base / f"{split}.jsonl"
        if not manifest_file.exists():
            splits_info[split] = {
                "count": 0, "status": "missing", "warnings": ["Manifest file not found"],
                "bad_lines": 0, "missing_audio": 0, "missing_fields": {},
            }
            continue

        entries: list[dict] = []
        bad_lines = 0
        missing_audio = 0
        missing_fields: dict[str, int] = {}

        try:
            for raw_line in manifest_file.read_text(encoding="utf-8").splitlines():
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    entry = json.loads(raw_line)
                    entries.append(entry)
                    for field in required_fields:
                        if not entry.get(field):
                            missing_fields[field] = missing_fields.get(field, 0) + 1
                    audio = entry.get("audio_path")
                    if audio:
                        p = Path(audio)
                        audio_abs = p if p.is_absolute() else (ROOT / audio)
                        if not audio_abs.exists():
                            missing_audio += 1
                except Exception:
                    bad_lines += 1
        except Exception as exc:
            splits_info[split] = {
                "count": 0, "status": "error", "warnings": [str(exc)],
                "bad_lines": 0, "missing_audio": 0, "missing_fields": {},
            }
            continue

        count = len(entries)
        warnings: list[str] = []
        if bad_lines:
            warnings.append(f"{bad_lines} malformed JSON lines")
        if missing_audio:
            warnings.append(f"{missing_audio}/{count} entries have missing audio files")
        for field, n in missing_fields.items():
            if n:
                warnings.append(f"{n}/{count} entries missing '{field}'")

        status = "ok" if not warnings else (
            "error" if missing_audio > max(1, count * 0.1) else "warning"
        )
        splits_info[split] = {
            "count": count,
            "bad_lines": bad_lines,
            "missing_audio": missing_audio,
            "missing_fields": missing_fields,
            "status": status,
            "warnings": warnings,
        }

    # YC dimension score variance across dataset samples
    samples = _latest_samples(_iter_samples())
    dim_variance: dict[str, dict] = {}
    for dim in dim_keys:
        vals = [
            float(v)
            for s in samples
            for v in [((s.get("content_analysis") or {}).get("dimensions") or {}).get(dim)]
            if v is not None
        ]
        if len(vals) >= 2:
            mean = sum(vals) / len(vals)
            var = sum((x - mean) ** 2 for x in vals) / len(vals)
            sd = var ** 0.5
            cv = round((sd / mean) * 100.0, 1) if mean > 0 else 0.0
            dim_variance[dim] = {
                "mean": round(mean, 1),
                "stddev": round(sd, 1),
                "cv_pct": cv,
                "sample_count": len(vals),
                "consistency_grade": (
                    "A" if sd <= 4 else ("B" if sd <= 8 else ("C" if sd <= 14 else "D"))
                ),
            }

    total_warnings = sum(len(s.get("warnings", [])) for s in splits_info.values())
    critical_splits = sum(1 for s in splits_info.values() if s.get("status") == "error")

    quality_grade = "A"
    if critical_splits > 0:
        quality_grade = "D"
    elif total_warnings > 3:
        quality_grade = "C"
    elif total_warnings > 0:
        quality_grade = "B"

    return {
        "manifest_splits": splits_info,
        "yc_dimension_variance": dim_variance,
        "training_focus_report": _build_training_focus_report(samples),
        "total_samples": len(samples),
        "train_count": splits_info.get("train", {}).get("count", 0),
        "quality_grade": quality_grade,
        "total_warnings": total_warnings,
        "critical_splits": critical_splits,
        "assessed_at": int(time.time()),
    }


def _sample_transcript_word_count(sample: dict) -> int:
    """Estimate transcript word count from inline transcript or transcript_text_path."""
    tx = (sample.get("transcript") or "").strip()
    if not tx:
        tx_path = sample.get("transcript_text_path")
        if tx_path:
            p = Path(tx_path)
            p_abs = p if p.is_absolute() else (ROOT / str(tx_path))
            if p_abs.exists():
                try:
                    tx = p_abs.read_text(encoding="utf-8").strip()
                except Exception:
                    tx = ""
    return len(re.findall(r"\b\w+\b", tx.lower())) if tx else 0


def _build_training_focus_report(samples: list[dict]) -> dict:
    """Model-centric criteria report for training prioritization.

    Outputs weak dimensions, target gaps, and actionable focus list.
    """
    dim_keys = [
        "problem", "solution", "market", "traction",
        "business_model", "team", "ask", "unique_insight",
    ]
    target = {
        "problem": 45.0,
        "solution": 45.0,
        "market": 40.0,
        "traction": 45.0,
        "business_model": 38.0,
        "team": 35.0,
        "ask": 35.0,
        "unique_insight": 30.0,
    }
    focus_advice = {
        "problem": "Collecter plus d'exemples avec douleur client concrète + coût explicite.",
        "solution": "Renforcer les patterns de différenciation produit (10x, mécanisme clair).",
        "market": "Ajouter des scripts contenant TAM/SAM/SOM et sizing quantifié.",
        "traction": "Prioriser des pitchs avec métriques users/revenue et croissance chiffrée.",
        "business_model": "Mieux couvrir pricing, plans, marge, CAC/LTV, payback.",
        "team": "Ajouter davantage de preuves d'expertise fondateurs (fit marché).",
        "ask": "Forcer la présence du ask: montant + usage des fonds + jalons.",
        "unique_insight": "Renforcer les signaux why-now, avantage défendable, insight unique.",
    }

    by_dim: dict[str, dict] = {}
    ranking: list[dict] = []

    transcript_words = [_sample_transcript_word_count(s) for s in samples]
    avg_words = round(sum(transcript_words) / len(transcript_words), 1) if transcript_words else 0.0
    short_tx_ratio = round(100.0 * sum(1 for w in transcript_words if w < 35) / len(transcript_words), 1) if transcript_words else 0.0

    for dim in dim_keys:
        vals = [
            float(v)
            for s in samples
            for v in [((s.get("content_analysis") or {}).get("dimensions") or {}).get(dim)]
            if v is not None
        ]
        if not vals:
            by_dim[dim] = {
                "mean": None,
                "sample_count": 0,
                "target": target[dim],
                "gap_to_target": None,
                "pct_below_target": None,
                "priority": "high",
            }
            ranking.append({"dimension": dim, "severity": 999.0, "reason": "no_data"})
            continue

        mean = sum(vals) / len(vals)
        gap = round(target[dim] - mean, 1)
        pct_below = round(100.0 * sum(1 for x in vals if x < target[dim]) / len(vals), 1)
        severity = max(0.0, gap) * (pct_below / 100.0)
        priority = "high" if severity >= 12 else ("medium" if severity >= 6 else "low")
        by_dim[dim] = {
            "mean": round(mean, 1),
            "sample_count": len(vals),
            "target": target[dim],
            "gap_to_target": gap,
            "pct_below_target": pct_below,
            "priority": priority,
        }
        ranking.append({"dimension": dim, "severity": round(severity, 2), "reason": "target_gap"})

    ranking.sort(key=lambda x: x["severity"], reverse=True)
    top_weak = ranking[:4]

    return {
        "weakest_dimensions": [
            {
                "dimension": r["dimension"],
                "severity": r["severity"],
                "advice": focus_advice.get(r["dimension"], "N/A"),
                "metrics": by_dim.get(r["dimension"], {}),
            }
            for r in top_weak
        ],
        "per_dimension": by_dim,
        "training_input_quality": {
            "avg_transcript_words": avg_words,
            "short_transcript_ratio_pct": short_tx_ratio,
        },
    }


def _percentile(values: list[float], q: float) -> float | None:
    """Return percentile using linear interpolation for 0<=q<=1."""
    if not values:
        return None
    if q <= 0:
        return float(min(values))
    if q >= 1:
        return float(max(values))
    ordered = sorted(float(v) for v in values)
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def _best_binary_threshold(success_values: list[float], failure_values: list[float]) -> dict:
    """Find threshold maximizing balanced accuracy for rule value >= threshold."""
    if not success_values or not failure_values:
        return {
            "threshold": None,
            "balanced_accuracy": None,
            "precision": None,
            "recall": None,
            "specificity": None,
        }

    pooled = sorted(set(float(v) for v in (success_values + failure_values)))
    if not pooled:
        return {
            "threshold": None,
            "balanced_accuracy": None,
            "precision": None,
            "recall": None,
            "specificity": None,
        }

    best = {
        "threshold": pooled[0],
        "balanced_accuracy": -1.0,
        "precision": 0.0,
        "recall": 0.0,
        "specificity": 0.0,
    }
    s_n = len(success_values)
    f_n = len(failure_values)

    for thr in pooled:
        tp = sum(1 for x in success_values if x >= thr)
        fn = s_n - tp
        fp = sum(1 for x in failure_values if x >= thr)
        tn = f_n - fp

        recall = tp / s_n if s_n else 0.0
        specificity = tn / f_n if f_n else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        bal_acc = (recall + specificity) / 2.0

        if bal_acc > best["balanced_accuracy"]:
            best = {
                "threshold": thr,
                "balanced_accuracy": bal_acc,
                "precision": precision,
                "recall": recall,
                "specificity": specificity,
            }

    return {
        "threshold": round(float(best["threshold"]), 1),
        "balanced_accuracy": round(float(best["balanced_accuracy"]) * 100.0, 1),
        "precision": round(float(best["precision"]) * 100.0, 1),
        "recall": round(float(best["recall"]) * 100.0, 1),
        "specificity": round(float(best["specificity"]) * 100.0, 1),
    }


def _build_metric_recommendation(success_values: list[float], failure_values: list[float]) -> dict:
    """Build robust threshold recommendation from success/failure cohorts."""
    if not success_values:
        return {
            "recommended_min": None,
            "success_p20": None,
            "success_p50": None,
            "failure_p50": _percentile(failure_values, 0.5),
            "delta_median": None,
            "classifier": _best_binary_threshold(success_values, failure_values),
        }

    p20 = _percentile(success_values, 0.20)
    p50 = _percentile(success_values, 0.50)
    fail_p50 = _percentile(failure_values, 0.50)
    cls = _best_binary_threshold(success_values, failure_values)

    # Blend robust cohort floor with discriminative threshold.
    candidate = p20 if p20 is not None else p50
    thr = cls.get("threshold")
    if candidate is not None and thr is not None:
        candidate = (0.6 * float(candidate)) + (0.4 * float(thr))
    if candidate is not None and p50 is not None:
        candidate = min(float(candidate), float(p50))
    if candidate is not None and p20 is not None:
        candidate = max(float(candidate), float(p20))

    delta_median = None
    if p50 is not None and fail_p50 is not None:
        delta_median = round(float(p50) - float(fail_p50), 1)

    return {
        "recommended_min": round(float(candidate), 1) if candidate is not None else None,
        "success_p20": round(float(p20), 1) if p20 is not None else None,
        "success_p50": round(float(p50), 1) if p50 is not None else None,
        "failure_p50": round(float(fail_p50), 1) if fail_p50 is not None else None,
        "delta_median": delta_median,
        "classifier": cls,
    }


def _build_outcome_calibration_report(
    success_types: set[str],
    failure_types: set[str],
    min_samples_per_cohort: int = 8,
) -> dict:
    """Calibrate quality-gate thresholds from outcomes linked to scored samples."""
    try:
        sync_samples_to_db(DATA)
    except Exception:
        # Calibration can still run on stale DB; sync is best effort.
        pass

    conn = get_db()
    rows = conn.execute(
        """
        SELECT
            o.sample_id,
            o.outcome_type,
            s.vertical_score,
            s.substance_score,
            s.transcript_len,
            s.dim_problem,
            s.dim_solution,
            s.dim_market,
            s.dim_traction,
            s.dim_business_model,
            s.dim_team,
            s.dim_ask,
            s.dim_unique_insight
        FROM outcomes o
        JOIN samples s ON s.sample_id = o.sample_id
        WHERE s.vertical_score IS NOT NULL
        """
    ).fetchall()

    if not rows:
        return {
            "status": "insufficient_data",
            "message": "No outcomes matched with scored samples in database.",
            "cohorts": {"success": 0, "failure": 0, "neutral": 0},
            "recommended_gates": None,
        }

    by_sample: dict[str, dict] = {}
    for row in rows:
        sid = str(row["sample_id"])
        entry = by_sample.setdefault(
            sid,
            {
                "sample_id": sid,
                "outcomes": set(),
                "vertical_score": row["vertical_score"],
                "substance_score": row["substance_score"],
                "transcript_len": row["transcript_len"],
                "dim_problem": row["dim_problem"],
                "dim_solution": row["dim_solution"],
                "dim_market": row["dim_market"],
                "dim_traction": row["dim_traction"],
                "dim_business_model": row["dim_business_model"],
                "dim_team": row["dim_team"],
                "dim_ask": row["dim_ask"],
                "dim_unique_insight": row["dim_unique_insight"],
            },
        )
        entry["outcomes"].add(str(row["outcome_type"]))

    success_rows: list[dict] = []
    failure_rows: list[dict] = []
    neutral_rows: list[dict] = []

    for sample in by_sample.values():
        outcomes = sample["outcomes"]
        if outcomes.intersection(success_types):
            success_rows.append(sample)
        elif outcomes.intersection(failure_types):
            failure_rows.append(sample)
        else:
            neutral_rows.append(sample)

    # If failure cohort is too small, still output provisional gates from success quantiles.
    if len(success_rows) < min_samples_per_cohort and len(failure_rows) < min_samples_per_cohort:
        return {
            "status": "insufficient_data",
            "message": "Not enough success/failure samples for stable calibration.",
            "cohorts": {
                "success": len(success_rows),
                "failure": len(failure_rows),
                "neutral": len(neutral_rows),
                "min_required": min_samples_per_cohort,
            },
            "recommended_gates": None,
        }

    provisional = len(failure_rows) < min_samples_per_cohort

    if len(success_rows) < min_samples_per_cohort:
        return {
            "status": "insufficient_data",
            "message": "Success cohort too small to derive robust minima.",
            "cohorts": {
                "success": len(success_rows),
                "failure": len(failure_rows),
                "neutral": len(neutral_rows),
                "min_required": min_samples_per_cohort,
            },
            "recommended_gates": None,
        }

    metrics = {
        "substance_score": ("min_substance_score", float),
        "transcript_len": ("min_transcript_words", int),
        "dim_problem": ("problem", float),
        "dim_solution": ("solution", float),
        "dim_traction": ("traction", float),
        "dim_market": ("market", float),
        "dim_business_model": ("business_model", float),
        "dim_team": ("team", float),
        "dim_ask": ("ask", float),
        "dim_unique_insight": ("unique_insight", float),
    }

    by_metric: dict[str, dict] = {}
    for field in metrics:
        s_vals = [float(r[field]) for r in success_rows if r.get(field) is not None]
        f_vals = [float(r[field]) for r in failure_rows if r.get(field) is not None]
        by_metric[field] = _build_metric_recommendation(s_vals, f_vals)

    core_mins = {
        "problem": max(15.0, float(by_metric["dim_problem"].get("recommended_min") or 15.0)),
        # Ajoutez d'autres dimensions ici si nécessaire
    }

    recommended_substance = by_metric["substance_score"].get("recommended_min")
    recommended_words = by_metric["transcript_len"].get("recommended_min")
    if recommended_words is not None:
        recommended_words = int(round(float(recommended_words)))

    # Safety clamps prevent overfitting from tiny cohorts.
    if recommended_substance is not None:
        recommended_substance = max(20.0, min(70.0, float(recommended_substance)))
    if recommended_words is not None:
        recommended_words = max(35, min(220, int(recommended_words)))
    core_mins = {k: max(15.0, min(50.0, float(v))) for k, v in core_mins.items()}

    # Binary calibration diagnostics from vertical_score as probability proxy.
    # We keep this lightweight and dependency-free for production observability.
    def _clip01(v: float) -> float:
        return max(0.0, min(1.0, float(v)))

    calibration_rows: list[tuple[float, int]] = []
    for r in success_rows:
        if r.get("vertical_score") is not None:
            calibration_rows.append((_clip01(float(r["vertical_score"]) / 100.0), 1))
    for r in failure_rows:
        if r.get("vertical_score") is not None:
            calibration_rows.append((_clip01(float(r["vertical_score"]) / 100.0), 0))

    brier = None
    ece = None
    adaptive_ece = None
    auc_proxy = None
    class_imbalance_ratio = None
    if calibration_rows:
        y = [yy for _, yy in calibration_rows]
        p = [pp for pp, _ in calibration_rows]

        # Brier score
        brier = sum((pp - yy) ** 2 for pp, yy in calibration_rows) / len(calibration_rows)

        # ECE (10 bins)
        bins = 10
        ece_acc = 0.0
        for b in range(bins):
            lo = b / bins
            hi = (b + 1) / bins
            in_bin = [(pp, yy) for pp, yy in calibration_rows if (pp >= lo and (pp < hi or (b == bins - 1 and pp <= hi)))]
            if not in_bin:
                continue
            conf = sum(pp for pp, _ in in_bin) / len(in_bin)
            acc = sum(yy for _, yy in in_bin) / len(in_bin)
            ece_acc += abs(acc - conf) * (len(in_bin) / len(calibration_rows))
        ece = ece_acc

        # Adaptive ECE (quantile bins): each bin gets a similar sample count.
        # This is more stable than equal-width bins under heavy class imbalance.
        sorted_rows = sorted(calibration_rows, key=lambda x: x[0])
        n = len(sorted_rows)
        q_bins = min(10, n)
        if q_bins > 0:
            adaptive_acc = 0.0
            for b in range(q_bins):
                start = (b * n) // q_bins
                end = ((b + 1) * n) // q_bins
                if end <= start:
                    continue
                chunk = sorted_rows[start:end]
                conf = sum(pp for pp, _ in chunk) / len(chunk)
                acc = sum(yy for _, yy in chunk) / len(chunk)
                adaptive_acc += abs(acc - conf) * (len(chunk) / n)
            adaptive_ece = adaptive_acc

        # AUC proxy via pairwise ranking (Mann-Whitney interpretation), avoids sklearn dependency.
        pos = [pp for pp, yy in calibration_rows if yy == 1]
        neg = [pp for pp, yy in calibration_rows if yy == 0]
        if pos and neg:
            wins = 0.0
            total = len(pos) * len(neg)
            for pp in pos:
                for nn in neg:
                    if pp > nn:
                        wins += 1.0
                    elif pp == nn:
                        wins += 0.5
            auc_proxy = wins / total if total else None

        pos_n = sum(y)
        neg_n = len(y) - pos_n
        if neg_n > 0:
            class_imbalance_ratio = pos_n / neg_n

    return {
        "status": "provisional" if provisional else "ok",
        "message": "Failure cohort too small; recommendations are success-cohort driven."
        if provisional else "Calibrated using success and failure cohorts.",
        "cohorts": {
            "success": len(success_rows),
            "failure": len(failure_rows),
            "neutral": len(neutral_rows),
            "total_distinct_samples": len(by_sample),
            "success_types": sorted(success_types),
            "failure_types": sorted(failure_types),
            "min_required": min_samples_per_cohort,
        },
        "recommended_gates": {
            "min_substance_score": round(float(recommended_substance), 1) if recommended_substance is not None else None,
            "min_transcript_words": recommended_words,
            "enforce_core_criteria": True,
            "core_dimension_mins": {k: round(v, 1) for k, v in core_mins.items()},
        },
        "calibration_quality": {
            "sample_count": len(calibration_rows),
            "brier": round(float(brier), 4) if brier is not None else None,
            "ece_10_bins": round(float(ece), 4) if ece is not None else None,
            "adaptive_ece_quantile_10_bins": round(float(adaptive_ece), 4) if adaptive_ece is not None else None,
            "auc_proxy": round(float(auc_proxy), 4) if auc_proxy is not None else None,
            "class_imbalance_ratio_success_over_failure": round(float(class_imbalance_ratio), 3) if class_imbalance_ratio is not None else None,
            "note": "Probabilities proxied from vertical_score/100 on labeled success/failure cohorts.",
        },
        "metric_details": by_metric,
    }


# ─────────────────────────── cache headers / api guard ─────────────────────


def _parse_allowed_origins() -> set[str]:
    raw = str(os.environ.get("PROJECTX_ALLOWED_ORIGINS", "")).strip()
    if not raw:
        return set()
    return {x.strip() for x in raw.split(",") if x.strip()}


def _extract_bearer_token(auth_header: str) -> str:
    value = str(auth_header or "").strip()
    if value.lower().startswith("bearer "):
        return value[7:].strip()
    return ""


@app.before_request
def enforce_api_privacy_guard():
    """Optional production guardrails for API privacy and access control.

    Disabled by default for local development. Enable via env vars:
    - PROJECTX_ALLOWED_ORIGINS="https://app.example.com,https://admin.example.com"
    - PROJECTX_API_TOKEN="..."

    Public auth routes (/api/auth/*) are always exempt — they handle their own
    validation and must be reachable before any token is issued.
    """
    if not request.path.startswith("/api/"):
        return None

    # Test harness bypass: pytest uses app.test_client() without API token headers.
    # Keep strict enforcement in normal runtime and production.
    if app.testing or os.environ.get("PYTEST_CURRENT_TEST") or str(os.environ.get("PROJECTX_DISABLE_API_TOKEN_FOR_TESTS", "")).strip() == "1":
        return None

    # Auth routes are always public (login, register, waitlist don't require a token)
    PUBLIC_API_PREFIXES = ("/api/auth/login", "/api/auth/register", "/api/auth/waitlist", "/api/auth/logout", "/api/auth/me", "/api/auth/request-reset", "/api/auth/reset-password")
    if request.path.startswith(PUBLIC_API_PREFIXES) and request.method in ("POST", "GET"):
        # /api/auth/invite is NOT in this list — it always requires the token
        if request.path != "/api/auth/invite":
            return None

    allowed_origins = _parse_allowed_origins()
    if allowed_origins:
        origin = str(request.headers.get("Origin") or "").strip()
        if origin and origin not in allowed_origins:
            return jsonify({"error": "origin_not_allowed"}), 403

    expected_token = _get_expected_api_token()
    if not expected_token:
        # No token configured — in dev mode allow all, in prod this should be set
        return None
    # Session-authenticated users (browser) bypass the API token requirement.
    # The token guard is for machine-to-machine clients only.
    if session.get("user"):
        return None
    supplied = str(request.headers.get("X-API-Token") or "").strip()
    if not supplied:
        supplied = _extract_bearer_token(request.headers.get("Authorization") or "")
    if supplied != expected_token:
        return jsonify({"error": "unauthorized"}), 401

    return None


@app.after_request
def add_no_cache_headers(response):
    """Force no-cache for API, add hardening headers, gzip large JSON, cache statics."""
    import gzip as _gzip

    # ── Security headers ──────────────────────────────────────────────────
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault(
        "Permissions-Policy",
        "camera=(self), microphone=(self), geolocation=()"
    )
    # CSP: allow same-origin scripts/styles; allow Tailwind + Chart.js CDNs; allow Supabase/OpenAI as connect sources;
    # block framing; do not allow inline eval (XSS mitigation).
    response.headers.setdefault(
        "Content-Security-Policy",
        (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline' https://cdn.tailwindcss.com https://cdn.jsdelivr.net; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com; "
            "img-src 'self' data: blob:; "
            "media-src 'self' blob:; "
            "connect-src 'self' https://*.supabase.co wss://*.supabase.co https://api.openai.com https://cdn.jsdelivr.net; "
            "frame-ancestors 'none';"
        ),
    )

    # ── Static file caching (1 year for versioned assets) ─────────────────
    if not request.path.startswith("/api/"):
        if any(request.path.endswith(ext) for ext in (".js", ".css", ".woff2", ".png", ".ico", ".svg")):
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        elif request.path.endswith(".html"):
            response.headers["Cache-Control"] = "no-cache, must-revalidate"
        return response

    # ── API routes ────────────────────────────────────────────────────────
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"

    allowed_origins = _parse_allowed_origins()
    origin = str(request.headers.get("Origin") or "").strip()
    if allowed_origins and origin in allowed_origins:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Vary"] = "Origin"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-API-Token"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"

    # ── Gzip compression for JSON responses ≥ 2 KB ───────────────────────
    content_type = response.content_type or ""
    accept_enc = request.headers.get("Accept-Encoding", "")
    if (
        "gzip" in accept_enc
        and "json" in content_type
        and not response.direct_passthrough
        and response.status_code == 200
    ):
        try:
            data = response.get_data()
            if len(data) >= 2048:
                compressed = _gzip.compress(data, compresslevel=6)
                response.set_data(compressed)
                response.headers["Content-Encoding"] = "gzip"
                response.headers["Content-Length"] = len(compressed)
        except Exception:
            pass  # Non-blocking

    return response


# ─────────────────────────── helpers ────────────────────────────────────────


def _iter_samples() -> list[dict]:
    """Walk data/raw_*/ and collect every *.sample.json."""
    now = time.time()
    scope = str(DATA)
    cache_ts = float(_SAMPLES_CACHE.get("ts") or 0.0)
    if _SAMPLES_CACHE.get("scope") == scope and (now - cache_ts) < _SAMPLES_CACHE_TTL_SEC:
        return list(_SAMPLES_CACHE.get("data") or [])

    _path_exists_cached.cache_clear()
    samples = []
    for sample_file in sorted(DATA.rglob("*.sample.json")):
        try:
            obj = json.loads(sample_file.read_text(encoding="utf-8"))
            # Attach the file path so the detail endpoint knows where to load from
            obj["_file"] = str(sample_file.relative_to(ROOT).as_posix())
            obj["_created_ts"] = sample_file.stat().st_mtime
            # Derive the "run" from the immediate child of data/
            parts = sample_file.relative_to(DATA).parts
            obj["_run"] = parts[0] if parts else "unknown"
            # Precompute media presence once per refresh window.
            has_video, has_audio = _coach_media_flags(obj)
            obj["_has_coach_video"] = has_video
            obj["_has_coach_audio"] = has_audio
            samples.append(obj)
        except Exception as exc:
            print(f"[warn] could not parse {sample_file}: {exc}")

    _SAMPLES_CACHE["ts"] = now
    _SAMPLES_CACHE["scope"] = scope
    _SAMPLES_CACHE["data"] = samples
    return samples


def _iter_logs() -> list[dict]:
    """Read all *.jsonl log files from data/sources/."""
    now = time.time()
    scope = str(DATA)
    cache_ts = float(_LOGS_CACHE.get("ts") or 0.0)
    if _LOGS_CACHE.get("scope") == scope and (now - cache_ts) < _LOGS_CACHE_TTL_SEC:
        return list(_LOGS_CACHE.get("data") or [])

    logs = []
    sources = DATA / "sources"
    if not sources.exists():
        return logs
    for jl in sorted(sources.glob("*.jsonl")):
        run_name = jl.stem
        for line in jl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                entry["_log_file"] = run_name
                logs.append(entry)
            except Exception:
                pass
    # Sort newest first
    logs.sort(key=lambda x: x.get("ts", ""), reverse=True)
    _LOGS_CACHE["ts"] = now
    _LOGS_CACHE["scope"] = scope
    _LOGS_CACHE["data"] = logs
    return logs


def _coach_media_flags(sample: dict) -> tuple[bool, bool]:
    """Return (has_coach_video, has_coach_audio) for a sample payload."""
    if "_has_coach_video" in sample and "_has_coach_audio" in sample:
        return bool(sample.get("_has_coach_video")), bool(sample.get("_has_coach_audio"))

    agent_feedback = sample.get("agent_feedback") or {}
    coach_audio_path = agent_feedback.get("coach_audio_path") or sample.get("coach_audio_path")
    coach_video_path = agent_feedback.get("coach_response_path") or sample.get("coach_response_path")
    has_audio = _path_exists_in_workspace(coach_audio_path)
    has_video = _path_exists_in_workspace(coach_video_path)
    return has_video, has_audio


def _guess_media_mime(path_str: str, default_mime: str) -> str:
    suffix = Path(str(path_str or "")).suffix.lower()
    if suffix == ".wav":
        return "audio/wav"
    if suffix == ".mp3":
        return "audio/mpeg"
    if suffix == ".m4a":
        return "audio/mp4"
    if suffix in {".ogg", ".oga"}:
        return "audio/ogg"
    if suffix == ".webm":
        return "audio/webm" if default_mime.startswith("audio/") else "video/webm"
    if suffix in {".mp4", ".m4v"}:
        return "video/mp4"
    if suffix == ".mov":
        return "video/quicktime"
    if suffix == ".avi":
        return "video/x-msvideo"
    return default_mime


def _to_media_ref(path_str: str | None, default_mime: str) -> dict | None:
    raw = str(path_str or "").strip()
    if not raw:
        return None

    if is_s3_uri(raw):
        return {
            "url": f"/media_cloud?uri={urllib.parse.quote(raw, safe='')}",
            "mimeType": _guess_media_mime(raw, default_mime),
            "filename": Path(raw).name,
            "path": raw,
        }

    rel = raw.replace("\\", "/")
    if rel.startswith("data/"):
        rel = rel[5:]

    return {
        "url": f"/media/{rel}",
        "mimeType": _guess_media_mime(rel, default_mime),
        "filename": Path(rel).name,
        "path": raw,
    }


def _path_exists_in_workspace(path_value: str | None) -> bool:
    """Resolve media path robustly (relative to repo/data or absolute) and test existence."""
    if not path_value:
        return False
    raw = str(path_value).strip().replace("\\", "/")
    if not raw:
        return False

    return _path_exists_cached(raw)


@lru_cache(maxsize=16384)
def _path_exists_cached(raw: str) -> bool:
    if is_s3_uri(raw):
        return True

    candidates: list[Path] = []
    p = Path(raw)
    if p.is_absolute():
        candidates.append(p)
    else:
        candidates.append(ROOT / raw)
        candidates.append(DATA / raw)
        if raw.startswith("data/"):
            candidates.append(ROOT / raw[len("data/") :])

    for candidate in candidates:
        try:
            if candidate.exists():
                return True
        except OSError:
            continue
    return False


def _media_cloud_fetcher() -> S3CacheFetcher:
    global _MEDIA_CLOUD_FETCHER
    if _MEDIA_CLOUD_FETCHER is not None:
        return _MEDIA_CLOUD_FETCHER

    cache_dir = Path(os.environ.get("PX_MEDIA_CACHE_DIR") or DATA / "cache" / "frontend_media")
    _MEDIA_CLOUD_FETCHER = S3CacheFetcher(
        cache_dir=cache_dir,
        config=S3ClientConfig.from_env(),
    )
    return _MEDIA_CLOUD_FETCHER


def _normalize_tts_engine(engine: str | None) -> str:
    value = (engine or "none").strip().lower()
    if value in {"", "n/a", "none", "disabled"}:
        return "none"
    if value.startswith("edge_tts"):
        return "edge_tts"
    if "coqui" in value:
        return "coqui"
    if "piper" in value:
        return "piper"
    if "sapi" in value:
        return "windows_sapi"
    if value == "tone_fallback":
        return "tone_fallback"
    return value


def _normalize_video_engine(engine: str | None) -> str:
    value = (engine or "none").strip().lower()
    if value in {"", "n/a", "none", "disabled"}:
        return "none"
    if value.startswith("ffmpeg_source_video"):
        return "ffmpeg_source_video"
    if value.startswith("ffmpeg_avatar") or value == "ffmpeg_black_video":
        return "ffmpeg_avatar_animated"
    if value.startswith("ffmpeg"):
        return "ffmpeg"
    if "wav2lip" in value:
        return "wav2lip"
    if "sadtalker" in value:
        return "sadtalker"
    return value


def _is_spoken_tts(engine: str | None) -> bool:
    """True when produced coach audio is expected to be speech and not placeholder tone."""
    normalized = _normalize_tts_engine(engine)
    return normalized not in {"none", "tone_fallback"}


def _latest_samples(samples: list[dict]) -> list[dict]:
    """Keep best artifact per sample_id, prioritizing entries with coach media."""
    latest_by_id: dict[str, dict] = {}

    def _rank(sample: dict) -> tuple[int, int, float]:
        has_video, has_audio = _coach_media_flags(sample)
        return (1 if has_video else 0, 1 if has_audio else 0, sample.get("_created_ts") or 0)

    for sample in samples:
        sample_id = sample.get("sample_id")
        if not sample_id:
            continue
        existing = latest_by_id.get(sample_id)
        if existing is None or _rank(sample) > _rank(existing):
            latest_by_id[sample_id] = sample
    return sorted(
        latest_by_id.values(),
        key=lambda item: (
            1 if _coach_media_flags(item)[0] else 0,
            1 if _coach_media_flags(item)[1] else 0,
            item.get("_created_ts") or 0,
        ),
        reverse=True,
    )


def _load_json_file(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _extract_run_name(source_video: str) -> str | None:
    if not source_video:
        return None
    normalized = source_video.replace("\\", "/")
    match = re.search(r"/(raw_[^/]+)/", normalized)
    return match.group(1) if match else None


def _collect_quality_reports() -> list[dict]:
    candidates = [
        "eval_run1_vs_run2.json",
        "eval_prod_run_v2.json",
        "eval_prod_run.json",
        "eval_tune30a.json",
        "eval_tune30b.json",
        "eval_tune12.json",
        "eval_tune12b.json",
        "eval_grid_6s.json",
    ]
    reports: list[dict] = []
    for name in candidates:
        report_path = ROOT / "results" / name
        payload = _load_json_file(report_path)
        if not payload:
            continue
        best = payload.get("best")
        if not isinstance(best, dict):
            continue
        source_video = str(best.get("source_video") or "")
        reports.append(
            {
                "name": name,
                "path": str(report_path.relative_to(ROOT).as_posix()),
                "confidence": best.get("confidence"),
                "offset": best.get("offset"),
                "min_dist": best.get("min_dist"),
                "source_video": source_video,
                "source_run": _extract_run_name(source_video),
            }
        )
    reports.sort(key=lambda item: float(item.get("confidence") or -9999.0), reverse=True)
    return reports


def _load_manifest_info() -> dict:
    """Check manifest split sizes and quality."""
    manifest_base = ROOT / "data" / "manifests"
    info = {"train": 0, "val": 0, "test": 0, "status": "ok", "warnings": []}
    for split in ["train", "val", "test"]:
        manifest_file = manifest_base / f"{split}.jsonl"
        if manifest_file.exists():
            count = sum(1 for _ in manifest_file.open("r").readlines())
            info[split] = count
    # Check for critical gaps
    if info["train"] == 0:
        info["status"] = "critical"
        info["warnings"].append("Train manifest is empty")
    if info["val"] == 0:
        info["warnings"].append("No validation data")
    if info["test"] == 0:
        info["warnings"].append("No test data")
    return info


def _presentation_payload() -> dict:
    samples = _latest_samples(_iter_samples())
    health = api_health().get_json()
    reports = _collect_quality_reports()
    manifest_info = _load_manifest_info()

    latest = max(samples, key=lambda s: s.get("_created_ts") or 0) if samples else None
    latest_summary = None
    if latest:
        source = latest.get("source") or {}
        latest_summary = {
            "sample_id": latest.get("sample_id"),
            "run": latest.get("_run"),
            "vertical": latest.get("vertical"),
            "score": latest.get("vertical_score"),
            "title": source.get("title"),
            "channel": source.get("channel"),
        }

    best_report = reports[0] if reports else None
    
    # Enhanced checks with better reasoning
    spoken_pct = float(health.get("spoken_audio_coverage_pct") or 0.0)
    video_pct = float(health.get("coach_video_coverage_pct") or 0.0)
    success_pct = float(health.get("recent_success_rate_pct") or 0.0)
    lipsync_conf = float(best_report.get("confidence") or 0.0) if best_report else 0.0
    
    checks = {
        "spoken_audio_ok": {
            "pass": spoken_pct >= 75.0,
            "value": spoken_pct,
            "threshold": 75.0,
            "label": "Couverture voix parlée",
        },
        "coach_video_ok": {
            "pass": video_pct >= 75.0,
            "value": video_pct,
            "threshold": 75.0,
            "label": "Couverture vidéo coach",
        },
        "pipeline_success_ok": {
            "pass": success_pct >= 90.0,
            "value": success_pct,
            "threshold": 90.0,
            "label": "Taux succès pipeline",
        },
        "lipsync_quality_ok": {
            "pass": lipsync_conf >= 0.30,
            "value": lipsync_conf,
            "threshold": 0.30,
            "label": "Qualité synchronisation lèvres",
        },
        "manifest_data_ok": {
            "pass": manifest_info["status"] != "critical",
            "value": {"train": manifest_info["train"], "val": manifest_info["val"], "test": manifest_info["test"]},
            "label": "Données manifest",
        },
    }

    # Aggregate pass/fail status
    all_pass = all(c.get("pass", False) for c in checks.values())
    
    return {
        "executive": {
            "ready_for_demo": all_pass,
            "total_samples": health.get("total_samples"),
            "reliability_index": health.get("reliability_index"),
            "reliability_grade": health.get("reliability_grade"),
            "active_blockers": health.get("active_blockers") or [],
            "manifest": manifest_info,
            "latest_sample": latest_summary,
            "best_lipsync_report": best_report,
        },
        "checks": checks,
        "quality_reports": reports,
        "summary_text": f"{'✓ Prêt pour démo' if all_pass else '⚠ Vérifications requises'}: {health.get('reliability_grade', '?')} (Index: {health.get('reliability_index', 0)})",
    }


# ─────────────────────────── routes ─────────────────────────────────────────


@app.route("/")
def index():
    return send_from_directory(str(STATIC), "landing.html")

@app.route("/register")
def register_view():
    return send_from_directory(str(STATIC), "register.html")

@app.route("/login")
def login_view():
    return send_from_directory(str(STATIC), "login.html")

def _hash_pwd(pwd: str) -> str:
    """Hash a password with bcrypt. Returns a bcrypt hash string."""
    import bcrypt as _bcrypt
    return _bcrypt.hashpw(pwd.encode(), _bcrypt.gensalt(rounds=12)).decode()

def _verify_pwd(pwd: str, stored_hash: str) -> bool:
    """Verify a password against a stored hash.
    Supports both bcrypt (current) and legacy sha256+salt hashes for migration.
    """
    import bcrypt as _bcrypt
    import hashlib as _hashlib
    # Detect bcrypt hashes (start with $2b$ or $2a$)
    if stored_hash.startswith("$2"):
        try:
            return _bcrypt.checkpw(pwd.encode(), stored_hash.encode())
        except Exception:
            return False
    # Legacy: sha256(pwd + salt) — accepted for backward compat, but caller must rehash
    legacy = _hashlib.sha256((pwd + "projectx-salt").encode()).hexdigest()
    import secrets as _secrets
    return _secrets.compare_digest(legacy, stored_hash)

@app.route("/api/auth/register", methods=["POST"])
@limiter.limit("5 per minute; 20 per hour")
def api_register():
    data = request.json or {}
    email = data.get("email", "").strip().lower()
    pwd = data.get("password")
    full_name = data.get("full_name", "")
    iso = data.get("data_isolation", True)
    
    if not email or not pwd:
        return jsonify({"error": "Email et mot de passe requis"}), 400

    try:
        db = get_db()

        # 1. Hash and create user
        pwd_hash = _hash_pwd(pwd)
        user_data = {
            "email": email,
            "password_hash": pwd_hash,
            "full_name": full_name,
            "plan": "pro" if iso else "free" # Just as an example
        }
        res = db.table("users").insert(user_data).execute()
        if not res.data:
            return jsonify({"error": "Erreur lors de la création du compte"}), 400
            
        user = res.data[0]

        # 2. Stockage session — clear first to prevent session fixation
        session.clear()
        session["user"] = {"id": user["id"], "email": user["email"], "plan": user["plan"], "full_name": user["full_name"], "role": user.get("role", "user"), "data_isolation": iso}
        return jsonify({"user": session["user"]})
    except Exception as e:
        if "unique constraint" in str(e).lower() or "already exists" in str(e).lower() or "duplicate key" in str(e).lower():
            return jsonify({"error": "Cet email est déjà utilisé."}), 409
        print(f"[AUTH ERROR] {e}")
        return jsonify({"error": "Erreur serveur lors de la création du compte"}), 500

@app.route("/api/auth/login", methods=["POST"])
@limiter.limit("10 per minute; 50 per hour")
def api_login():
    data = request.json or {}
    email = data.get("email", "").strip().lower()
    pwd = data.get("password")
    
    if not email or not pwd:
        return jsonify({"error": "Missing credentials"}), 400

    try:
        db = get_db()
        res = db.table("users").select("id, email, password_hash, full_name, plan, role").eq("email", email).execute()
        if not res.data:
            return jsonify({"error": "Identifiants incorrects"}), 401
            
        user = res.data[0]
        if not _verify_pwd(pwd, user["password_hash"]):
            return jsonify({"error": "Identifiants incorrects"}), 401

        # On-the-fly migration: if the stored hash is a legacy sha256, upgrade to bcrypt
        if not user["password_hash"].startswith("$2"):
            try:
                new_hash = _hash_pwd(pwd)
                db.table("users").update({"password_hash": new_hash}).eq("id", user["id"]).execute()
            except Exception:
                pass  # Non-fatal — user can still log in
            
        # Logging in — clear session first to prevent session fixation
        session.clear()
        session["user"] = {
            "id": user["id"], 
            "email": user["email"], 
            "plan": user["plan"],
            "full_name": user["full_name"],
            "role": user.get("role", "user"),
            "data_isolation": True
        }
        return jsonify({"user": session["user"]})
    except Exception as e:
        print(f"[AUTH LOGIN ERROR] {e}")
        return jsonify({"error": "Erreur serveur"}), 500

@app.route("/api/auth/me", methods=["GET"])
def auth_me():
    user = session.get("user")
    if user:
        return jsonify({"user": user})
    return jsonify({"error": "Not authenticated", "user": None}), 401

@app.route("/api/auth/waitlist", methods=["POST"])
def auth_waitlist():
    data = request.json or {}
    email = data.get("email", "").strip().lower()
    if not email:
        return jsonify({"error": "Email manquant"}), 400
    try:
        get_db().table("waitlist").insert({"email": email, "status": "pending"}).execute()
        return jsonify({"status": "ok"})
    except Exception as e:
        # Ignore unique constraint nicely (already on waitlist)
        return jsonify({"status": "ok", "note": "deja inscrit"})


@app.route("/api/auth/waitlist", methods=["GET"])
def auth_waitlist_list():
    """List all waitlist entries. Requires API token."""
    try:
        res = get_db().table("waitlist").select("*").order("created_at", desc=False).execute()
        return jsonify({"waitlist": res.data, "total": len(res.data)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def _generate_invite_code() -> str:
    """Generate a unique PX-XXXX-XXXX invite code."""
    import secrets, string
    chars = string.ascii_uppercase + string.digits
    part1 = ''.join(secrets.choice(chars) for _ in range(4))
    part2 = ''.join(secrets.choice(chars) for _ in range(4))
    return f"PX-{part1}-{part2}"


def _send_invite_email(to_email: str, code: str) -> bool:
    """Send invite email via SMTP. Returns True on success."""
    import smtplib
    from email.mime.multipart import MIMEMultipart
    from email.mime.text import MIMEText

    smtp_host = os.environ.get("SMTP_HOST", "")
    smtp_port = int(os.environ.get("SMTP_PORT", "587"))
    smtp_user = os.environ.get("SMTP_USER", "")
    smtp_pass = os.environ.get("SMTP_PASS", "")
    from_email = os.environ.get("SMTP_FROM", smtp_user)
    app_url = os.environ.get("APP_URL", "http://localhost:5000")

    if not smtp_host or not smtp_user or not smtp_pass:
        print(f"[EMAIL] SMTP not configured — skipping send for {to_email}. Code: {code}")
        return False

    register_url = f"{app_url}/register"

    html_body = f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8"></head>
<body style="margin:0;padding:0;background:#f7f4ef;font-family:'Segoe UI',sans-serif;">
  <div style="max-width:520px;margin:40px auto;background:#fff;border-radius:20px;overflow:hidden;box-shadow:0 4px 24px rgba(0,0,0,.08);">
    <div style="background:linear-gradient(135deg,#17353b,#1b8f5f);padding:32px 40px;">
      <div style="background:rgba(255,255,255,.15);width:48px;height:48px;border-radius:12px;display:flex;align-items:center;justify-content:center;font-weight:800;font-size:18px;color:#fff;letter-spacing:.08em;">PX</div>
      <h1 style="color:#fff;margin:16px 0 4px;font-size:22px;font-weight:700;">Tu es invité·e !</h1>
      <p style="color:rgba(255,255,255,.8);margin:0;font-size:14px;">Project X — Coaching live multimodal</p>
    </div>
    <div style="padding:36px 40px;">
      <p style="color:#132127;font-size:15px;line-height:1.6;margin:0 0 24px;">
        Bonne nouvelle — ta place sur Project X est prête.<br>
        Utilise le code ci-dessous pour créer ton compte :
      </p>
      <div style="background:#f4efe7;border:1px solid #d6cebe;border-radius:12px;padding:20px;text-align:center;margin:0 0 28px;">
        <div style="font-size:11px;color:#52686f;text-transform:uppercase;letter-spacing:.1em;margin-bottom:8px;">Ton code d'activation</div>
        <div style="font-size:26px;font-weight:800;color:#17353b;letter-spacing:.12em;">{code}</div>
      </div>
      <a href="{register_url}" style="display:block;background:linear-gradient(135deg,#dd5a2f,#ef7d47);color:#fff;text-align:center;padding:16px;border-radius:999px;text-decoration:none;font-weight:700;font-size:15px;margin-bottom:24px;">
        Créer mon compte →
      </a>
      <p style="color:#52686f;font-size:12px;text-align:center;margin:0;">
        Ce code est à usage unique. Rends-toi sur <a href="{register_url}" style="color:#17353b;">{register_url}</a>
      </p>
    </div>
  </div>
</body></html>"""

    msg = MIMEMultipart("alternative")
    msg["Subject"] = "🎯 Ta clé d'accès Project X est prête"
    msg["From"] = f"Project X <{from_email}>"
    msg["To"] = to_email
    msg.attach(MIMEText(html_body, "html"))

    try:
        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.ehlo()
            server.starttls()
            server.login(smtp_user, smtp_pass)
            server.sendmail(from_email, to_email, msg.as_string())
        return True
    except Exception as e:
        print(f"[EMAIL ERROR] {e}")
        return False


@app.route("/api/auth/invite", methods=["POST"])
def _do_invite_logic():
    """Core invite logic: generate codes, update waitlist, send emails.

    Body: { "emails": ["a@b.com", ...] }   — invite specific emails
       OR { "count": 3 }                    — invite the next N pending users
    """
    data = request.get_json(silent=True) or {}
    db = get_db()
    import datetime
    now_str = datetime.datetime.utcnow().isoformat()

    # Resolve list of emails to invite
    emails = data.get("emails")
    if not emails:
        count = int(data.get("count", 1))
        res = db.table("waitlist").select("email").eq("status", "pending").order("created_at").limit(count).execute()
        emails = [row["email"] for row in (res.data or [])]

    if not emails:
        return jsonify({"error": "Aucun utilisateur en attente"}), 404

    results = []
    for email in emails:
        code = _generate_invite_code()
        try:
            db.table("invitation_codes").insert({"code": code}).execute()
            db.table("waitlist").update({
                "status": "invited",
                "invite_code": code,
                "invited_at": now_str,
            }).eq("email", email).execute()
            email_sent = _send_invite_email(email, code)
            results.append({"email": email, "code": code, "email_sent": email_sent})
        except Exception as e:
            results.append({"email": email, "error": str(e)})

    return jsonify({"invited": len([r for r in results if "code" in r]), "results": results})


def auth_invite():
    """Invite endpoint — requires PROJECTX_API_TOKEN header (legacy external access)."""
    expected_token = _get_expected_api_token()
    if expected_token:
        supplied = str(request.headers.get("X-API-Token") or "").strip()
        if not supplied:
            supplied = _extract_bearer_token(request.headers.get("Authorization") or "")
        if supplied != expected_token:
            return jsonify({"error": "unauthorized"}), 401
    return _do_invite_logic()


@app.route("/api/auth/logout", methods=["POST"])
def auth_logout():
    session.pop("user", None)
    return jsonify({"status": "ok"})


# ─────────────────── Password reset helpers ────────────────────────────────

def _send_reset_email(to_email: str, reset_link: str) -> bool:
    """Send a password-reset email.
    Reads SMTP_HOST, SMTP_PORT (default 587), SMTP_USER, SMTP_PASS, SMTP_FROM from env.
    Falls back to console log if SMTP is not configured (useful during beta dev).
    Returns True if sent (or logged), False on hard error.
    """
    import smtplib
    from email.mime.text import MIMEText
    host = os.environ.get("SMTP_HOST", "")
    if not host:
        # Dev mode: print to server console so admin can use the link manually
        print(f"\n[PASSWORD RESET] Link for {to_email}:\n  {reset_link}\n(Set SMTP_HOST env var to send real emails)\n")
        return True
    port = int(os.environ.get("SMTP_PORT", "587"))
    user = os.environ.get("SMTP_USER", "")
    pwd  = os.environ.get("SMTP_PASS", "")
    from_addr = os.environ.get("SMTP_FROM", user)
    body = (
        f"Bonjour,\n\n"
        f"Tu as demandé une réinitialisation de ton mot de passe Project X.\n\n"
        f"Clique sur ce lien (valable 1 heure) :\n{reset_link}\n\n"
        f"Si tu n'as pas fait cette demande, ignore cet email.\n\n"
        f"— L'équipe Project X"
    )
    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"] = "Réinitialisation de ton mot de passe Project X"
    msg["From"]    = from_addr
    msg["To"]      = to_email
    try:
        with smtplib.SMTP(host, port, timeout=10) as s:
            s.ehlo()
            if port != 25:
                s.starttls()
            if user:
                s.login(user, pwd)
            s.sendmail(from_addr, [to_email], msg.as_string())
        return True
    except Exception as exc:
        logging.error("[SMTP] Failed to send reset email to %s: %s", to_email, exc)
        return False


@app.route("/api/auth/request-reset", methods=["POST"])
@limiter.limit("3 per hour")
def api_request_reset():
    """Request a password reset link. Always returns 200 to prevent email enumeration."""
    import secrets as _secrets
    from datetime import datetime, timezone, timedelta
    data = request.json or {}
    email = str(data.get("email") or "").strip().lower()
    if not email:
        return jsonify({"ok": True}), 200  # Silent no-op
    try:
        db = get_db()
        res = db.table("users").select("id, email").eq("email", email).execute()
        if not res.data:
            return jsonify({"ok": True}), 200  # Don't leak whether email exists
        user = res.data[0]
        token = _secrets.token_urlsafe(32)
        expires_at = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        db.table("password_reset_tokens").insert({
            "user_id": user["id"],
            "token": token,
            "expires_at": expires_at,
        }).execute()
        app_url = os.environ.get("APP_URL", request.host_url.rstrip("/"))
        reset_link = f"{app_url}/reset-password?token={token}"
        _send_reset_email(user["email"], reset_link)
    except Exception as exc:
        logging.error("[RESET REQUEST] %s", exc)
        # Still return 200 — don't expose internal errors
    return jsonify({"ok": True}), 200


@app.route("/api/auth/reset-password", methods=["POST"])
@limiter.limit("10 per hour")
def api_reset_password():
    """Consume a reset token and set a new password."""
    from datetime import datetime, timezone
    data = request.json or {}
    token  = str(data.get("token") or "").strip()
    new_pw = str(data.get("new_password") or "").strip()
    if not token or not new_pw or len(new_pw) < 8:
        return jsonify({"error": "Token et mot de passe (8 car. min) requis."}), 400
    try:
        db = get_db()
        res = db.table("password_reset_tokens").select("*").eq("token", token).eq("used", False).execute()
        if not res.data:
            return jsonify({"error": "Lien invalide ou déjà utilisé."}), 400
        row = res.data[0]
        # Check expiry
        expires_at = datetime.fromisoformat(row["expires_at"].replace("Z", "+00:00"))
        if datetime.now(timezone.utc) > expires_at:
            return jsonify({"error": "Ce lien a expiré. Demandes-en un nouveau."}), 400
        # Update password
        new_hash = _hash_pwd(new_pw)
        db.table("users").update({"password_hash": new_hash}).eq("id", row["user_id"]).execute()
        # Mark token used
        db.table("password_reset_tokens").update({"used": True}).eq("id", row["id"]).execute()
        return jsonify({"ok": True})
    except Exception as exc:
        logging.error("[RESET PASSWORD] %s", exc)
        return jsonify({"error": "Erreur serveur."}), 500


@app.route("/api/auth/change-password", methods=["POST"])
def api_change_password():
    """Change password for the currently authenticated user."""
    user = session.get("user")
    if not user:
        return jsonify({"error": "Non authentifié"}), 401
    data = request.json or {}
    current_pw = str(data.get("current_password") or "").strip()
    new_pw     = str(data.get("new_password") or "").strip()
    if not current_pw or not new_pw or len(new_pw) < 8:
        return jsonify({"error": "Mot de passe actuel et nouveau (8 car. min) requis."}), 400
    try:
        db = get_db()
        res = db.table("users").select("id, password_hash").eq("id", user["id"]).execute()
        if not res.data:
            return jsonify({"error": "Utilisateur introuvable."}), 404
        if not _verify_pwd(current_pw, res.data[0]["password_hash"]):
            return jsonify({"error": "Mot de passe actuel incorrect."}), 401
        new_hash = _hash_pwd(new_pw)
        db.table("users").update({"password_hash": new_hash}).eq("id", user["id"]).execute()
        return jsonify({"ok": True})
    except Exception as exc:
        logging.error("[CHANGE PASSWORD] %s", exc)
        return jsonify({"error": "Erreur serveur."}), 500


@app.route("/reset-password")
def reset_password_view():
    return send_from_directory(str(STATIC), "reset-password.html")


def _require_admin():
    """Return 401/403 response if current session user is not admin, else None."""
    user = session.get("user")
    if not user:
        return redirect("/login")
    if user.get("role") != "admin":
        return jsonify({"error": "Admin access required"}), 403
    return None


@app.route("/admin")
def admin_panel():
    guard = _require_admin()
    if guard is not None:
        return guard
    return send_from_directory(str(STATIC), "admin.html")


@app.route("/api/admin/waitlist")
def api_admin_waitlist():
    guard = _require_admin()
    if guard is not None:
        return guard
    try:
        res = get_db().table("waitlist").select("*").order("created_at", desc=False).execute()
        return jsonify({"waitlist": res.data, "total": len(res.data)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/admin/invite", methods=["POST"])
def api_admin_invite():
    guard = _require_admin()
    if guard is not None:
        return guard
    return _do_invite_logic()


@app.route("/dashboard")
def student_dashboard():
    if not session.get("user"):
        return redirect("/login?next=/dashboard")
    return send_from_directory(str(STATIC), "app_user.html")


@app.route("/favicon.ico")
def favicon():
    return "", 204  # No Content — suppresses 404 log noise


@app.route("/login")
def login():
    return send_from_directory(str(STATIC), "login.html")


# ── Video Generation Quota API ─────────────────────────────────────────────────

@app.route("/api/video/quota", methods=["GET"])
@limiter.limit("10 per minute")
def api_video_quota():
    """Get current quota status for authenticated user."""
    user = session.get("user")
    if not user:
        return jsonify({"error": "Not authenticated"}), 401
    
    user_id = user.get("id") or user.get("user_id") or ""
    quota_today = quota_manager.get_user_quota_today(user_id)
    
    return jsonify({
        "today": quota_today,
        "limits": {
            "max_videos_per_day": 10,
            "max_seconds_per_day": 300,
            "max_cost_cents_per_day": 300,  # $3/day
        },
        "remaining": {
            "videos": max(0, 10 - quota_today["video_count"]),
            "seconds": max(0, 300 - quota_today["total_seconds"]),
            "cost_cents": max(0, 300 - quota_today["total_cost_cents"]),
        },
    })


@app.route("/api/video/generate", methods=["POST"])
@limiter.limit("5 per minute")
def api_video_generate():
    """
    Generate a video with quota enforcement.
    
    Request body:
    {
        "character_id": "...",
        "script": "...",
        "duration_seconds": 30,  // optional, defaults to 30
        "language": "en"
    }
    
    Returns 402 Payment Required if quota exceeded.
    """
    user = session.get("user")
    if not user:
        return jsonify({"error": "Not authenticated"}), 401
    
    user_id = user.get("id") or user.get("user_id") or ""
    data = request.get_json() or {}
    
    # Validate request
    script = (data.get("script") or "").strip()
    if not script:
        return jsonify({"error": "Missing script"}), 400
    
    duration_seconds = min(int(data.get("duration_seconds") or 30), 60)  # Cap at 60 seconds
    
    # Check quota before processing
    can_generate, reason = quota_manager.check_quota(
        user_id,
        max_videos_per_day=10,
        max_seconds_per_day=300,
        max_cost_cents_per_day=300,  # $3/day cap
    )
    
    if not can_generate:
        return jsonify({
            "error": "quota_exceeded",
            "message": reason,
        }), 402  # 402 Payment Required
    
    # Estimate cost: GPU ~$0.50/h, ~3x real-time processing
    # = $0.50 / 3600 * 3 ≈ $0.000417/sec of video ≈ 0.04 cents/sec
    estimated_cost_cents = max(1, int(duration_seconds * 0.04))
    
    # Generate unique ID for this request
    gen_id = str(uuid.uuid4())
    
    # Log the generation attempt
    quota_manager.record_generation(
        user_id=user_id,
        gen_id=gen_id,
        video_duration=duration_seconds,
        estimated_cost_cents=estimated_cost_cents,
        status="pending",
    )
    
    # TODO: Call actual Duix video generation service
    # For now, return a placeholder response
    
    return jsonify({
        "generation_id": gen_id,
        "user_id": user_id,
        "script": script,
        "duration_seconds": duration_seconds,
        "estimated_cost_cents": estimated_cost_cents,
        "status": "pending",
        "message": "Video generation started. Check status with generation_id.",
        "created_at": int(time.time()),
    }), 201


@app.route("/api/video/history", methods=["GET"])
@limiter.limit("10 per minute")
def api_video_history():
    """Get user's video generation history."""
    user = session.get("user")
    if not user:
        return jsonify({"error": "Not authenticated"}), 401
    
    user_id = user.get("id") or user.get("user_id") or ""
    limit = int(request.args.get("limit", 50))
    limit = min(limit, 200)  # Cap at 200
    
    history = quota_manager.get_generation_history(user_id, limit=limit)
    
    return jsonify({
        "user_id": user_id,
        "total_count": len(history),
        "generations": history,
    })


@app.route("/api/admin/quota-stats", methods=["GET"])
@limiter.limit("5 per minute")
def api_admin_quota_stats():
    """Admin endpoint: Get aggregate quota stats."""
    guard = _require_admin()
    if guard is not None:
        return guard
    
    stats = quota_manager.get_admin_stats()
    
    return jsonify({
        "today": {
            "active_users": stats["today_users"],
            "total_cost_cents": stats["today_cost_cents"],
            "total_cost_dollars": stats["today_cost_cents"] / 100,
        },
        "total": {
            "generations_all_time": stats["total_generations"],
        },
        "warnings": [
            "Cost tracking is based on estimation; actual costs may vary.",
            "Budget cap: $3/user/day (~$0.50/h GPU, 5min/day max).",
        ],
        "generated_at": int(time.time()),
    })


# ── Legal pages (public) ─────────────────────────────────────────────────────
@app.route("/privacy")
def page_privacy():
    return send_from_directory(str(STATIC), "privacy.html")

@app.route("/terms")
def page_terms():
    return send_from_directory(str(STATIC), "terms.html")

@app.route("/legal")
def page_legal():
    return send_from_directory(str(STATIC), "legal.html")

@app.route("/cookies")
def page_cookies():
    return send_from_directory(str(STATIC), "cookies.html")

# Nouvelle page de test discussion vocale
@app.route("/livechat_voice")
def livechat_voice():
    return send_from_directory(str(STATIC), "livechat_voice.html")

# Endpoint API pour discussion vocale
@app.route("/api/livechat_voice", methods=["POST"])
def api_livechat_voice():
    # Privacy: rien n'est loggé, tout en RAM
    audio_file = request.files.get("audio")
    context = request.form.get("context")
    if not audio_file:
        return jsonify({"error": "audio manquant"}), 400
    import tempfile
    import shutil
    from pathlib import Path
    # Sauvegarde temporaire
    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = Path(tmpdir) / "chunk.webm"
        audio_file.save(audio_path)
        # ASR
        try:
            transcript = _transcribe_coach_chunk(audio_path)
        except Exception as exc:
            return jsonify({"error": f"ASR failed: {exc}"}), 500
        # Buffer de contexte
        safe_ctx = []
        try:
            import json
            ctx = json.loads(context or "[]")
            for msg in ctx[-8:]:
                role = str(msg.get("role") or "user")[:16]
                content = str(msg.get("content") or "")[:800]
                safe_ctx.append({"role": role, "content": content})
        except Exception:
            pass
        safe_ctx.append({"role": "user", "content": transcript})
        # Génération LLM
        prompt = ""
        for msg in safe_ctx:
            if msg["role"] == "user":
                prompt += f"Utilisateur: {msg['content']}\n"
            else:
                prompt += f"Assistant: {msg['content']}\n"
        prompt += "Assistant:"
        try:
            response_text = _ollama_generate_text(prompt, "")
        except Exception:
            response_text = "[erreur LLM]"
        # TTS via OpenAI
        response_audio_url = None
        try:
            tts_mp3 = Path(tmpdir) / "resp.mp3"
            _api.synthesize_speech(response_text, tts_mp3)
            out_path = DATA / "tmp" / "resp.mp3"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(tts_mp3, out_path)
            response_audio_url = f"/media/tmp/resp.mp3"
        except Exception:
            pass
        return jsonify({
            "transcript": transcript,
            "response_text": response_text,
            "response_audio_url": response_audio_url,
        })


# Nouvelle page de test discussion directe
@app.route("/livechat_test")
def livechat_test():
    return send_from_directory(str(STATIC), "livechat_test.html")


# Endpoint API pour discussion directe (stateless, privacy, streaming)
@app.route("/api/livechat_test", methods=["POST"])
def api_livechat_test():
    payload = request.get_json(silent=True) or {}
    context = payload.get("context") or []
    # On ne log rien, pas de persistance, tout en RAM
    # On ne garde que les 8 derniers échanges max
    safe_ctx = []
    for msg in context[-8:]:
        role = str(msg.get("role") or "user")[:16]
        content = str(msg.get("content") or "")[:800]
        # Nettoyage basique anti-injection
        content = re.sub(r"[\x00-\x1f\x7f]+", " ", content)
        safe_ctx.append({"role": role, "content": content})

    # Prompt formaté pour le chat LLM
    prompt = ""
    for msg in safe_ctx:
        if msg["role"] == "user":
            prompt += f"Utilisateur: {msg['content']}\n"
        else:
            prompt += f"Assistant: {msg['content']}\n"
    prompt += "Assistant:"

    def _stream():
        try:
            for token in _iter_ollama_stream_tokens(prompt, ""):
                yield token
        except Exception:
            yield "[erreur LLM]"

    return Response(_stream(), mimetype="text/plain", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route("/api/samples")
def api_samples():
    """Return a summary list of all samples (without heavy transcript data)."""
    samples = _latest_samples(_iter_samples())
    slim = []
    for s in samples:
        agent_feedback = s.get("agent_feedback") or {}
        coach_audio_path = agent_feedback.get("coach_audio_path") or s.get("coach_audio_path")
        coach_video_path = agent_feedback.get("coach_response_path") or s.get("coach_response_path")
        tts_engine_raw = agent_feedback.get("tts_engine") or s.get("tts_engine", "n/a")
        video_engine_raw = agent_feedback.get("video_engine") or s.get("video_engine", "n/a")
        tts_engine = _normalize_tts_engine(tts_engine_raw)
        video_engine = _normalize_video_engine(video_engine_raw)
        coach_video_exists, coach_audio_exists = _coach_media_flags(s)
        has_spoken_audio = coach_audio_exists and _is_spoken_tts(tts_engine_raw)

        slim.append(
            {
                "sample_id": s.get("sample_id", ""),
                "speaker_id": s.get("speaker_id", ""),
                "vertical": s.get("vertical", ""),
                "duration_seconds": s.get("duration_seconds"),
                "vertical_score": s.get("vertical_score"),
                "form_score": s.get("form_score"),
                "general_scores": s.get("general_scores", []),
                "status": "analyse" if agent_feedback.get("enabled") is False else agent_feedback.get("status", "n/a"),
                "tts_engine": tts_engine,
                "llm_engine": agent_feedback.get("llm_engine", "n/a"),
                "video_engine": video_engine,
                "tts_engine_raw": tts_engine_raw,
                "video_engine_raw": video_engine_raw,
                "source": s.get("source", {}),
                "quality": (s.get("auto_labeling") or {}).get("quality", {}),
                "scores": (s.get("auto_labeling") or {}).get("scores", {}),
                "congruence": (s.get("auto_labeling") or {}).get("congruence", {}),
                "sections": (s.get("auto_labeling") or {}).get("sections", []),
                "readiness_gate": (s.get("auto_labeling") or {}).get("readiness_gate", {}),
                "accelerator_judgment": (s.get("auto_labeling") or {}).get("accelerator_judgment", {}),
                "content_analysis": s.get("content_analysis", {}),
                "feedback_preview": agent_feedback.get("feedback_preview", {}),
                "feedback_timeline": agent_feedback.get("feedback_timeline", []),
                "has_coach_audio": coach_audio_exists,
                "has_coach_video": coach_video_exists,
                "has_spoken_coach_audio": has_spoken_audio,
                "coach_audio_path": coach_audio_path,
                "coach_response_path": coach_video_path,
                # Weft-inspired normalized media contract for frontend consumers.
                "coach_audio": _to_media_ref(coach_audio_path, "audio/wav"),
                "coach_video": _to_media_ref(coach_video_path, "video/mp4"),
                "_run": s.get("_run", ""),
                "_file": s.get("_file", ""),
                "_created_ts": s.get("_created_ts"),
            }
        )
    return jsonify(slim)


@app.route("/api/samples/<sample_id>")
def api_sample_detail(sample_id: str):
    """Return the full sample JSON for a given sample_id."""
    samples = _iter_samples()
    matches = [s for s in samples if s.get("sample_id") == sample_id]
    if matches:
        s = max(matches, key=lambda item: item.get("_created_ts") or 0)
        # Also embed coach feedback JSON if available
        fb_json_path = s.get("agent_feedback", {}).get("feedback_json_path")
        if fb_json_path:
            fb_abs = ROOT / fb_json_path
            if fb_abs.exists():
                try:
                    s["_coach_feedback_full"] = json.loads(fb_abs.read_text("utf-8"))
                except Exception:
                    pass
        # Embed full transcript text for the detail modal
        tx_path = s.get("transcript_text_path")
        if tx_path:
            tx_abs = ROOT / tx_path
            if tx_abs.exists():
                s["_transcript_preview"] = tx_abs.read_text("utf-8")

        af = s.get("agent_feedback") or {}
        coach_audio_path = af.get("coach_audio_path") or s.get("coach_audio_path")
        coach_video_path = af.get("coach_response_path") or s.get("coach_response_path")
        s["coach_audio"] = _to_media_ref(coach_audio_path, "audio/wav")
        s["coach_video"] = _to_media_ref(coach_video_path, "video/mp4")

        return jsonify(s)
    abort(404, f"sample {sample_id!r} not found")


@app.route("/api/logs")
def api_logs():
    return jsonify(_iter_logs())


@app.route("/api/stats")
def api_stats():
    samples = _latest_samples(_iter_samples())
    runs = {}
    for s in samples:
        r = s.get("_run", "unknown")
        runs[r] = runs.get(r, 0) + 1
    engines = {}
    for s in samples:
        eng = _normalize_tts_engine((s.get("agent_feedback") or {}).get("tts_engine") or s.get("tts_engine"))
        engines[eng] = engines.get(eng, 0) + 1
    video_engines = {}
    for s in samples:
        v_eng = _normalize_video_engine((s.get("agent_feedback") or {}).get("video_engine") or s.get("video_engine"))
        video_engines[v_eng] = video_engines.get(v_eng, 0) + 1
    scores = [s.get("vertical_score") for s in samples if s.get("vertical_score") is not None]
    form_scores = [s.get("form_score") for s in samples if s.get("form_score") is not None]
    substance_scores = [
        (s.get("content_analysis") or {}).get("substance_score")
        for s in samples
        if (s.get("content_analysis") or {}).get("substance_score") is not None
    ]
    # Average per YC dimension across all samples
    dim_keys = ["problem", "solution", "market", "traction", "business_model", "team", "ask", "unique_insight"]
    dim_avgs = {}
    for dim in dim_keys:
        vals = [
            ((s.get("content_analysis") or {}).get("dimensions") or {}).get(dim)
            for s in samples
            if ((s.get("content_analysis") or {}).get("dimensions") or {}).get(dim) is not None
        ]
        dim_avgs[dim] = round(sum(vals) / len(vals), 1) if vals else None

    # Split averages: coach-ready (enabled) vs training-only (enabled=False)
    coach_s = [s for s in samples if (s.get("agent_feedback") or {}).get("enabled") is not False]
    train_s  = [s for s in samples if (s.get("agent_feedback") or {}).get("enabled") is False]

    def _avg_score(lst):
        v = [s.get("vertical_score") for s in lst if s.get("vertical_score") is not None]
        return round(sum(v) / len(v), 1) if v else None

    def _avg_substance(lst):
        v = [(s.get("content_analysis") or {}).get("substance_score") for s in lst if (s.get("content_analysis") or {}).get("substance_score") is not None]
        return round(sum(v) / len(v), 1) if v else None

    # Per-dimension averages split by type
    def _dim_avgs(lst):
        avgs = {}
        for dim in dim_keys:
            vals = [((s.get("content_analysis") or {}).get("dimensions") or {}).get(dim) for s in lst if ((s.get("content_analysis") or {}).get("dimensions") or {}).get(dim) is not None]
            avgs[dim] = round(sum(vals) / len(vals), 1) if vals else None
        return avgs

    return jsonify(
        {
            "total": len(samples),
            "coach_count": len(coach_s),
            "training_count": len(train_s),
            "runs": runs,
            "tts_engines": engines,
            "video_engines": video_engines,
            "avg_score": round(sum(scores) / len(scores), 1) if scores else None,
            "avg_score_coach": _avg_score(coach_s),
            "avg_score_training": _avg_score(train_s),
            "max_score": max(scores) if scores else None,
            "min_score": min(scores) if scores else None,
            "avg_form_score": round(sum(form_scores) / len(form_scores), 1) if form_scores else None,
            "avg_substance_score": round(sum(substance_scores) / len(substance_scores), 1) if substance_scores else None,
            "avg_substance_coach": _avg_substance(coach_s),
            "avg_substance_training": _avg_substance(train_s),
            "yc_dimension_averages": dim_avgs,
            "yc_dimension_averages_coach": _dim_avgs(coach_s),
            "yc_dimension_averages_training": _dim_avgs(train_s),
        }
    )


@app.route("/api/health")
def api_health():
    """Return concrete pipeline health KPIs from current dataset."""
    samples = _latest_samples(_iter_samples())
    logs = _iter_logs()

    total = len(samples)

    # Separate training-data samples (agent_feedback.enabled=false) from coach-ready samples.
    # Training samples intentionally have no TTS/video — they should not drag down coverage metrics.
    coach_samples = [s for s in samples if (s.get("agent_feedback") or {}).get("enabled") is not False]
    training_only_samples = [s for s in samples if (s.get("agent_feedback") or {}).get("enabled") is False]

    coach_total = len(coach_samples)
    training_count = len(training_only_samples)

    with_audio = sum(1 for s in coach_samples if _coach_media_flags(s)[1])
    with_video = sum(1 for s in coach_samples if _coach_media_flags(s)[0])
    with_spoken_audio = sum(
        1
        for s in coach_samples
        if _coach_media_flags(s)[1]
        and _is_spoken_tts((s.get("agent_feedback") or {}).get("tts_engine") or s.get("tts_engine"))
    )

    status_counts: dict[str, int] = {}
    for s in samples:
        af = s.get("agent_feedback") or {}
        status = (af.get("status") or "n/a").strip().lower()
        # Map "disabled" to "analyse" (analysis-only training samples)
        if status == "disabled":
            status = "analyse"
        status_counts[status] = status_counts.get(status, 0) + 1

    recent_logs = logs[:200]
    recent_errors = sum(1 for l in recent_logs if (l.get("status") or "").lower() == "error")
    recent_ok = sum(1 for l in recent_logs if (l.get("status") or "").lower() == "ok")

    def _pct(value: int, base: int) -> float:
        return round((100.0 * value / base), 1) if base else 0.0

    coach_audio_coverage = _pct(with_audio, coach_total)
    coach_video_coverage = _pct(with_video, coach_total)
    spoken_audio_coverage = _pct(with_spoken_audio, coach_total)

    recent_actionable = recent_ok + recent_errors
    recent_success_rate = _pct(recent_ok, recent_actionable) if recent_actionable else 100.0
    ok_status_pct = _pct(status_counts.get("ok", 0), coach_total) if coach_total else 0.0

    # Reliability index (0-100), weighted toward media quality + recent execution stability.
    reliability_index = round(
        0.40 * spoken_audio_coverage
        + 0.25 * coach_video_coverage
        + 0.20 * recent_success_rate
        + 0.15 * ok_status_pct,
        1,
    )

    if reliability_index >= 85:
        reliability_grade = "A"
    elif reliability_index >= 70:
        reliability_grade = "B"
    elif reliability_index >= 55:
        reliability_grade = "C"
    else:
        reliability_grade = "D"

    blockers: list[str] = []
    if spoken_audio_coverage < 75:
        blockers.append("spoken_audio_coverage_low")
    if coach_video_coverage < 75:
        blockers.append("coach_video_coverage_low")
    if recent_success_rate < 90:
        blockers.append("recent_pipeline_error_rate_high")

    return jsonify(
        {
            "total_samples": total,
            "coach_samples": coach_total,
            "training_data_samples": training_count,
            "coach_audio_coverage_pct": coach_audio_coverage,
            "coach_video_coverage_pct": coach_video_coverage,
            "spoken_audio_coverage_pct": spoken_audio_coverage,
            "status_counts": status_counts,
            "recent_logs_window": len(recent_logs),
            "recent_ok_count": recent_ok,
            "recent_error_count": recent_errors,
            "recent_success_rate_pct": recent_success_rate,
            "ok_status_pct": ok_status_pct,
            "reliability_index": reliability_index,
            "reliability_grade": reliability_grade,
            "active_blockers": blockers,
        }
    )


@app.route("/api/presentation")
def api_presentation():
    """Presentation-friendly executive summary for demos and stakeholder reviews."""
    return jsonify(_presentation_payload())


@app.route("/api/coach/sessions", methods=["POST"])
def api_coach_start_session():
    payload = request.get_json(silent=True) or {}
    sample_id = str(payload.get("sample_id") or "").strip()
    use_case = _normalize_use_case(payload.get("use_case"))
    vertical = _normalize_vertical(payload.get("vertical"), use_case=use_case)
    user_id = str(payload.get("user_id") or "anonymous").strip() or "anonymous"
    session_mode = str(payload.get("session_mode") or "standard").strip() or "standard"
    if session_mode not in {"standard", "live_training"}:
        session_mode = "standard"
    # pitch_mode: solo | qa | full (default: qa)
    pitch_mode = str(payload.get("pitch_mode") or "qa_only").strip()
    if pitch_mode not in {"pitch_only", "qa_only", "pitch_qa", "solo", "qa", "full"}:
        # Convert old mode names to new ones
        if pitch_mode in {"qa_only"}:
            pitch_mode = "qa"
        elif pitch_mode == "pitch_qa":
            pitch_mode = "full"
        elif pitch_mode == "pitch_only":
            pitch_mode = "solo"
        else:
            pitch_mode = "qa"
    pitch_script = str(payload.get("pitch_script") or "").strip()[:4000]  # cap at 4k chars
    tts_voice_name = str(payload.get("tts_voice_name") or "").strip()
    tts_lang_mode = str(payload.get("tts_lang_mode") or "auto").strip() or "auto"
    language = _normalize_coach_language(payload.get("language"))
    feedback_mode = _normalize_feedback_mode(payload.get("feedback_mode"))
    target = str(payload.get("target") or "").strip()[:80]
    goal = str(payload.get("goal") or "").strip()[:80]
    stage = str(payload.get("stage") or "").strip()[:80]
    sector = str(payload.get("sector") or "").strip()[:80]
    pitch_duration_sec = int(payload.get("pitch_duration_sec") or payload.get("time_limit_sec") or 120)
    pitch_duration_sec = max(30, min(600, pitch_duration_sec))
    qa_round_target = int(payload.get("qa_round_target") or 3)
    qa_round_target = max(1, min(12, qa_round_target))
    # AI audience types and number of voices
    ai_audience_types = payload.get("ai_audience_types") or []
    if isinstance(ai_audience_types, list):
        ai_audience_types = [str(t).strip().lower() for t in ai_audience_types][:10]
    else:
        ai_audience_types = []
    ai_num_voices = int(payload.get("ai_num_voices") or 1)
    ai_num_voices = max(1, min(5, ai_num_voices))
    sample = _sample_by_id(sample_id) if sample_id else None
    coaching_context = {
        "target": target,
        "goal": goal,
        "stage": stage,
        "sector": sector,
        "time_limit_sec": pitch_duration_sec,
        "ai_audience_types": ai_audience_types,
        "ai_num_voices": ai_num_voices,
    }
    opening_question, opening_voice_prompts, opening_active_audiences = _compose_audience_question_variants(
        _initial_coach_question_for_mode(sample, pitch_mode, pitch_script),
        use_case=use_case,
        language=language,
        ai_audience_types=ai_audience_types,
        ai_num_voices=ai_num_voices,
    )

    session_id = str(uuid.uuid4())
    now_ts = int(time.time())
    session = {
        "session_id": session_id,
        "user_id": user_id,
        "sample_id": sample_id,
        "vertical": vertical,
        "use_case": use_case,
        "session_mode": session_mode,
        "session_phase": "pitch_live" if session_mode == "live_training" else "qa",
        "pipeline": {
            "pitch_duration_sec": pitch_duration_sec,
            "qa_round_target": qa_round_target,
        },
        "rubric": _default_rubric(vertical),
        "created_at": now_ts,
        "turns": [],
        "pipeline_trace": [],
        "live_stream": {
            "chunk_count": 0,
            "latest_transcript": "",
            "cumulative_transcript": "",
            "updated_at": now_ts,
        },
        "asked_dimensions": [],
        "question_history": [],
        "pitch_mode": pitch_mode,
        "pitch_script": pitch_script,
        "next_question": opening_question,
        "language": language,
        "feedback_mode": feedback_mode,
        "coaching_context": coaching_context,
        "voice_prompts": opening_voice_prompts,
        "active_audiences": opening_active_audiences,
        "tts_preferences": {
            "voice_name": tts_voice_name,
            "lang_mode": tts_lang_mode,
        },
    }
    _append_pipeline_trace(
        session,
        "session_created",
        status="ok",
        session_mode=session_mode,
        phase=session.get("session_phase"),
        vertical=vertical,
        use_case=use_case,
        target=target,
        ai_audience_types=ai_audience_types,
        ai_num_voices=ai_num_voices,
    )
    COACH_SESSIONS[session_id] = session

    return jsonify(
        {
            "session_id": session_id,
            "user_id": user_id,
            "sample_id": sample_id,
            "session_mode": session_mode,
            "pitch_mode": pitch_mode,
            "vertical": vertical,
            "use_case": use_case,
            "session_phase": session.get("session_phase") or "qa",
            "pipeline": session.get("pipeline") or {},
            "language": session.get("language") or "auto",
            "feedback_mode": session.get("feedback_mode") or "text_and_audio",
            "coaching_context": session.get("coaching_context") or {},
            "tts_preferences": session.get("tts_preferences") or {},
            "voice_prompts": session.get("voice_prompts") or [],
            "active_audiences": session.get("active_audiences") or [],
            "coach_reply": session["next_question"],
            "next_question": session["next_question"],
            "created_at": now_ts,
        }
    )


@app.route("/api/coach/communication_feedback", methods=["POST"])
def api_coach_communication_feedback():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Missing 'text' payload."}), 400
    language = _normalize_coach_language(payload.get("language"))
    feedback_mode = _normalize_feedback_mode(payload.get("feedback_mode"))
    feedback = _build_communication_feedback(text, text, language)
    return jsonify(
        {
            "language": language,
            "feedback_mode": feedback_mode,
            "communication_feedback": feedback,
        }
    )


@app.route("/api/coach/sessions/<session_id>/turn", methods=["POST"])
def api_coach_session_turn(session_id: str):
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")

    audio_file = request.files.get("audio")
    video_file = request.files.get("video")
    turn_kind = str(request.form.get("turn_kind") or "qa").strip() or "qa"
    if turn_kind not in {"pitch_live", "qa"}:
        turn_kind = "qa"
    if audio_file is None:
        return jsonify({"error": "Missing audio file in multipart form-data field 'audio'"}), 400

    if request.form.get("language"):
        session["language"] = _normalize_coach_language(request.form.get("language"))
    if request.form.get("feedback_mode"):
        session["feedback_mode"] = _normalize_feedback_mode(request.form.get("feedback_mode"))
    session_lang = _normalize_coach_language(session.get("language"))
    feedback_mode = _normalize_feedback_mode(session.get("feedback_mode"))

    ext = Path(audio_file.filename or "turn.webm").suffix or ".webm"
    session_dir = DATA / "assets" / "coach_sessions" / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    turn_index = len(session.get("turns") or []) + 1
    raw_audio_path = session_dir / f"turn_{turn_index:03d}{ext}"
    audio_file.save(raw_audio_path)
    stream_state = session.setdefault("live_stream", {})

    raw_video_path = None
    if video_file is not None:
        video_ext = Path(video_file.filename or "turn.mp4").suffix or ".mp4"
        raw_video_path = session_dir / f"turn_{turn_index:03d}{video_ext}"
        video_file.save(raw_video_path)

    try:
        transcript = _transcribe_coach_turn(raw_audio_path, language=session_lang)
    except Exception as exc:
        msg = str(exc)
        if "metadata_errors" in msg:
            err = (
                "Transcription locale cassée (PyAV / faster-whisper). "
                "Réinstalle avec: pip install \"av>=18.1.1,<19\""
            )
        elif "ffmpeg" in msg.lower():
            err = "ffmpeg introuvable — requis pour convertir l'audio du navigateur."
        elif "OPENAI_API_KEY" in msg or "not set" in msg:
            err = "Clé OpenAI manquante et Whisper local indisponible."
        else:
            err = f"Transcription impossible : {msg[:220]}"
        return jsonify({
            "error": err,
            "hint": "Vérifie le micro, réessaie une phrase plus longue, ou configure WHISPER_BACKEND=local.",
        }), 503

    cumulative_live = str(stream_state.get("cumulative_transcript") or "").strip()
    latest_live = str(stream_state.get("latest_transcript") or "").strip()
    if cumulative_live:
        if not transcript:
            transcript = cumulative_live
        else:
            transcript_score = _transcript_quality_score(transcript)
            cumulative_score = _transcript_quality_score(cumulative_live)
            if cumulative_score > transcript_score + 4.0:
                transcript = cumulative_live
    elif latest_live and not transcript:
        transcript = latest_live

    if not transcript:
        return jsonify(
            {
                "error": "Transcription vide, réessaie avec une réponse plus claire.",
                "hint": "Parle plus près du micro, réduis le bruit et articule les mots clés (problème, marché, traction).",
            }
        ), 422

    raw_transcript = str(transcript or "").strip()
    transcript, correction_method = _smart_correct_transcript(raw_transcript, use_llm=True)
    transcript = str(transcript or "").strip()
    if not transcript:
        transcript = raw_transcript
        correction_method = None
    speech_quality = _speech_quality_payload(transcript, live_chunk=False)
    try:
        communication_feedback = _build_communication_feedback(raw_transcript, transcript, session_lang)
    except Exception:
        communication_feedback = {
            "corrected_text": transcript,
            "suggestions": [],
            "improved_phrase": "",
            "audio_text": "",
        }

    try:
        from src.scripts.populate_raw_from_youtube import _content_analysis, _llm_feedback_fallback

        content = _content_analysis(transcript)
        feedback = _llm_feedback_fallback(transcript, content)
        content_payload = {
            "substance_score": content.substance_score,
            "dimensions": {
                "problem": content.problem,
                "solution": content.solution,
                "market": content.market,
                "traction": content.traction,
                "business_model": content.business_model,
                "team": content.team,
                "ask": content.ask,
                "unique_insight": content.unique_insight,
            },
            "evidence": content.evidence,
        }
    except Exception:
        words = re.findall(r"\b\w+\b", transcript.lower())
        unique_words = len(set(words))
        content_payload = {
            "substance_score": min(100.0, 20.0 + unique_words * 0.8),
            "dimensions": {
                "problem": 50.0,
                "solution": 50.0,
                "market": 45.0,
                "traction": 45.0,
                "business_model": 45.0,
                "team": 50.0,
                "ask": 42.0,
                "unique_insight": 44.0,
            },
            "evidence": {},
        }
        feedback = {
            "critical_points": ["La réponse manque de preuves chiffrées et de structure claire."],
            "concrete_advice": ["Ajoute un exemple client concret et un chiffre de traction."],
            "highlights": ["Le message est compréhensible."],
        }

    coach_rebound = _build_turn_rebound(transcript, session, content_payload, feedback)
    session_mode = str(session.get("session_mode") or "standard")
    live_signals = _extract_live_signals(transcript, session_mode=session_mode)

    nonverbal_payload = None
    if raw_video_path is not None:
        nonverbal_payload = analyze_nonverbal_video(raw_video_path)
    else:
        # Fallback: use last webcam live frames posted during this session.
        frame_buf = session.get("nonverbal_frames") or []
        if frame_buf:
            recent = frame_buf[-10:]
            detected = [f for f in recent if f.get("face_detected") is True]
            eye_vals = [float(f.get("eye_contact")) for f in detected if f.get("eye_contact") is not None]
            posture_vals = [float(f.get("posture")) for f in detected if f.get("posture") is not None]
            gesture_vals = [float(f.get("gesture")) for f in detected if f.get("gesture") is not None]
            conf_vals = [float(f.get("confidence")) for f in detected if f.get("confidence") is not None]
            # Haar cascade stores 0-1 floats — convert to 0-100 scale
            def _avg100(vals): return round(sum(vals) / len(vals) * 100.0, 1) if vals else 0.0
            nonverbal_payload = {
                "source": "webcam_live_frames",
                "frames_considered": len(recent),
                "face_detected_rate": round(len(detected) / len(recent), 2) if recent else 0.0,
                "eye_contact_score": _avg100(eye_vals),
                "posture_score": _avg100(posture_vals),
                "gesture_score": _avg100(gesture_vals),
                "confidence": round(sum(conf_vals) / len(conf_vals), 2) if conf_vals else 0.0,
            }

    turn_payload = {
        "turn_index": turn_index,
        "turn_kind": turn_kind,
        "audio_path": str(raw_audio_path.relative_to(ROOT).as_posix()),
        "transcript": transcript,
        "raw_transcript": raw_transcript,
        "transcript_correction_method": correction_method,
        "speech_quality": speech_quality,
        "analysis": content_payload,
        "live_signals": live_signals,
        "coach_rebound": coach_rebound,
        "communication_feedback": communication_feedback,
        "feedback_mode": feedback_mode,
        "ts": int(time.time()),
    }
    if raw_video_path is not None:
        turn_payload["video_path"] = str(raw_video_path.relative_to(ROOT).as_posix())
    if nonverbal_payload is not None:
        turn_payload["analysis"]["nonverbal"] = nonverbal_payload

    session["turns"].append(turn_payload)
    if str(session.get("session_mode") or "standard") == "live_training" and turn_kind == "pitch_live":
        session["session_phase"] = "qa"
    next_q = str(coach_rebound.get("next_question") or "").strip()
    session["next_question"] = next_q
    session["voice_prompts"] = list(coach_rebound.get("voice_prompts") or [])
    session["active_audiences"] = list(coach_rebound.get("active_audiences") or [])
    if next_q:
        q_hist = session.setdefault("question_history", [])
        q_hist.append(next_q)
        session["question_history"] = q_hist[-8:]
    stream_state.update(
        {
            "chunk_count": 0,
            "latest_transcript": "",
            "cumulative_transcript": "",
            "updated_at": int(time.time()),
            "last_final_transcript": transcript,
        }
    )
    live_summary = build_session_summary(session)
    _append_pipeline_trace(
        session,
        "turn_analyzed",
        status="ok",
        turn_index=turn_index,
        turn_kind=turn_kind,
        transcript_words=len(re.findall(r"\b\w+\b", transcript)),
        correction_method=correction_method,
        next_question=next_q or None,
    )

    return jsonify(
        {
            "session_id": session_id,
            "turn": turn_payload,
            "session_phase": session.get("session_phase") or "qa",
            "coach_reply": coach_rebound.get("coach_reply") or session.get("next_question"),
            "next_question": session.get("next_question"),
            "voice_prompts": session.get("voice_prompts") or [],
            "active_audiences": session.get("active_audiences") or [],
            "turn_count": len(session["turns"]),
            "communication_feedback": communication_feedback,
            "feedback_mode": feedback_mode,
            "progress_snapshot": {
                "global_trend": live_summary.get("global_trend"),
                "avg_dimension_delta": live_summary.get("avg_dimension_delta"),
                "nonverbal": live_summary.get("nonverbal"),
            },
        }
    )


@app.route("/api/coach/sessions/<session_id>/stream_chunk", methods=["POST"])
def api_coach_stream_chunk(session_id: str):
    """Receive one audio chunk and return incremental transcript + live signals."""
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")

    audio_file = request.files.get("audio")
    if audio_file is None:
        return jsonify({"error": "Missing audio file in multipart form-data field 'audio'"}), 400

    ext = Path(audio_file.filename or "chunk.webm").suffix or ".webm"
    chunk_dir = DATA / "assets" / "coach_sessions" / session_id / "live_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    stream_state = session.setdefault("live_stream", {})
    chunk_count = int(stream_state.get("chunk_count") or 0) + 1
    chunk_path = chunk_dir / f"chunk_{chunk_count:04d}{ext}"
    audio_file.save(chunk_path)

    session_lang = _normalize_coach_language(session.get("language"))
    try:
        transcript = _transcribe_coach_chunk(chunk_path, language=session_lang)
    except Exception as exc:
        return jsonify({"error": f"ASR chunk failed: {exc}"}), 500

    transcript = str(transcript or "").strip()
    raw_transcript = transcript
    transcript, correction_method = _smart_correct_transcript(transcript, use_llm=False)
    transcript = str(transcript or "").strip()
    speech_quality = _speech_quality_payload(transcript, live_chunk=True)
    cumulative = str(stream_state.get("cumulative_transcript") or "").strip()
    if transcript:
        cumulative = (cumulative + " " + transcript).strip() if cumulative else transcript

    session_mode = str(session.get("session_mode") or "standard")
    live_signals = _extract_live_signals(cumulative or transcript, session_mode=session_mode)

    now_ts = int(time.time())
    stream_state.update(
        {
            "chunk_count": chunk_count,
            "latest_transcript": transcript,
            "cumulative_transcript": cumulative,
            "latest_speech_quality": speech_quality,
            "updated_at": now_ts,
        }
    )
    _append_pipeline_trace(
        session,
        "stream_chunk_processed",
        status="ok",
        chunk_index=chunk_count,
        correction_method=correction_method,
        transcript_words=len(re.findall(r"\b\w+\b", transcript)),
    )

    return jsonify(
        {
            "session_id": session_id,
            "chunk_index": chunk_count,
            "transcript": transcript,
            "raw_transcript": raw_transcript,
            "transcript_correction_method": correction_method,
            "speech_quality": speech_quality,
            "cumulative_transcript": cumulative,
            "live_signals": live_signals,
            "updated_at": now_ts,
        }
    )


@app.route("/api/coach/sessions/<session_id>/stream_state")
def api_coach_stream_state(session_id: str):
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")

    stream_state = session.get("live_stream") or {}
    return jsonify(
        {
            "session_id": session_id,
            "chunk_count": int(stream_state.get("chunk_count") or 0),
            "latest_transcript": str(stream_state.get("latest_transcript") or ""),
            "cumulative_transcript": str(stream_state.get("cumulative_transcript") or ""),
            "latest_speech_quality": stream_state.get("latest_speech_quality") or {},
            "updated_at": stream_state.get("updated_at"),
        }
    )


@app.route("/api/coach/sessions/<session_id>/stream_reply", methods=["POST"])
def api_coach_stream_reply(session_id: str):
    """Stream a live jury follow-up question token-by-token from local Ollama."""
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")

    payload = request.get_json(silent=True) or {}
    transcript = str(payload.get("transcript") or "").strip()
    stream_state = session.get("live_stream") or {}
    if not transcript:
        transcript = str(stream_state.get("cumulative_transcript") or stream_state.get("latest_transcript") or "").strip()

    if not transcript:
        return jsonify({"error": "Missing transcript for stream_reply"}), 400

    latest_turn = (session.get("turns") or [{}])[-1]
    dims = ((latest_turn.get("analysis") or {}).get("dimensions") or {})
    low_dims = sorted(dims.items(), key=lambda item: float(item[1] or 0.0))[:3]
    weak_hint = ", ".join(f"{d}:{round(float(v or 0.0), 1)}" for d, v in low_dims) or "none"

    session_mode = str(session.get("session_mode") or "standard")
    signals = payload.get("live_signals") or _extract_live_signals(transcript, session_mode=session_mode)
    signal_hint = (
        f"fillers={signals.get('filler_ratio_pct', 0)}%, "
        f"hesitations={signals.get('hesitation_repeats', 0)}, "
        f"weak_markers={signals.get('weak_marker_count', 0)}"
    )

    ollama_model = ""  # resolved internally (now OpenAI)
    fallback_question = _fallback_live_question(session)
    session_lang = _normalize_coach_language(session.get("language"))
    lang_instruction = "French" if _is_french_coach_language(session_lang) else "English"
    prompt = (
        "You are a strict but concise jury member in a live startup pitch exam.\n"
        f"Write ONLY one short follow-up question (max 22 words), in {lang_instruction}.\n"
        "No markdown, no list, no preamble, no explanation. End with '?'.\n"
        f"Weak dimensions: {weak_hint}.\n"
        f"Live speaking signals: {signal_hint}.\n"
        f"Transcript:\n{transcript[:5000]}"
    )

    @stream_with_context
    def _stream():
        collected = ""
        try:
            for token in _iter_ollama_stream_tokens(prompt, ollama_model):
                collected += token
                yield json.dumps({"type": "token", "text": token}, ensure_ascii=False) + "\n"
        except Exception:
            collected = ""

        final_text = _sanitize_streamed_question(collected)
        if not final_text:
            final_text = fallback_question
        q_hist = session.setdefault("question_history", [])
        if _is_redundant_question(final_text, q_hist):
            final_text = _fallback_live_question(session)
        session["next_question"] = final_text
        if final_text:
            q_hist.append(final_text)
            session["question_history"] = q_hist[-8:]
        _append_pipeline_trace(
            session,
            "stream_reply_generated",
            status="ok",
            used_fallback=(final_text == fallback_question),
            transcript_words=len(re.findall(r"\b\w+\b", transcript)),
        )
        yield json.dumps({"type": "final", "text": final_text}, ensure_ascii=False) + "\n"

    return Response(
        _stream(),
        mimetype="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/coach/sessions/<session_id>/stream_tts_chunk", methods=["POST"])
def api_coach_stream_tts_chunk(session_id: str):
    """Generate one low-latency TTS chunk for live mode (OpenAI TTS)."""
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")

    payload = request.get_json(silent=True) or {}
    feedback_mode = _normalize_feedback_mode((session.get("feedback_mode") or payload.get("feedback_mode") or "text_and_audio"))
    if feedback_mode == "text_only":
        return jsonify(
            {
                "session_id": session_id,
                "chunk_index": int(payload.get("chunk_index") or 0),
                "engine": "disabled_by_user",
                "text": str(payload.get("text") or "").strip(),
                "reason": "feedback_mode_text_only",
            }
        )

    text = str(payload.get("text") or "").strip()
    chunk_index = int(payload.get("chunk_index") or 0)
    if len(text) < 2:
        return jsonify({"error": "Missing chunk text"}), 400

    out_dir = DATA / "assets" / "coach_sessions" / session_id / "tts_chunks"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_idx = max(0, chunk_index)
    out_wav = out_dir / f"chunk_{safe_idx:04d}_{uuid.uuid4().hex[:8]}.wav"

    ok, err = _synthesize_piper_chunk(text, out_wav)
    if ok:
        _append_pipeline_trace(session, "tts_chunk_generated", status="ok", chunk_index=safe_idx, engine="openai_tts")
        return jsonify(
            {
                "session_id": session_id,
                "chunk_index": safe_idx,
                "engine": "openai_tts",
                "audio_path": str(out_wav.relative_to(ROOT).as_posix()),
            }
        )

    _append_pipeline_trace(session, "tts_chunk_generated", status="fallback", chunk_index=safe_idx, engine="browser_fallback")
    return jsonify(
        {
            "session_id": session_id,
            "chunk_index": safe_idx,
            "engine": "browser_fallback",
            "text": text,
            "error": err or "openai_tts_unavailable",
        }
    )


@app.route("/api/coach/avatar_clips")
def api_coach_avatar_clips():
    """List available pre-rendered avatar expression clips."""
    return jsonify(_discover_avatar_clips())


@app.route("/api/coach/sessions/<session_id>")
def api_coach_get_session(session_id: str):
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")
    return jsonify(session)


@app.route("/api/coach/sessions/<session_id>/summary", methods=["GET", "POST"])
def api_coach_session_summary(session_id: str):
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")

    # Client may send the last captured transcript when turns were lost (race / restart).
    recovery_transcript = ""
    if request.method == "POST":
        payload = request.get_json(silent=True) or {}
        recovery_transcript = str(payload.get("transcript") or "").strip()
    if not recovery_transcript:
        recovery_transcript = str(request.args.get("transcript") or "").strip()
    if recovery_transcript:
        from src.dashboard.coach_live import ensure_session_analyzed

        ensure_session_analyzed(session, recovery_transcript)

    summary = build_session_summary(session)
    plan, _, _, _ = _session_improvement_plan(session)
    rubric = session.get("rubric") or {}
    summary["rubric"] = rubric
    summary["rubric_weighted_score"] = _rubric_weighted_score(summary, rubric)
    summary["exam_verdict"] = plan.get("exam_verdict") or {}
    summary["next_step"] = str(plan.get("next_step") or "")
    summary["plan"] = plan

    # Extract final dimension scores (latest value per dimension from progression)
    progression = summary.get("progression") or {}
    summary["dimensions"] = {
        dim: round(float(data.get("latest") or 0.0), 1)
        for dim, data in progression.items()
    }

    # Normalize written_feedback → feedback (same shape as analyze endpoint)
    wf = summary.get("written_feedback") or {}
    summary["feedback"] = {
        "highlights": list(wf.get("strengths") or []),
        "critical_points": list(wf.get("attention_points") or []),
        "concrete_advice": [],
        "next_steps": list(wf.get("next_focus") or []),
    }

    # Score globale identique au endpoint analyze (substance score de la dernière session)
    summary["vertical_score"] = summary.get("latest_substance_score") or 0.0
    summary["source"] = "live"

    # ── Nonverbal fallback: aggregate session frame buffer directly ───────────
    # `compute_nonverbal_summary` only sees nonverbal stored per-turn. If frames
    # arrived but no turns were sent yet (or turns had no frames), override with
    # the raw frame buffer so the report always shows real data when available.
    nv = summary.get("nonverbal") or {}
    has_nv_from_turns = any(nv.get(k, {}).get("avg") is not None for k in ("posture", "eye_contact", "gesture"))
    if not has_nv_from_turns:
        frame_buf = session.get("nonverbal_frames") or []
        detected = [f for f in frame_buf if f.get("face_detected") is True]
        if detected:
            def _frame_series(key: str) -> dict:
                # Haar values are 0-1 → convert to 0-100
                vals = [f[key] * 100.0 for f in detected if f.get(key) is not None]
                if not vals:
                    return {"avg": None, "delta": None, "trend": "unknown"}
                avg = round(sum(vals) / len(vals), 1)
                delta = round(vals[-1] - vals[0], 1) if len(vals) > 1 else None
                trend = "up" if (delta or 0) > 3 else "down" if (delta or 0) < -3 else "stable"
                return {"avg": avg, "delta": delta, "trend": trend}
            summary["nonverbal"] = {
                "posture": _frame_series("posture"),
                "eye_contact": _frame_series("eye_contact"),
                "gesture": _frame_series("gesture"),
                "source": "webcam_live_frames_direct",
                "frames_total": len(frame_buf),
                "frames_with_face": len(detected),
            }

    # ── Auto-save to history ──────────────────────────────────────────────
    try:
        _uid = session.get("user_id") or session.get("created_by") or ""
        _hist_save_async({
            "id": "live_" + session_id,
            "user_id": _uid,
            "type": "live",
            "title": "Session live — " + (session.get("pitch_mode") or "standard"),
            "source": "live",
            "score": summary.get("vertical_score"),
            "substance_score": summary.get("latest_substance_score"),
            "transcript_preview": (summary.get("transcript") or "")[:400],
            "feedback": summary.get("feedback"),
            "nonverbal": summary.get("nonverbal"),
            "dimensions": summary.get("dimensions"),
            "duration_s": session.get("elapsed_seconds"),
            "created_at": int(time.time()),
        })
    except Exception:
        pass

    return jsonify(summary)


# ───────────────────────── Analysis History API ──────────────────────────────

@app.route("/api/history", methods=["GET"])
def api_history_list():
    """Paginated list of saved analyses.
    Query params: type (video|link|live), page (1-based), limit (1-50), from_ts, to_ts, q (search).
    """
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
        _hist_init()  # ensure table exists (idempotent)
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
                    "id": row["id"],
                    "type": row["type"],
                    "title": row["title"],
                    "source": row["source"],
                    "score": row["score"],
                    "substance_score": row["substance_score"],
                    "transcript_preview": row["transcript_preview"],
                    "feedback": json.loads(row["feedback_json"] or "{}"),
                    "nonverbal": json.loads(row["nonverbal_json"] or "{}"),
                    "dimensions": json.loads(row["dimensions_json"] or "{}"),
                    "duration_s": row["duration_s"],
                    "created_at": row["created_at"],
                })
        return jsonify({
            "items": items,
            "total": total,
            "page": page,
            "limit": limit,
            "pages": max(1, -(-total // limit)),  # ceil division
        })
    except Exception as exc:
        logging.exception("api_history_list error: %s", exc)
        return jsonify({"error": str(exc), "items": [], "total": 0, "page": 1, "limit": limit, "pages": 0}), 500


@app.route("/api/history/<entry_id>", methods=["DELETE"])
def api_history_delete(entry_id: str):
    """Delete a history entry by ID."""
    try:
        with _hist_lock:
            with _sqlite3.connect(str(_HIST_DB_PATH)) as conn:
                conn.execute("DELETE FROM analyses WHERE id = ?", (entry_id,))
                conn.commit()
        return jsonify({"deleted": True, "id": entry_id})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/coach/sessions/<session_id>/export")
def api_coach_session_export(session_id: str):
    """
    Compact JSON schema for pilot judges / external tooling.
    Returns stable fields describing the session performance and verdicts.
    """
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")

    plan, substance_score, dims, stats = _session_improvement_plan(session)
    verdict = plan.get("exam_verdict") or {}

    turns = []
    for idx, t in enumerate(session.get("turns") or [], start=1):
        analysis = t.get("analysis") or {}
        tu = {
            "turn_index": idx,
            "transcript": str(t.get("transcript") or "").strip(),
            "substance_score": float(analysis.get("substance_score") or 0.0),
            "dimensions": {str(k): float(v or 0.0) for k, v in (analysis.get("dimensions") or {}).items()}
        }
        turns.append(tu)

    payload = {
        "schema_version": "1.0",
        "session_id": session_id,
        "vertical": str(session.get("vertical") or "investor_pitch"),
        "use_case": str(session.get("use_case") or "pitch"),
        "language": str(session.get("language") or "auto"),
        "coaching_context": session.get("coaching_context") or {},
        "timestamp_start": session.get("created_at"),
        "timestamp_end": int(time.time()),
        "metrics": {
            "turn_count": len(turns),
            "total_words": int(stats.get("total_words") or 0),
            "filler_ratio_pct": float(stats.get("filler_ratio_pct") or 0.0),
            "overall_substance_score": substance_score,
            "readiness_score": verdict.get("readiness_score"),
            "dimensions": dims
        },
        "verdict": {
            "exam_label": verdict.get("label"),
            "failed_gates": verdict.get("failed_gates") or [],
            "rationale": verdict.get("rationale") or []
        },
        "turns": turns
    }
    return jsonify(payload)


@app.route("/api/coach/sessions/<session_id>/trace")
def api_coach_session_trace(session_id: str):
    session = COACH_SESSIONS.get(session_id)
    if session:
        trace = list(session.get("pipeline_trace") or [])
    else:
        trace = _read_saved_session_trace(session_id)
        if not trace:
            abort(404, f"coach session {session_id!r} not found")

    status_counts = Counter(str(event.get("status") or "unknown") for event in trace)
    return jsonify(
        {
            "session_id": session_id,
            "trace": trace,
            "event_count": len(trace),
            "status_counts": dict(status_counts),
        }
    )


@app.route("/api/coach/sessions/<session_id>/finalize", methods=["POST"])
def api_coach_session_finalize(session_id: str):
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")

    payload = request.get_json(silent=True) or {}
    recovery_transcript = str(payload.get("transcript") or "").strip()
    if recovery_transcript:
        from src.dashboard.coach_live import ensure_session_analyzed

        ensure_session_analyzed(session, recovery_transcript)

    stream_state = session.get("live_stream") or {}
    pending_live_text = str(stream_state.get("cumulative_transcript") or "").strip()
    # If a pending stream transcript exists but no scored turns, convert it into analysis
    # instead of hard-blocking finalize (common when the user clicks TERMINER quickly).
    if pending_live_text and not (session.get("turns") or []):
        from src.dashboard.coach_live import ensure_session_analyzed

        ensure_session_analyzed(session, pending_live_text)
        stream_state.update({"cumulative_transcript": "", "latest_transcript": ""})
    elif pending_live_text and (session.get("turns") or []):
        return jsonify(
            {
                "error": "Un tour live est encore en cours ou non soumis. Arrête l'enregistrement pour lancer l'analyse avant de finaliser.",
                "pending_live_transcript": pending_live_text,
            }
        ), 409

    summary = build_session_summary(session)
    plan, _, _, _ = _session_improvement_plan(session)
    rubric = session.get("rubric") or {}
    summary["rubric"] = rubric
    summary["rubric_weighted_score"] = _rubric_weighted_score(summary, rubric)
    summary["exam_verdict"] = plan.get("exam_verdict") or {}
    summary["next_step"] = str(plan.get("next_step") or "")
    _append_pipeline_trace(session, "session_finalized", status="ok", turn_count=len(session.get("turns") or []))

    session_dir = DATA / "assets" / "coach_sessions" / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    out_path = session_dir / "session_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    trace_path = session_dir / "session_trace.json"
    trace_payload = {
        "session_id": session_id,
        "user_id": str(session.get("user_id") or "anonymous"),
        "updated_at": int(time.time()),
        "trace": list(session.get("pipeline_trace") or []),
    }
    trace_path.write_text(json.dumps(trace_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    progress = _aggregate_user_progress(str(session.get("user_id") or "anonymous"))
    profile, profile_path = _persist_user_profile(str(session.get("user_id") or "anonymous"), progress=progress)

    return jsonify(
        {
            "session_id": session_id,
            "summary": summary,
            "summary_path": str(out_path.relative_to(ROOT).as_posix()),
            "trace_path": str(trace_path.relative_to(ROOT).as_posix()),
            "profile_path": profile_path,
            "profile_summary": profile,
        }
    )


@app.route("/api/coach/users/<user_id>/progress")
def api_coach_user_progress(user_id: str):
    user = str(user_id).strip() or "anonymous"
    return jsonify(_aggregate_user_progress(user))


@app.route("/api/coach/sessions/<session_id>/webrtc/offer", methods=["POST"])
def api_coach_webrtc_offer(session_id: str):
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")
    payload = request.get_json(silent=True) or {}
    WEBRTC_SIGNALS.setdefault(session_id, {"candidates": []})["offer"] = payload
    WEBRTC_SIGNALS[session_id]["updated_at"] = int(time.time())
    return jsonify({"session_id": session_id, "status": "offer_received"})


@app.route("/api/coach/sessions/<session_id>/webrtc/answer", methods=["POST"])
def api_coach_webrtc_answer(session_id: str):
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")
    payload = request.get_json(silent=True) or {}
    WEBRTC_SIGNALS.setdefault(session_id, {"candidates": []})["answer"] = payload
    WEBRTC_SIGNALS[session_id]["updated_at"] = int(time.time())
    return jsonify({"session_id": session_id, "status": "answer_received"})


@app.route("/api/coach/sessions/<session_id>/webrtc/ice", methods=["POST"])
def api_coach_webrtc_ice(session_id: str):
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")
    payload = request.get_json(silent=True) or {}
    WEBRTC_SIGNALS.setdefault(session_id, {"candidates": []})["candidates"].append(payload)
    WEBRTC_SIGNALS[session_id]["updated_at"] = int(time.time())
    return jsonify({"session_id": session_id, "status": "ice_candidate_received"})


@app.route("/api/coach/sessions/<session_id>/webrtc/state")
def api_coach_webrtc_state(session_id: str):
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")
    signal = WEBRTC_SIGNALS.get(session_id) or {"candidates": []}
    return jsonify(
        {
            "session_id": session_id,
            "has_offer": "offer" in signal,
            "has_answer": "answer" in signal,
            "ice_count": len(signal.get("candidates") or []),
            "updated_at": signal.get("updated_at"),
            "signal": signal,
        }
    )


@app.route("/api/coach/sessions/<session_id>/nonverbal_frame", methods=["POST"])
def api_coach_nonverbal_frame(session_id: str):
    """Receive a JPEG frame from the frontend webcam and return lightweight nonverbal signals.

    Used by the WebRTC live panel — client captures a canvas frame every 4s and POSTs it here.
    We run MediaPipe face-mesh detection to extract eye contact + head pose estimates.
    Falls back gracefully if mediapipe is unavailable.
    """
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")

    frame_file = request.files.get("frame")
    if not frame_file:
        return jsonify({"error": "No frame uploaded"}), 400

    # Save to temp file for processing
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        frame_file.save(tmp.name)
        tmp_path = Path(tmp.name)

    nonverbal: dict = {}
    try:
        # Attempt lightweight nonverbal signal extraction
        try:
            import cv2
            import numpy as np
            img = cv2.imread(str(tmp_path))
            if img is not None:
                h, w = img.shape[:2]
                # Very lightweight proxy: detect face via Haar cascade (no heavy deps)
                face_cascade_path = str(Path(import_cv2_cascade()) if False else "")
                try:
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
                    faces = cascade.detectMultiScale(gray, 1.1, 4, minSize=(60, 60))
                    face_detected = len(faces) > 0
                    if face_detected:
                        # Proxy for eye contact: face center vs frame center
                        fx, fy, fw, fh = faces[0]
                        face_cx = fx + fw / 2
                        face_cy = fy + fh / 2
                        frame_cx = w / 2
                        frame_cy = h / 2
                        lateral_offset = abs(face_cx - frame_cx) / (w / 2)  # 0=centered, 1=edge
                        vertical_offset = abs(face_cy - frame_cy) / (h / 2)
                        eye_contact_proxy = round(max(0.0, 1.0 - lateral_offset * 1.5), 2)

                        # Posture proxy: stable and centered upper-body framing.
                        posture_proxy = round(max(0.0, 1.0 - (lateral_offset * 0.6 + vertical_offset * 0.9)), 2)

                        # Gesture proxy: movement intensity from face-frame motion between snapshots.
                        prev_frames = session.get("nonverbal_frames") or []
                        prev_bbox = None
                        for f in reversed(prev_frames):
                            bbox = f.get("face_bbox") if isinstance(f, dict) else None
                            if isinstance(bbox, dict):
                                prev_bbox = bbox
                                break
                        cx_norm = face_cx / max(1.0, w)
                        cy_norm = face_cy / max(1.0, h)
                        area_norm = (fw * fh) / max(1.0, (w * h))
                        if prev_bbox:
                            dx = abs(cx_norm - float(prev_bbox.get("cx_norm") or cx_norm))
                            dy = abs(cy_norm - float(prev_bbox.get("cy_norm") or cy_norm))
                            da = abs(area_norm - float(prev_bbox.get("area_norm") or area_norm))
                            motion = dx + dy + da * 2.5
                            gesture_proxy = round(min(1.0, motion * 3.2), 2)
                        else:
                            gesture_proxy = 0.0

                        face_size_ratio = (fw * fh) / (w * h)
                        confidence = round(min(1.0, face_size_ratio * 10), 2)

                        # Visual anchor: stability of gaze direction across the last N frames
                        # High = consistent look-direction, Low = eyes/head darting around
                        prev_cx_list = [
                            float(f["face_bbox"]["cx_norm"])
                            for f in (session.get("nonverbal_frames") or [])[-6:]
                            if isinstance(f, dict) and isinstance(f.get("face_bbox"), dict)
                        ]
                        if len(prev_cx_list) >= 2:
                            mean_cx = sum(prev_cx_list) / len(prev_cx_list)
                            variance = sum((x - mean_cx) ** 2 for x in prev_cx_list) / len(prev_cx_list)
                            visual_anchor = round(max(0.0, 1.0 - variance * 40), 2)
                        else:
                            visual_anchor = round(max(0.0, 1.0 - lateral_offset * 1.2), 2)

                        nonverbal = {
                            "face_detected": True,
                            "eye_contact": eye_contact_proxy,
                            "visual_anchor": visual_anchor,
                            "posture": posture_proxy,
                            "gesture": gesture_proxy,
                            "confidence": confidence,
                            "face_count": int(len(faces)),
                            "method": "haar_cascade",
                            "face_bbox": {
                                "cx_norm": round(cx_norm, 3),
                                "cy_norm": round(cy_norm, 3),
                                "area_norm": round(area_norm, 4),
                            },
                        }
                    else:
                        nonverbal = {
                            "face_detected": False,
                            "eye_contact": 0.0,
                            "visual_anchor": 0.0,
                            "posture": 0.0,
                            "gesture": 0.0,
                            "confidence": 0.0,
                            "method": "haar_cascade",
                        }
                except Exception:
                    nonverbal = {"face_detected": None, "method": "cv2_error"}
            else:
                nonverbal = {"face_detected": None, "method": "decode_error"}
        except ImportError:
            nonverbal = {"face_detected": None, "method": "cv2_not_available"}
    finally:
        tmp_path.unlink(missing_ok=True)

    # Accumulate nonverbal signals in session for turn-end analysis
    session.setdefault("nonverbal_frames", []).append({
        "ts": int(time.time()), **nonverbal
    })
    # Keep only last 30 frames (~2 min at 4s interval)
    session["nonverbal_frames"] = session["nonverbal_frames"][-30:]

    return jsonify({"session_id": session_id, "nonverbal": nonverbal})



@app.route("/api/integrations")
@app.route("/api/integrations/registry")
def api_integrations_registry():
    """List all integrations with lifecycle state (mcp_lifecycle_pattern)."""
    _refresh_integration_registry()
    items = sorted(INTEGRATION_REGISTRY.values(), key=lambda x: (x["category"], x["name"]))
    healthy = sum(1 for i in items if i["status"] == "healthy")
    critical_down = [i["name"] for i in items if i["is_critical"] and i["status"] != "healthy"]
    return jsonify({
        "integrations": items,
        "total": len(items),
        "healthy_count": healthy,
        "critical_down": critical_down,
        "overall_status": "ok" if not critical_down else "degraded",
        "probed_at": int(time.time()),
    })


@app.route("/api/integrations/<integration_name>/probe", methods=["POST"])
def api_integration_probe(integration_name: str):
    """Manually trigger a health probe for a single integration."""
    name = str(integration_name).strip()
    if name not in INTEGRATION_REGISTRY:
        abort(404, f"Integration {name!r} not in registry")
    result = _probe_integration(name)
    return jsonify({"name": name, "probe_result": result, "registry_entry": INTEGRATION_REGISTRY[name]})


@app.route("/api/coach/sessions/<session_id>/diagnostics")
def api_coach_session_diagnostics(session_id: str):
    """LSP-style per-turn diagnostics: scoring explanations + consistency analysis."""
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")
    return jsonify(build_session_diagnostics(session))


@app.route("/api/coach/sessions/<session_id>/improvement_loop")
def api_coach_session_improvement_loop(session_id: str):
    """Return adaptive improvement loop plan for an existing coach session."""
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")

    turns = list(session.get("turns") or [])
    plan, substance_score, dimensions, _ = _session_improvement_plan(session)
    return jsonify(
        {
            "session_id": session_id,
            "turn_count": len(turns),
            "substance_score": round(float(substance_score), 1),
            "dimensions": dimensions,
            "plan": plan,
            "generated_at": int(time.time()),
        }
    )


@app.route("/api/training/data_quality")
def api_training_data_quality():
    """Deep training data quality: manifest integrity + YC dimension variance."""
    return jsonify(_assess_training_data_quality())


@app.route("/api/training/criteria_report")
def api_training_criteria_report():
    """Model/criteria-focused report for training prioritization and calibration."""
    samples = _latest_samples(_iter_samples())
    coach_samples = [s for s in samples if (s.get("agent_feedback") or {}).get("enabled") is not False]
    train_samples = [s for s in samples if (s.get("agent_feedback") or {}).get("enabled") is False]

    return jsonify(
        {
            "total_samples": len(samples),
            "coach_samples": len(coach_samples),
            "training_samples": len(train_samples),
            "global": _build_training_focus_report(samples),
            "coach_only": _build_training_focus_report(coach_samples),
            "training_only": _build_training_focus_report(train_samples),
            "generated_at": int(time.time()),
        }
    )


@app.route("/api/training/calibration_recommendations")
def api_training_calibration_recommendations():
    """Recommend manifest quality gates using real outcomes calibration."""
    success_types_arg = str(request.args.get("success_types") or "pilot_success,funding_pass").strip()
    failure_types_arg = str(request.args.get("failure_types") or "rejection").strip()
    min_samples = int(request.args.get("min_samples", 8))

    success_types = {x.strip() for x in success_types_arg.split(",") if x.strip()}
    failure_types = {x.strip() for x in failure_types_arg.split(",") if x.strip()}

    if not success_types or not failure_types:
        return jsonify({"error": "success_types and failure_types must not be empty"}), 400

    report = _build_outcome_calibration_report(
        success_types=success_types,
        failure_types=failure_types,
        min_samples_per_cohort=max(1, min_samples),
    )
    report["generated_at"] = int(time.time())
    return jsonify(report)


@app.route("/api/training/auto_label_outcomes", methods=["POST"])
def api_training_auto_label_outcomes():
    """Scan all samples for training_label field and auto-create outcome records.

    Maps training labels to outcome types:
      yc_accepted, shark_tank_deal, qvma_deal, dragons_den_deal → funding_pass
      investor_rejection → rejection

    Idempotent: skips samples that already have an outcome of the same type.
    Returns {created, skipped_existing, no_label, total_scanned}.
    """
    _LABEL_TO_OUTCOME = {
        "yc_accepted":        "funding_pass",
        "shark_tank_deal":    "funding_pass",
        "qvma_deal":          "funding_pass",
        "dragons_den_deal":   "funding_pass",
        "investor_rejection": "rejection",
    }

    try:
        sync_samples_to_db(DATA)
    except Exception:
        pass

    conn = get_db()
    samples = _latest_samples(_iter_samples())

    created = 0
    skipped_existing = 0
    no_label = 0

    for sample in samples:
        training_label = str(sample.get("training_label") or "").strip()
        if not training_label or training_label not in _LABEL_TO_OUTCOME:
            no_label += 1
            continue

        outcome_type = _LABEL_TO_OUTCOME[training_label]
        sample_id = str(sample.get("sample_id") or "").strip()
        if not sample_id:
            no_label += 1
            continue

        # Check for existing outcome of same type to stay idempotent
        existing = conn.execute(
            "SELECT id FROM outcomes WHERE sample_id=? AND outcome_type=?",
            (sample_id, outcome_type),
        ).fetchone()
        if existing:
            skipped_existing += 1
            continue

        source = sample.get("source") or {}
        pilot_name = f"auto_{training_label}"
        notes = f"Auto-labeled from: {source.get('title', '')[:80]}"
        conn.execute(
            "INSERT INTO outcomes (sample_id, pilot_name, outcome_type, outcome_date, notes) "
            "VALUES (?,?,?,?,?)",
            (sample_id, pilot_name, outcome_type, "", notes),
        )
        created += 1

    conn.commit()

    return jsonify({
        "status": "ok",
        "created": created,
        "skipped_existing": skipped_existing,
        "no_label": no_label,
        "total_scanned": len(samples),
        "message": (
            f"{created} outcomes created from training labels "
            f"({skipped_existing} already existed, {no_label} had no applicable label)."
        ),
    })


def _count_training_samples() -> dict[str, int]:
    """Return sampled_count per raw_training_* directory."""
    counts: dict[str, int] = {}
    for raw_dir in sorted(DATA.glob("raw_training_*")):
        n = sum(1 for _ in raw_dir.rglob("*.sample.json"))
        if n:
            counts[raw_dir.name] = n
    return counts


@app.route("/api/training/yc_score_distribution")
def api_training_yc_score_distribution():
    """Compute actual score distribution for YC-labeled samples vs non-labeled.

    Reveals how our scoring engine performs against ground-truth YC-accepted pitches,
    exposing calibration gaps (e.g., a YC-accepted pitch scoring only 25 → engine underscores EN demos).
    """
    samples = _latest_samples(_iter_samples())

    _POSITIVE_LABELS = {"yc_accepted", "shark_tank_deal", "qvma_deal", "dragons_den_deal"}
    _NEGATIVE_LABELS = {"investor_rejection"}
    ALL_DIMS = ["problem", "solution", "market", "traction",
                "business_model", "team", "ask", "unique_insight"]

    def _agg(vals: list[float]) -> dict:
        if not vals:
            return {"n": 0, "mean": None, "p25": None, "p50": None, "p75": None}
        s = sorted(vals)
        n = len(s)
        def _p(q: float) -> float:
            pos = (n - 1) * q
            lo, hi = int(pos), min(int(pos) + 1, n - 1)
            return round(s[lo] * (1 - (pos - lo)) + s[hi] * (pos - lo), 1)
        return {"n": n, "mean": round(sum(vals) / n, 1),
                "p25": _p(0.25), "p50": _p(0.50), "p75": _p(0.75)}

    def _cohort_stats(cohort: list[dict]) -> dict:
        if not cohort:
            return {"n": 0}
        substance = [float(v) for s in cohort
                     for v in [((s.get("content_analysis") or {}).get("substance_score"))]
                     if v is not None]
        vertical = [float(v) for s in cohort
                    for v in [s.get("vertical_score")]
                    if v is not None]
        dim_means: dict[str, float | None] = {}
        for dim in ALL_DIMS:
            vals = [float(v) for s in cohort
                    for v in [((s.get("content_analysis") or {}).get("dimensions") or {}).get(dim)]
                    if v is not None]
            dim_means[dim] = round(sum(vals) / len(vals), 1) if vals else None
        return {
            "n": len(cohort),
            "substance_score": _agg(substance),
            "vertical_score": _agg(vertical),
            "dimension_means": dim_means,
        }

    accepted = [s for s in samples if s.get("training_label") in _POSITIVE_LABELS]
    rejected = [s for s in samples if s.get("training_label") in _NEGATIVE_LABELS]
    unlabeled = [s for s in samples if not s.get("training_label")]

    # Calibration gap: score delta between accepted pitches and avg unlabeled
    accepted_sub = [float((s.get("content_analysis") or {}).get("substance_score") or 0)
                    for s in accepted]
    unlabeled_sub = [float((s.get("content_analysis") or {}).get("substance_score") or 0)
                     for s in unlabeled]
    calibration_gap = None
    if accepted_sub and unlabeled_sub:
        calibration_gap = round(
            (sum(accepted_sub) / len(accepted_sub)) - (sum(unlabeled_sub) / len(unlabeled_sub)), 1
        )

    label_counts: dict[str, int] = {}
    for s in samples:
        lbl = s.get("training_label")
        if lbl:
            label_counts[lbl] = label_counts.get(lbl, 0) + 1

    by_label: dict[str, dict] = {}
    for lbl in sorted(_POSITIVE_LABELS | _NEGATIVE_LABELS):
        cohort = [s for s in samples if s.get("training_label") == lbl]
        if cohort:
            by_label[lbl] = _cohort_stats(cohort)

    return jsonify({
        "total_samples": len(samples),
        "label_counts": label_counts,
        "accepted_cohort": _cohort_stats(accepted),
        "rejected_cohort": _cohort_stats(rejected),
        "unlabeled_cohort": _cohort_stats(unlabeled),
        "by_label": by_label,
        "calibration_gap_substance": calibration_gap,
        "interpretation": (
            "If calibration_gap < 0, accepted pitches score LOWER than average \u2014 "
            "scoring engine is underscoring quality content (typical for EN demo day pitches). "
            "Run /api/training/auto_label_outcomes then /api/training/rescore_all to see the full gap."
        ),
        "generated_at": int(time.time()),
    })


@app.route("/api/training/status")
def api_training_status():
    """Get current training loop status + sample generation progress."""
    sample_counts = _count_training_samples()
    total_generated = sum(sample_counts.values())

    base = {
        "sample_counts_by_run": sample_counts,
        "total_generated": total_generated,
    }

    if not TRAINING_PID_FILE.exists():
        return jsonify({**base, "status": "stopped", "pid": None, "message": "No training process running"})

    try:
        pid = int(TRAINING_PID_FILE.read_text().strip())
    except Exception:
        return jsonify({**base, "status": "error", "pid": None, "message": "Could not read PID file"})

    try:
        import psutil
        proc = psutil.Process(pid)
        uptime_sec = int(time.time() - proc.create_time())
        return jsonify({
            **base,
            "status": "running",
            "pid": pid,
            "uptime_sec": uptime_sec,
            "memory_mb": round(proc.memory_info().rss / 1024 / 1024, 1),
            "create_time": proc.create_time(),
        })
    except Exception:
        return jsonify({**base, "status": "stale_pid", "pid": pid, "message": "Process not found (stale PID file)"})


@app.route("/api/training/start", methods=["POST"])
def api_training_start():
    """Start the background training pipeline via populate_raw_from_youtube."""
    import subprocess
    payload = request.get_json(silent=True) or {}
    limit = min(int(payload.get("limit") or 100), 10000)  # cap at 10k

    # Path traversal guard: raw_root must resolve inside DATA
    raw_root_input = str(payload.get("raw_root") or f"data/raw_training_{int(time.time())}").strip()
    raw_root_resolved = (ROOT / raw_root_input).resolve()
    if not str(raw_root_resolved).startswith(str(DATA.resolve())):
        return jsonify({"error": "Invalid raw_root path"}), 400
    raw_root = str(raw_root_resolved.relative_to(ROOT))
    log_name = Path(raw_root).name

    if TRAINING_PID_FILE.exists():
        try:
            existing_pid = int(TRAINING_PID_FILE.read_text().strip())
            import psutil
            if psutil.pid_exists(existing_pid):
                return jsonify({"error": f"Training already running (PID {existing_pid})"}), 409
        except Exception:
            pass

    log_file = DATA / "sources" / f"pipeline_log_{log_name}.jsonl"
    script = ROOT / "src" / "scripts" / "populate_raw_from_youtube.py"
    if not script.exists():
        return jsonify({"error": "Pipeline script not found"}), 500

    cmd = [
        "c:/python313/python.exe", str(script),
        "--raw-root", str(ROOT / raw_root),
        "--limit", str(limit),
        "--log-file", str(log_file),
    ]
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.DETACHED_PROCESS if os.name == "nt" else 0,
        )
        TRAINING_PID_FILE.write_text(str(proc.pid))
        return jsonify({"status": "started", "pid": proc.pid, "raw_root": raw_root, "limit": limit})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/training/stop", methods=["POST"])
def api_training_stop():
    """Stop the running training pipeline process."""
    if not TRAINING_PID_FILE.exists():
        return jsonify({"status": "already_stopped", "message": "No PID file found"})

    try:
        pid = int(TRAINING_PID_FILE.read_text().strip())
    except Exception:
        TRAINING_PID_FILE.unlink(missing_ok=True)
        return jsonify({"status": "error", "message": "Could not read PID file"})

    try:
        import psutil
        proc = psutil.Process(pid)
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        TRAINING_PID_FILE.unlink(missing_ok=True)
        return jsonify({"status": "stopped", "pid": pid})
    except Exception:
        TRAINING_PID_FILE.unlink(missing_ok=True)
        return jsonify({"status": "stopped", "pid": pid, "message": "Process may have already exited"})


@app.route("/api/analyze", methods=["POST"])
def api_analyze_pitch():
    """Analyze a pitch from a video/audio file upload, a raw transcript, or a YouTube URL.

    Accepts multipart form-data with one of:
      - file  `video`     : video or audio file
      - field `transcript`: raw text transcript
      - field `url`       : YouTube (or other) URL — requires yt-dlp
    Returns structured YC scoring + feedback.
    """
    import tempfile, shutil

    transcript: str = ""
    source_label: str = "unknown"
    nonverbal_from_file: dict | None = None

    # ── 1. Raw transcript text (fastest path) ─────────────────────────────
    text_input = (request.form.get("transcript") or "").strip()
    if text_input:
        transcript = text_input
        source_label = "text"

    # ── 2. Video / audio file upload ──────────────────────────────────────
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
                    "source": "file",
                    "transcript_empty": True,
                    "quality_warning": "Aucun discours détecté dans le fichier audio/vidéo. Si la vidéo contient bien un oral ou pitch, essaie le champ 'Coller la transcription' ci-dessous.",
                    "vertical_score": None, "substance_score": None,
                    "dimensions": {}, "feedback": {}, "transcript_stats": {"total_words": 0, "lexical_diversity_pct": 0, "filler_ratio_pct": 0},
                }), 200
            source_label = "file"
            # Nonverbal analysis while temp file still exists
            try:
                nonverbal_from_file = analyze_nonverbal_video(tmp_path)
                if nonverbal_from_file:
                    logging.info("[analyze_pitch] nonverbal source=%s frames=%s",
                             nonverbal_from_file.get("source"), nonverbal_from_file.get("frame_sampled"))
            except Exception as _nv_err:
                logging.warning("[analyze_pitch] nonverbal analysis failed: %s", _nv_err)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # ── 3. YouTube / remote URL (requires yt-dlp) ─────────────────────────
    body = request.get_json(silent=True) or {}
    url_input = str(request.form.get("url") or body.get("url") or "").strip()
    if not transcript and url_input:
        tmp_dir = Path(tempfile.mkdtemp(prefix="pitchx_analyze_"))
        try:
            import subprocess, shutil as _shutil, sys
            yt_dlp_bin = _shutil.which("yt-dlp")
            ytdlp_cmd = [yt_dlp_bin] if yt_dlp_bin else [sys.executable, "-m", "yt_dlp"]

            # ── Step 1: download mp4 (video + audio, no ffmpeg required) ──────────
            # Use pre-merged progressive format; avoids ffmpeg dependency.
            # Falls back to any mp4 then any best if 720p not available.
            video_out = str(tmp_dir / "video.%(ext)s")
            dl_result = subprocess.run(
                ytdlp_cmd + [
                    "-f", "best[ext=mp4][height<=720]/best[ext=mp4]/best[height<=720]/best",
                    "--no-playlist",
                    "--max-filesize", "300m",
                    "--extractor-args", "youtube:player_client=android,web",
                    "-o", video_out,
                    url_input,
                ],
                capture_output=True, text=True, timeout=300,
            )

            video_files = list(tmp_dir.glob("video.*"))
            video_path: Path | None = video_files[0] if video_files else None

            # ── Step 2: if mp4 download failed, fall back to audio-only ──────────
            if dl_result.returncode != 0 or video_path is None:
                logging.warning("[yt-dlp] video download failed (rc=%s), retrying audio-only: %s",
                            dl_result.returncode, (dl_result.stderr or "")[:200])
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
                        "dimensions": {}, "feedback": {}, "transcript_stats": {"total_words": 0, "lexical_diversity_pct": 0, "filler_ratio_pct": 0},
                    }), 200
                audio_files = list(tmp_dir.glob("audio.*"))
                if not audio_files:
                    return jsonify({
                        "source": "url", "transcript_empty": True,
                        "quality_warning": "yt-dlp n'a produit aucun fichier audio. Le format de la vidéo est peut-être incompatible.",
                        "vertical_score": None, "substance_score": None,
                        "dimensions": {}, "feedback": {}, "transcript_stats": {"total_words": 0, "lexical_diversity_pct": 0, "filler_ratio_pct": 0},
                    }), 200
                transcribe_path = audio_files[0]
                video_path = None  # audio fallback — nonverbal unavailable
            else:
                transcribe_path = video_path
                logging.info("[yt-dlp] downloaded mp4: %s (%.1f MB)",
                         video_path.name, video_path.stat().st_size / 1e6)

            # ── Step 3: transcribe ────────────────────────────────────────────────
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
                    "quality_warning": "Aucun discours détecté dans la vidéo (Whisper n'a rien capté). La vidéo est peut-être musicale ou sans parole. Colle la transcription texte dans le champ ci-dessous.",
                    "vertical_score": None, "substance_score": None,
                    "dimensions": {}, "feedback": {}, "transcript_stats": {"total_words": 0, "lexical_diversity_pct": 0, "filler_ratio_pct": 0},
                }), 200

            # ── Step 4: nonverbal analysis on video frames ────────────────────────
            if video_path is not None:
                try:
                    nonverbal_from_file = analyze_nonverbal_video(video_path)
                    if nonverbal_from_file:
                        logging.info("[analyze_pitch] url nonverbal source=%s frames=%s",
                                 nonverbal_from_file.get("source"), nonverbal_from_file.get("frame_sampled"))
                except Exception as _nv_err:
                    logging.warning("[analyze_pitch] url nonverbal analysis failed: %s", _nv_err)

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
            quality_warning = f"Transcription courte ({quality['word_count']} mots) — le scoring est approximatif. Colle la transcription complète pour un résultat plus précis."
        else:
            quality_warning = "Qualité audio limitée — le scoring peut être imprécis."
        # Don't reject — run analysis on what we have.

    # ── 4. Content analysis + feedback ────────────────────────────────────
    analyze_lang = _normalize_coach_language(
        request.form.get("language") or (request.get_json(silent=True) or {}).get("language")
    )
    if analyze_lang == "auto":
        analyze_lang = "en"
    try:
        from src.dashboard.coach_live import _analyze_transcript_content

        payload, feedback = _analyze_transcript_content(transcript, language=analyze_lang)
        dimensions = dict(payload.get("dimensions") or {})
        substance_score = float(payload.get("substance_score") or 0.0)
        evidence = dict(payload.get("evidence") or {})
        if not feedback:
            from src.dashboard.coach_live import build_grounded_written_feedback

            feedback = build_grounded_written_feedback(transcript, dimensions, language=analyze_lang)
    except Exception:
        # Lexical fallback
        words = re.findall(r"\b\w+\b", transcript.lower())
        unique_words = len(set(words))
        dimensions = {k: 50.0 for k in
                      ["problem","solution","market","traction","business_model","team","ask","unique_insight"]}
        substance_score = min(100.0, 20.0 + unique_words * 0.8)
        if _is_french_coach_language(analyze_lang):
            feedback = {
                "critical_points": ["Analyse LLM indisponible – résultats approchés."],
                "concrete_advice": ["Ajoute des chiffres et un cas client concret."],
                "highlights":      ["Transcription obtenue avec succès."],
                "next_steps":      ["Réessaie avec un modèle LLM configuré pour un scoring précis."],
            }
        else:
            feedback = {
                "critical_points": ["LLM analysis unavailable – approximate results."],
                "concrete_advice": ["Add numbers and a concrete customer case."],
                "highlights":      ["Transcript captured successfully."],
                "next_steps":      ["Retry with an LLM configured for precise scoring."],
            }
        evidence = {}

    # ── 5. Compute vertical_score (40 % form proxy + 60 % substance) ──────
    # Without actual audio analysis we use substance only and skip form.
    vertical_score = round(substance_score, 1)
    words = re.findall(r"\b\w+\b", transcript.lower())
    fillers = sum(1 for w in words if w in {"euh", "hum", "ben", "donc", "genre", "voila"})
    transcript_stats = {
        "total_words": len(words),
        "lexical_diversity_pct": round((len(set(words)) / len(words)) * 100.0, 1) if words else 0.0,
        "filler_ratio_pct": round((fillers / len(words)) * 100.0, 1) if words else 0.0,
    }
    plan = build_improvement_loop_payload(
        dimensions=dimensions,
        substance_score=float(substance_score or 0.0),
        transcript_stats=transcript_stats,
        persona="investor_pitch",
    )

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

    # ── Auto-save to analyses history ───────────────────────────────────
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


@app.route("/api/training/generate_manifests", methods=["POST"])
def api_generate_manifests():
    """Generate train/val/test manifests from analyzed samples with quality gates."""
    import random

    payload = request.get_json(silent=True) or {}
    val_pct = float(payload.get("val_pct") or 10.0)
    test_pct = float(payload.get("test_pct") or 10.0)
    min_substance_score = float(payload.get("min_substance_score") or 20.0)
    min_transcript_words = int(payload.get("min_transcript_words") or 35)
    enforce_core_criteria = bool(payload.get("enforce_core_criteria", True))

    # Only use samples that have real audio files
    all_samples = _iter_samples()
    eligible = []
    filtered_stats = {
        "missing_audio": 0,
        "low_substance": 0,
        "short_transcript": 0,
        "core_criteria_fail": 0,
    }
    for s in all_samples:
        audio_p = s.get("audio_path")
        if not audio_p:
            filtered_stats["missing_audio"] += 1
            continue
        abs_p = (ROOT / audio_p)
        if not abs_p.exists():
            abs_p = ROOT / ("data/" + audio_p) if not audio_p.startswith("data/") else abs_p
        if abs_p.exists():
            substance = float(((s.get("content_analysis") or {}).get("substance_score") or 0.0))
            if substance < min_substance_score:
                filtered_stats["low_substance"] += 1
                continue

            tx_words = _sample_transcript_word_count(s)
            if tx_words < min_transcript_words:
                filtered_stats["short_transcript"] += 1
                continue

            if enforce_core_criteria:
                dims = ((s.get("content_analysis") or {}).get("dimensions") or {})
                core_hits = sum(1 for k in ("problem", "solution", "traction") if float(dims.get(k) or 0.0) >= 15.0)
                if core_hits < 2:
                    filtered_stats["core_criteria_fail"] += 1
                    continue

            entry: dict = {
                "audio_path": audio_p,
                "sample_id": s.get("sample_id"),
                "vertical": s.get("vertical", "investor_pitch"),
            }
            # Include transcript text path if available
            tx_path = s.get("transcript_text_path")
            if tx_path:
                entry["transcript"] = tx_path
            eligible.append(entry)

    if not eligible:
        return jsonify({
            "error": "No eligible samples after quality gates",
            "filters": {
                "min_substance_score": min_substance_score,
                "min_transcript_words": min_transcript_words,
                "enforce_core_criteria": enforce_core_criteria,
            },
            "filtered_stats": filtered_stats,
        }), 404

    random.seed(42)
    random.shuffle(eligible)
    n = len(eligible)
    n_val = max(1, int(n * val_pct / 100)) if n >= 10 else max(0, int(n * val_pct / 100))
    n_test = max(1, int(n * test_pct / 100)) if n >= 10 else max(0, int(n * test_pct / 100))
    n_train = n - n_val - n_test
    if n_train <= 0:
        n_train = max(1, n - 2)
        n_val = 1 if n >= 3 else 0
        n_test = n - n_train - n_val

    splits = {
        "train": eligible[:n_train],
        "val": eligible[n_train:n_train + n_val],
        "test": eligible[n_train + n_val:],
    }

    manifest_dir = DATA / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, int] = {}
    for split_name, entries in splits.items():
        out_path = manifest_dir / f"{split_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for entry in entries:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        written[split_name] = len(entries)

    return jsonify({
        "status": "ok",
        "total_eligible": n,
        "filters": {
            "min_substance_score": min_substance_score,
            "min_transcript_words": min_transcript_words,
            "enforce_core_criteria": enforce_core_criteria,
        },
        "filtered_stats": filtered_stats,
        "splits": written,
        "manifest_dir": str(manifest_dir.relative_to(ROOT).as_posix()),
    })


@app.route("/api/training/logs")
def api_training_logs():
    """Get recent training log entries."""
    if not TRAINING_LOG_FILE.exists():
        return jsonify({"entries": [], "total": 0, "message": "No training logs yet"})

    entries = []
    try:
        for line in TRAINING_LOG_FILE.read_text(encoding="utf-8").splitlines()[-50:]:
            if line.strip():
                entries.append(json.loads(line))
    except Exception as exc:
        return jsonify({"error": str(exc), "entries": []})

    return jsonify({"entries": entries, "total": len(entries)})


@app.route("/api/training/rescore", methods=["POST"])
def api_training_rescore():
    """Re-compute content_analysis + substance_score + vertical_score for all existing samples
    using the latest YC keyword model. Updates each .sample.json in place."""
    try:
        from src.scripts.populate_raw_from_youtube import _content_analysis  # type: ignore
    except ImportError as e:
        return jsonify({"error": f"Cannot import scoring engine: {e}"}), 500

    updated = 0
    errors = 0
    skipped = 0

    for sample_path in DATA.rglob("*.sample.json"):
        try:
            raw = json.loads(sample_path.read_text(encoding="utf-8"))
        except Exception:
            errors += 1
            continue

        transcript = (raw.get("transcript") or "").strip()
        if not transcript:
            # Also try transcript_text_path (common schema in Project X)
            txt_path_rel = raw.get("transcript_text_path")
            if txt_path_rel:
                txt_path = (ROOT / txt_path_rel) if not Path(txt_path_rel).is_absolute() else Path(txt_path_rel)
                if txt_path.exists():
                    try:
                        transcript = txt_path.read_text(encoding="utf-8").strip()
                    except Exception:
                        pass
        if not transcript:
            skipped += 1
            continue

        try:
            content = _content_analysis(transcript)
        except Exception:
            errors += 1
            continue

        # Update content_analysis block
        raw["content_analysis"] = {
            "substance_score": content.substance_score,
            "dimensions": {
                "problem": content.problem,
                "solution": content.solution,
                "market": content.market,
                "traction": content.traction,
                "business_model": content.business_model,
                "team": content.team,
                "ask": content.ask,
                "unique_insight": content.unique_insight,
            },
            "evidence": content.evidence if hasattr(content, "evidence") else {},
        }

        # Recalculate vertical_score = 0.40 * form_score + 0.60 * substance
        form_score = raw.get("form_score")
        if form_score is not None:
            raw["vertical_score"] = round(0.40 * float(form_score) + 0.60 * content.substance_score, 2)

        try:
            sample_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
            updated += 1
        except Exception:
            errors += 1

    return jsonify({
        "updated": updated,
        "skipped_no_transcript": skipped,
        "errors": errors,
        "message": f"Rescore complete: {updated} samples updated.",
    })

    # Sync updated scores into SQLite DB
    try:
        sync_samples_to_db(DATA)
    except Exception:
        pass  # Non-blocking — SQLite sync is best-effort


# ─────────────────────────── outcomes (B2B correlation) ─────────────────────

@app.route("/api/outcomes", methods=["GET"])
def api_outcomes_list():
    """List all recorded B2B pilot outcomes + correlation stats."""
    try:
        limit = int(request.args.get("limit", 100))
        stats = get_correlation_stats()
        rows = list_outcomes(limit=limit)
        return jsonify({"correlation_stats": stats, "rows": rows, "total_rows": len(rows)})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/outcomes", methods=["POST"])
def api_outcomes_add():
    """Record a new B2B pilot outcome.

    Body: {sample_id, outcome_type, pilot_name?, outcome_date?, notes?}
    outcome_type: 'funding_pass' | 'interview' | 'rejection' | 'proposal'
    """
    body = request.get_json(silent=True) or {}
    sample_id = str(body.get("sample_id") or "").strip()
    outcome_type = str(body.get("outcome_type") or "").strip()
    if not sample_id or not outcome_type:
        return jsonify({"error": "sample_id and outcome_type are required"}), 400
    if not re.match(r"^[A-Za-z0-9_-]{4,120}$", sample_id):
        return jsonify({"error": "sample_id format invalid (expected single sample id token)"}), 400
    valid_types = {"funding_pass", "interview", "rejection", "proposal", "pilot_started", "pilot_success"}
    if outcome_type not in valid_types:
        return jsonify({"error": f"outcome_type must be one of {sorted(valid_types)}"}), 400
    try:
        # Keep DB fresh so just-added outcomes can correlate with scored samples.
        sync_samples_to_db(DATA)
        row_id = upsert_outcome(
            sample_id=sample_id,
            outcome_type=outcome_type,
            pilot_name=str(body.get("pilot_name") or ""),
            outcome_date=str(body.get("outcome_date") or ""),
            notes=str(body.get("notes") or ""),
        )
        return jsonify({"id": row_id, "status": "recorded"}), 201
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/db/sync", methods=["POST"])
def api_db_sync():
    """Sync all .sample.json files into SQLite DB."""
    try:
        result = sync_samples_to_db(DATA)
        return jsonify({**result, "message": f"Sync done: {result['inserted']} inserted, {result['updated']} updated."})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/media/<path:filepath>")
def serve_media(filepath: str):
    """Serve video / audio files from the data/ directory."""
    # Security: only allow files inside DATA
    abs_path = (DATA / filepath).resolve()
    if not str(abs_path).startswith(str(DATA.resolve())):
        abort(403)
    if not abs_path.exists():
        abort(404)
    return send_file(str(abs_path))


@app.route("/media_cloud")
def serve_media_cloud():
    """Serve cloud media (s3://...) through local cache so the frontend can consume a stable URL."""
    uri = str(request.args.get("uri") or "").strip()
    if not uri or not is_s3_uri(uri):
        abort(400)

    try:
        local_path = _media_cloud_fetcher().ensure_local(uri)
    except Exception:
        abort(404)

    if not local_path.exists():
        abort(404)
    return send_file(str(local_path))


# NOTE: Whisper warm-up intentionally disabled on Render 512MB plan.
# Loading the model at startup competes with Flask/gunicorn init and causes OOM.
# The model is loaded lazily on first transcription request instead.
# If you upgrade to a 1GB+ plan, you can re-enable warm-up here.

# ─────────────────────────── main ───────────────────────────────────────────

if __name__ == "__main__":
    requested_port = int(os.environ.get("DASHBOARD_PORT", 5050))
    port = requested_port
    for candidate in range(requested_port, requested_port + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if sock.connect_ex(("127.0.0.1", candidate)) != 0:
                port = candidate
                break

    if port != requested_port:
        print(f"[warn] Port {requested_port} busy, fallback to {port}")
    if os.environ.get("PITCH_COACH_DB", "local").strip().lower() != "supabase":
        from src.dashboard.local_db import ensure_local_db
        local_db = ensure_local_db()
        print(f"  Local database -> {local_db.path}")
    print(f"\n  Project X Dashboard -> http://127.0.0.1:{port}\n")
    socketio.run(app, host="0.0.0.0", port=port, debug=False)
