"""Shared mutable runtime state and path constants.

Importing this module from any blueprint gives access to the same dict
objects without circular imports.
"""
from __future__ import annotations

from pathlib import Path

# ── Path constants ────────────────────────────────────────────────────────────
ROOT               = Path(__file__).parent.parent.parent   # repo root
DATA               = ROOT / "data"
STATIC             = Path(__file__).parent / "static"
TRAINING_PID_FILE  = DATA / "training_loop.pid"
TRAINING_LOG_FILE  = DATA / "training_logs" / "continuous_training.jsonl"

# ── In-memory coach session store ─────────────────────────────────────────────
# { session_id: session_dict }
COACH_SESSIONS: dict[str, dict] = {}

# ── WebRTC signalling buffer ───────────────────────────────────────────────────
WEBRTC_SIGNALS: dict[str, dict] = {}

# ── SocketIO per-connection context (audio_stream handler) ───────────────────
session_contexts: dict[str, list] = {}

# ── Sample / log file caches (short TTL, shared across request handlers) ─────
_SAMPLES_CACHE_TTL_SEC = 15.0
_LOGS_CACHE_TTL_SEC    = 10.0
_SAMPLES_CACHE: dict   = {"ts": 0.0, "data": []}
_LOGS_CACHE: dict      = {"ts": 0.0, "data": []}

# ── Cloud media fetcher (lazy singleton) ──────────────────────────────────────
_MEDIA_CLOUD_FETCHER = None   # set on first use inside data_helpers.py

# ── Whisper upload size cap ───────────────────────────────────────────────────
WHISPER_MAX_BYTES = 25 * 1024 * 1024   # 25 MB
