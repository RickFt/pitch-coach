"""SocketIO event handlers for Project X.

Register with the factory's socketio instance by calling register(socketio).
"""
from __future__ import annotations

import os
import tempfile
import threading
from pathlib import Path

from flask import request
from flask_socketio import emit

from src.dashboard.ai_helpers import _transcribe_coach_chunk

# Per-socket conversation contexts: {sid: [{role, content}, ...]}
session_contexts: dict[str, list[dict]] = {}
_lock = threading.Lock()


def _get_expected_api_token() -> str:
    return str(os.environ.get("PROJECTX_API_TOKEN", "")).strip()


def _extract_socket_token(auth: object) -> str:
    if isinstance(auth, dict):
        return str(auth.get("token") or auth.get("apiToken") or "").strip()
    token = request.args.get("token")
    if token:
        return str(token).strip()
    # Bearer fallback
    header = request.headers.get("Authorization") or ""
    value = str(header).strip()
    if value.lower().startswith("bearer "):
        return value[7:].strip()
    return ""


def register(socketio) -> None:  # noqa: ANN001
    """Attach all socket event handlers to *socketio*."""

    @socketio.on("connect")
    def handle_socket_connect(auth):
        expected_token = _get_expected_api_token()
        if not expected_token:
            return False
        if _extract_socket_token(auth) != expected_token:
            return False

    @socketio.on("disconnect")
    def handle_socket_disconnect():
        with _lock:
            session_contexts.pop(request.sid, None)

    @socketio.on("audio_stream")
    def handle_audio_stream(data):
        """Receive a raw audio chunk → ASR → LLM → TTS, return to client."""
        from src.dashboard import _api  # lazy import to avoid circular dep

        sid = request.sid
        with _lock:
            ctx = session_contexts.setdefault(sid, [])

        # 1. Save temp audio chunk
        with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as tmp_audio:
            tmp_audio.write(data)
            tmp_audio.flush()
            audio_path = tmp_audio.name

        # 2. ASR via OpenAI Whisper
        try:
            transcript = _transcribe_coach_chunk(Path(audio_path))
        except Exception as exc:
            transcript = f"[ASR error: {exc}]"

        # 3. Append to context
        if transcript and not transcript.startswith("[ASR error"):
            ctx.append({"role": "user", "content": transcript})

        # 4. LLM via OpenAI Chat
        try:
            response_text = _api.chat_complete_multi(
                ctx[-8:],
                temperature=0.25,
                max_tokens=512,
            )
        except Exception as exc:
            response_text = f"[LLM error: {exc}]"

        if response_text and not response_text.startswith("[LLM error"):
            ctx.append({"role": "assistant", "content": response_text})

        # 5. TTS via OpenAI
        tts_audio = b""
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp_out:
                out_mp3 = Path(tmp_out.name)
            _api.synthesize_speech(response_text, out_mp3)
            tts_audio = out_mp3.read_bytes()
        except Exception:
            pass

        # 6. Return to client
        emit(
            "audio_response",
            {
                "transcript": transcript,
                "response_text": response_text,
                "audio": list(tts_audio),
            },
            broadcast=False,
        )
