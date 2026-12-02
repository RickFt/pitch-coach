"""Static page routes + lightweight livechat endpoints."""
from __future__ import annotations

import re
from pathlib import Path

from flask import Blueprint, Response, abort, jsonify, redirect, request, send_file, send_from_directory, session

import src.api_clients as _api
from src.dashboard.ai_helpers import (
    _ollama_generate_text,
    _iter_ollama_stream_tokens,
    _transcribe_coach_chunk,
)
from src.dashboard.state import DATA, STATIC

# Root of the Neoma Venture Lab resource folder (relative to project root at runtime)
_NEOMA_RESOURCES = Path(__file__).resolve().parents[3] / "NEOMA_Venture_LAB"

pages_bp = Blueprint("pages", __name__)


@pages_bp.route("/")
def index():
    return send_from_directory(str(STATIC), "landing.html")


@pages_bp.route("/dashboard")
def student_dashboard():
    if not session.get("user"):
        return redirect("/login?next=/dashboard")
    return send_from_directory(str(STATIC), "app_user.html")


@pages_bp.route("/favicon.ico")
def favicon():
    return "", 204


@pages_bp.route("/login")
def login():
    return send_from_directory(str(STATIC), "login.html")


@pages_bp.route("/privacy")
def page_privacy():
    return send_from_directory(str(STATIC), "privacy.html")


@pages_bp.route("/terms")
def page_terms():
    return send_from_directory(str(STATIC), "terms.html")


@pages_bp.route("/legal")
def page_legal():
    return send_from_directory(str(STATIC), "legal.html")


@pages_bp.route("/cookies")
def page_cookies():
    return send_from_directory(str(STATIC), "cookies.html")


# ── Neoma Venture Lab (private) ───────────────────────────────────────────────

def _is_neoma_or_admin(user: dict | None) -> bool:
    """Returns True if the session user has neoma or admin role access."""
    if not user:
        return False
    role = str(user.get("role") or "").lower()
    return role in {"admin", "neoma"}


@pages_bp.route("/neoma")
def neoma_portal():
    user = session.get("user")
    if not user:
        return redirect("/login?next=/neoma")
    if not _is_neoma_or_admin(user):
        abort(403)
    return send_from_directory(str(STATIC), "neoma.html")


@pages_bp.route("/api/neoma/files/<path:filename>")
def neoma_file(filename: str):
    """Serve Neoma Venture Lab resources — neoma/admin only."""
    user = session.get("user")
    if not user or not _is_neoma_or_admin(user):
        abort(403)
    # Security: prevent path traversal
    safe_path = (_NEOMA_RESOURCES / filename).resolve()
    if not str(safe_path).startswith(str(_NEOMA_RESOURCES.resolve())):
        abort(403)
    if not safe_path.exists() or not safe_path.is_file():
        abort(404)
    return send_file(str(safe_path), as_attachment=False)


@pages_bp.route("/livechat_voice")
def livechat_voice():
    return send_from_directory(str(STATIC), "livechat_voice.html")


@pages_bp.route("/livechat_call")
def livechat_call():
    return send_from_directory(str(STATIC), "livechat_call.html")


@pages_bp.route("/livechat_test")
def livechat_test():
    return send_from_directory(str(STATIC), "livechat_test.html")


@pages_bp.route("/api/livechat_voice", methods=["POST"])
def api_livechat_voice():
    import json, shutil, tempfile
    audio_file = request.files.get("audio")
    context    = request.form.get("context")
    if not audio_file:
        return jsonify({"error": "audio manquant"}), 400

    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = Path(tmpdir) / "chunk.webm"
        audio_file.save(audio_path)
        try:
            transcript = _transcribe_coach_chunk(audio_path)
        except Exception as exc:
            return jsonify({"error": f"ASR failed: {exc}"}), 500

        safe_ctx = []
        try:
            ctx = json.loads(context or "[]")
            for msg in ctx[-8:]:
                safe_ctx.append({
                    "role":    str(msg.get("role") or "user")[:16],
                    "content": str(msg.get("content") or "")[:800],
                })
        except Exception:
            pass
        safe_ctx.append({"role": "user", "content": transcript})

        prompt = "".join(
            f"{'Utilisateur' if m['role']=='user' else 'Assistant'}: {m['content']}\n"
            for m in safe_ctx
        ) + "Assistant:"

        try:
            response_text = _ollama_generate_text(prompt, "")
        except Exception:
            response_text = "[erreur LLM]"

        response_audio_url = None
        try:
            tts_mp3 = Path(tmpdir) / "resp.mp3"
            _api.synthesize_speech(response_text, tts_mp3)
            out_path = DATA / "tmp" / "resp.mp3"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(tts_mp3, out_path)
            response_audio_url = "/media/tmp/resp.mp3"
        except Exception:
            pass

        return jsonify({
            "transcript": transcript,
            "response_text": response_text,
            "response_audio_url": response_audio_url,
        })


@pages_bp.route("/api/livechat_test", methods=["POST"])
def api_livechat_test():
    payload  = request.get_json(silent=True) or {}
    context  = payload.get("context") or []
    safe_ctx = []
    for msg in context[-8:]:
        content = re.sub(r"[\x00-\x1f\x7f]+", " ", str(msg.get("content") or ""))
        safe_ctx.append({"role": str(msg.get("role") or "user")[:16], "content": content[:800]})

    prompt = "".join(
        f"{'Utilisateur' if m['role']=='user' else 'Assistant'}: {m['content']}\n"
        for m in safe_ctx
    ) + "Assistant:"

    def _stream():
        try:
            for token in _iter_ollama_stream_tokens(prompt, ""):
                yield token
        except Exception:
            yield "[erreur LLM]"

    return Response(
        _stream(),
        mimetype="text/plain",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
