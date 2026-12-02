from __future__ import annotations

import json
import re
import time
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from flask import Blueprint, Response, abort, jsonify, request, session, stream_with_context

from src.dashboard.ai_helpers import (
    _smart_correct_transcript,
    _speech_quality_payload,
    _transcript_quality_score,
    _whisper_error_response,
)
from src.adapters.container import container as _container
from src.dashboard.coach_live import analyze_nonverbal_video, build_session_diagnostics, build_session_summary
import src.domain.scoring as _domain_scoring
from src.domain.coach import CoachSession as _CoachSession
from src.domain.pitch import PitchAnalysis as _PitchAnalysis, PitchContext as _PitchContext
from src.domain.rubrics import persona_from_context as _persona_from_context
from src.dashboard.coach_state import (
    _aggregate_user_progress,
    _append_pipeline_trace,
    _default_rubric,
    _discover_avatar_clips,
    _initial_coach_question_for_mode,
    _persist_user_profile,
    _read_saved_session_trace,
    _rubric_weighted_score,
    _sanitize_streamed_question,
    _session_improvement_plan,
)
from src.dashboard.data_helpers import _sample_by_id
from src.dashboard.db import get_db
from src.dashboard.history_db import _hist_save_async
from src.dashboard.live_jury import compact_live_jury_state, initialize_live_jury, update_live_jury_reactions
from src.dashboard.state import COACH_SESSIONS, DATA, ROOT, WEBRTC_SIGNALS

coach_bp = Blueprint("coach", __name__)


def _request_user() -> dict:
    return session.get("user") or {}


def _request_user_id(default: str = "anonymous") -> str:
    user = _request_user()
    return str(user.get("id") or default).strip() or default


def _request_role() -> str:
    return str(_request_user().get("role") or "user").strip().lower()


def _can_access_session(session_obj: dict) -> bool:
    user = _request_user()
    if not user:
        return True
    role = _request_role()
    if role in {"admin", "instructor", "institution"}:
        return True
    return str(session_obj.get("user_id") or "") == str(user.get("id") or "")


def _validate_live_booking(user_id: str, booking_id: str) -> tuple[dict | None, str | None]:
    if not booking_id:
        return None, "booking_id is required for instructor_live sessions"
    try:
        db = get_db()
        rows = (
            db.table("institution_live_bookings")
            .select("id,slot_id,learner_id,institution_id,cohort_id,status")
            .eq("id", booking_id)
            .limit(1)
            .execute()
            .data
            or []
        )
        if not rows:
            return None, "Booking not found"
        booking = rows[0]
        if str(booking.get("learner_id") or "") != str(user_id or ""):
            return None, "Booking does not belong to this learner"
        if str(booking.get("status") or "") != "booked":
            return None, "Booking is not active"

        slots = (
            db.table("institution_live_slots")
            .select("id,start_at,end_at,status,meeting_url,timezone,cohort_id")
            .eq("id", str(booking.get("slot_id") or ""))
            .limit(1)
            .execute()
            .data
            or []
        )
        if not slots:
            return None, "Associated slot not found"
        slot = slots[0]
        if str(slot.get("status") or "") != "open":
            return None, "Associated slot is not open"

        now_utc = datetime.now(timezone.utc)
        start_at = datetime.fromisoformat(str(slot.get("start_at") or "").replace("Z", "+00:00"))
        end_at = datetime.fromisoformat(str(slot.get("end_at") or "").replace("Z", "+00:00"))
        if start_at.tzinfo is None:
            start_at = start_at.replace(tzinfo=timezone.utc)
        if end_at.tzinfo is None:
            end_at = end_at.replace(tzinfo=timezone.utc)

        # Production guardrails: allow session start slightly before slot and shortly after start.
        if now_utc < (start_at - timedelta(hours=2)):
            return None, "Booking starts too far in the future"
        if now_utc > (end_at + timedelta(minutes=30)):
            return None, "Booking slot has already ended"

        return {
            "booking": booking,
            "slot": slot,
        }, None
    except Exception:
        return None, "Booking validation failed"


def _latest_nonverbal_snapshot(session_obj: dict) -> dict | None:
    turns = list(session_obj.get("turns") or [])
    for turn in reversed(turns):
        analysis = turn.get("analysis") if isinstance(turn, dict) else None
        nonverbal = analysis.get("nonverbal") if isinstance(analysis, dict) else None
        if isinstance(nonverbal, dict):
            return nonverbal

    frames = list(session_obj.get("nonverbal_frames") or [])
    if not frames:
        return None
    recent = frames[-10:]
    detected = [frame for frame in recent if isinstance(frame, dict) and frame.get("face_detected") is True]
    if not detected:
        return None

    def _avg100(key: str) -> float:
        vals = [float(frame.get(key) or 0.0) for frame in detected if frame.get(key) is not None]
        return round((sum(vals) / len(vals)) * 100.0, 1) if vals else 50.0

    return {
        "source": "webcam_live_frames",
        "eye_contact_score": _avg100("eye_contact"),
        "posture_score": _avg100("posture"),
        "gesture_score": _avg100("gesture"),
    }


@coach_bp.route("/api/coach/sessions", methods=["POST"])
def api_coach_start_session():
    payload = request.get_json(silent=True) or {}
    sample_id = str(payload.get("sample_id") or "").strip()
    vertical = str(payload.get("vertical") or "investor_pitch").strip() or "investor_pitch"
    user_id = _request_user_id(str(payload.get("user_id") or "anonymous"))
    session_mode = str(payload.get("session_mode") or "standard").strip() or "standard"
    if session_mode not in {"standard", "live_training"}:
        session_mode = "standard"

    pitch_mode = str(payload.get("pitch_mode") or "qa_only").strip()
    if pitch_mode not in {"pitch_only", "qa_only", "pitch_qa"}:
        pitch_mode = "qa_only"

    pitch_script = str(payload.get("pitch_script") or "").strip()[:4000]
    tts_voice_name = str(payload.get("tts_voice_name") or "").strip()
    tts_lang_mode = str(payload.get("tts_lang_mode") or "auto").strip() or "auto"
    pitch_duration_sec = max(30, min(600, int(payload.get("pitch_duration_sec") or 120)))
    qa_round_target = max(1, min(12, int(payload.get("qa_round_target") or 3)))
    booking_id = str(payload.get("appointment_booking_id") or payload.get("booking_id") or "").strip()
    sample = _sample_by_id(sample_id) if sample_id else None

    # Build PitchContext from request
    _valid_targets = {"investor", "hec", "yc", "station_f", "vc_series_a", "angel", "corporate", "instructor_live"}
    # `mba_admission` kept only for backward compatibility with old payloads.
    _valid_goals   = {"seed", "series_a", "mba_admission", "partnership", "competition"}
    _valid_stages  = {"idea", "mvp", "revenue", "scale"}
    _valid_sectors = {"saas", "fintech", "deeptech", "impact", "other"}
    pitch_target = str(payload.get("target") or "investor").strip()
    if pitch_target not in _valid_targets:
        pitch_target = "investor"

    # Institutional learners can request a dedicated instructor-live mode.
    if pitch_target == "instructor_live":
        try:
            usr = get_db().table("users").select("institution_id, cohort_id").eq("id", user_id).limit(1).execute()
            row = (usr.data or [{}])[0]
            if not row.get("institution_id") or not row.get("cohort_id"):
                return jsonify({"error": "Mode instructeur live reserve aux apprenants relies a une institution/cohorte."}), 403
        except Exception:
            return jsonify({"error": "Verification institutionnelle impossible."}), 500

        booking_ctx, booking_err = _validate_live_booking(user_id, booking_id)
        if booking_err:
            return jsonify({"error": booking_err}), 403

        session_mode = "live_training"
        pitch_goal = "competition"
    pitch_goal = str(payload.get("goal") or "seed").strip()
    if pitch_goal not in _valid_goals:
        pitch_goal = "seed"
    if pitch_goal == "mba_admission":
        pitch_goal = "partnership"
    if pitch_target == "instructor_live":
        pitch_goal = "competition"
    pitch_stage = str(payload.get("stage") or "mvp").strip()
    if pitch_stage not in _valid_stages:
        pitch_stage = "mvp"
    pitch_sector = str(payload.get("sector") or "saas").strip()
    if pitch_sector not in _valid_sectors:
        pitch_sector = "saas"
    ctx_time_limit = max(30, min(600, int(payload.get("time_limit_sec") or pitch_duration_sec)))
    ctx_language = str(payload.get("language") or "fr").strip()
    if ctx_language not in {"fr", "en"}:
        ctx_language = "fr"
    pitch_context = _PitchContext(
        target=pitch_target,
        goal=pitch_goal,
        stage=pitch_stage,
        sector=pitch_sector,
        time_limit_sec=ctx_time_limit,
        language=ctx_language,
    )

    session_id = str(uuid.uuid4())
    now_ts = int(time.time())
    session = {
        "session_id": session_id,
        "user_id": user_id,
        "sample_id": sample_id,
        "vertical": vertical,
        "session_mode": session_mode,
        "session_phase": "pitch_live" if session_mode == "live_training" else "qa",
        "pipeline": {
            "pitch_duration_sec": pitch_duration_sec,
            "qa_round_target": qa_round_target,
        },
        "rubric": _default_rubric(vertical, pitch_target),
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
        "next_question": _initial_coach_question_for_mode(
            sample, pitch_mode, pitch_script,
            target=pitch_target, language=ctx_language,
        ),
        "pitch_context": pitch_context.to_dict(),
        "tts_preferences": {
            "voice_name": tts_voice_name,
            "lang_mode": tts_lang_mode,
        },
        "live_jury": initialize_live_jury(payload, pitch_context.to_dict()),
    }
    if pitch_target == "instructor_live" and booking_id:
        session["booking_id"] = booking_id
        session["booking_slot"] = (booking_ctx or {}).get("slot") or {}
    _append_pipeline_trace(
        session,
        "session_created",
        status="ok",
        session_mode=session_mode,
        phase=session.get("session_phase"),
        vertical=vertical,
    )
    COACH_SESSIONS[session_id] = session

    return jsonify(
        {
            "session_id": session_id,
            "user_id": user_id,
            "sample_id": sample_id,
            "session_mode": session_mode,
            "pitch_mode": pitch_mode,
            "session_phase": session.get("session_phase") or "qa",
            "pipeline": session.get("pipeline") or {},
            "tts_preferences": session.get("tts_preferences") or {},
            "next_question": session["next_question"],
            "created_at": now_ts,
            "booking_id": session.get("booking_id"),
            "booking_slot": session.get("booking_slot") or None,
        }
    )


@coach_bp.route("/api/coach/sessions/<session_id>")
def api_coach_get_session(session_id: str):
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")
    if not _can_access_session(session):
        abort(403, "forbidden")
    return jsonify(session)


@coach_bp.route("/api/coach/sessions/<session_id>/summary")
def api_coach_session_summary(session_id: str):
    session = COACH_SESSIONS.get(session_id)
    if not session:
        persisted = None
        try:
            persisted = _container.coach_repo.load(session_id)
        except Exception:
            persisted = None

        # Session may have been finalized before machine autosuspend/restart.
        if persisted and isinstance(persisted.get("summary"), dict):
            summary = dict(persisted.get("summary") or {})
            summary.setdefault("source", "live_persisted")
            return jsonify(summary)

        # Last fallback: rebuild a minimal summary from persisted turns only.
        if persisted and isinstance(persisted.get("turns"), list):
            session = {
                "session_id": session_id,
                "user_id": persisted.get("user_id"),
                "vertical": persisted.get("scenario") or "investor_pitch",
                "turns": persisted.get("turns") or [],
                "rubric": {},
                "created_at": int(time.time()),
            }
        else:
            abort(404, f"coach session {session_id!r} not found")

    summary = build_session_summary(session)
    if not _can_access_session(session):
        abort(403, "forbidden")
    plan, _, _, _ = _session_improvement_plan(session)
    rubric = session.get("rubric") or {}
    summary["rubric"] = rubric
    summary["rubric_weighted_score"] = _rubric_weighted_score(summary, rubric)
    summary["exam_verdict"] = plan.get("exam_verdict") or {}
    summary["next_step"] = str(plan.get("next_step") or "")
    summary["plan"] = plan
    progression = summary.get("progression") or {}
    summary["dimensions"] = {
        dim: round(float(data.get("latest") or 0.0), 1)
        for dim, data in progression.items()
    }

    written_feedback = summary.get("written_feedback") or {}
    summary["feedback"] = {
        "highlights": list(written_feedback.get("strengths") or []),
        "critical_points": list(written_feedback.get("attention_points") or []),
        "concrete_advice": [],
        "next_steps": list(written_feedback.get("next_focus") or []),
    }
    summary["vertical_score"] = summary.get("latest_substance_score") or 0.0
    summary["source"] = "live"

    nonverbal = summary.get("nonverbal") or {}
    has_turn_nonverbal = any(nonverbal.get(key, {}).get("avg") is not None for key in ("posture", "eye_contact", "gesture"))
    if not has_turn_nonverbal:
        frame_buf = session.get("nonverbal_frames") or []
        detected = [frame for frame in frame_buf if frame.get("face_detected") is True]
        if detected:
            def _frame_series(key: str) -> dict:
                vals = [frame[key] * 100.0 for frame in detected if frame.get(key) is not None]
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

    try:
        user_id = session.get("user_id") or session.get("created_by") or ""
        _hist_save_async(
            {
                "id": "live_" + session_id,
                "user_id": user_id,
                "type": "live",
                "title": "Session live - " + (session.get("pitch_mode") or "standard"),
                "source": "live",
                "score": summary.get("vertical_score"),
                "substance_score": summary.get("latest_substance_score"),
                "transcript_preview": (summary.get("transcript") or "")[:400],
                "feedback": summary.get("feedback"),
                "nonverbal": summary.get("nonverbal"),
                "dimensions": summary.get("dimensions"),
                "duration_s": session.get("elapsed_seconds"),
                "created_at": int(time.time()),
            }
        )
    except Exception:
        pass

    return jsonify(summary)


@coach_bp.route("/api/coach/sessions/<session_id>/export")
def api_coach_session_export(session_id: str):
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")
    if not _can_access_session(session):
        abort(403, "forbidden")

    plan, substance_score, dims, stats = _session_improvement_plan(session)
    verdict = plan.get("exam_verdict") or {}
    turns = []
    for idx, turn in enumerate(session.get("turns") or [], start=1):
        analysis = turn.get("analysis") or {}
        turns.append(
            {
                "turn_index": idx,
                "transcript": str(turn.get("transcript") or "").strip(),
                "substance_score": float(analysis.get("substance_score") or 0.0),
                "dimensions": {str(key): float(value or 0.0) for key, value in (analysis.get("dimensions") or {}).items()},
            }
        )

    payload = {
        "schema_version": "1.0",
        "session_id": session_id,
        "vertical": str(session.get("vertical") or "investor_pitch"),
        "timestamp_start": session.get("created_at"),
        "timestamp_end": int(time.time()),
        "metrics": {
            "turn_count": len(turns),
            "total_words": int(stats.get("total_words") or 0),
            "filler_ratio_pct": float(stats.get("filler_ratio_pct") or 0.0),
            "overall_substance_score": substance_score,
            "readiness_score": verdict.get("readiness_score"),
            "dimensions": dims,
        },
        "verdict": {
            "exam_label": verdict.get("label"),
            "failed_gates": verdict.get("failed_gates") or [],
            "rationale": verdict.get("rationale") or [],
        },
        "turns": turns,
    }
    return jsonify(payload)


@coach_bp.route("/api/coach/sessions/<session_id>/trace")
def api_coach_session_trace(session_id: str):
    session = COACH_SESSIONS.get(session_id)
    if session:
        if not _can_access_session(session):
            abort(403, "forbidden")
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


@coach_bp.route("/api/coach/sessions/<session_id>/finalize", methods=["POST"])
def api_coach_session_finalize(session_id: str):
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")
    if not _can_access_session(session):
        abort(403, "forbidden")

    stream_state = session.get("live_stream") or {}
    pending_live_text = str(stream_state.get("cumulative_transcript") or "").strip()
    if pending_live_text:
        return jsonify(
            {
                "error": "Un tour live est encore en cours ou non soumis. Arrete l'enregistrement pour lancer l'analyse avant de finaliser.",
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

    # Persist to Supabase via the coach repo port (best-effort — don't fail the response).
    try:
        _ctx_dict = session.get("pitch_context") or {}
        scores = {
            "rubric_weighted_score": summary.get("rubric_weighted_score"),
            "exam_verdict": summary.get("exam_verdict"),
            "latest_substance_score": summary.get("latest_substance_score"),
            "jury_target": str(_ctx_dict.get("target") or "investor"),
            "final_score": float(summary.get("rubric_weighted_score") or 0),
        }
        _container.coach_repo.finalize(session_id, summary, scores)
    except Exception as _exc:
        import logging
        logging.getLogger(__name__).warning("Supabase finalize skipped: %s", _exc)

    booking_update_status = None
    booking_id = str(session.get("booking_id") or "").strip()
    if booking_id:
        try:
            get_db().table("institution_live_bookings").update(
                {
                    "status": "completed",
                    "coach_session_id": session_id,
                    "summary_path": str(out_path.relative_to(ROOT).as_posix()),
                }
            ).eq("id", booking_id).execute()
            booking_update_status = "completed"
        except Exception:
            booking_update_status = "failed"

    return jsonify(
        {
            "session_id": session_id,
            "summary": summary,
            "summary_path": str(out_path.relative_to(ROOT).as_posix()),
            "trace_path": str(trace_path.relative_to(ROOT).as_posix()),
            "profile_path": profile_path,
            "profile_summary": profile,
            "booking_id": booking_id or None,
            "booking_update_status": booking_update_status,
        }
    )


@coach_bp.route("/api/coach/users/<user_id>/progress")
def api_coach_user_progress(user_id: str):
    user = str(user_id).strip() or "anonymous"
    return jsonify(_aggregate_user_progress(user))


@coach_bp.route("/api/coach/sessions/<session_id>/webrtc/offer", methods=["POST"])
def api_coach_webrtc_offer(session_id: str):
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")
    payload = request.get_json(silent=True) or {}
    WEBRTC_SIGNALS.setdefault(session_id, {"candidates": []})["offer"] = payload
    WEBRTC_SIGNALS[session_id]["updated_at"] = int(time.time())
    return jsonify({"session_id": session_id, "status": "offer_received"})


@coach_bp.route("/api/coach/sessions/<session_id>/webrtc/answer", methods=["POST"])
def api_coach_webrtc_answer(session_id: str):
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")
    payload = request.get_json(silent=True) or {}
    WEBRTC_SIGNALS.setdefault(session_id, {"candidates": []})["answer"] = payload
    WEBRTC_SIGNALS[session_id]["updated_at"] = int(time.time())
    return jsonify({"session_id": session_id, "status": "answer_received"})


@coach_bp.route("/api/coach/sessions/<session_id>/webrtc/ice", methods=["POST"])
def api_coach_webrtc_ice(session_id: str):
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")
    payload = request.get_json(silent=True) or {}
    WEBRTC_SIGNALS.setdefault(session_id, {"candidates": []})["candidates"].append(payload)
    WEBRTC_SIGNALS[session_id]["updated_at"] = int(time.time())
    return jsonify({"session_id": session_id, "status": "ice_candidate_received"})


@coach_bp.route("/api/coach/sessions/<session_id>/webrtc/state")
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


@coach_bp.route("/api/coach/sessions/<session_id>/nonverbal_frame", methods=["POST"])
def api_coach_nonverbal_frame(session_id: str):
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")

    frame_file = request.files.get("frame")
    if not frame_file:
        return jsonify({"error": "No frame uploaded"}), 400

    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        frame_file.save(tmp.name)
        tmp_path = Path(tmp.name)

    nonverbal: dict = {}
    try:
        try:
            import cv2

            img = cv2.imread(str(tmp_path))
            if img is not None:
                height, width = img.shape[:2]
                try:
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
                    faces = cascade.detectMultiScale(gray, 1.1, 4, minSize=(60, 60))
                    face_detected = len(faces) > 0
                    if face_detected:
                        fx, fy, fw, fh = faces[0]
                        face_cx = fx + fw / 2
                        face_cy = fy + fh / 2
                        frame_cx = width / 2
                        frame_cy = height / 2
                        lateral_offset = abs(face_cx - frame_cx) / (width / 2)
                        vertical_offset = abs(face_cy - frame_cy) / (height / 2)
                        eye_contact_proxy = round(max(0.0, 1.0 - lateral_offset * 1.5), 2)
                        posture_proxy = round(max(0.0, 1.0 - (lateral_offset * 0.6 + vertical_offset * 0.9)), 2)

                        prev_frames = session.get("nonverbal_frames") or []
                        prev_bbox = None
                        for frame in reversed(prev_frames):
                            bbox = frame.get("face_bbox") if isinstance(frame, dict) else None
                            if isinstance(bbox, dict):
                                prev_bbox = bbox
                                break

                        cx_norm = face_cx / max(1.0, width)
                        cy_norm = face_cy / max(1.0, height)
                        area_norm = (fw * fh) / max(1.0, (width * height))
                        if prev_bbox:
                            dx = abs(cx_norm - float(prev_bbox.get("cx_norm") or cx_norm))
                            dy = abs(cy_norm - float(prev_bbox.get("cy_norm") or cy_norm))
                            da = abs(area_norm - float(prev_bbox.get("area_norm") or area_norm))
                            motion = dx + dy + da * 2.5
                            gesture_proxy = round(min(1.0, motion * 3.2), 2)
                        else:
                            gesture_proxy = 0.0

                        face_size_ratio = (fw * fh) / (width * height)
                        confidence = round(min(1.0, face_size_ratio * 10), 2)
                        prev_cx_list = [
                            float(frame["face_bbox"]["cx_norm"])
                            for frame in (session.get("nonverbal_frames") or [])[-6:]
                            if isinstance(frame, dict) and isinstance(frame.get("face_bbox"), dict)
                        ]
                        if len(prev_cx_list) >= 2:
                            mean_cx = sum(prev_cx_list) / len(prev_cx_list)
                            variance = sum((value - mean_cx) ** 2 for value in prev_cx_list) / len(prev_cx_list)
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

    now_ts = int(time.time())
    session.setdefault("nonverbal_frames", []).append({"ts": now_ts, **nonverbal})
    session["nonverbal_frames"] = session["nonverbal_frames"][-30:]

    # Adaptive calibration: use the first ~10 seconds of valid frames as baseline.
    calib = session.setdefault(
        "nonverbal_calibration",
        {
            "started_at": now_ts,
            "duration_sec": 10,
            "min_samples": 8,
            "completed": False,
        },
    )

    if not calib.get("completed"):
        started_at = int(calib.get("started_at") or now_ts)
        duration_sec = int(calib.get("duration_sec") or 10)
        min_samples = int(calib.get("min_samples") or 8)
        frames = [
            f for f in (session.get("nonverbal_frames") or [])
            if isinstance(f, dict) and f.get("face_detected") is True and int(f.get("ts") or 0) >= started_at
        ]
        elapsed = now_ts - started_at
        if elapsed >= duration_sec and len(frames) >= min_samples:
            eye_vals = [float(f.get("eye_contact") or 0.0) * 100.0 for f in frames]
            posture_vals = [float(f.get("posture") or 0.0) * 100.0 for f in frames]
            gesture_vals = [float(f.get("gesture") or 0.0) * 100.0 for f in frames]
            if eye_vals and posture_vals and gesture_vals:
                eye_avg = round(sum(eye_vals) / len(eye_vals), 1)
                posture_avg = round(sum(posture_vals) / len(posture_vals), 1)
                gesture_avg = round(sum(gesture_vals) / len(gesture_vals), 1)
                engagement_avg = round(0.4 * eye_avg + 0.35 * posture_avg + 0.25 * gesture_avg, 1)
                session["nonverbal_baseline"] = {
                    "window_sec": duration_sec,
                    "sample_count": len(frames),
                    "eye_contact_score": eye_avg,
                    "posture_score": posture_avg,
                    "gesture_score": gesture_avg,
                    "engagement_score": engagement_avg,
                    "created_at": now_ts,
                }
                calib["completed"] = True
                calib["completed_at"] = now_ts

    return jsonify({"session_id": session_id, "nonverbal": nonverbal})


@coach_bp.route("/api/coach/sessions/<session_id>/diagnostics")
def api_coach_session_diagnostics(session_id: str):
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")
    return jsonify(build_session_diagnostics(session))


@coach_bp.route("/api/coach/sessions/<session_id>/improvement_loop")
def api_coach_session_improvement_loop(session_id: str):
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")

    turns = list(session.get("turns") or [])
    plan, substance_score, dims, _ = _session_improvement_plan(session)
    return jsonify(
        {
            "session_id": session_id,
            "turn_count": len(turns),
            "overall_substance_score": substance_score,
            "dimensions": dims,
            "plan": plan,
        }
    )


# ---------------------------------------------------------------------------
# Live audio / streaming routes
# ---------------------------------------------------------------------------

@coach_bp.route("/api/coach/sessions/<session_id>/turn", methods=["POST"])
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
        transcript = _container.asr.transcribe(raw_audio_path)
    except Exception as exc:
        resp, code = _whisper_error_response(exc, "live_turn")
        return jsonify(resp), code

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
        from src.scripts.populate_raw_from_youtube import _content_analysis, _llm_feedback_fallback

        _turn_target = str((session.get("pitch_context") or {}).get("target") or "investor")
        content = _content_analysis(transcript)
        feedback = _llm_feedback_fallback(transcript, content, target=_turn_target)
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

    # Build rebound via domain service — updates session["asked_dimensions"] via CoachSession.from_dict.
    _dom_session = _CoachSession.from_dict(session)
    _dom_analysis = _PitchAnalysis.from_content_payload(content_payload, feedback)
    _dom_rebound = _domain_scoring.build_rebound(transcript, _dom_session, _dom_analysis)
    # Sync asked_dimensions back to the in-memory session dict.
    session["asked_dimensions"] = _dom_session.asked_dimensions
    coach_rebound = _dom_rebound.as_dict()
    session_mode = str(session.get("session_mode") or "standard")
    live_signals = _domain_scoring.extract_live_signals(transcript, session_mode=session_mode).as_dict()

    nonverbal_payload = None
    if raw_video_path is not None:
        nonverbal_payload = analyze_nonverbal_video(raw_video_path)
    else:
        frame_buf = session.get("nonverbal_frames") or []
        if frame_buf:
            recent = frame_buf[-10:]
            detected = [f for f in recent if f.get("face_detected") is True]
            eye_vals = [float(f.get("eye_contact")) for f in detected if f.get("eye_contact") is not None]
            posture_vals = [float(f.get("posture")) for f in detected if f.get("posture") is not None]
            gesture_vals = [float(f.get("gesture")) for f in detected if f.get("gesture") is not None]
            conf_vals = [float(f.get("confidence")) for f in detected if f.get("confidence") is not None]

            def _avg100(vals: list) -> float:
                return round(sum(vals) / len(vals) * 100.0, 1) if vals else 0.0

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
        "ts": int(time.time()),
    }
    if raw_video_path is not None:
        turn_payload["video_path"] = str(raw_video_path.relative_to(ROOT).as_posix())
    if nonverbal_payload is not None:
        turn_payload["analysis"]["nonverbal"] = nonverbal_payload

    session["turns"].append(turn_payload)
    if str(session.get("session_mode") or "standard") == "live_training" and turn_kind == "pitch_live":
        session["session_phase"] = "qa"
    nonverbal_snapshot = nonverbal_payload if isinstance(nonverbal_payload, dict) else _latest_nonverbal_snapshot(session)
    session["live_jury"] = update_live_jury_reactions(
        session.get("live_jury"),
        transcript,
        live_signals,
        nonverbal_snapshot,
        str(session.get("session_phase") or "qa"),
    )
    jury_compact = compact_live_jury_state(session.get("live_jury"))
    next_q = str(coach_rebound.get("next_question") or "").strip()
    session["next_question"] = next_q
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

    # Async-safe Supabase save (best-effort).
    try:
        _container.coach_repo.save(session)
    except Exception as _exc:
        import logging
        logging.getLogger(__name__).warning("Supabase save skipped: %s", _exc)

    return jsonify(
        {
            "session_id": session_id,
            "turn": turn_payload,
            "session_phase": session.get("session_phase") or "qa",
            "next_question": session.get("next_question"),
            "turn_count": len(session["turns"]),
            "progress_snapshot": {
                "global_trend": live_summary.get("global_trend"),
                "avg_dimension_delta": live_summary.get("avg_dimension_delta"),
                "nonverbal": live_summary.get("nonverbal"),
            },
            "live_jury": jury_compact,
        }
    )


@coach_bp.route("/api/coach/sessions/<session_id>/stream_chunk", methods=["POST"])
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

    try:
        transcript = _container.asr.transcribe_chunk(chunk_path)
    except Exception as exc:
        resp, code = _whisper_error_response(exc, "live_chunk")
        return jsonify(resp), code

    transcript = str(transcript or "").strip()
    raw_transcript = transcript
    transcript, correction_method = _smart_correct_transcript(transcript, use_llm=False)
    transcript = str(transcript or "").strip()
    speech_quality = _speech_quality_payload(transcript, live_chunk=True)
    cumulative = str(stream_state.get("cumulative_transcript") or "").strip()
    if transcript:
        cumulative = (cumulative + " " + transcript).strip() if cumulative else transcript

    session_mode = str(session.get("session_mode") or "standard")
    live_signals = _domain_scoring.extract_live_signals(cumulative or transcript, session_mode=session_mode).as_dict()
    nonverbal_snapshot = _latest_nonverbal_snapshot(session)
    session["live_jury"] = update_live_jury_reactions(
        session.get("live_jury"),
        cumulative or transcript,
        live_signals,
        nonverbal_snapshot,
        str(session.get("session_phase") or "qa"),
    )
    jury_compact = compact_live_jury_state(session.get("live_jury"))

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
            "live_jury": jury_compact,
            "updated_at": now_ts,
        }
    )


@coach_bp.route("/api/coach/sessions/<session_id>/stream_state")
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
            "live_jury": compact_live_jury_state(session.get("live_jury")),
            "updated_at": stream_state.get("updated_at"),
        }
    )


@coach_bp.route("/api/coach/sessions/<session_id>/jury_state")
def api_coach_jury_state(session_id: str):
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")
    return jsonify(
        {
            "session_id": session_id,
            "session_phase": session.get("session_phase") or "qa",
            "live_jury": compact_live_jury_state(session.get("live_jury")),
        }
    )


@coach_bp.route("/api/coach/sessions/<session_id>/stream_reply", methods=["POST"])
def api_coach_stream_reply(session_id: str):
    """Stream a live jury follow-up question token-by-token."""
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
    signals = payload.get("live_signals") or _domain_scoring.extract_live_signals(transcript, session_mode=session_mode).as_dict()
    signal_hint = (
        f"fillers={signals.get('filler_ratio_pct', 0)}%, "
        f"hesitations={signals.get('hesitation_repeats', 0)}, "
        f"weak_markers={signals.get('weak_marker_count', 0)}"
    )

    ollama_model = ""
    _domain_session = _CoachSession.from_dict(session)
    fallback_question = _domain_scoring.fallback_question(_domain_session)

    # Build jury persona from PitchContext
    ctx_dict = session.get("pitch_context") or {}
    _ctx = _PitchContext.from_dict(ctx_dict) if ctx_dict else _PitchContext()
    jury_persona = _persona_from_context(_ctx)

    prompt = (
        f"{jury_persona}\n\n"
        "Write ONLY one short follow-up question (max 22 words). "
        "No markdown, no list, no preamble, no explanation. End with '?'.\n"
        f"Weak dimensions: {weak_hint}.\n"
        f"Live speaking signals: {signal_hint}.\n"
        f"Transcript:\n{transcript[:5000]}"
    )

    @stream_with_context
    def _stream():
        collected = ""
        try:
            for token in _container.llm.stream_tokens(prompt):
                collected += token
                yield json.dumps({"type": "token", "text": token}, ensure_ascii=False) + "\n"
        except Exception:
            collected = ""

        final_text = _sanitize_streamed_question(collected)
        if not final_text:
            final_text = fallback_question
        q_hist = session.setdefault("question_history", [])
        if _domain_scoring.is_redundant_question(final_text, q_hist):
            final_text = _domain_scoring.fallback_question(_CoachSession.from_dict(session))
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


@coach_bp.route("/api/coach/sessions/<session_id>/stream_tts_chunk", methods=["POST"])
def api_coach_stream_tts_chunk(session_id: str):
    """Generate one low-latency TTS chunk for live mode (OpenAI TTS)."""
    session = COACH_SESSIONS.get(session_id)
    if not session:
        abort(404, f"coach session {session_id!r} not found")

    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text") or "").strip()
    chunk_index = int(payload.get("chunk_index") or 0)
    if len(text) < 2:
        return jsonify({"error": "Missing chunk text"}), 400

    out_dir = DATA / "assets" / "coach_sessions" / session_id / "tts_chunks"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_idx = max(0, chunk_index)
    out_wav = out_dir / f"chunk_{safe_idx:04d}_{uuid.uuid4().hex[:8]}.wav"

    ok, err = _container.tts.synthesize(text, out_wav)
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


@coach_bp.route("/api/coach/avatar_clips")
def api_coach_avatar_clips():
    """List available pre-rendered avatar expression clips."""
    return jsonify(_discover_avatar_clips())