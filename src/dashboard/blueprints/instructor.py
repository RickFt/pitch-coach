"""
Instructor blueprint — async review of finalized coach sessions.

Role required: 'instructor' or 'admin'.

Routes
------
GET  /instructor                                → Instructor dashboard page
GET  /api/instructor/cohorts                    → Cohorts accessible to this instructor
GET  /api/instructor/sessions                   → Finalized sessions in instructor's cohorts
GET  /api/instructor/sessions/<id>              → Session detail (summary + turns + scores)
GET  /api/instructor/sessions/<id>/review       → Get existing review (if any)
POST /api/instructor/sessions/<id>/review       → Create or update review
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

from flask import Blueprint, jsonify, redirect, request, send_from_directory, session

from src.dashboard.db import get_db
from src.dashboard.roles import effective_role_for_user, user_has_role
from src.dashboard.state import STATIC

instructor_bp = Blueprint("instructor", __name__)
log = logging.getLogger(__name__)


# ── Auth guard ────────────────────────────────────────────────────────────────

def _require_instructor():
    user = session.get("user")
    if not user:
        return redirect("/login")
    if not user_has_role(user, "instructor", "admin"):
        return redirect("/dashboard")
    return None


def _current_user():
    return session.get("user") or {}


# ── Pages ─────────────────────────────────────────────────────────────────────

@instructor_bp.route("/instructor")
def instructor_panel():
    guard = _require_instructor()
    if guard is not None:
        return guard
    return send_from_directory(str(STATIC), "instructor.html")


# ── API: cohorts accessible to this instructor ────────────────────────────────

@instructor_bp.route("/api/instructor/cohorts")
def api_instructor_cohorts():
    guard = _require_instructor()
    if guard is not None:
        return jsonify({"error": "Unauthorized"}), 401

    user = _current_user()
    try:
        db = get_db()
        if effective_role_for_user(user) == "admin":
            res = db.table("cohorts").select("*, institutions(name)").order("created_at", desc=False).execute()
        else:
            institution_row = db.table("users").select("institution_id").eq("id", user["id"]).limit(1).execute()
            if not institution_row.data or not institution_row.data[0].get("institution_id"):
                return jsonify({"cohorts": []})
            inst_id = institution_row.data[0]["institution_id"]
            res = db.table("cohorts").select("*, institutions(name)").eq("institution_id", inst_id).order("created_at", desc=False).execute()

        rows = []
        for r in (res.data or []):
            inst = r.pop("institutions", None) or {}
            r["institution_name"] = inst.get("name", "—")
            rows.append(r)
        return jsonify({"cohorts": rows})
    except Exception as e:
        log.exception("instructor cohorts error")
        return jsonify({"error": str(e)}), 500


# ── API: finalized sessions in instructor's cohorts ───────────────────────────

@instructor_bp.route("/api/instructor/sessions")
def api_instructor_sessions():
    guard = _require_instructor()
    if guard is not None:
        return jsonify({"error": "Unauthorized"}), 401

    user = _current_user()
    cohort_id = request.args.get("cohort_id", "").strip()
    page = max(1, int(request.args.get("page", 1)))
    limit = 50
    offset = (page - 1) * limit

    try:
        db = get_db()

        # Determine which cohort ids are accessible
        if effective_role_for_user(user) == "admin":
            accessible_cohorts = None  # all
        else:
            institution_row = db.table("users").select("institution_id").eq("id", user["id"]).limit(1).execute()
            if not institution_row.data or not institution_row.data[0].get("institution_id"):
                return jsonify({"sessions": [], "total": 0})
            inst_id = institution_row.data[0]["institution_id"]
            cohorts_res = db.table("cohorts").select("id").eq("institution_id", inst_id).execute()
            accessible_cohorts = [r["id"] for r in (cohorts_res.data or [])]
            if not accessible_cohorts:
                return jsonify({"sessions": [], "total": 0})

        # Get learner ids in accessible cohorts
        q = db.table("users").select("id, full_name, email, cohort_id")
        if accessible_cohorts is not None:
            q = q.in_("cohort_id", accessible_cohorts)
        if cohort_id:
            q = q.eq("cohort_id", cohort_id)
        learner_res = q.execute()
        learner_map = {r["id"]: r for r in (learner_res.data or [])}
        if not learner_map:
            return jsonify({"sessions": [], "total": 0})

        learner_ids = list(learner_map.keys())

        # Get finalized sessions for those learners
        sessions_q = (
            db.table("coach_sessions")
            .select("session_id, user_id, status, jury_target, final_score, scenario, language, created_at, finalized_at")
            .eq("status", "finalized")
            .in_("user_id", learner_ids)
            .order("finalized_at", desc=True)
            .range(offset, offset + limit - 1)
        )
        sessions_res = sessions_q.execute()
        session_ids = [s["session_id"] for s in (sessions_res.data or [])]

        # Fetch existing reviews for these sessions
        reviews_map = {}
        if session_ids:
            rev_res = db.table("session_reviews").select("session_id, rating, reviewer_id").in_("session_id", session_ids).execute()
            for rev in (rev_res.data or []):
                reviews_map[rev["session_id"]] = rev

        rows = []
        for s in (sessions_res.data or []):
            learner = learner_map.get(s["user_id"]) or {}
            rev = reviews_map.get(s["session_id"])
            rows.append({
                **s,
                "learner_name": learner.get("full_name") or learner.get("email") or "—",
                "learner_email": learner.get("email") or "—",
                "cohort_id": learner.get("cohort_id"),
                "has_review": rev is not None,
                "review_rating": rev["rating"] if rev else None,
            })

        return jsonify({"sessions": rows, "total": len(rows), "page": page})
    except Exception as e:
        log.exception("instructor sessions error")
        return jsonify({"error": str(e)}), 500


# ── API: session detail ───────────────────────────────────────────────────────

@instructor_bp.route("/api/instructor/sessions/<session_id>")
def api_instructor_session_detail(session_id: str):
    guard = _require_instructor()
    if guard is not None:
        return jsonify({"error": "Unauthorized"}), 401

    try:
        db = get_db()
        res = db.table("coach_sessions").select("*").eq("session_id", session_id).limit(1).execute()
        if not res.data:
            return jsonify({"error": "Session not found"}), 404
        row = res.data[0]

        # Security: verify instructor has access to this session's learner
        user = _current_user()
        if effective_role_for_user(user) != "admin":
            learner_res = db.table("users").select("institution_id").eq("id", row["user_id"]).limit(1).execute()
            if not learner_res.data:
                return jsonify({"error": "Forbidden"}), 403
            inst_id = db.table("users").select("institution_id").eq("id", user["id"]).limit(1).execute()
            if not inst_id.data or inst_id.data[0].get("institution_id") != learner_res.data[0].get("institution_id"):
                return jsonify({"error": "Forbidden"}), 403

        # Enrich with learner info
        learner_res = db.table("users").select("full_name, email, cohort_id").eq("id", row["user_id"]).limit(1).execute()
        learner = learner_res.data[0] if learner_res.data else {}

        # Enrich with cohort info
        cohort = {}
        if learner.get("cohort_id"):
            cres = db.table("cohorts").select("name, jury_target").eq("id", learner["cohort_id"]).limit(1).execute()
            cohort = cres.data[0] if cres.data else {}

        return jsonify({
            "session": row,
            "learner": learner,
            "cohort": cohort,
        })
    except Exception as e:
        log.exception("instructor session detail error")
        return jsonify({"error": str(e)}), 500


# ── API: get review ───────────────────────────────────────────────────────────

@instructor_bp.route("/api/instructor/sessions/<session_id>/review", methods=["GET"])
def api_instructor_get_review(session_id: str):
    guard = _require_instructor()
    if guard is not None:
        return jsonify({"error": "Unauthorized"}), 401

    user = _current_user()
    try:
        db = get_db()
        res = db.table("session_reviews").select("*").eq("session_id", session_id).eq("reviewer_id", user["id"]).limit(1).execute()
        return jsonify({"review": res.data[0] if res.data else None})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── API: create/update review ─────────────────────────────────────────────────

@instructor_bp.route("/api/instructor/sessions/<session_id>/review", methods=["POST"])
def api_instructor_upsert_review(session_id: str):
    guard = _require_instructor()
    if guard is not None:
        return jsonify({"error": "Unauthorized"}), 401

    user = _current_user()
    body = request.get_json(silent=True) or {}
    rating = body.get("rating")
    feedback_text = str(body.get("feedback_text") or "").strip() or None
    strengths = str(body.get("strengths") or "").strip() or None
    improvements = str(body.get("improvements") or "").strip() or None
    timestamp_notes = body.get("timestamp_notes")
    if timestamp_notes is not None and not isinstance(timestamp_notes, list):
        timestamp_notes = None

    if rating is not None:
        try:
            rating = int(rating)
            if not (1 <= rating <= 5):
                return jsonify({"error": "rating must be between 1 and 5"}), 400
        except (ValueError, TypeError):
            return jsonify({"error": "rating must be an integer"}), 400

    try:
        db = get_db()
        now_str = datetime.now(timezone.utc).isoformat()
        payload = {
            "session_id": session_id,
            "reviewer_id": user["id"],
            "updated_at": now_str,
        }
        if rating is not None:
            payload["rating"] = rating
        if feedback_text is not None:
            payload["feedback_text"] = feedback_text
        if strengths is not None:
            payload["strengths"] = strengths
        if improvements is not None:
            payload["improvements"] = improvements
        if timestamp_notes is not None:
            payload["timestamp_notes"] = timestamp_notes

        # Upsert
        existing = db.table("session_reviews").select("id").eq("session_id", session_id).eq("reviewer_id", user["id"]).limit(1).execute()
        if existing.data:
            db.table("session_reviews").update(payload).eq("session_id", session_id).eq("reviewer_id", user["id"]).execute()
        else:
            payload["created_at"] = now_str
            db.table("session_reviews").insert(payload).execute()

        res = db.table("session_reviews").select("*").eq("session_id", session_id).eq("reviewer_id", user["id"]).limit(1).execute()
        return jsonify({"review": res.data[0] if res.data else {}, "ok": True})
    except Exception as e:
        log.exception("instructor review upsert error")
        return jsonify({"error": str(e)}), 500


# ── API: learner read-only access to their own session review ─────────────────

@instructor_bp.route("/api/coach/sessions/<session_id>/review", methods=["GET"])
def api_learner_get_review(session_id: str):
    user = session.get("user")
    if not user:
        return jsonify({"error": "Unauthorized"}), 401
    try:
        db = get_db()
        # Verify session belongs to this user
        sess_res = db.table("coach_sessions").select("user_id").eq("session_id", session_id).limit(1).execute()
        if not sess_res.data:
            # Historical or migrated sessions may no longer exist in coach_sessions.
            # Return empty review to keep learner UI stable.
            return jsonify({"review": None})
        if sess_res.data[0]["user_id"] != user["id"]:
            return jsonify({"error": "Forbidden"}), 403
        # Return review (any reviewer)
        rev_res = db.table("session_reviews").select("rating, feedback_text, strengths, improvements, timestamp_notes, created_at").eq("session_id", session_id).limit(1).execute()
        return jsonify({"review": rev_res.data[0] if rev_res.data else None})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
