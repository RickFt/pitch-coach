"""
Institution blueprint — B2B reporting API for incubators, accelerators & business schools.

Role required: 'institution' (read own cohorts only) or 'admin' (read all).

Routes
------
GET  /institution                              → Institution dashboard page
GET  /api/institution/me                       → Current institution profile
GET  /api/institution/cohorts                  → List cohorts for current institution
POST /api/institution/cohorts                  → Create a cohort (admin only)
GET  /api/institution/cohorts/<id>/learners    → Learner list + progress per cohort
GET  /api/institution/cohorts/<id>/heatmap     → Collective dimension heatmap
GET  /api/institution/cohorts/<id>/export      → CSV export of learner scores
PATCH /api/institution/cohorts/<id>            → Update cohort metadata (weekly_focus, etc.)
"""
from __future__ import annotations

import csv
import io
import logging
from datetime import date, datetime, timedelta, timezone

from flask import Blueprint, jsonify, redirect, request, send_from_directory, session

from src.dashboard.db import get_db
from src.dashboard.roles import effective_role_for_user, user_has_role
from src.dashboard.state import STATIC

institution_bp = Blueprint("institution", __name__)
log = logging.getLogger(__name__)

# ── Auth helpers ──────────────────────────────────────────────────────────────

def _require_institution():
    """Return None if caller has role institution or admin, else a redirect/403."""
    user = session.get("user")
    if not user:
        return redirect("/login")
    if not user_has_role(user, "institution", "admin"):
        return jsonify({"error": "Institution access required"}), 403
    return None


def _require_admin():
    user = session.get("user")
    if not user:
        return redirect("/login")
    if effective_role_for_user(user) != "admin":
        return jsonify({"error": "Admin access required"}), 403
    return None


def _current_user():
    return session.get("user") or {}


def _require_logged_in_json():
    user = session.get("user")
    if not user:
        return None, (jsonify({"error": "Authentication required"}), 401)
    return user, None


def _safe_int(value, default: int, min_value: int | None = None, max_value: int | None = None) -> int:
    try:
        out = int(value)
    except Exception:
        out = default
    if min_value is not None:
        out = max(min_value, out)
    if max_value is not None:
        out = min(max_value, out)
    return out


def _parse_iso_utc(raw: str | None) -> str | None:
    txt = str(raw or "").strip()
    if not txt:
        return None
    try:
        dt = datetime.fromisoformat(txt.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except Exception:
        return None


def _load_user_linkage(user_id: str) -> dict:
    try:
        res = (
            get_db()
            .table("users")
            .select("id, email, full_name, role, institution_id, cohort_id")
            .eq("id", user_id)
            .limit(1)
            .execute()
        )
        return (res.data or [{}])[0]
    except Exception:
        return {}


def _active_bookings_count_by_slot(slot_ids: list[str]) -> dict[str, int]:
    if not slot_ids:
        return {}
    try:
        rows = (
            get_db()
            .table("institution_live_bookings")
            .select("slot_id,status")
            .in_("slot_id", slot_ids)
            .eq("status", "booked")
            .execute()
            .data
            or []
        )
        counts: dict[str, int] = {}
        for row in rows:
            sid = str(row.get("slot_id") or "")
            if sid:
                counts[sid] = counts.get(sid, 0) + 1
        return counts
    except Exception:
        return {}


def _institution_id_for_user(user: dict) -> str | None:
    """Look up institution_id from DB for the logged-in user."""
    try:
        res = (
            get_db()
            .table("users")
            .select("institution_id")
            .eq("id", user["id"])
            .single()
            .execute()
        )
        return (res.data or {}).get("institution_id")
    except Exception:
        return None


# ── Pages ─────────────────────────────────────────────────────────────────────

@institution_bp.route("/institution")
def institution_page():
    guard = _require_institution()
    if guard is not None:
        return guard
    return send_from_directory(str(STATIC), "institution.html")


# ── API ───────────────────────────────────────────────────────────────────────

@institution_bp.route("/api/institution/me")
def api_institution_me():
    guard = _require_institution()
    if guard is not None:
        return guard
    user = _current_user()
    inst_id = _institution_id_for_user(user)
    if not inst_id:
        return jsonify({"error": "No institution linked to this account"}), 404
    try:
        res = get_db().table("institutions").select("*").eq("id", inst_id).single().execute()
        return jsonify({"institution": res.data})
    except Exception as exc:
        log.exception("api_institution_me")
        return jsonify({"error": str(exc)}), 500


@institution_bp.route("/api/institution/cohorts", methods=["GET"])
def api_list_cohorts():
    guard = _require_institution()
    if guard is not None:
        return guard
    user = _current_user()
    try:
        db = get_db()
        if effective_role_for_user(user) == "admin":
            res = db.table("cohorts").select("*, institutions(name,slug)").order("created_at", desc=True).execute()
        else:
            inst_id = _institution_id_for_user(user)
            if not inst_id:
                return jsonify({"cohorts": []})
            res = (
                db.table("cohorts")
                .select("*, institutions(name,slug)")
                .eq("institution_id", inst_id)
                .order("created_at", desc=True)
                .execute()
            )
        return jsonify({"cohorts": res.data or []})
    except Exception as exc:
        log.exception("api_list_cohorts")
        return jsonify({"error": str(exc)}), 500


@institution_bp.route("/api/institution/cohorts", methods=["POST"])
def api_create_cohort():
    guard = _require_admin()
    if guard is not None:
        return guard
    body = request.get_json(silent=True) or {}
    required = ("institution_id", "name")
    if any(k not in body for k in required):
        return jsonify({"error": f"Missing fields: {required}"}), 400
    payload = {
        "institution_id": str(body["institution_id"]),
        "name": str(body["name"])[:120],
        "jury_target": str(body.get("jury_target") or "investor"),
        "score_threshold": float(body.get("score_threshold") or 70),
        "weekly_focus": body.get("weekly_focus"),
    }
    if body.get("start_date"):
        payload["start_date"] = str(body["start_date"])
    if body.get("end_date"):
        payload["end_date"] = str(body["end_date"])
    try:
        res = get_db().table("cohorts").insert(payload).execute()
        return jsonify({"cohort": (res.data or [{}])[0]}), 201
    except Exception as exc:
        log.exception("api_create_cohort")
        return jsonify({"error": str(exc)}), 500


@institution_bp.route("/api/institution/cohorts/<cohort_id>", methods=["PATCH"])
def api_update_cohort(cohort_id: str):
    guard = _require_institution()
    if guard is not None:
        return guard
    body = request.get_json(silent=True) or {}
    allowed = {"name", "jury_target", "score_threshold", "weekly_focus", "start_date", "end_date"}
    updates = {k: v for k, v in body.items() if k in allowed}
    if not updates:
        return jsonify({"error": "No valid fields to update"}), 400
    # Institution users can only update their own cohorts
    user = _current_user()
    try:
        db = get_db()
        if effective_role_for_user(user) != "admin":
            inst_id = _institution_id_for_user(user)
            check = db.table("cohorts").select("institution_id").eq("id", cohort_id).single().execute()
            if not check.data or str(check.data.get("institution_id")) != str(inst_id):
                return jsonify({"error": "Not authorised to update this cohort"}), 403
        res = db.table("cohorts").update(updates).eq("id", cohort_id).execute()
        return jsonify({"cohort": (res.data or [{}])[0]})
    except Exception as exc:
        log.exception("api_update_cohort")
        return jsonify({"error": str(exc)}), 500


@institution_bp.route("/api/institution/cohorts/<cohort_id>/learners")
def api_cohort_learners(cohort_id: str):
    guard = _require_institution()
    if guard is not None:
        return guard
    user = _current_user()
    try:
        db = get_db()
        # Access control: institution users may only see their own cohorts
        cohort_res = db.table("cohorts").select("*").eq("id", cohort_id).single().execute()
        cohort = cohort_res.data
        if not cohort:
            return jsonify({"error": "Cohort not found"}), 404
        if effective_role_for_user(user) != "admin":
            inst_id = _institution_id_for_user(user)
            if str(cohort.get("institution_id")) != str(inst_id):
                return jsonify({"error": "Access denied"}), 403

        # Fetch learners in this cohort
        learner_res = (
            db.table("users")
            .select("id, full_name, email, created_at")
            .eq("cohort_id", cohort_id)
            .execute()
        )
        learners = learner_res.data or []
        user_ids = [u["id"] for u in learners]

        # Fetch progress for all learners
        progress_map: dict[str, dict] = {}
        if user_ids:
            prog_res = (
                db.table("user_progress")
                .select("*")
                .in_("user_id", user_ids)
                .execute()
            )
            for p in (prog_res.data or []):
                progress_map[str(p["user_id"])] = p

        # Fetch session counts per learner
        sessions_map: dict[str, int] = {}
        if user_ids:
            sess_res = (
                db.table("coach_sessions")
                .select("user_id, session_id")
                .in_("user_id", user_ids)
                .eq("status", "finalized")
                .execute()
            )
            for s in (sess_res.data or []):
                uid = str(s["user_id"])
                sessions_map[uid] = sessions_map.get(uid, 0) + 1

        # Check badges
        badge_res = db.table("cohort_badges").select("user_id, score, awarded_at").eq("cohort_id", cohort_id).execute()
        badge_map = {str(b["user_id"]): b for b in (badge_res.data or [])}

        result = []
        for u in learners:
            uid = str(u["id"])
            prog = progress_map.get(uid, {})
            result.append({
                "user_id": uid,
                "full_name": u.get("full_name") or "—",
                "email": u.get("email"),
                "joined_at": u.get("created_at"),
                "sessions_total": sessions_map.get(uid, 0),
                "avg_score": prog.get("avg_score", 0),
                "best_score": prog.get("best_score", 0),
                "sessions_this_week": prog.get("sessions_this_week", 0),
                "dimensions": {
                    "problem":        prog.get("dim_structure", 0),  # mapped
                    "clarity":        prog.get("dim_clarity", 0),
                    "impact":         prog.get("dim_impact", 0),
                    "objections":     prog.get("dim_objections", 0),
                    "presence":       prog.get("dim_presence", 0),
                    "closing":        prog.get("dim_closing", 0),
                },
                "badge": badge_map.get(uid),
            })

        # Sort by avg_score descending (leaderboard order)
        result.sort(key=lambda x: x["avg_score"], reverse=True)

        return jsonify({
            "cohort": cohort,
            "learners": result,
            "total": len(result),
        })
    except Exception as exc:
        log.exception("api_cohort_learners")
        return jsonify({"error": str(exc)}), 500


@institution_bp.route("/api/institution/cohorts/<cohort_id>/heatmap")
def api_cohort_heatmap(cohort_id: str):
    """Return average score per coaching dimension for the whole cohort."""
    guard = _require_institution()
    if guard is not None:
        return guard
    user = _current_user()
    try:
        db = get_db()
        cohort_res = db.table("cohorts").select("institution_id, name, jury_target").eq("id", cohort_id).single().execute()
        cohort = cohort_res.data
        if not cohort:
            return jsonify({"error": "Cohort not found"}), 404
        if effective_role_for_user(user) != "admin":
            inst_id = _institution_id_for_user(user)
            if str(cohort.get("institution_id")) != str(inst_id):
                return jsonify({"error": "Access denied"}), 403

        learner_res = db.table("users").select("id").eq("cohort_id", cohort_id).execute()
        user_ids = [u["id"] for u in (learner_res.data or [])]
        if not user_ids:
            return jsonify({"cohort_id": cohort_id, "heatmap": {}, "learner_count": 0})

        prog_res = (
            db.table("user_progress")
            .select("dim_structure,dim_clarity,dim_impact,dim_objections,dim_presence,dim_closing,avg_score")
            .in_("user_id", user_ids)
            .execute()
        )
        rows = prog_res.data or []
        dims = ["dim_structure", "dim_clarity", "dim_impact", "dim_objections", "dim_presence", "dim_closing"]
        labels = ["structure", "clarity", "impact", "objections", "presence", "closing"]
        heatmap = {}
        for dim, label in zip(dims, labels):
            values = [r.get(dim) or 0 for r in rows]
            heatmap[label] = round(sum(values) / len(values), 1) if values else 0
        avg_overall = round(sum(r.get("avg_score") or 0 for r in rows) / len(rows), 1) if rows else 0

        # Identify weakest dimension
        weakest = min(heatmap, key=lambda k: heatmap[k]) if heatmap else None

        return jsonify({
            "cohort_id": cohort_id,
            "cohort_name": cohort.get("name"),
            "jury_target": cohort.get("jury_target"),
            "learner_count": len(user_ids),
            "avg_overall": avg_overall,
            "heatmap": heatmap,
            "weakest_dimension": weakest,
        })
    except Exception as exc:
        log.exception("api_cohort_heatmap")
        return jsonify({"error": str(exc)}), 500


@institution_bp.route("/api/institution/cohorts/<cohort_id>/export")
def api_cohort_export(cohort_id: str):
    """Download learner scores as CSV."""
    guard = _require_institution()
    if guard is not None:
        return guard
    user = _current_user()
    try:
        db = get_db()
        cohort_res = db.table("cohorts").select("institution_id, name").eq("id", cohort_id).single().execute()
        cohort = cohort_res.data
        if not cohort:
            return jsonify({"error": "Cohort not found"}), 404
        if effective_role_for_user(user) != "admin":
            inst_id = _institution_id_for_user(user)
            if str(cohort.get("institution_id")) != str(inst_id):
                return jsonify({"error": "Access denied"}), 403

        learner_res = db.table("users").select("id, full_name, email, created_at").eq("cohort_id", cohort_id).execute()
        learners = learner_res.data or []
        user_ids = [u["id"] for u in learners]

        progress_map: dict[str, dict] = {}
        if user_ids:
            prog_res = db.table("user_progress").select("*").in_("user_id", user_ids).execute()
            for p in (prog_res.data or []):
                progress_map[str(p["user_id"])] = p

        sessions_map: dict[str, int] = {}
        if user_ids:
            sess_res = (
                db.table("coach_sessions")
                .select("user_id, session_id")
                .in_("user_id", user_ids)
                .eq("status", "finalized")
                .execute()
            )
            for s in (sess_res.data or []):
                uid = str(s["user_id"])
                sessions_map[uid] = sessions_map.get(uid, 0) + 1

        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow([
            "Nom", "Email", "Sessions", "Score moyen", "Meilleur score",
            "Structure", "Clarté", "Impact", "Objections", "Présence", "Conclusion",
            "Inscrit le"
        ])
        for u in learners:
            uid = str(u["id"])
            p = progress_map.get(uid, {})
            writer.writerow([
                u.get("full_name") or "",
                u.get("email") or "",
                sessions_map.get(uid, 0),
                round(p.get("avg_score") or 0, 1),
                round(p.get("best_score") or 0, 1),
                round(p.get("dim_structure") or 0, 1),
                round(p.get("dim_clarity") or 0, 1),
                round(p.get("dim_impact") or 0, 1),
                round(p.get("dim_objections") or 0, 1),
                round(p.get("dim_presence") or 0, 1),
                round(p.get("dim_closing") or 0, 1),
                str(u.get("created_at") or "")[:10],
            ])

        cohort_name_slug = (cohort.get("name") or "cohort").lower().replace(" ", "-")[:30]
        filename = f"cohorte_{cohort_name_slug}_{date.today().isoformat()}.csv"

        from flask import Response
        return Response(
            output.getvalue(),
            mimetype="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    except Exception as exc:
        log.exception("api_cohort_export")
        return jsonify({"error": str(exc)}), 500


# ── Production live scheduling APIs ──────────────────────────────────────────

@institution_bp.route("/api/institution/schedule/slots", methods=["GET"])
def api_institution_schedule_slots():
    user, err = _require_logged_in_json()
    if err is not None:
        return err

    role = effective_role_for_user(user)
    if role not in {"admin", "institution", "learner", "user"}:
        return jsonify({"error": "Access denied"}), 403

    db = get_db()
    linked = _load_user_linkage(str(user.get("id") or ""))
    inst_id = str(linked.get("institution_id") or "").strip()

    if role == "admin":
        inst_id = str(request.args.get("institution_id") or inst_id).strip()
    if not inst_id:
        return jsonify({"slots": [], "total": 0})

    cohort_filter = str(request.args.get("cohort_id") or "").strip()
    if role in {"learner", "user"}:
        cohort_filter = str(linked.get("cohort_id") or "").strip()

    now_utc = datetime.now(timezone.utc)
    from_ts = _parse_iso_utc(request.args.get("from")) or (now_utc - timedelta(days=2)).isoformat()
    to_ts = _parse_iso_utc(request.args.get("to")) or (now_utc + timedelta(days=60)).isoformat()
    only_open = str(request.args.get("only_open") or "1").strip() in {"1", "true", "yes"}

    try:
        q = (
            db.table("institution_live_slots")
            .select("id,institution_id,cohort_id,instructor_id,start_at,end_at,timezone,capacity,location_type,meeting_url,notes,status,created_at,updated_at")
            .eq("institution_id", inst_id)
            .gte("start_at", from_ts)
            .lte("start_at", to_ts)
            .order("start_at", desc=False)
        )
        if only_open:
            q = q.eq("status", "open")
        if cohort_filter:
            q = q.eq("cohort_id", cohort_filter)
        slots = q.execute().data or []

        slot_ids = [str(s.get("id")) for s in slots if s.get("id")]
        booked_counts = _active_bookings_count_by_slot(slot_ids)

        learner_booked_slot_ids: set[str] = set()
        if role in {"learner", "user"} and slot_ids:
            rows = (
                db.table("institution_live_bookings")
                .select("slot_id")
                .eq("learner_id", str(user.get("id") or ""))
                .eq("status", "booked")
                .in_("slot_id", slot_ids)
                .execute()
                .data
                or []
            )
            learner_booked_slot_ids = {str(r.get("slot_id")) for r in rows if r.get("slot_id")}

        out = []
        for s in slots:
            sid = str(s.get("id") or "")
            booked = int(booked_counts.get(sid, 0))
            cap = int(s.get("capacity") or 1)
            is_full = booked >= cap
            row = dict(s)
            row["booked_count"] = booked
            row["is_full"] = is_full
            row["can_book"] = (role in {"learner", "user"}) and (sid not in learner_booked_slot_ids) and (not is_full)
            out.append(row)

        return jsonify({"slots": out, "total": len(out), "institution_id": inst_id})
    except Exception as exc:
        log.exception("api_institution_schedule_slots")
        return jsonify({"error": str(exc)}), 500


@institution_bp.route("/api/institution/schedule/slots", methods=["POST"])
def api_institution_schedule_create_slot():
    user, err = _require_logged_in_json()
    if err is not None:
        return err
    role = effective_role_for_user(user)
    if role not in {"admin", "institution"}:
        return jsonify({"error": "Institution access required"}), 403

    body = request.get_json(silent=True) or {}
    start_at = _parse_iso_utc(body.get("start_at"))
    end_at = _parse_iso_utc(body.get("end_at"))
    if not start_at or not end_at:
        return jsonify({"error": "start_at and end_at are required (ISO datetime)"}), 400
    if end_at <= start_at:
        return jsonify({"error": "end_at must be greater than start_at"}), 400

    linked = _load_user_linkage(str(user.get("id") or ""))
    inst_id = str(linked.get("institution_id") or "").strip()
    if role == "admin":
        inst_id = str(body.get("institution_id") or inst_id).strip()
    if not inst_id:
        return jsonify({"error": "institution_id is required"}), 400

    cohort_id = str(body.get("cohort_id") or "").strip() or None
    instructor_id = str(body.get("instructor_id") or "").strip() or None
    capacity = _safe_int(body.get("capacity"), 1, 1, 200)
    timezone_name = str(body.get("timezone") or "Europe/Paris").strip()[:64] or "Europe/Paris"
    location_type = str(body.get("location_type") or "online").strip().lower()
    if location_type not in {"online", "onsite"}:
        location_type = "online"
    meeting_url = str(body.get("meeting_url") or "").strip()[:500] or None
    notes = str(body.get("notes") or "").strip()[:3000] or None

    try:
        db = get_db()
        if cohort_id:
            cohort = db.table("cohorts").select("id,institution_id").eq("id", cohort_id).limit(1).execute().data or []
            if not cohort:
                return jsonify({"error": "Unknown cohort_id"}), 404
            if str(cohort[0].get("institution_id") or "") != inst_id:
                return jsonify({"error": "cohort_id does not belong to institution"}), 400

        if instructor_id:
            ins = db.table("users").select("id,role,institution_id").eq("id", instructor_id).limit(1).execute().data or []
            if not ins:
                return jsonify({"error": "Unknown instructor_id"}), 404
            ins_row = ins[0]
            if str(ins_row.get("institution_id") or "") != inst_id:
                return jsonify({"error": "Instructor is not linked to this institution"}), 400

        row = {
            "institution_id": inst_id,
            "cohort_id": cohort_id,
            "instructor_id": instructor_id,
            "start_at": start_at,
            "end_at": end_at,
            "timezone": timezone_name,
            "capacity": capacity,
            "location_type": location_type,
            "meeting_url": meeting_url,
            "notes": notes,
            "status": "open",
            "created_by": str(user.get("id") or "") or None,
        }
        created = db.table("institution_live_slots").insert(row).execute().data or []
        return jsonify({"slot": (created[0] if created else row)}), 201
    except Exception as exc:
        log.exception("api_institution_schedule_create_slot")
        return jsonify({"error": str(exc)}), 500


@institution_bp.route("/api/institution/schedule/slots/<slot_id>", methods=["PATCH"])
def api_institution_schedule_update_slot(slot_id: str):
    user, err = _require_logged_in_json()
    if err is not None:
        return err
    role = effective_role_for_user(user)
    if role not in {"admin", "institution"}:
        return jsonify({"error": "Institution access required"}), 403

    body = request.get_json(silent=True) or {}
    updates = {}
    if "start_at" in body:
        parsed = _parse_iso_utc(body.get("start_at"))
        if not parsed:
            return jsonify({"error": "Invalid start_at"}), 400
        updates["start_at"] = parsed
    if "end_at" in body:
        parsed = _parse_iso_utc(body.get("end_at"))
        if not parsed:
            return jsonify({"error": "Invalid end_at"}), 400
        updates["end_at"] = parsed
    if "capacity" in body:
        updates["capacity"] = _safe_int(body.get("capacity"), 1, 1, 200)
    if "meeting_url" in body:
        updates["meeting_url"] = str(body.get("meeting_url") or "").strip()[:500] or None
    if "notes" in body:
        updates["notes"] = str(body.get("notes") or "").strip()[:3000] or None
    if "status" in body:
        status = str(body.get("status") or "").strip().lower()
        if status not in {"open", "closed", "cancelled"}:
            return jsonify({"error": "Invalid status"}), 400
        updates["status"] = status
    if "timezone" in body:
        updates["timezone"] = str(body.get("timezone") or "Europe/Paris").strip()[:64] or "Europe/Paris"

    if not updates:
        return jsonify({"error": "No valid fields to update"}), 400

    try:
        db = get_db()
        slot_rows = db.table("institution_live_slots").select("id,institution_id").eq("id", slot_id).limit(1).execute().data or []
        if not slot_rows:
            return jsonify({"error": "Slot not found"}), 404
        slot = slot_rows[0]
        if role != "admin":
            linked = _load_user_linkage(str(user.get("id") or ""))
            inst_id = str(linked.get("institution_id") or "")
            if str(slot.get("institution_id") or "") != inst_id:
                return jsonify({"error": "Not authorised"}), 403

        updated = db.table("institution_live_slots").update(updates).eq("id", slot_id).execute().data or []
        return jsonify({"slot": (updated[0] if updated else None)})
    except Exception as exc:
        log.exception("api_institution_schedule_update_slot")
        return jsonify({"error": str(exc)}), 500


@institution_bp.route("/api/institution/schedule/bookings", methods=["GET"])
def api_institution_schedule_bookings():
    user, err = _require_logged_in_json()
    if err is not None:
        return err
    role = effective_role_for_user(user)
    if role not in {"admin", "institution"}:
        return jsonify({"error": "Institution access required"}), 403

    linked = _load_user_linkage(str(user.get("id") or ""))
    inst_id = str(linked.get("institution_id") or "").strip()
    if role == "admin":
        inst_id = str(request.args.get("institution_id") or inst_id).strip()
    if not inst_id:
        return jsonify({"bookings": [], "total": 0})

    status_filter = str(request.args.get("status") or "").strip().lower()

    try:
        db = get_db()
        q = db.table("institution_live_bookings").select("*").eq("institution_id", inst_id).order("booked_at", desc=True)
        if status_filter in {"booked", "cancelled", "completed", "no_show"}:
            q = q.eq("status", status_filter)
        bookings = q.execute().data or []

        learner_ids = list({str(b.get("learner_id")) for b in bookings if b.get("learner_id")})
        slot_ids = list({str(b.get("slot_id")) for b in bookings if b.get("slot_id")})

        learners_map: dict[str, dict] = {}
        if learner_ids:
            rows = db.table("users").select("id,full_name,email").in_("id", learner_ids).execute().data or []
            learners_map = {str(r.get("id")): r for r in rows if r.get("id")}

        slots_map: dict[str, dict] = {}
        if slot_ids:
            rows = db.table("institution_live_slots").select("id,start_at,end_at,timezone,meeting_url,status,cohort_id,instructor_id").in_("id", slot_ids).execute().data or []
            slots_map = {str(r.get("id")): r for r in rows if r.get("id")}

        out = []
        for b in bookings:
            sid = str(b.get("slot_id") or "")
            lid = str(b.get("learner_id") or "")
            out.append(
                {
                    **b,
                    "slot": slots_map.get(sid),
                    "learner": learners_map.get(lid),
                }
            )
        return jsonify({"bookings": out, "total": len(out), "institution_id": inst_id})
    except Exception as exc:
        log.exception("api_institution_schedule_bookings")
        return jsonify({"error": str(exc)}), 500


@institution_bp.route("/api/institution/schedule/bookings/<booking_id>", methods=["PATCH"])
def api_institution_schedule_update_booking(booking_id: str):
    user, err = _require_logged_in_json()
    if err is not None:
        return err
    role = effective_role_for_user(user)
    if role not in {"admin", "institution"}:
        return jsonify({"error": "Institution access required"}), 403

    body = request.get_json(silent=True) or {}
    status = str(body.get("status") or "").strip().lower()
    if status not in {"booked", "cancelled", "completed", "no_show"}:
        return jsonify({"error": "Invalid status"}), 400

    try:
        db = get_db()
        rows = db.table("institution_live_bookings").select("id,institution_id,status").eq("id", booking_id).limit(1).execute().data or []
        if not rows:
            return jsonify({"error": "Booking not found"}), 404
        booking = rows[0]
        if role != "admin":
            linked = _load_user_linkage(str(user.get("id") or ""))
            if str(booking.get("institution_id") or "") != str(linked.get("institution_id") or ""):
                return jsonify({"error": "Not authorised"}), 403

        updates = {"status": status}
        if status == "cancelled":
            updates["cancel_reason"] = str(body.get("cancel_reason") or "").strip()[:500] or None
        updated = db.table("institution_live_bookings").update(updates).eq("id", booking_id).execute().data or []
        return jsonify({"booking": (updated[0] if updated else None)})
    except Exception as exc:
        log.exception("api_institution_schedule_update_booking")
        return jsonify({"error": str(exc)}), 500


@institution_bp.route("/api/learner/schedule/slots", methods=["GET"])
def api_learner_schedule_slots():
    user, err = _require_logged_in_json()
    if err is not None:
        return err
    role = effective_role_for_user(user)
    if role not in {"learner", "user", "admin"}:
        return jsonify({"error": "Learner access required"}), 403

    linked = _load_user_linkage(str(user.get("id") or ""))
    inst_id = str(linked.get("institution_id") or "").strip()
    cohort_id = str(linked.get("cohort_id") or "").strip()
    if not inst_id:
        return jsonify({"slots": [], "total": 0})

    now_utc = datetime.now(timezone.utc)
    from_ts = _parse_iso_utc(request.args.get("from")) or (now_utc - timedelta(hours=2)).isoformat()
    to_ts = _parse_iso_utc(request.args.get("to")) or (now_utc + timedelta(days=30)).isoformat()

    try:
        db = get_db()
        q = (
            db.table("institution_live_slots")
            .select("id,institution_id,cohort_id,instructor_id,start_at,end_at,timezone,capacity,location_type,meeting_url,notes,status")
            .eq("institution_id", inst_id)
            .eq("status", "open")
            .gte("start_at", from_ts)
            .lte("start_at", to_ts)
            .order("start_at", desc=False)
        )
        slots = q.execute().data or []
        if cohort_id:
            slots = [s for s in slots if (not s.get("cohort_id")) or str(s.get("cohort_id")) == cohort_id]

        slot_ids = [str(s.get("id")) for s in slots if s.get("id")]
        booked_counts = _active_bookings_count_by_slot(slot_ids)
        existing = (
            db.table("institution_live_bookings")
            .select("slot_id")
            .eq("learner_id", str(user.get("id") or ""))
            .eq("status", "booked")
            .in_("slot_id", slot_ids)
            .execute()
            .data
            or []
        ) if slot_ids else []
        already_booked = {str(r.get("slot_id")) for r in existing if r.get("slot_id")}

        out = []
        for s in slots:
            sid = str(s.get("id") or "")
            booked = int(booked_counts.get(sid, 0))
            cap = int(s.get("capacity") or 1)
            out.append(
                {
                    **s,
                    "booked_count": booked,
                    "is_full": booked >= cap,
                    "already_booked": sid in already_booked,
                    "can_book": (sid not in already_booked) and (booked < cap),
                }
            )
        return jsonify({"slots": out, "total": len(out)})
    except Exception as exc:
        log.exception("api_learner_schedule_slots")
        return jsonify({"error": str(exc)}), 500


@institution_bp.route("/api/learner/schedule/bookings", methods=["GET"])
def api_learner_schedule_bookings():
    user, err = _require_logged_in_json()
    if err is not None:
        return err

    try:
        db = get_db()
        rows = (
            db.table("institution_live_bookings")
            .select("*")
            .eq("learner_id", str(user.get("id") or ""))
            .order("booked_at", desc=True)
            .execute()
            .data
            or []
        )
        slot_ids = list({str(r.get("slot_id")) for r in rows if r.get("slot_id")})
        slots_map: dict[str, dict] = {}
        if slot_ids:
            srows = db.table("institution_live_slots").select("id,start_at,end_at,timezone,meeting_url,status,location_type,notes,cohort_id").in_("id", slot_ids).execute().data or []
            slots_map = {str(s.get("id")): s for s in srows if s.get("id")}
        out = [{**r, "slot": slots_map.get(str(r.get("slot_id") or ""))} for r in rows]
        return jsonify({"bookings": out, "total": len(out)})
    except Exception as exc:
        log.exception("api_learner_schedule_bookings")
        return jsonify({"error": str(exc)}), 500


@institution_bp.route("/api/learner/schedule/bookings", methods=["POST"])
def api_learner_schedule_book_slot():
    user, err = _require_logged_in_json()
    if err is not None:
        return err
    role = effective_role_for_user(user)
    if role not in {"learner", "user", "admin"}:
        return jsonify({"error": "Learner access required"}), 403

    linked = _load_user_linkage(str(user.get("id") or ""))
    inst_id = str(linked.get("institution_id") or "").strip()
    cohort_id = str(linked.get("cohort_id") or "").strip() or None
    if not inst_id:
        return jsonify({"error": "No institution linked to learner"}), 400

    body = request.get_json(silent=True) or {}
    slot_id = str(body.get("slot_id") or "").strip()
    if not slot_id:
        return jsonify({"error": "slot_id is required"}), 400

    try:
        db = get_db()
        slot_rows = db.table("institution_live_slots").select("*").eq("id", slot_id).limit(1).execute().data or []
        if not slot_rows:
            return jsonify({"error": "Slot not found"}), 404
        slot = slot_rows[0]
        if str(slot.get("institution_id") or "") != inst_id:
            return jsonify({"error": "Slot does not belong to your institution"}), 403
        if slot.get("cohort_id") and str(slot.get("cohort_id")) != str(cohort_id or ""):
            return jsonify({"error": "Slot reserved to another cohort"}), 403
        if str(slot.get("status") or "") != "open":
            return jsonify({"error": "Slot is not open"}), 400

        now_iso = datetime.now(timezone.utc).isoformat()
        if str(slot.get("start_at") or "") <= now_iso:
            return jsonify({"error": "Cannot book a past slot"}), 400

        row = {
            "slot_id": slot_id,
            "learner_id": str(user.get("id") or ""),
            "institution_id": inst_id,
            "cohort_id": cohort_id,
            "status": "booked",
        }
        created = db.table("institution_live_bookings").insert(row).execute().data or []
        return jsonify({"booking": (created[0] if created else row)}), 201
    except Exception as exc:
        # Trigger exceptions return here on capacity or linkage issues.
        log.exception("api_learner_schedule_book_slot")
        return jsonify({"error": str(exc)}), 400


@institution_bp.route("/api/learner/schedule/bookings/<booking_id>", methods=["DELETE"])
def api_learner_schedule_cancel_booking(booking_id: str):
    user, err = _require_logged_in_json()
    if err is not None:
        return err

    body = request.get_json(silent=True) or {}
    reason = str(body.get("cancel_reason") or "").strip()[:500] or "Cancelled by learner"

    try:
        db = get_db()
        rows = (
            db.table("institution_live_bookings")
            .select("id,learner_id,status")
            .eq("id", booking_id)
            .limit(1)
            .execute()
            .data
            or []
        )
        if not rows:
            return jsonify({"error": "Booking not found"}), 404
        booking = rows[0]
        if str(booking.get("learner_id") or "") != str(user.get("id") or ""):
            return jsonify({"error": "Not authorised"}), 403
        if str(booking.get("status") or "") != "booked":
            return jsonify({"error": "Only booked appointments can be cancelled"}), 400

        updated = (
            db.table("institution_live_bookings")
            .update({"status": "cancelled", "cancel_reason": reason})
            .eq("id", booking_id)
            .execute()
            .data
            or []
        )
        return jsonify({"booking": (updated[0] if updated else None)})
    except Exception as exc:
        log.exception("api_learner_schedule_cancel_booking")
        return jsonify({"error": str(exc)}), 500
