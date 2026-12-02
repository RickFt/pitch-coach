import random
import re
import string
import uuid

from flask import Blueprint, abort, jsonify, request, send_from_directory

from src.dashboard.blueprints.auth import _do_invite_logic, _require_admin
from src.dashboard.db import get_db
from src.dashboard.roles import NEOMA_SLUGS
from src.dashboard.state import STATIC

admin_bp = Blueprint("admin", __name__)


@admin_bp.route("/admin")
def admin_panel():
    guard = _require_admin()
    if guard is not None:
        return guard
    return send_from_directory(str(STATIC), "admin.html")


@admin_bp.route("/api/admin/waitlist")
def api_admin_waitlist():
    guard = _require_admin()
    if guard is not None:
        return guard
    try:
        res = get_db().table("waitlist").select("*").order("created_at", desc=False).execute()
        return jsonify({"waitlist": res.data, "total": len(res.data)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@admin_bp.route("/api/admin/invite", methods=["POST"])
def api_admin_invite():
    guard = _require_admin()
    if guard is not None:
        return guard
    return _do_invite_logic()


# ── Institution CRUD ──────────────────────────────────────────────────────────

@admin_bp.route("/api/admin/institutions", methods=["GET"])
def api_admin_institutions_list():
    guard = _require_admin()
    if guard is not None:
        return guard
    try:
        res = get_db().table("institutions").select("*").order("created_at", desc=False).execute()
        return jsonify({"institutions": res.data or []})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@admin_bp.route("/api/admin/institutions", methods=["POST"])
def api_admin_institutions_create():
    guard = _require_admin()
    if guard is not None:
        return guard
    body = request.get_json(silent=True) or {}
    name = str(body.get("name") or "").strip()
    slug = str(body.get("slug") or "").strip().lower()
    contact_email = str(body.get("contact_email") or "").strip()
    plan = str(body.get("plan") or "starter").strip()
    if not name or not slug:
        return jsonify({"error": "name and slug are required"}), 400
    if not re.match(r'^[a-z0-9_-]+$', slug):
        return jsonify({"error": "slug must be lowercase letters, digits, hyphens or underscores"}), 400
    try:
        res = get_db().table("institutions").insert({
            "id": str(uuid.uuid4()),
            "name": name,
            "slug": slug,
            "contact_email": contact_email or None,
            "plan": plan,
        }).execute()
        row = res.data[0] if res.data else {}
        return jsonify({"institution": row}), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Cohort CRUD ───────────────────────────────────────────────────────────────

@admin_bp.route("/api/admin/cohorts", methods=["GET"])
def api_admin_cohorts_list():
    guard = _require_admin()
    if guard is not None:
        return guard
    try:
        res = get_db().table("cohorts").select("*, institutions(name)").order("created_at", desc=False).execute()
        rows = []
        for r in (res.data or []):
            inst = r.pop("institutions", None) or {}
            r["institution_name"] = inst.get("name", "—")
            rows.append(r)
        return jsonify({"cohorts": rows})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@admin_bp.route("/api/admin/cohorts", methods=["POST"])
def api_admin_cohorts_create():
    guard = _require_admin()
    if guard is not None:
        return guard
    body = request.get_json(silent=True) or {}
    institution_id = str(body.get("institution_id") or "").strip()
    name = str(body.get("name") or "").strip()
    jury_target = str(body.get("jury_target") or "investor").strip()
    start_date = body.get("start_date") or None
    end_date = body.get("end_date") or None
    if not institution_id or not name:
        return jsonify({"error": "institution_id and name are required"}), 400
    try:
        res = get_db().table("cohorts").insert({
            "id": str(uuid.uuid4()),
            "institution_id": institution_id,
            "name": name,
            "jury_target": jury_target,
            "start_date": start_date,
            "end_date": end_date,
        }).execute()
        row = res.data[0] if res.data else {}
        return jsonify({"cohort": row}), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── User ↔ Cohort assignment ──────────────────────────────────────────────────

@admin_bp.route("/api/admin/users/<user_id>/assign-cohort", methods=["PATCH"])
def api_admin_assign_cohort(user_id: str):
    guard = _require_admin()
    if guard is not None:
        return guard
    body = request.get_json(silent=True) or {}
    cohort_id = str(body.get("cohort_id") or "").strip() or None
    current_role = "user"
    # Resolve institution_id from cohort
    institution_id = None
    try:
        ures = get_db().table("users").select("role").eq("id", user_id).limit(1).execute()
        if ures.data:
            current_role = str(ures.data[0].get("role") or "user").strip().lower()
    except Exception:
        pass
    if cohort_id:
        try:
            res = get_db().table("cohorts").select("institution_id").eq("id", cohort_id).limit(1).execute()
            if res.data:
                institution_id = res.data[0].get("institution_id")
        except Exception:
            pass
    role_update = None
    if cohort_id and current_role in {"user", "learner", "neoma", ""}:
        # Check if cohort belongs to a Neoma institution → auto-assign neoma role
        role_update = "learner"
        if institution_id:
            try:
                inst_res = get_db().table("institutions").select("name, slug").eq("id", institution_id).limit(1).execute()
                if inst_res.data:
                    inst = inst_res.data[0]
                    inst_identifier = ((inst.get("slug") or "") + (inst.get("name") or "")).lower()
                    if any(slug in inst_identifier for slug in NEOMA_SLUGS):
                        role_update = "neoma"
            except Exception:
                pass
    if not cohort_id and current_role in {"learner", "neoma"}:
        role_update = "user"

    updates = {
        "cohort_id": cohort_id,
        "institution_id": institution_id,
    }
    if role_update:
        updates["role"] = role_update

    try:
        get_db().table("users").update({
            **updates,
        }).eq("id", user_id).execute()
        return jsonify({"ok": True, "user_id": user_id, "cohort_id": cohort_id, "role": role_update or current_role})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@admin_bp.route("/api/admin/users", methods=["GET"])
def api_admin_users_list():
    guard = _require_admin()
    if guard is not None:
        return guard
    try:
        res = get_db().table("users").select("id, email, role, cohort_id, institution_id, created_at").order("created_at", desc=True).limit(200).execute()
        return jsonify({"users": res.data or []})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Instructor management ─────────────────────────────────────────────────────

@admin_bp.route("/api/admin/instructors", methods=["POST"])
def api_admin_create_instructor():
    guard = _require_admin()
    if guard is not None:
        return guard
    body = request.get_json(silent=True) or {}
    email = str(body.get("email") or "").strip().lower()
    full_name = str(body.get("full_name") or "").strip()
    institution_id = str(body.get("institution_id") or "").strip() or None
    if not email or "@" not in email:
        return jsonify({"error": "email is required"}), 400
    # Generate a random invite / temporary password
    tmp_password = "".join(random.choices(string.ascii_letters + string.digits, k=16))
    try:
        db = get_db()
        # Check email not already used
        existing = db.table("users").select("id").eq("email", email).limit(1).execute()
        if existing.data:
            return jsonify({"error": "Email already registered"}), 409
        import bcrypt
        pw_hash = bcrypt.hashpw(tmp_password.encode(), bcrypt.gensalt()).decode()
        row = {
            "id": str(uuid.uuid4()),
            "email": email,
            "full_name": full_name or None,
            "password_hash": pw_hash,
            "role": "instructor",
            "plan": "pro",
            "institution_id": institution_id,
        }
        res = db.table("users").insert(row).execute()
        created = res.data[0] if res.data else row
        return jsonify({
            "instructor": {
                "id": created.get("id"),
                "email": email,
                "full_name": full_name or None,
                "institution_id": institution_id,
            },
            "tmp_password": tmp_password,
        }), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@admin_bp.route("/api/admin/institution-users", methods=["POST"])
def api_admin_create_institution_user():
    guard = _require_admin()
    if guard is not None:
        return guard
    body = request.get_json(silent=True) or {}
    email = str(body.get("email") or "").strip().lower()
    full_name = str(body.get("full_name") or "").strip()
    institution_id = str(body.get("institution_id") or "").strip()
    if not email or "@" not in email:
        return jsonify({"error": "email is required"}), 400
    if not institution_id:
        return jsonify({"error": "institution_id is required"}), 400

    tmp_password = "".join(random.choices(string.ascii_letters + string.digits, k=16))
    try:
        db = get_db()
        existing = db.table("users").select("id").eq("email", email).limit(1).execute()
        if existing.data:
            return jsonify({"error": "Email already registered"}), 409
        import bcrypt
        pw_hash = bcrypt.hashpw(tmp_password.encode(), bcrypt.gensalt()).decode()
        row = {
            "id": str(uuid.uuid4()),
            "email": email,
            "full_name": full_name or None,
            "password_hash": pw_hash,
            "role": "institution",
            "plan": "pro",
            "institution_id": institution_id,
        }
        res = db.table("users").insert(row).execute()
        created = res.data[0] if res.data else row
        return jsonify({
            "institution_user": {
                "id": created.get("id"),
                "email": email,
                "full_name": full_name or None,
                "institution_id": institution_id,
            },
            "tmp_password": tmp_password,
        }), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@admin_bp.route("/api/admin/cohorts/<cohort_id>/generate-code", methods=["PATCH"])
def api_admin_cohort_generate_code(cohort_id: str):
    guard = _require_admin()
    if guard is not None:
        return guard
    try:
        db = get_db()
        # Check if code already set
        res = db.table("cohorts").select("cohort_code, name").eq("id", cohort_id).limit(1).execute()
        if not res.data:
            return jsonify({"error": "Cohort not found"}), 404
        existing_code = res.data[0].get("cohort_code")
        if existing_code:
            return jsonify({"cohort_code": existing_code, "already_existed": True})
        # Generate: 3 uppercase letters + 4 digits
        code = "".join(random.choices(string.ascii_uppercase, k=3)) + "".join(random.choices(string.digits, k=4))
        db.table("cohorts").update({"cohort_code": code}).eq("id", cohort_id).execute()
        return jsonify({"cohort_code": code, "already_existed": False})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

