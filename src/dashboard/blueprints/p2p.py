"""
P2P Live Booking API (Feature Flag: FEATURE_P2P_ENABLED)

Enables peer-to-peer live session scheduling between users.
Hidden behind feature flag; UI not exposed until post-NEOMA validation.

Endpoints:
  - GET  /api/p2p/slots?status=available&start_after=ISO8601
  - POST /api/p2p/slots (create user's availability slot)
  - GET  /api/p2p/slots/{slot_id}
  - PATCH /api/p2p/slots/{slot_id} (update availability)
  - DELETE /api/p2p/slots/{slot_id}
  
  - GET  /api/p2p/bookings (my bookings as booker or owner)
  - POST /api/p2p/bookings (request a slot)
  - GET  /api/p2p/bookings/{booking_id}
  - PATCH /api/p2p/bookings/{booking_id} (accept/decline/cancel)
  - DELETE /api/p2p/bookings/{booking_id} (cancel)

  - GET  /api/p2p/users (directory: list users with public profiles)
  - GET  /api/p2p/users/{user_id} (user availability summary)
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
import uuid

from flask import Blueprint, jsonify, request, session
from functools import wraps

from src.dashboard.db import get_db


p2p_bp = Blueprint("p2p", __name__, url_prefix="/api/p2p")


# ── Feature Flag ──────────────────────────────────────────────────────────────
FEATURE_P2P_ENABLED = str(os.environ.get("FEATURE_P2P_ENABLED", "0")).strip().lower() in {"1", "true", "yes", "on"}


def _require_p2p_enabled(f):
    """Decorator: block access to P2P endpoints unless feature flag enabled."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not FEATURE_P2P_ENABLED:
            return jsonify({"error": "P2P feature not yet enabled"}), 403
        return f(*args, **kwargs)
    return decorated_function


def _get_current_user() -> dict | None:
    """Extract current user from session."""
    return session.get("user") or {}


def _get_current_user_id() -> str | None:
    """Get current user's UUID."""
    user = _get_current_user()
    return str(user.get("id") or "") if user.get("id") else None


def _require_auth(f):
    """Decorator: require user to be logged in."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        user_id = _get_current_user_id()
        if not user_id:
            return jsonify({"error": "Authentication required"}), 401
        return f(*args, **kwargs)
    return decorated_function


def _build_reviewer_playbook(level: int) -> dict:
    level = max(1, min(10, int(level or 1)))
    if level <= 3:
        return {
            "level": level,
            "focus": "Foundations",
            "goals": [
                "Repere 1 point fort et 1 point d'amelioration par tour",
                "Pose des questions ouvertes avant de donner une conclusion",
            ],
            "question_starters": [
                "Peux-tu preciser... ?",
                "Qu'est-ce qui te differencie exactement ?",
                "Quel resultat concret peux-tu montrer ?",
            ],
        }
    if level <= 7:
        return {
            "level": level,
            "focus": "Structured coaching",
            "goals": [
                "Verifier problem/solution/traction a chaque session",
                "Donner un feedback actionnable en 3 points",
            ],
            "question_starters": [
                "Quel est ton TAM/SAM/SOM ?",
                "Pourquoi maintenant ?",
                "Quel est ton principal risque execution ?",
            ],
        }
    return {
        "level": level,
        "focus": "Advanced challenger",
        "goals": [
            "Tester les hypotheses critiques et le go-to-market",
            "Prioriser le feedback selon impact business",
        ],
        "question_starters": [
            "Quel signal prouve la repetabilite de ton acquisition ?",
            "Quel scenario ferait echouer ce plan en 90 jours ?",
            "Quelle metrique defend ta these la plus importante ?",
        ],
    }


def _safe_int(value: object, default: int, min_value: int, max_value: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(min_value, min(max_value, parsed))


def _build_session_plan(payload: dict | None) -> dict:
    payload = payload or {}
    pitch_seconds = _safe_int(payload.get("pitch_seconds"), 180, 60, 900)
    qa_seconds = _safe_int(payload.get("qa_seconds"), 300, 60, 1200)
    question_count = _safe_int(payload.get("question_count"), 5, 1, 20)
    transition_seconds = _safe_int(payload.get("transition_seconds"), 15, 5, 120)
    return {
        "phases": [
            {
                "name": "pitch",
                "duration_seconds": pitch_seconds,
                "goal": "presentation chronometree",
            },
            {
                "name": "qa",
                "duration_seconds": qa_seconds,
                "question_count": question_count,
                "goal": "questions/reponses chronometrees",
            },
        ],
        "transition_seconds": transition_seconds,
        "total_seconds": pitch_seconds + qa_seconds + transition_seconds,
    }


def _suggest_questions(topic_hint: str, reviewer_level: int, question_count: int) -> list[str]:
    base_bank = [
        "Quel est ton probleme principal et pour qui exactement ?",
        "Pourquoi maintenant et pas il y a 12 mois ?",
        "Quel est ton avantage defenable face aux alternatives ?",
        "Comment prouves-tu la traction aujourd'hui ?",
        "Quelle metrique te ferait changer de strategie ?",
        "Quel est ton plan de go-to-market sur 90 jours ?",
        "Quel risque majeur peut casser ton execution ?",
        "Comment evolue ton unit economics quand tu scales ?",
    ]
    topic = (topic_hint or "").strip().lower()
    topic_bonus = []
    if "invest" in topic or "fund" in topic:
        topic_bonus = [
            "Quel milestone justifie ta levee maintenant ?",
            "Comment utilises-tu le capital sur les 12 prochains mois ?",
        ]
    elif "saas" in topic or "b2b" in topic:
        topic_bonus = [
            "Quel est ton cycle de vente moyen et son taux de conversion ?",
            "Quel est ton churn et comment tu le reduis ?",
        ]

    playbook = _build_reviewer_playbook(reviewer_level)
    starters = playbook.get("question_starters") or []
    merged = starters + topic_bonus + base_bank
    deduped = []
    for q in merged:
        if q not in deduped:
            deduped.append(q)
    return deduped[:question_count]


def _compute_dual_final_analysis(payload: dict | None) -> dict:
    payload = payload or {}
    speaker = payload.get("speaker") or {}
    reviewer = payload.get("reviewer") or {}

    speaker_clarity = _safe_int(speaker.get("clarity"), 70, 0, 100)
    speaker_structure = _safe_int(speaker.get("structure"), 70, 0, 100)
    speaker_presence = _safe_int(speaker.get("presence"), 70, 0, 100)
    speaker_score = round((speaker_clarity + speaker_structure + speaker_presence) / 3.0, 1)

    reviewer_relevance = _safe_int(reviewer.get("question_relevance"), 70, 0, 100)
    reviewer_listening = _safe_int(reviewer.get("listening"), 70, 0, 100)
    reviewer_challenge = _safe_int(reviewer.get("challenge_quality"), 70, 0, 100)
    reviewer_score = round((reviewer_relevance + reviewer_listening + reviewer_challenge) / 3.0, 1)

    return {
        "speaker": {
            "score": speaker_score,
            "clarity": speaker_clarity,
            "structure": speaker_structure,
            "presence": speaker_presence,
            "notes": speaker.get("notes") or "",
        },
        "reviewer": {
            "score": reviewer_score,
            "question_relevance": reviewer_relevance,
            "listening": reviewer_listening,
            "challenge_quality": reviewer_challenge,
            "notes": reviewer.get("notes") or "",
        },
    }


# ──────────────────────────────────────────────────────────────────────────────
# User Availability Slots
# ──────────────────────────────────────────────────────────────────────────────

@p2p_bp.route("/slots", methods=["GET"])
@_require_p2p_enabled
def list_available_slots():
    """
    GET /api/p2p/slots?status=available&start_after=ISO8601&limit=50
    
    List available slots (public discovery for directory).
    Filters:
      - status: 'available' (default), 'booked', 'cancelled'
      - start_after: ISO8601 timestamp (default: now)
      - limit: max 100 slots
    """
    status = request.args.get("status", "available")
    start_after = request.args.get("start_after", datetime.now(timezone.utc).isoformat())
    limit = min(int(request.args.get("limit", 50)), 100)
    
    try:
        db = get_db()
        query = (
            db.table("user_live_slots")
            .select("id,user_id,start_at,end_at,timezone,status,title,description,max_duration_min,created_at")
            .eq("status", status)
            .gte("start_at", start_after)
            .order("start_at", desc=False)
            .limit(limit)
        )
        result = query.execute()
        return jsonify(result.data or []), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@p2p_bp.route("/slots", methods=["POST"])
@_require_p2p_enabled
@_require_auth
def create_slot():
    """
    POST /api/p2p/slots
    
    Create a new availability slot for current user.
    Body:
      {
        "start_at": "2026-05-15T14:00:00Z",
        "end_at": "2026-05-15T14:30:00Z",
        "timezone": "Europe/Paris",
        "title": "Available for peer coaching",
        "description": "Can give feedback on pitches",
        "max_duration_min": 30
      }
    """
    user_id = _get_current_user_id()
    data = request.get_json() or {}
    
    try:
        start_at = data.get("start_at")
        end_at = data.get("end_at")
        timezone_str = data.get("timezone", "Europe/Paris")
        title = data.get("title", "Available for peer coaching")
        description = data.get("description", "")
        max_duration_min = int(data.get("max_duration_min", 30))
        
        if not start_at or not end_at:
            return jsonify({"error": "start_at and end_at are required"}), 400
        
        # Validate times
        start_dt = datetime.fromisoformat(start_at.replace("Z", "+00:00"))
        end_dt = datetime.fromisoformat(end_at.replace("Z", "+00:00"))
        
        if end_dt <= start_dt:
            return jsonify({"error": "end_at must be after start_at"}), 400
        if start_dt < datetime.now(timezone.utc):
            return jsonify({"error": "Cannot create slots in the past"}), 400
        
        db = get_db()
        slot_id = str(uuid.uuid4())
        
        new_slot = {
            "id": slot_id,
            "user_id": user_id,
            "start_at": start_at,
            "end_at": end_at,
            "timezone": timezone_str,
            "status": "available",
            "title": title,
            "description": description,
            "max_duration_min": max_duration_min,
        }
        
        result = db.table("user_live_slots").insert(new_slot).execute()
        return jsonify(result.data[0] if result.data else new_slot), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@p2p_bp.route("/slots/<slot_id>", methods=["GET"])
@_require_p2p_enabled
def get_slot(slot_id: str):
    """GET /api/p2p/slots/{slot_id}"""
    try:
        db = get_db()
        result = (
            db.table("user_live_slots")
            .select("*")
            .eq("id", slot_id)
            .limit(1)
            .execute()
        )
        if not result.data:
            return jsonify({"error": "Slot not found"}), 404
        return jsonify(result.data[0]), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@p2p_bp.route("/slots/<slot_id>", methods=["PATCH"])
@_require_p2p_enabled
@_require_auth
def update_slot(slot_id: str):
    """PATCH /api/p2p/slots/{slot_id} (cancel, update status)"""
    user_id = _get_current_user_id()
    data = request.get_json() or {}
    
    try:
        db = get_db()
        
        # Verify ownership
        slot_result = (
            db.table("user_live_slots")
            .select("user_id,status")
            .eq("id", slot_id)
            .limit(1)
            .execute()
        )
        if not slot_result.data:
            return jsonify({"error": "Slot not found"}), 404
        
        slot = slot_result.data[0]
        if str(slot["user_id"]) != str(user_id):
            return jsonify({"error": "Not authorized to update this slot"}), 403
        
        # Allow status updates
        update_data = {}
        if "status" in data:
            status = data["status"]
            if status not in ("available", "booked", "cancelled"):
                return jsonify({"error": "Invalid status"}), 400
            update_data["status"] = status
        
        if "title" in data:
            update_data["title"] = data["title"]
        if "description" in data:
            update_data["description"] = data["description"]
        
        if not update_data:
            return jsonify({"error": "No fields to update"}), 400
        
        result = (
            db.table("user_live_slots")
            .update(update_data)
            .eq("id", slot_id)
            .execute()
        )
        return jsonify(result.data[0] if result.data else {}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@p2p_bp.route("/slots/<slot_id>", methods=["DELETE"])
@_require_p2p_enabled
@_require_auth
def delete_slot(slot_id: str):
    """DELETE /api/p2p/slots/{slot_id}"""
    user_id = _get_current_user_id()
    
    try:
        db = get_db()
        
        # Verify ownership
        slot_result = (
            db.table("user_live_slots")
            .select("user_id")
            .eq("id", slot_id)
            .limit(1)
            .execute()
        )
        if not slot_result.data:
            return jsonify({"error": "Slot not found"}), 404
        
        slot = slot_result.data[0]
        if str(slot["user_id"]) != str(user_id):
            return jsonify({"error": "Not authorized"}), 403
        
        # Soft delete: mark as cancelled
        result = (
            db.table("user_live_slots")
            .update({"status": "cancelled"})
            .eq("id", slot_id)
            .execute()
        )
        return jsonify({"message": "Slot cancelled"}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ──────────────────────────────────────────────────────────────────────────────
# P2P Bookings
# ──────────────────────────────────────────────────────────────────────────────

@p2p_bp.route("/bookings", methods=["GET"])
@_require_p2p_enabled
@_require_auth
def list_user_bookings():
    """
    GET /api/p2p/bookings?role=booker|owner&status=pending
    
    List bookings for current user (as booker or slot owner).
    """
    user_id = _get_current_user_id()
    role = request.args.get("role", "all")  # 'booker' | 'owner' | 'all'
    status = request.args.get("status", "")  # optional filter
    
    try:
        db = get_db()
        
        queries = []
        
        if role in ("booker", "all"):
            q = (
                db.table("user_live_bookings")
                .select("*")
                .eq("booker_id", user_id)
            )
            if status:
                q = q.eq("status", status)
            queries.append(q.execute().data or [])
        
        if role in ("owner", "all"):
            q = (
                db.table("user_live_bookings")
                .select("*")
                .eq("slot_owner_id", user_id)
            )
            if status:
                q = q.eq("status", status)
            queries.append(q.execute().data or [])
        
        all_bookings = []
        for q_data in queries:
            all_bookings.extend(q_data)
        
        # Sort by creation date, newest first
        all_bookings.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        
        return jsonify(all_bookings), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@p2p_bp.route("/bookings", methods=["POST"])
@_require_p2p_enabled
@_require_auth
def create_booking():
    """
    POST /api/p2p/bookings
    
    Request a booking on a user's available slot.
    Body:
      {
        "slot_id": "uuid-of-slot",
        "booking_reason": "Would love peer feedback on my investor pitch"
      }
    """
    booker_id = _get_current_user_id()
    data = request.get_json() or {}
    
    try:
        slot_id = data.get("slot_id")
        booking_reason = data.get("booking_reason", "")
        
        if not slot_id:
            return jsonify({"error": "slot_id is required"}), 400
        
        db = get_db()
        
        # Fetch slot
        slot_result = (
            db.table("user_live_slots")
            .select("id,user_id,status,start_at,end_at")
            .eq("id", slot_id)
            .limit(1)
            .execute()
        )
        if not slot_result.data:
            return jsonify({"error": "Slot not found"}), 404
        
        slot = slot_result.data[0]
        slot_owner_id = slot["user_id"]
        
        if str(booker_id) == str(slot_owner_id):
            return jsonify({"error": "Cannot book your own slot"}), 400
        
        if slot["status"] != "available":
            return jsonify({"error": "Slot is not available"}), 400
        
        # Check for existing pending/accepted bookings on this slot
        existing = (
            db.table("user_live_bookings")
            .select("id,status")
            .eq("slot_id", slot_id)
            .in_("status", ["pending", "accepted"])
            .execute()
        )
        if existing.data:
            return jsonify({"error": "Slot already has a pending/accepted booking"}), 409
        
        booking_id = str(uuid.uuid4())
        reviewer_level = max(1, min(10, int(data.get("reviewer_level", 1))))
        new_booking = {
            "id": booking_id,
            "slot_id": slot_id,
            "booker_id": booker_id,
            "slot_owner_id": slot_owner_id,
            # Product rule: by default the booker trains as speaker.
            "speaker_id": booker_id,
            "reviewer_id": slot_owner_id,
            "roles_swapped": False,
            "reviewer_level": reviewer_level,
            "reviewer_xp": 0,
            "reviewer_feedback": {},
            "status": "pending",
            "booking_reason": booking_reason,
        }
        
        result = db.table("user_live_bookings").insert(new_booking).execute()
        return jsonify(result.data[0] if result.data else new_booking), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@p2p_bp.route("/bookings/<booking_id>", methods=["GET"])
@_require_p2p_enabled
@_require_auth
def get_booking(booking_id: str):
    """GET /api/p2p/bookings/{booking_id}"""
    user_id = _get_current_user_id()
    
    try:
        db = get_db()
        result = (
            db.table("user_live_bookings")
            .select("*")
            .eq("id", booking_id)
            .limit(1)
            .execute()
        )
        if not result.data:
            return jsonify({"error": "Booking not found"}), 404
        
        booking = result.data[0]
        
        # Verify access: must be booker or slot owner
        if str(booking["booker_id"]) != str(user_id) and str(booking["slot_owner_id"]) != str(user_id):
            return jsonify({"error": "Not authorized"}), 403
        
        return jsonify(booking), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@p2p_bp.route("/bookings/<booking_id>", methods=["PATCH"])
@_require_p2p_enabled
@_require_auth
def update_booking(booking_id: str):
    """
    PATCH /api/p2p/bookings/{booking_id}
    
        Slot owner: accept/decline pending bookings.
        Booker/Owner: cancel active bookings.
        Optional: roles can be swapped while booking is pending.

        Product default:
            - speaker_id = booker_id
            - reviewer_id = slot_owner_id

        Body:
            {
                "status": "accepted" | "declined" | "cancelled" | "completed" | "no_show",
                "swap_roles": false,
                "session_plan": {
                    "pitch_seconds": 180,
                    "qa_seconds": 300,
                    "question_count": 5,
                    "transition_seconds": 15
                },
                "final_analysis": {
                    "speaker": {"clarity": 80, "structure": 75, "presence": 78, "notes": "..."},
                    "reviewer": {"question_relevance": 74, "listening": 82, "challenge_quality": 76, "notes": "..."}
                }
            }
    """
    user_id = _get_current_user_id()
    data = request.get_json() or {}
    
    try:
        new_status = data.get("status")
        if not new_status:
            return jsonify({"error": "status is required"}), 400
        
        valid_statuses = ("accepted", "declined", "cancelled", "completed", "no_show")
        if new_status not in valid_statuses:
            return jsonify({"error": f"Invalid status. Must be one of: {valid_statuses}"}), 400
        
        db = get_db()
        
        # Fetch booking
        result = (
            db.table("user_live_bookings")
            .select("*")
            .eq("id", booking_id)
            .limit(1)
            .execute()
        )
        if not result.data:
            return jsonify({"error": "Booking not found"}), 404
        
        booking = result.data[0]
        current_status = booking["status"]
        slot_owner_id = booking["slot_owner_id"]
        booker_id = booking["booker_id"]
        slot_id = booking["slot_id"]
        roles_swapped = bool(booking.get("roles_swapped") or False)

        # Optional role swap while pending (off by default)
        swap_roles = data.get("swap_roles", None)
        if swap_roles is not None:
            if current_status != "pending":
                return jsonify({"error": "Roles can only be swapped while booking is pending"}), 400
            if str(user_id) not in (str(slot_owner_id), str(booker_id)):
                return jsonify({"error": "Not authorized to swap roles"}), 403
            roles_swapped = bool(swap_roles)
        
        # Authorization: slot owner can accept/decline, either party can cancel
        if new_status in ("accepted", "declined"):
            if str(user_id) != str(slot_owner_id):
                return jsonify({"error": "Only slot owner can accept/decline"}), 403
        elif new_status in ("cancelled",):
            if str(user_id) not in (str(slot_owner_id), str(booker_id)):
                return jsonify({"error": "Not authorized to cancel"}), 403
        
        # Validate state transitions
        if new_status == "accepted" and current_status != "pending":
            return jsonify({"error": "Can only accept pending bookings"}), 400
        if new_status == "declined" and current_status != "pending":
            return jsonify({"error": "Can only decline pending bookings"}), 400
        
        # Resolve roles according to default + optional swap.
        if roles_swapped:
            speaker_id = str(slot_owner_id)
            reviewer_id = str(booker_id)
        else:
            speaker_id = str(booker_id)
            reviewer_id = str(slot_owner_id)

        update_data = {
            "status": new_status,
            "roles_swapped": roles_swapped,
            "speaker_id": speaker_id,
            "reviewer_id": reviewer_id,
        }

        session_plan = _build_session_plan(data.get("session_plan"))
        question_count = int((session_plan.get("phases") or [{}, {}])[1].get("question_count") or 5)
        suggested_questions = _suggest_questions(
            topic_hint=str(booking.get("booking_reason") or data.get("topic_hint") or ""),
            reviewer_level=int(booking.get("reviewer_level") or 1),
            question_count=question_count,
        )

        # Acceptance flow: create linked sessions speaker/reviewer.
        if new_status == "accepted":
            speaker_session_id = f"{booking_id}-speaker"
            reviewer_session_id = f"{booking_id}-reviewer"

            speaker_session = {
                "session_id": speaker_session_id,
                "user_id": speaker_id,
                "status": "active",
                "scenario": "peer_live_speaker",
                "language": "fr",
                "peer_role": "speaker",
                "linked_session_id": reviewer_session_id,
                "turns": [],
                "summary": {
                    "session_plan": session_plan,
                    "phase": "pitch",
                },
                "scores": {},
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            reviewer_session = {
                "session_id": reviewer_session_id,
                "user_id": reviewer_id,
                "status": "active",
                "scenario": "peer_live_reviewer",
                "language": "fr",
                "peer_role": "coach",
                "linked_session_id": speaker_session_id,
                "turns": [],
                "summary": {
                    "session_plan": session_plan,
                    "phase": "qa",
                    "suggested_questions": suggested_questions,
                },
                "scores": {},
                "created_at": datetime.now(timezone.utc).isoformat(),
            }

            try:
                db.table("coach_sessions").insert(speaker_session).execute()
                db.table("coach_sessions").insert(reviewer_session).execute()
                update_data["coach_session_id"] = speaker_session_id
            except Exception as e:
                print(f"Warning: Could not create coach sessions: {e}")

        # Persist the live format contract on booking for UI/timers.
        update_data["reviewer_feedback"] = {
            **(booking.get("reviewer_feedback") or {}),
            "session_plan": session_plan,
            "suggested_questions": suggested_questions,
        }

        # Completion flow: reward reviewer practice and persist dual analysis.
        if new_status == "completed":
            previous_xp = int(booking.get("reviewer_xp") or 0)
            previous_level = int(booking.get("reviewer_level") or 1)
            gained_xp = 15 if not roles_swapped else 10
            new_xp = previous_xp + gained_xp
            new_level = min(10, max(previous_level, 1 + (new_xp // 60)))
            dual_analysis = _compute_dual_final_analysis(data.get("final_analysis"))

            # Best effort update linked sessions with final scores for both users.
            speaker_session_id = str(booking.get("coach_session_id") or f"{booking_id}-speaker")
            reviewer_session_id = f"{booking_id}-reviewer"
            try:
                db.table("coach_sessions").update(
                    {
                        "status": "finalized",
                        "scores": dual_analysis.get("speaker"),
                        "summary": {
                            "final_analysis": dual_analysis,
                            "session_plan": session_plan,
                        },
                        "finalized_at": datetime.now(timezone.utc).isoformat(),
                    }
                ).eq("session_id", speaker_session_id).execute()
                db.table("coach_sessions").update(
                    {
                        "status": "finalized",
                        "scores": dual_analysis.get("reviewer"),
                        "summary": {
                            "final_analysis": dual_analysis,
                            "suggested_questions": suggested_questions,
                        },
                        "finalized_at": datetime.now(timezone.utc).isoformat(),
                    }
                ).eq("session_id", reviewer_session_id).execute()
            except Exception as e:
                print(f"Warning: Could not finalize linked sessions: {e}")

            update_data["reviewer_xp"] = new_xp
            update_data["reviewer_level"] = new_level
            update_data["reviewer_feedback"] = {
                **(update_data.get("reviewer_feedback") or {}),
                "xp_gained": gained_xp,
                "focus": _build_reviewer_playbook(new_level).get("focus"),
                "final_analysis": dual_analysis,
            }
        
        update_result = (
            db.table("user_live_bookings")
            .update(update_data)
            .eq("id", booking_id)
            .execute()
        )
        
        return jsonify(update_result.data[0] if update_result.data else {}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@p2p_bp.route("/bookings/<booking_id>/reviewer-playbook", methods=["GET"])
@_require_p2p_enabled
@_require_auth
def get_reviewer_playbook(booking_id: str):
    """Return reviewer coaching playbook for this booking.

    Default model:
      - booker trains as speaker.
      - slot owner acts as reviewer.
    If roles_swapped=true, the reviewer changes accordingly.
    """
    user_id = _get_current_user_id()

    try:
        db = get_db()
        result = (
            db.table("user_live_bookings")
            .select("id,booker_id,slot_owner_id,speaker_id,reviewer_id,roles_swapped,reviewer_level,reviewer_xp,status")
            .eq("id", booking_id)
            .limit(1)
            .execute()
        )
        if not result.data:
            return jsonify({"error": "Booking not found"}), 404

        booking = result.data[0]
        if str(user_id) not in (str(booking.get("booker_id")), str(booking.get("slot_owner_id"))):
            return jsonify({"error": "Not authorized"}), 403

        reviewer_id = str(booking.get("reviewer_id") or booking.get("slot_owner_id"))
        speaker_id = str(booking.get("speaker_id") or booking.get("booker_id"))
        reviewer_level = int(booking.get("reviewer_level") or 1)
        reviewer_xp = int(booking.get("reviewer_xp") or 0)
        playbook = _build_reviewer_playbook(reviewer_level)

        return jsonify(
            {
                "booking_id": booking_id,
                "status": booking.get("status"),
                "roles_swapped": bool(booking.get("roles_swapped") or False),
                "speaker_id": speaker_id,
                "reviewer_id": reviewer_id,
                "reviewer_level": reviewer_level,
                "reviewer_xp": reviewer_xp,
                "playbook": playbook,
            }
        ), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@p2p_bp.route("/bookings/<booking_id>/session-format", methods=["GET"])
@_require_p2p_enabled
@_require_auth
def get_session_format(booking_id: str):
    """Return timed multi-phase format: pitch then Q&A, with suggested questions."""
    user_id = _get_current_user_id()
    try:
        db = get_db()
        result = (
            db.table("user_live_bookings")
            .select("id,booker_id,slot_owner_id,reviewer_level,reviewer_feedback,booking_reason")
            .eq("id", booking_id)
            .limit(1)
            .execute()
        )
        if not result.data:
            return jsonify({"error": "Booking not found"}), 404

        booking = result.data[0]
        if str(user_id) not in (str(booking.get("booker_id")), str(booking.get("slot_owner_id"))):
            return jsonify({"error": "Not authorized"}), 403

        reviewer_feedback = booking.get("reviewer_feedback") or {}
        session_plan = reviewer_feedback.get("session_plan") or _build_session_plan({})
        question_count = int((session_plan.get("phases") or [{}, {}])[1].get("question_count") or 5)
        suggested_questions = reviewer_feedback.get("suggested_questions") or _suggest_questions(
            topic_hint=str(booking.get("booking_reason") or ""),
            reviewer_level=int(booking.get("reviewer_level") or 1),
            question_count=question_count,
        )

        return jsonify(
            {
                "booking_id": booking_id,
                "session_plan": session_plan,
                "suggested_questions": suggested_questions,
            }
        ), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@p2p_bp.route("/bookings/<booking_id>/suggested-questions", methods=["GET"])
@_require_p2p_enabled
@_require_auth
def get_suggested_questions(booking_id: str):
    """Return suggested questions for the Q&A phase."""
    user_id = _get_current_user_id()
    try:
        db = get_db()
        result = (
            db.table("user_live_bookings")
            .select("id,booker_id,slot_owner_id,reviewer_level,reviewer_feedback,booking_reason")
            .eq("id", booking_id)
            .limit(1)
            .execute()
        )
        if not result.data:
            return jsonify({"error": "Booking not found"}), 404

        booking = result.data[0]
        if str(user_id) not in (str(booking.get("booker_id")), str(booking.get("slot_owner_id"))):
            return jsonify({"error": "Not authorized"}), 403

        requested_count = _safe_int(request.args.get("count"), 5, 1, 20)
        questions = _suggest_questions(
            topic_hint=str(booking.get("booking_reason") or ""),
            reviewer_level=int(booking.get("reviewer_level") or 1),
            question_count=requested_count,
        )
        return jsonify({"booking_id": booking_id, "questions": questions}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@p2p_bp.route("/bookings/<booking_id>", methods=["DELETE"])
@_require_p2p_enabled
@_require_auth
def delete_booking(booking_id: str):
    """DELETE /api/p2p/bookings/{booking_id} (soft delete: mark as cancelled)"""
    user_id = _get_current_user_id()
    
    try:
        db = get_db()
        
        result = (
            db.table("user_live_bookings")
            .select("slot_owner_id,booker_id")
            .eq("id", booking_id)
            .limit(1)
            .execute()
        )
        if not result.data:
            return jsonify({"error": "Booking not found"}), 404
        
        booking = result.data[0]
        if str(user_id) not in (str(booking["booker_id"]), str(booking["slot_owner_id"])):
            return jsonify({"error": "Not authorized"}), 403
        
        # Soft delete: mark as cancelled
        update_result = (
            db.table("user_live_bookings")
            .update({"status": "cancelled"})
            .eq("id", booking_id)
            .execute()
        )
        
        return jsonify({"message": "Booking cancelled"}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ──────────────────────────────────────────────────────────────────────────────
# User Directory
# ──────────────────────────────────────────────────────────────────────────────

@p2p_bp.route("/users", methods=["GET"])
@_require_p2p_enabled
def list_users():
    """
    GET /api/p2p/users?limit=50&search=name_query
    
    List users with public profiles (for directory/discovery).
    Returns: minimal user info (id, full_name, persona, plus slot count).
    """
    limit = min(int(request.args.get("limit", 50)), 100)
    search = request.args.get("search", "").strip()
    
    try:
        db = get_db()
        
        # Build query: fetch active users with slot availability
        query = (
            db.table("users")
            .select("id,full_name,persona,created_at")
            .neq("role", "admin")
            .order("created_at", desc=True)
            .limit(limit)
        )
        
        if search:
            # Simple ILIKE search on full_name
            query = query.ilike("full_name", f"%{search}%")
        
        result = query.execute()
        users = result.data or []
        
        # Enhance each user with available slot count
        for user in users:
            user_id = user["id"]
            slots_result = (
                db.table("user_live_slots")
                .select("id", count="exact")
                .eq("user_id", user_id)
                .eq("status", "available")
                .execute()
            )
            user["available_slots_count"] = slots_result.count or 0
        
        return jsonify(users), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@p2p_bp.route("/users/<user_id>", methods=["GET"])
@_require_p2p_enabled
def get_user_profile(user_id: str):
    """
    GET /api/p2p/users/{user_id}
    
    Get user's public profile + available slots.
    """
    try:
        db = get_db()
        
        # Fetch user
        user_result = (
            db.table("users")
            .select("id,full_name,persona,created_at")
            .eq("id", user_id)
            .limit(1)
            .execute()
        )
        if not user_result.data:
            return jsonify({"error": "User not found"}), 404
        
        user = user_result.data[0]
        
        # Fetch user's available slots
        slots_result = (
            db.table("user_live_slots")
            .select("id,start_at,end_at,timezone,title,description,max_duration_min")
            .eq("user_id", user_id)
            .eq("status", "available")
            .gte("end_at", datetime.now(timezone.utc).isoformat())
            .order("start_at", desc=False)
            .execute()
        )
        
        user["available_slots"] = slots_result.data or []
        return jsonify(user), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Health check for P2P module ───────────────────────────────────────────────

@p2p_bp.route("/health", methods=["GET"])
def p2p_health():
    """GET /api/p2p/health — quick health check (feature flag status included)."""
    return jsonify({
        "status": "ok",
        "feature_enabled": FEATURE_P2P_ENABLED,
    }), 200
