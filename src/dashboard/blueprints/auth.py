from __future__ import annotations

import logging
import os
import secrets
import string

from flask import Blueprint, jsonify, redirect, request, send_from_directory, session

from src.dashboard.db import get_db
from src.dashboard.extensions import limiter
from src.dashboard.roles import apply_effective_role, effective_role, effective_role_for_user, NEOMA_SLUGS
from src.dashboard.state import STATIC
from src.adapters.container import container as _container

auth_bp = Blueprint("auth", __name__)


# ── Password helpers ──────────────────────────────────────────────────────────

def _hash_pwd(pwd: str) -> str:
    import bcrypt as _bcrypt
    return _bcrypt.hashpw(pwd.encode(), _bcrypt.gensalt(rounds=12)).decode()


def _verify_pwd(pwd: str, stored_hash: str) -> bool:
    import bcrypt as _bcrypt, hashlib as _hl
    if stored_hash.startswith("$2"):
        try:
            return _bcrypt.checkpw(pwd.encode(), stored_hash.encode())
        except Exception:
            return False
    legacy = _hl.sha256((pwd + "projectx-salt").encode()).hexdigest()
    return secrets.compare_digest(legacy, stored_hash)


# ── Invite helpers ────────────────────────────────────────────────────────────

def _generate_invite_code() -> str:
    chars = string.ascii_uppercase + string.digits
    part1 = "".join(secrets.choice(chars) for _ in range(4))
    part2 = "".join(secrets.choice(chars) for _ in range(4))
    return f"PX-{part1}-{part2}"


def _send_invite_email(to_email: str, code: str) -> bool:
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
            server.ehlo(); server.starttls()
            server.login(smtp_user, smtp_pass)
            server.sendmail(from_email, to_email, msg.as_string())
        return True
    except Exception as exc:
        print(f"[EMAIL ERROR] {exc}")
        return False


def _send_reset_email(to_email: str, reset_link: str) -> bool:
    import smtplib
    from email.mime.text import MIMEText
    host = os.environ.get("SMTP_HOST", "")
    if not host:
        print(f"\n[PASSWORD RESET] Link for {to_email}:\n  {reset_link}\n")
        return True
    port = int(os.environ.get("SMTP_PORT", "587"))
    user = os.environ.get("SMTP_USER", "")
    pwd  = os.environ.get("SMTP_PASS", "")
    from_addr = os.environ.get("SMTP_FROM", user)
    body = (
        f"Bonjour,\n\nTu as demandé une réinitialisation de ton mot de passe Project X.\n\n"
        f"Clique sur ce lien (valable 1 heure) :\n{reset_link}\n\n"
        f"Si tu n'as pas fait cette demande, ignore cet email.\n\n— L'équipe Project X"
    )
    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"] = "Réinitialisation de ton mot de passe Project X"
    msg["From"] = from_addr
    msg["To"]   = to_email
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


# ── Page routes ───────────────────────────────────────────────────────────────

@auth_bp.route("/register")
def register_view():
    return send_from_directory(str(STATIC), "register.html")


@auth_bp.route("/login")
def login_view():
    return send_from_directory(str(STATIC), "login.html")


@auth_bp.route("/reset-password")
def reset_password_view():
    return send_from_directory(str(STATIC), "reset-password.html")


# ── API routes ────────────────────────────────────────────────────────────────

@auth_bp.route("/api/auth/register", methods=["POST"])
@limiter.limit("5 per minute; 20 per hour")
def api_register():
    data = request.json or {}
    email = data.get("email", "").strip().lower()
    pwd = data.get("password")
    full_name = data.get("full_name", "")
    iso = data.get("data_isolation", True)
    invite_code = data.get("invite_code", "").strip()
    cohort_code = data.get("cohort_code", "").strip().upper()

    if not email or not pwd or not invite_code:
        return jsonify({"error": "Email, mot de passe et clé d'activation requis"}), 400

    try:
        db = get_db()
        code_res = db.table("invitation_codes").select("*").eq("code", invite_code).is_("used_by", "null").execute()
        if not code_res.data:
            return jsonify({"error": "Clé d'activation invalide ou déjà utilisée."}), 403

        # Validate cohort code if provided
        cohort_id = None
        institution_id = None
        if cohort_code:
            cohort_res = db.table("cohorts").select("id, institution_id").eq("cohort_code", cohort_code).limit(1).execute()
            if not cohort_res.data:
                return jsonify({"error": f"Code cohorte '{cohort_code}' introuvable."}), 403
            cohort_id = cohort_res.data[0]["id"]
            institution_id = cohort_res.data[0]["institution_id"]

        existing = _container.user_repo.find_by_email(email)
        if existing:
            return jsonify({"error": "Cet email est déjà utilisé."}), 409

        pwd_hash = _hash_pwd(pwd)
        user = _container.user_repo.create(
            email=email,
            password_hash=pwd_hash,
            full_name=full_name,
            plan="pro" if iso else "free",
        )
        if not user:
            return jsonify({"error": "Erreur lors de la création du compte"}), 400

        # Mark invite code used
        from datetime import datetime, timezone
        now_str = datetime.now(timezone.utc).isoformat()
        db.table("invitation_codes").update({"used_by": user["id"], "used_at": now_str}).eq("code", invite_code).execute()

        # Link user to cohort/institution if cohort_code provided
        assigned_role = session_role
        if cohort_id:
            # Check if cohort belongs to a Neoma institution
            new_role = "learner"
            if institution_id:
                try:
                    inst_res = db.table("institutions").select("name, slug").eq("id", institution_id).limit(1).execute()
                    if inst_res.data:
                        inst = inst_res.data[0]
                        inst_identifier = ((inst.get("slug") or "") + (inst.get("name") or "")).lower()
                        if any(slug in inst_identifier for slug in NEOMA_SLUGS):
                            new_role = "neoma"
                except Exception:
                    pass
            db.table("users").update({
                "cohort_id": cohort_id,
                "institution_id": institution_id,
                "role": new_role,
            }).eq("id", user["id"]).execute()
            assigned_role = new_role

        # Optional admin override for Project X team members.
        session_role = effective_role(user.get("email"), assigned_role)
        if session_role == "admin" and user.get("role") != "admin":
            try:
                db.table("users").update({"role": "admin"}).eq("id", user["id"]).execute()
            except Exception:
                pass

        session.clear()
        session["user"] = {
            "id": user["id"], "email": user["email"], "plan": user["plan"],
            "full_name": user["full_name"], "role": session_role,
            "data_isolation": iso,
        }
        return jsonify({"user": session["user"]})
    except Exception as e:
        if any(k in str(e).lower() for k in ("unique constraint", "already exists", "duplicate key")):
            return jsonify({"error": "Cet email est déjà utilisé."}), 409
        print(f"[AUTH ERROR] {e}")
        return jsonify({"error": "Erreur serveur lors de la création du compte"}), 500


@auth_bp.route("/api/auth/login", methods=["POST"])
@limiter.limit("10 per minute; 50 per hour")
def api_login():
    data = request.json or {}
    email = data.get("email", "").strip().lower()
    pwd   = data.get("password")
    if not email or not pwd:
        return jsonify({"error": "Missing credentials"}), 400

    try:
        user = _container.user_repo.find_by_email(email)
        if not user:
            return jsonify({"error": "Email ou mot de passe incorrect"}), 401
        if not _verify_pwd(pwd, user["password_hash"]):
            return jsonify({"error": "Email ou mot de passe incorrect"}), 401

        role = effective_role(user.get("email"), user.get("role"))
        if role == "admin" and user.get("role") != "admin":
            try:
                get_db().table("users").update({"role": "admin"}).eq("id", user["id"]).execute()
            except Exception:
                pass

        session.clear()
        session["user"] = {
            "id": user["id"], "email": user["email"], "plan": user.get("plan", "free"),
            "full_name": user.get("full_name", ""), "role": role,
        }
        return jsonify({"user": session["user"]})
    except Exception as e:
        print(f"[LOGIN ERROR] {e}")
        return jsonify({"error": "Erreur serveur"}), 500


@auth_bp.route("/api/auth/me", methods=["GET"])
def auth_me():
    user = session.get("user")
    if not user:
        return jsonify({"error": "Not authenticated", "user": None}), 401
    user = apply_effective_role(user)
    # Enrich with cohort/institution context (best-effort)
    try:
        db = get_db()
        row = db.table("users").select(
            "cohort_id, institution_id, role, onboarding_done, persona, cohorts(name, jury_target, weekly_focus, score_threshold), institutions(name)"
        ).eq("id", user["id"]).limit(1).execute()
        if row.data:
            r = row.data[0]
            cohort = r.get("cohorts") or {}
            institution = r.get("institutions") or {}
            user = dict(user)
            user["cohort_id"] = r.get("cohort_id")
            user["institution_id"] = r.get("institution_id")
            user["role"] = effective_role(user.get("email"), r.get("role") or user.get("role"))
            user["cohort_name"] = cohort.get("name")
            user["institution_name"] = institution.get("name")
            user["jury_target"] = cohort.get("jury_target")
            user["weekly_focus"] = cohort.get("weekly_focus")
            user["score_threshold"] = cohort.get("score_threshold")
            user["is_linked_learner"] = bool(user.get("cohort_id") and user.get("institution_id"))
            user["can_call_instructor_live"] = bool(user.get("is_linked_learner"))
            # Strict access flag: role-based only
            is_neoma = user["role"] in {"neoma", "admin"}
            user["is_neoma"] = is_neoma
            user["onboarding_done"] = bool(r.get("onboarding_done"))
            user["persona"] = r.get("persona")
    except Exception:
        pass
    return jsonify({"user": user})


@auth_bp.route("/api/auth/waitlist", methods=["POST"])
def auth_waitlist():
    data = request.json or {}
    email = data.get("email", "").strip().lower()
    if not email:
        return jsonify({"error": "Email manquant"}), 400
    try:
        get_db().table("waitlist").insert({"email": email, "status": "pending"}).execute()
        return jsonify({"status": "ok"})
    except Exception:
        return jsonify({"status": "ok", "note": "deja inscrit"})


@auth_bp.route("/api/auth/waitlist", methods=["GET"])
def auth_waitlist_list():
    try:
        res = get_db().table("waitlist").select("*").order("created_at", desc=False).execute()
        return jsonify({"waitlist": res.data, "total": len(res.data)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@auth_bp.route("/api/auth/invite", methods=["POST"])
def api_auth_invite():
    return _do_invite_logic()


@auth_bp.route("/api/auth/onboarding-complete", methods=["POST"])
def api_onboarding_complete():
    """Mark the user's onboarding as done and record data-consent timestamp."""
    user = session.get("user")
    if not user:
        return jsonify({"error": "Not authenticated"}), 401
    data = request.json or {}
    persona = str(data.get("persona") or "").strip()[:32]
    scenario_pref = str(data.get("scenario_pref") or "").strip()[:64]
    try:
        from datetime import datetime, timezone
        now_str = datetime.now(timezone.utc).isoformat()
        updates: dict = {"onboarding_done": True, "data_consent_at": now_str}
        if persona:
            updates["persona"] = persona
        get_db().table("users").update(updates).eq("id", user["id"]).execute()
        session["user"] = dict(user, onboarding_done=True, persona=persona or user.get("persona"))
    except Exception as exc:
        print(f"[ONBOARDING] {exc}")
    return jsonify({"ok": True})


@auth_bp.route("/api/auth/logout", methods=["POST"])
def auth_logout():
    session.pop("user", None)
    return jsonify({"status": "ok"})


@auth_bp.route("/api/auth/request-reset", methods=["POST"])
@limiter.limit("3 per hour")
def api_request_reset():
    import secrets as _secrets
    from datetime import datetime, timezone, timedelta
    data = request.json or {}
    email = str(data.get("email") or "").strip().lower()
    if not email:
        return jsonify({"ok": True}), 200
    try:
        db  = get_db()
        res = db.table("users").select("id, email").eq("email", email).execute()
        if not res.data:
            return jsonify({"ok": True}), 200
        user    = res.data[0]
        token   = _secrets.token_urlsafe(32)
        expires = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        db.table("password_reset_tokens").insert({
            "user_id": user["id"], "token": token, "expires_at": expires,
        }).execute()
        app_url    = os.environ.get("APP_URL", request.host_url.rstrip("/"))
        reset_link = f"{app_url}/reset-password?token={token}"
        _send_reset_email(user["email"], reset_link)
    except Exception as exc:
        logging.error("[RESET REQUEST] %s", exc)
    return jsonify({"ok": True}), 200


@auth_bp.route("/api/auth/reset-password", methods=["POST"])
@limiter.limit("10 per hour")
def api_reset_password():
    from datetime import datetime, timezone
    data   = request.json or {}
    token  = str(data.get("token") or "").strip()
    new_pw = str(data.get("new_password") or "").strip()
    if not token or not new_pw or len(new_pw) < 8:
        return jsonify({"error": "Token et mot de passe (8 car. min) requis."}), 400
    try:
        db  = get_db()
        res = db.table("password_reset_tokens").select("*").eq("token", token).eq("used", False).execute()
        if not res.data:
            return jsonify({"error": "Lien invalide ou déjà utilisé."}), 400
        row = res.data[0]
        expires_at = datetime.fromisoformat(row["expires_at"].replace("Z", "+00:00"))
        if datetime.now(timezone.utc) > expires_at:
            return jsonify({"error": "Ce lien a expiré. Demandes-en un nouveau."}), 400
        db.table("users").update({"password_hash": _hash_pwd(new_pw)}).eq("id", row["user_id"]).execute()
        db.table("password_reset_tokens").update({"used": True}).eq("id", row["id"]).execute()
        return jsonify({"ok": True})
    except Exception as exc:
        logging.error("[RESET PASSWORD] %s", exc)
        return jsonify({"error": "Erreur serveur."}), 500


@auth_bp.route("/api/auth/change-password", methods=["POST"])
def api_change_password():
    user = session.get("user")
    if not user:
        return jsonify({"error": "Non authentifié"}), 401
    data       = request.json or {}
    current_pw = str(data.get("current_password") or "").strip()
    new_pw     = str(data.get("new_password") or "").strip()
    if not current_pw or not new_pw or len(new_pw) < 8:
        return jsonify({"error": "Mot de passe actuel et nouveau (8 car. min) requis."}), 400
    try:
        db  = get_db()
        res = db.table("users").select("id, password_hash").eq("id", user["id"]).execute()
        if not res.data:
            return jsonify({"error": "Utilisateur introuvable."}), 404
        if not _verify_pwd(current_pw, res.data[0]["password_hash"]):
            return jsonify({"error": "Mot de passe actuel incorrect."}), 401
        db.table("users").update({"password_hash": _hash_pwd(new_pw)}).eq("id", user["id"]).execute()
        return jsonify({"ok": True})
    except Exception as exc:
        logging.error("[CHANGE PASSWORD] %s", exc)
        return jsonify({"error": "Erreur serveur."}), 500


# ── Shared helper used by admin blueprint ─────────────────────────────────────

def _do_invite_logic():
    import datetime
    data = request.get_json(silent=True) or {}
    db   = get_db()
    now_str = datetime.datetime.utcnow().isoformat()

    emails = data.get("emails")
    if not emails:
        count = int(data.get("count", 1))
        res   = db.table("waitlist").select("email").eq("status", "pending").order("created_at").limit(count).execute()
        emails = [row["email"] for row in (res.data or [])]
    if not emails:
        return jsonify({"error": "Aucun utilisateur en attente"}), 404

    results = []
    for email in emails:
        code = _generate_invite_code()
        try:
            db.table("invitation_codes").insert({"code": code}).execute()
            db.table("waitlist").update({
                "status": "invited", "invite_code": code, "invited_at": now_str,
            }).eq("email", email).execute()
            results.append({"email": email, "code": code, "email_sent": _send_invite_email(email, code)})
        except Exception as e:
            results.append({"email": email, "error": str(e)})

    return jsonify({"invited": len([r for r in results if "code" in r]), "results": results})


def _require_admin():
    user = session.get("user")
    if not user:
        return redirect("/login")
    if effective_role_for_user(user) != "admin":
        return jsonify({"error": "Admin access required"}), 403
    return None
