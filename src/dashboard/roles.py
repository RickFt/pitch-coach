from __future__ import annotations

import os


_VALID_ROLES = {"user", "learner", "admin", "instructor", "institution", "neoma"}

# Institution slugs / name fragments that trigger the neoma role
NEOMA_SLUGS = {"neoma"}


def _normalize_role(role: str | None) -> str:
    val = str(role or "user").strip().lower()
    return val if val in _VALID_ROLES else "user"


def _admin_email_set() -> set[str]:
    raw = os.environ.get("PROJECTX_ADMIN_EMAILS", "")
    return {e.strip().lower() for e in raw.split(",") if e.strip()}


def is_projectx_admin_email(email: str | None) -> bool:
    return str(email or "").strip().lower() in _admin_email_set()


def effective_role(email: str | None, stored_role: str | None) -> str:
    if is_projectx_admin_email(email):
        return "admin"
    return _normalize_role(stored_role)


def effective_role_for_user(user: dict | None) -> str:
    user = user or {}
    return effective_role(user.get("email"), user.get("role"))


def apply_effective_role(user: dict | None) -> dict:
    out = dict(user or {})
    out["role"] = effective_role_for_user(out)
    return out


def user_has_role(user: dict | None, *roles: str) -> bool:
    allowed = {str(r).strip().lower() for r in roles if str(r).strip()}
    return effective_role_for_user(user) in allowed
