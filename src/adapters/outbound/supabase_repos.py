"""Outbound adapter: Supabase repos — implements src.ports.repos protocols."""
from __future__ import annotations

from typing import Optional


# ── User repository ───────────────────────────────────────────────────────────

class SupabaseUserRepo:
    """Implements IUserRepo against the Supabase `users` table."""

    def _db(self):
        from src.dashboard.db import get_db
        return get_db()

    def find_by_email(self, email: str) -> Optional[dict]:
        res = self._db().table("users").select("*").eq("email", email).limit(1).execute()
        return res.data[0] if res.data else None

    def find_by_id(self, user_id: str) -> Optional[dict]:
        res = self._db().table("users").select("*").eq("id", user_id).limit(1).execute()
        return res.data[0] if res.data else None

    def create(
        self,
        email: str,
        password_hash: str,
        full_name: str,
        plan: str = "free",
    ) -> dict:
        res = (
            self._db()
            .table("users")
            .insert({"email": email, "password_hash": password_hash, "full_name": full_name, "plan": plan})
            .execute()
        )
        return res.data[0]

    def update_password(self, user_id: str, new_hash: str) -> None:
        self._db().table("users").update({"password_hash": new_hash}).eq("id", user_id).execute()


# ── Coach session repository ──────────────────────────────────────────────────

class SupabaseCoachRepo:
    """Implements ICoachRepo against the Supabase `coach_sessions` table."""

    def _db(self):
        from src.dashboard.db import get_db
        return get_db()

    def save(self, session: dict) -> None:
        import json
        from datetime import datetime, timezone
        payload = {
            "session_id": session["session_id"],
            "user_id":    session.get("user_id"),
            "status":     session.get("status", "active"),
            "scenario":   session.get("scenario", ""),
            "language":   session.get("language", "fr"),
            "turns":      json.dumps(session.get("turns") or []),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self._db().table("coach_sessions").upsert(payload, on_conflict="session_id").execute()

    def load(self, session_id: str) -> Optional[dict]:
        import json
        res = self._db().table("coach_sessions").select("*").eq("session_id", session_id).limit(1).execute()
        if not res.data:
            return None
        row = res.data[0]
        if isinstance(row.get("turns"), str):
            row["turns"] = json.loads(row["turns"])
        if isinstance(row.get("summary"), str):
            try:
                row["summary"] = json.loads(row["summary"])
            except Exception:
                row["summary"] = None
        if isinstance(row.get("scores"), str):
            try:
                row["scores"] = json.loads(row["scores"])
            except Exception:
                row["scores"] = None
        return row

    def list_for_user(self, user_id: str, limit: int = 50) -> list[dict]:
        res = (
            self._db()
            .table("coach_sessions")
            .select("session_id, status, scenario, language, created_at, updated_at")
            .eq("user_id", user_id)
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        return res.data or []

    def finalize(self, session_id: str, summary: dict, scores: dict) -> None:
        import json
        from datetime import datetime, timezone
        update_payload = {
            "status":       "finalized",
            "summary":      json.dumps(summary),
            "scores":       json.dumps(scores),
            "finalized_at": datetime.now(timezone.utc).isoformat(),
            "updated_at":   datetime.now(timezone.utc).isoformat(),
        }
        if scores.get("jury_target"):
            update_payload["jury_target"] = str(scores["jury_target"])
        if scores.get("final_score") is not None:
            update_payload["final_score"] = float(scores["final_score"])
        self._db().table("coach_sessions").update(update_payload).eq("session_id", session_id).execute()


# ── Sample repository ─────────────────────────────────────────────────────────

class SupabaseSampleRepo:
    """Implements ISampleRepo against the Supabase `samples` table."""

    def _db(self):
        from src.dashboard.db import get_db
        return get_db()

    def list_samples(self, limit: int = 500) -> list[dict]:
        res = self._db().table("samples").select("*").order("updated_at", desc=True).limit(limit).execute()
        return res.data or []

    def get_sample(self, sample_id: str) -> Optional[dict]:
        res = self._db().table("samples").select("*").eq("sample_id", sample_id).limit(1).execute()
        return res.data[0] if res.data else None
