"""The local database is created on launch and covers the dashboard queries."""
from pathlib import Path

from src.dashboard.local_db import LocalDatabase


def _db(tmp_path: Path) -> LocalDatabase:
    database = LocalDatabase(tmp_path / "pitch_coach.db")
    database.ensure()
    return database


def test_launch_creates_database_and_invite(tmp_path: Path):
    database = _db(tmp_path)
    assert database.path.exists()
    assert database.invite_code
    assert (tmp_path / "pitch_coach.invite").read_text(encoding="utf-8").strip() == database.invite_code
    again = LocalDatabase(database.path)
    again.ensure()
    assert again.invite_code == database.invite_code
    assert again.created_invite is False


def test_register_with_invite_and_login_lookup(tmp_path: Path):
    database = _db(tmp_path)
    code = database.invite_code
    found = (
        database.table("invitation_codes")
        .select("*")
        .eq("code", code)
        .is_("used_by", "null")
        .execute()
    )
    assert len(found.data) == 1

    created = database.table("users").insert({
        "email": "ada@example.com",
        "password_hash": "hash",
        "full_name": "Ada",
    }).execute()
    user = created.data[0]
    assert user["id"]
    assert user["onboarding_done"] is False

    database.table("invitation_codes").update({
        "used_by": user["id"],
        "used_at": "2026-12-02T00:00:00Z",
    }).eq("code", code).execute()
    used = (
        database.table("invitation_codes")
        .select("*")
        .eq("code", code)
        .is_("used_by", "null")
        .execute()
    )
    assert used.data == []

    login = (
        database.table("users")
        .select("id, email, password_hash, full_name, plan, role")
        .eq("email", "ada@example.com")
        .execute()
    )
    assert login.data[0]["role"] == "user"


def test_cohort_embed_and_sample_upsert(tmp_path: Path):
    database = _db(tmp_path)
    institution = database.table("institutions").insert({
        "name": "Atelier",
        "slug": "atelier",
    }).execute().data[0]
    database.table("cohorts").insert({
        "institution_id": institution["id"],
        "name": "Winter",
    }).execute()
    rows = (
        database.table("cohorts")
        .select("*, institutions(name)")
        .order("created_at", desc=False)
        .execute()
    )
    assert rows.data[0]["institutions"]["name"] == "Atelier"

    database.table("samples").upsert(
        [{"sample_id": "s1", "vertical_score": 70, "status": "analyse"}],
        on_conflict="sample_id",
    ).execute()
    database.table("samples").upsert(
        [{"sample_id": "s1", "vertical_score": 80, "status": "analyse"}],
        on_conflict="sample_id",
    ).execute()
    database.table("outcomes").insert({
        "sample_id": "s1",
        "outcome_type": "funding_pass",
    }).execute()
    joined = (
        database.table("outcomes")
        .select("sample_id, outcome_type, samples!inner(vertical_score, status)")
        .not_.is_("samples.vertical_score", "null")
        .execute()
    )
    assert joined.data[0]["samples"]["vertical_score"] == 80

    scored = (
        database.table("samples")
        .select("vertical_score")
        .not_.is_("vertical_score", "null")
        .execute()
    )
    assert scored.data[0]["vertical_score"] == 80


def test_directory_filters(tmp_path: Path):
    database = _db(tmp_path)
    database.table("users").insert({
        "email": "ada@example.com",
        "password_hash": "hash",
        "full_name": "Ada Lovelace",
        "role": "user",
    }).execute()
    database.table("users").insert({
        "email": "admin@example.com",
        "password_hash": "hash",
        "full_name": "Admin",
        "role": "admin",
    }).execute()
    found = (
        database.table("users")
        .select("id,full_name,persona,created_at")
        .neq("role", "admin")
        .ilike("full_name", "%ada%")
        .execute()
    )
    assert len(found.data) == 1
    user_id = found.data[0]["id"]
    database.table("user_live_slots").insert({
        "user_id": user_id,
        "start_at": "2026-12-03T10:00:00Z",
        "end_at": "2026-12-03T10:30:00Z",
        "status": "available",
    }).execute()
    counted = (
        database.table("user_live_slots")
        .select("id", count="exact")
        .eq("user_id", user_id)
        .eq("status", "available")
        .execute()
    )
    assert counted.count == 1

    one = database.table("users").select("institution_id").eq("id", user_id).single().execute()
    assert one.data["institution_id"] is None
