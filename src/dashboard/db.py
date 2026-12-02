"""
Project X — Supabase persistence layer.

Tables:
  samples     — one row per .sample.json (denormalized for fast aggregation)
  outcomes    — B2B pilot outcomes: maps sample_id → real-world result (funding, interview, etc.)
  rescore_log — history of rescore runs

Usage:
  from src.dashboard.db import get_db, sync_samples_to_db, upsert_outcome
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

try:
    from supabase import create_client, Client
except ImportError:
    pass  # Allow tests/scripts to fail later if supabase isn't used there

ROOT = Path(__file__).parent.parent.parent

# Load environment variables
load_dotenv(ROOT / ".env")

_local = threading.local()

# ──────────────────────────── connection ─────────────────────────────────────

def get_db():
    """Return the database used by the dashboard.

    The default is a SQLite file created on first use. Set PITCH_COACH_DB=supabase
    to keep the hosted client instead.
    """
    mode = os.environ.get("PITCH_COACH_DB", "local").strip().lower()
    if mode == "supabase":
        if not hasattr(_local, "conn") or _local.conn is None:
            url = os.environ.get("SUPABASE_URL")
            key = os.environ.get("SUPABASE_KEY")
            if not url or not key:
                raise ValueError("SUPABASE_URL and SUPABASE_KEY must be set in .env")
            _local.conn = create_client(url, key)
        return _local.conn
    from src.dashboard.local_db import ensure_local_db
    return ensure_local_db()

# ──────────────────────────── sync ───────────────────────────────────────────

def sync_samples_to_db(data_dir: Path | None = None) -> dict:
    """Scan all .sample.json files and upsert into samples table.
    Returns {inserted, updated, errors}."""
    data_dir = data_dir or ROOT / "data"
    conn = get_db()
    now = datetime.utcnow().isoformat()
    
    rows = []
    errors = 0

    for path in data_dir.rglob("*.sample.json"):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            errors += 1
            continue

        sid = raw.get("sample_id") or path.stem.replace(".sample", "")
        af  = raw.get("agent_feedback") or {}
        ca  = raw.get("content_analysis") or {}
        dims = ca.get("dimensions") or {}

        status = af.get("status") or "n/a"
        if status.lower() == "disabled" or af.get("enabled") is False:
            status = "analyse"

        # Detect media presence
        sample_dir = path.parent
        has_audio = int(any(sample_dir.glob(f"{path.stem.split('.')[0]}*.wav")) or
                        any(sample_dir.glob(f"{path.stem.split('.')[0]}*.mp3")))
        has_video = int(any(sample_dir.glob(f"{path.stem.split('.')[0]}*.mp4")))
        transcript = (raw.get("transcript") or "").strip()
        if not transcript:
            txt_path_rel = raw.get("transcript_text_path")
            if txt_path_rel:
                txt_path = (ROOT / txt_path_rel) if not Path(txt_path_rel).is_absolute() else Path(txt_path_rel)
                try:
                    if txt_path.exists():
                        transcript = txt_path.read_text(encoding="utf-8").strip()
                except Exception:
                    pass

        row = {
            "sample_id":         sid,
            "run":               raw.get("_run") or path.parent.name,
            "status":            status,
            "vertical_score":    raw.get("vertical_score"),
            "form_score":        raw.get("form_score"),
            "substance_score":   ca.get("substance_score"),
            "dim_problem":       dims.get("problem"),
            "dim_solution":      dims.get("solution"),
            "dim_market":        dims.get("market"),
            "dim_traction":      dims.get("traction"),
            "dim_business_model":dims.get("business_model"),
            "dim_team":          dims.get("team"),
            "dim_ask":           dims.get("ask"),
            "dim_unique_insight":dims.get("unique_insight"),
            "tts_engine":        af.get("tts_engine") or raw.get("tts_engine"),
            "video_engine":      af.get("video_engine") or raw.get("video_engine"),
            "has_audio":         has_audio,
            "has_video":         has_video,
            "transcript_len":    len(transcript.split()) if transcript else 0,
            "updated_at":        now,
            "source_path":       str(path.relative_to(ROOT)).replace("\\", "/"),
        }
        rows.append(row)

    if not rows:
        return {"inserted": 0, "updated": 0, "errors": errors}

    # Burst upsert to Supabase
    try:
        # The supabase-py client accepts lists of dicts
        conn.table("samples").upsert(rows, on_conflict="sample_id").execute()
        inserted = len(rows)  # Upsert overwrites/inserts, we just track total processed
    except Exception as e:
        print(f"Error during sync: {e}")
        errors += len(rows)
        inserted = 0

    return {"inserted": inserted, "updated": 0, "errors": errors}


# ──────────────────────────── outcomes ───────────────────────────────────────

def upsert_outcome(sample_id: str, outcome_type: str, pilot_name: str = "",
                   outcome_date: str = "", notes: str = "") -> int:
    """Insert a B2B pilot outcome record. Returns new row id."""
    conn = get_db()
    res = conn.table("outcomes").insert({
        "sample_id": sample_id,
        "pilot_name": pilot_name,
        "outcome_type": outcome_type,
        "outcome_date": outcome_date,
        "notes": notes
    }).execute()
    
    return res.data[0]["id"] if res.data else 0


def get_correlation_stats() -> dict:
    """Return correlation stats between vertical_score and real outcomes."""
    conn = get_db()
    
    # We join outcomes with samples and keep only those with non-null vertical_score
    res = conn.table("outcomes").select("outcome_type, samples!inner(vertical_score)").execute()
    
    rows = []
    if res.data:
        for r in res.data:
            s_data = r.get("samples")
            if s_data and s_data.get("vertical_score") is not None:
                rows.append({
                    "outcome_type": r["outcome_type"],
                    "vertical_score": s_data["vertical_score"]
                })

    if not rows:
        return {
            "n": 0,
            "message": "No outcomes with matched scored samples yet. Add outcomes then run /api/db/sync.",
            "_total": {
                "n": 0,
                "avg_score": None,
                "pct_ge_50": 0.0,
                "pct_ge_60": 0.0,
                "pct_ge_70": 0.0,
            },
        }

    by_type: dict[str, list[float]] = {}
    for r in rows:
        by_type.setdefault(r["outcome_type"], []).append(r["vertical_score"])

    stats = {t: {"n": len(v), "avg_score": round(sum(v)/len(v), 1), "min": min(v), "max": max(v)}
             for t, v in by_type.items()}
    all_scores = [r["vertical_score"] for r in rows]
    
    stats["_total"] = {
        "n": len(all_scores),
        "avg_score": round(sum(all_scores)/len(all_scores), 1),
        "pct_ge_50": round(100.0 * sum(1 for x in all_scores if x >= 50) / len(all_scores), 1),
        "pct_ge_60": round(100.0 * sum(1 for x in all_scores if x >= 60) / len(all_scores), 1),
        "pct_ge_70": round(100.0 * sum(1 for x in all_scores if x >= 70) / len(all_scores), 1),
    }
    return stats


def list_outcomes(limit: int = 100) -> list[dict]:
    """Return recent outcome rows with attached sample score for manual review."""
    conn = get_db()
    res = conn.table("outcomes") \
        .select("id, sample_id, pilot_name, outcome_type, outcome_date, notes, created_at, samples!inner(vertical_score, substance_score, status)") \
        .order("id", desc=True) \
        .limit(max(1, min(int(limit), 1000))) \
        .execute()
    
    outcomes_list = []
    if res.data:
        for r in res.data:
            s_data = r.get("samples") or {}
            outcomes_list.append({
                "id": r.get("id"),
                "sample_id": r.get("sample_id"),
                "pilot_name": r.get("pilot_name"),
                "outcome_type": r.get("outcome_type"),
                "outcome_date": r.get("outcome_date"),
                "notes": r.get("notes"),
                "created_at": r.get("created_at"),
                "vertical_score": s_data.get("vertical_score"),
                "substance_score": s_data.get("substance_score"),
                "status": s_data.get("status")
            })
            
    return outcomes_list


# ──────────────────────────── aggregations ────────────────────────────────────

def get_fast_stats() -> dict:
    """Fast aggregation query based on all records fetched (safe for <10k rows)."""
    conn = get_db()
    # Fetch relevant columns for aggregation where vertical_score is not null
    res = conn.table("samples").select(
        "vertical_score, form_score, substance_score, status, "
        "dim_problem, dim_solution, dim_market, dim_traction, dim_business_model, dim_team, dim_ask, dim_unique_insight"
    ).not_.is_("vertical_score", "null").execute()
    
    data = res.data or []
    total = len(data)
    
    if total == 0:
        return {
            "total": 0, "avg_score": None, "max_score": None, "min_score": None,
            "avg_form_score": None, "avg_substance_score": None,
            "avg_score_coach": None, "avg_score_training": None,
            "avg_substance_coach": None, "avg_substance_training": None,
            "yc_dimension_averages": {}
        }
    
    def avg(col, filter_status=None):
        vals = [r.get(col) for r in data if r.get(col) is not None and (filter_status is None or (r.get("status") == "analyse" if filter_status == "analyse" else r.get("status") != "analyse"))]
        return sum(vals)/len(vals) if vals else None

    v_scores = [r["vertical_score"] for r in data if r.get("vertical_score") is not None]
    
    def rnd(v):
        return round(v, 1) if v is not None else None

    return {
        "total": total,
        "avg_score": rnd(avg("vertical_score")),
        "max_score": rnd(max(v_scores)) if v_scores else None,
        "min_score": rnd(min(v_scores)) if v_scores else None,
        "avg_form_score": rnd(avg("form_score")),
        "avg_substance_score": rnd(avg("substance_score")),
        "avg_score_coach": rnd(avg("vertical_score", filter_status="other")),
        "avg_score_training": rnd(avg("vertical_score", filter_status="analyse")),
        "avg_substance_coach": rnd(avg("substance_score", filter_status="other")),
        "avg_substance_training": rnd(avg("substance_score", filter_status="analyse")),
        "yc_dimension_averages": {
            "problem": rnd(avg("dim_problem")),
            "solution": rnd(avg("dim_solution")),
            "market": rnd(avg("dim_market")),
            "traction": rnd(avg("dim_traction")),
            "business_model": rnd(avg("dim_business_model")),
            "team": rnd(avg("dim_team")),
            "ask": rnd(avg("dim_ask")),
            "unique_insight": rnd(avg("dim_unique_insight")),
        }
    }
