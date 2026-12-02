"""
Project X — SQLite persistence layer.

Tables:
  samples     — one row per .sample.json (denormalized for fast aggregation)
  outcomes    — B2B pilot outcomes: maps sample_id → real-world result (funding, interview, etc.)
  rescore_log — history of rescore runs

Usage:
  from src.dashboard.db import get_db, sync_samples_to_db, upsert_outcome
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
DB_PATH = ROOT / "data" / "project_x.db"

_local = threading.local()

# ──────────────────────────── connection ─────────────────────────────────────

def get_db() -> sqlite3.Connection:
    """Return a thread-local SQLite connection (WAL mode, row factory)."""
    if not hasattr(_local, "conn") or _local.conn is None:
        _local.conn = _open_db()
    return _local.conn


def _open_db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    _create_schema(conn)
    return conn


def _create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS samples (
        sample_id        TEXT PRIMARY KEY,
        run              TEXT,
        status           TEXT,
        vertical_score   REAL,
        form_score       REAL,
        substance_score  REAL,
        dim_problem      REAL,
        dim_solution     REAL,
        dim_market       REAL,
        dim_traction     REAL,
        dim_business_model REAL,
        dim_team         REAL,
        dim_ask          REAL,
        dim_unique_insight REAL,
        tts_engine       TEXT,
        video_engine     TEXT,
        has_audio        INTEGER DEFAULT 0,
        has_video        INTEGER DEFAULT 0,
        transcript_len   INTEGER DEFAULT 0,
        created_at       TEXT,
        updated_at       TEXT,
        source_path      TEXT
    );

    CREATE INDEX IF NOT EXISTS idx_samples_run    ON samples(run);
    CREATE INDEX IF NOT EXISTS idx_samples_status ON samples(status);
    CREATE INDEX IF NOT EXISTS idx_samples_vscore ON samples(vertical_score);

    CREATE TABLE IF NOT EXISTS outcomes (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        sample_id        TEXT NOT NULL,
        pilot_name       TEXT,
        outcome_type     TEXT NOT NULL,  -- 'funding_pass','interview','rejection','proposal'
        outcome_date     TEXT,
        notes            TEXT,
        created_at       TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS rescore_log (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        run_at           TEXT DEFAULT (datetime('now')),
        updated          INTEGER,
        skipped          INTEGER,
        errors           INTEGER,
        model_version    TEXT
    );
    """)
    conn.commit()


# ──────────────────────────── sync ───────────────────────────────────────────

def sync_samples_to_db(data_dir: Path | None = None) -> dict:
    """Scan all .sample.json files and upsert into samples table.
    Returns {inserted, updated, errors}."""
    data_dir = data_dir or ROOT / "data"
    conn = get_db()
    inserted = updated = errors = 0
    now = datetime.utcnow().isoformat()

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
            "source_path":       str(path.relative_to(ROOT)),
        }

        existing = conn.execute("SELECT sample_id FROM samples WHERE sample_id=?", (sid,)).fetchone()
        if existing:
            conn.execute("""UPDATE samples SET
                run=:run, status=:status, vertical_score=:vertical_score, form_score=:form_score,
                substance_score=:substance_score, dim_problem=:dim_problem, dim_solution=:dim_solution,
                dim_market=:dim_market, dim_traction=:dim_traction, dim_business_model=:dim_business_model,
                dim_team=:dim_team, dim_ask=:dim_ask, dim_unique_insight=:dim_unique_insight,
                tts_engine=:tts_engine, video_engine=:video_engine, has_audio=:has_audio,
                has_video=:has_video, transcript_len=:transcript_len, updated_at=:updated_at,
                source_path=:source_path WHERE sample_id=:sample_id""", row)
            updated += 1
        else:
            row["created_at"] = now
            conn.execute("""INSERT INTO samples VALUES (
                :sample_id, :run, :status, :vertical_score, :form_score, :substance_score,
                :dim_problem, :dim_solution, :dim_market, :dim_traction, :dim_business_model,
                :dim_team, :dim_ask, :dim_unique_insight, :tts_engine, :video_engine,
                :has_audio, :has_video, :transcript_len, :created_at, :updated_at, :source_path
            )""", row)
            inserted += 1

    conn.commit()
    return {"inserted": inserted, "updated": updated, "errors": errors}


# ──────────────────────────── outcomes ───────────────────────────────────────

def upsert_outcome(sample_id: str, outcome_type: str, pilot_name: str = "",
                   outcome_date: str = "", notes: str = "") -> int:
    """Insert a B2B pilot outcome record. Returns new row id."""
    conn = get_db()
    cur = conn.execute(
        "INSERT INTO outcomes (sample_id, pilot_name, outcome_type, outcome_date, notes) "
        "VALUES (?,?,?,?,?)",
        (sample_id, pilot_name, outcome_type, outcome_date, notes),
    )
    conn.commit()
    return cur.lastrowid


def get_correlation_stats() -> dict:
    """Return correlation stats between vertical_score and real outcomes."""
    conn = get_db()
    rows = conn.execute("""
        SELECT s.vertical_score, o.outcome_type
        FROM outcomes o
        JOIN samples s ON s.sample_id = o.sample_id
        WHERE s.vertical_score IS NOT NULL
    """).fetchall()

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
    # Simple decision-threshold telemetry for product fit checks.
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
    rows = conn.execute(
        """
        SELECT o.id, o.sample_id, o.pilot_name, o.outcome_type, o.outcome_date, o.notes, o.created_at,
               s.vertical_score, s.substance_score, s.status
        FROM outcomes o
        LEFT JOIN samples s ON s.sample_id = o.sample_id
        ORDER BY o.id DESC
        LIMIT ?
        """,
        (max(1, min(int(limit), 1000)),),
    ).fetchall()
    return [dict(r) for r in rows]


# ──────────────────────────── aggregations ────────────────────────────────────

def get_fast_stats() -> dict:
    """Fast aggregation query — avoids re-scanning all JSON files."""
    conn = get_db()
    agg = conn.execute("""
        SELECT
            COUNT(*) as total,
            AVG(vertical_score) as avg_score,
            MAX(vertical_score) as max_score,
            MIN(vertical_score) as min_score,
            AVG(form_score) as avg_form_score,
            AVG(substance_score) as avg_substance_score,
            AVG(CASE WHEN status != 'analyse' THEN vertical_score END) as avg_score_coach,
            AVG(CASE WHEN status  = 'analyse' THEN vertical_score END) as avg_score_training,
            AVG(CASE WHEN status != 'analyse' THEN substance_score END) as avg_substance_coach,
            AVG(CASE WHEN status  = 'analyse' THEN substance_score END) as avg_substance_training,
            AVG(dim_problem)       as dim_problem,
            AVG(dim_solution)      as dim_solution,
            AVG(dim_market)        as dim_market,
            AVG(dim_traction)      as dim_traction,
            AVG(dim_business_model) as dim_business_model,
            AVG(dim_team)          as dim_team,
            AVG(dim_ask)           as dim_ask,
            AVG(dim_unique_insight) as dim_unique_insight
        FROM samples WHERE vertical_score IS NOT NULL
    """).fetchone()

    def rnd(v):
        return round(v, 1) if v is not None else None

    return {
        "total":                  agg["total"],
        "avg_score":              rnd(agg["avg_score"]),
        "max_score":              rnd(agg["max_score"]),
        "min_score":              rnd(agg["min_score"]),
        "avg_form_score":         rnd(agg["avg_form_score"]),
        "avg_substance_score":    rnd(agg["avg_substance_score"]),
        "avg_score_coach":        rnd(agg["avg_score_coach"]),
        "avg_score_training":     rnd(agg["avg_score_training"]),
        "avg_substance_coach":    rnd(agg["avg_substance_coach"]),
        "avg_substance_training": rnd(agg["avg_substance_training"]),
        "yc_dimension_averages": {
            "problem":       rnd(agg["dim_problem"]),
            "solution":      rnd(agg["dim_solution"]),
            "market":        rnd(agg["dim_market"]),
            "traction":      rnd(agg["dim_traction"]),
            "business_model":rnd(agg["dim_business_model"]),
            "team":          rnd(agg["dim_team"]),
            "ask":           rnd(agg["dim_ask"]),
            "unique_insight":rnd(agg["dim_unique_insight"]),
        }
    }
