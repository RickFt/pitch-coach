"""SQLite analyses_history — fire-and-forget persistence for every scored session."""
from __future__ import annotations

import json
import logging
import sqlite3 as _sqlite3
import threading
import time
import uuid

from src.dashboard.state import DATA

_HIST_DB_PATH = DATA / "analyses_history.db"
_hist_lock    = threading.Lock()


def _hist_init() -> None:
    _HIST_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _sqlite3.connect(str(_HIST_DB_PATH)) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id                  TEXT PRIMARY KEY,
                user_id             TEXT NOT NULL DEFAULT '',
                type                TEXT NOT NULL DEFAULT 'unknown',
                title               TEXT NOT NULL DEFAULT '',
                source              TEXT NOT NULL DEFAULT '',
                score               REAL,
                substance_score     REAL,
                transcript_preview  TEXT,
                feedback_json       TEXT,
                nonverbal_json      TEXT,
                dimensions_json     TEXT,
                duration_s          INTEGER,
                created_at          INTEGER NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_analyses_user ON analyses(user_id, created_at DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_analyses_type ON analyses(type, created_at DESC)")
        conn.commit()


try:
    _hist_init()
except Exception as _e:
    logging.warning("analyses_history DB init failed: %s", _e)


def _hist_save(entry: dict) -> None:
    try:
        with _hist_lock:
            with _sqlite3.connect(str(_HIST_DB_PATH)) as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO analyses
                        (id, user_id, type, title, source, score, substance_score,
                         transcript_preview, feedback_json, nonverbal_json,
                         dimensions_json, duration_s, created_at)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, (
                    entry.get("id") or str(uuid.uuid4()),
                    entry.get("user_id") or "",
                    entry.get("type") or "unknown",
                    (entry.get("title") or "")[:160],
                    entry.get("source") or "",
                    entry.get("score"),
                    entry.get("substance_score"),
                    (entry.get("transcript_preview") or "")[:400],
                    json.dumps(entry.get("feedback") or {}, ensure_ascii=False),
                    json.dumps(entry.get("nonverbal") or {}, ensure_ascii=False),
                    json.dumps(entry.get("dimensions") or {}, ensure_ascii=False),
                    entry.get("duration_s"),
                    entry.get("created_at") or int(time.time()),
                ))
                conn.commit()
    except Exception as exc:
        logging.warning("_hist_save failed: %s", exc)


def _hist_save_async(entry: dict) -> None:
    threading.Thread(target=_hist_save, args=(entry,), daemon=True).start()
