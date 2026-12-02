"""
Quota Management System - Track GPU usage per user
Prevents runaway costs by limiting video generation per user per day
"""

import sqlite3
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional


class QuotaManager:
    """Thread-safe quota tracking for video generation requests."""
    
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.lock = threading.RLock()
        self._init_db()
    
    def _init_db(self):
        """Initialize quota tracking database."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS user_quotas (
                    user_id     TEXT NOT NULL,
                    date        TEXT NOT NULL,
                    video_count INTEGER DEFAULT 0,
                    total_seconds INTEGER DEFAULT 0,
                    total_cost_cents INTEGER DEFAULT 0,
                    PRIMARY KEY (user_id, date)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS generation_logs (
                    id              TEXT PRIMARY KEY,
                    user_id         TEXT NOT NULL,
                    timestamp       INTEGER NOT NULL,
                    video_duration  INTEGER,
                    estimated_cost_cents INTEGER,
                    status          TEXT,
                    error_msg       TEXT
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_gen_user_ts ON generation_logs(user_id, timestamp DESC)")
            conn.commit()
    
    def check_quota(
        self,
        user_id: str,
        max_videos_per_day: int = 10,
        max_seconds_per_day: int = 300,  # 5 min total per day
        max_cost_cents_per_day: int = 300,  # $3/day cap (~$0.50/h GPU)
    ) -> tuple[bool, str]:
        """
        Check if user can generate a video.
        
        Returns: (is_allowed: bool, reason: str)
        """
        with self.lock:
            today = datetime.now().strftime("%Y-%m-%d")
            
            with sqlite3.connect(str(self.db_path)) as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute(
                    "SELECT * FROM user_quotas WHERE user_id = ? AND date = ?",
                    (user_id, today),
                ).fetchone()
            
            if row is None:
                # Fresh quota for today
                return True, "quota available"
            
            row = dict(row)
            
            # Check limits
            if row["video_count"] >= max_videos_per_day:
                return False, f"Daily video limit ({max_videos_per_day}) reached"
            
            if row["total_seconds"] >= max_seconds_per_day:
                return False, f"Daily duration limit ({max_seconds_per_day}s) reached"
            
            if row["total_cost_cents"] >= max_cost_cents_per_day:
                return False, f"Daily budget limit (${max_cost_cents_per_day / 100:.2f}) reached"
            
            return True, "quota available"
    
    def record_generation(
        self,
        user_id: str,
        gen_id: str,
        video_duration: int = 0,  # seconds
        estimated_cost_cents: int = 0,
        status: str = "pending",
        error_msg: Optional[str] = None,
    ):
        """Log a video generation request."""
        with self.lock:
            today = datetime.now().strftime("%Y-%m-%d")
            timestamp = int(time.time())
            
            with sqlite3.connect(str(self.db_path)) as conn:
                # Insert generation log
                conn.execute("""
                    INSERT INTO generation_logs
                    (id, user_id, timestamp, video_duration, estimated_cost_cents, status, error_msg)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (gen_id, user_id, timestamp, video_duration, estimated_cost_cents, status, error_msg))
                
                # Update daily quota
                conn.execute("""
                    INSERT INTO user_quotas (user_id, date, video_count, total_seconds, total_cost_cents)
                    VALUES (?, ?, 1, ?, ?)
                    ON CONFLICT(user_id, date) DO UPDATE SET
                        video_count = video_count + 1,
                        total_seconds = total_seconds + ?,
                        total_cost_cents = total_cost_cents + ?
                """, (user_id, today, video_duration, estimated_cost_cents, video_duration, estimated_cost_cents))
                
                conn.commit()
    
    def get_user_quota_today(self, user_id: str) -> dict:
        """Get user's current quota usage for today."""
        with self.lock:
            today = datetime.now().strftime("%Y-%m-%d")
            
            with sqlite3.connect(str(self.db_path)) as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute(
                    "SELECT * FROM user_quotas WHERE user_id = ? AND date = ?",
                    (user_id, today),
                ).fetchone()
            
            if row is None:
                return {
                    "user_id": user_id,
                    "date": today,
                    "video_count": 0,
                    "total_seconds": 0,
                    "total_cost_cents": 0,
                }
            
            return dict(row)
    
    def get_generation_history(self, user_id: str, limit: int = 100) -> list[dict]:
        """Get user's generation history."""
        with self.lock:
            with sqlite3.connect(str(self.db_path)) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT * FROM generation_logs WHERE user_id = ? ORDER BY timestamp DESC LIMIT ?",
                    (user_id, limit),
                ).fetchall()
            
            return [dict(r) for r in rows]
    
    def get_admin_stats(self) -> dict:
        """Get aggregate stats for admin dashboard."""
        with self.lock:
            today = datetime.now().strftime("%Y-%m-%d")
            yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
            
            with sqlite3.connect(str(self.db_path)) as conn:
                # Today's stats
                today_stats = conn.execute(
                    "SELECT COUNT(*) as count, SUM(total_cost_cents) as cost FROM user_quotas WHERE date = ?",
                    (today,),
                ).fetchone()
                
                # Total stats
                total_stats = conn.execute(
                    "SELECT COUNT(*) as count FROM generation_logs",
                ).fetchone()
            
            return {
                "today_users": today_stats[0] or 0,
                "today_cost_cents": today_stats[1] or 0,
                "total_generations": total_stats[0] or 0,
            }
