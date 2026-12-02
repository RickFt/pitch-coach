"""Local SQLite database created the first time the app starts.

The query object speaks the small part of the Supabase client that the
dashboard already uses (`table().select().eq().execute()`), so accounts,
sessions, and history stay on the machine that launches the app.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import sqlite3
import threading
import uuid
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

TABLES = {
    "samples",
    "outcomes",
    "rescore_log",
    "users",
    "invitation_codes",
    "waitlist",
    "coach_sessions",
    "user_progress",
    "password_reset_tokens",
    "institutions",
    "cohorts",
    "cohort_badges",
    "session_reviews",
    "institution_live_slots",
    "institution_live_bookings",
    "user_live_slots",
    "user_live_bookings",
}

# Many-to-one embeds used by the dashboard: (table, relation) -> (local fk, remote pk)
RELATIONS = {
    ("cohorts", "institutions"): ("institution_id", "id"),
    ("outcomes", "samples"): ("sample_id", "sample_id"),
    ("users", "institutions"): ("institution_id", "id"),
    ("users", "cohorts"): ("cohort_id", "id"),
    ("samples", "users"): ("user_id", "id"),
    ("coach_sessions", "users"): ("user_id", "id"),
}

JSON_COLUMNS = {
    ("coach_sessions", "turns"),
    ("coach_sessions", "summary"),
    ("coach_sessions", "scores"),
    ("coach_sessions", "coaching_context"),
    ("coach_sessions", "ai_audience_types"),
    ("coach_sessions", "ai_voice_profiles"),
    ("session_reviews", "timestamp_notes"),
    ("user_live_bookings", "reviewer_feedback"),
}

BOOL_COLUMNS = {
    ("users", "onboarding_done"),
    ("password_reset_tokens", "used"),
    ("user_live_bookings", "roles_swapped"),
}

UUID_COLUMNS = {
    "users": "id",
    "password_reset_tokens": "id",
    "institutions": "id",
    "cohorts": "id",
    "cohort_badges": "id",
    "session_reviews": "id",
    "institution_live_slots": "id",
    "institution_live_bookings": "id",
    "user_live_slots": "id",
    "user_live_bookings": "id",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS institutions (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    slug TEXT NOT NULL UNIQUE,
    contact_email TEXT,
    plan TEXT DEFAULT 'standard',
    created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS cohorts (
    id TEXT PRIMARY KEY,
    institution_id TEXT NOT NULL REFERENCES institutions(id),
    name TEXT NOT NULL,
    jury_target TEXT DEFAULT 'investor',
    start_date TEXT,
    end_date TEXT,
    score_threshold REAL DEFAULT 70,
    weekly_focus TEXT,
    created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    cohort_code TEXT UNIQUE
);

CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    full_name TEXT,
    plan TEXT DEFAULT 'free',
    created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    role TEXT DEFAULT 'user',
    institution_id TEXT REFERENCES institutions(id),
    cohort_id TEXT REFERENCES cohorts(id),
    onboarding_done INTEGER NOT NULL DEFAULT 0,
    data_consent_at TEXT,
    persona TEXT
);

CREATE TABLE IF NOT EXISTS invitation_codes (
    code TEXT PRIMARY KEY,
    used_by TEXT REFERENCES users(id),
    created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    used_at TEXT
);

CREATE TABLE IF NOT EXISTS waitlist (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT NOT NULL UNIQUE,
    created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    status TEXT DEFAULT 'pending',
    invite_code TEXT REFERENCES invitation_codes(code),
    invited_at TEXT
);

CREATE TABLE IF NOT EXISTS samples (
    sample_id TEXT PRIMARY KEY,
    run TEXT,
    status TEXT,
    vertical_score REAL,
    form_score REAL,
    substance_score REAL,
    dim_problem REAL,
    dim_solution REAL,
    dim_market REAL,
    dim_traction REAL,
    dim_business_model REAL,
    dim_team REAL,
    dim_ask REAL,
    dim_unique_insight REAL,
    tts_engine TEXT,
    video_engine TEXT,
    has_audio INTEGER DEFAULT 0,
    has_video INTEGER DEFAULT 0,
    transcript_len INTEGER DEFAULT 0,
    created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    source_path TEXT,
    user_id TEXT REFERENCES users(id)
);

CREATE INDEX IF NOT EXISTS idx_samples_run ON samples(run);
CREATE INDEX IF NOT EXISTS idx_samples_status ON samples(status);
CREATE INDEX IF NOT EXISTS idx_samples_vscore ON samples(vertical_score);

CREATE TABLE IF NOT EXISTS outcomes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id TEXT NOT NULL REFERENCES samples(sample_id),
    pilot_name TEXT,
    outcome_type TEXT NOT NULL,
    outcome_date TEXT,
    notes TEXT,
    created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS rescore_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated INTEGER,
    skipped INTEGER,
    errors INTEGER,
    model_version TEXT
);

CREATE TABLE IF NOT EXISTS coach_sessions (
    session_id TEXT PRIMARY KEY,
    user_id TEXT REFERENCES users(id),
    status TEXT DEFAULT 'active',
    scenario TEXT,
    language TEXT DEFAULT 'fr',
    turns TEXT DEFAULT '[]',
    summary TEXT,
    scores TEXT,
    created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    finalized_at TEXT,
    jury_target TEXT,
    final_score REAL,
    use_case TEXT DEFAULT 'pitch',
    vertical TEXT DEFAULT 'investor_pitch',
    target TEXT,
    goal TEXT,
    stage TEXT,
    sector TEXT,
    time_limit_sec INTEGER DEFAULT 120,
    pitch_mode TEXT DEFAULT 'qa_only',
    feedback_mode TEXT DEFAULT 'text_and_audio',
    coaching_context TEXT DEFAULT '{}',
    peer_role TEXT,
    linked_session_id TEXT,
    ai_audience_types TEXT DEFAULT '[]',
    ai_num_voices INTEGER DEFAULT 1,
    ai_voice_profiles TEXT DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS user_progress (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT UNIQUE REFERENCES users(id),
    sessions_total INTEGER DEFAULT 0,
    sessions_this_week INTEGER DEFAULT 0,
    avg_score REAL DEFAULT 0,
    best_score REAL DEFAULT 0,
    dim_structure REAL DEFAULT 0,
    dim_clarity REAL DEFAULT 0,
    dim_impact REAL DEFAULT 0,
    dim_objections REAL DEFAULT 0,
    dim_presence REAL DEFAULT 0,
    dim_closing REAL DEFAULT 0,
    updated_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS password_reset_tokens (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id),
    token TEXT NOT NULL UNIQUE,
    expires_at TEXT NOT NULL,
    used INTEGER NOT NULL DEFAULT 0,
    created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS cohort_badges (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id),
    cohort_id TEXT NOT NULL REFERENCES cohorts(id),
    score REAL NOT NULL,
    awarded_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS session_reviews (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES coach_sessions(session_id),
    reviewer_id TEXT NOT NULL REFERENCES users(id),
    rating INTEGER CHECK (rating >= 1 AND rating <= 5),
    feedback_text TEXT,
    strengths TEXT,
    improvements TEXT,
    timestamp_notes TEXT DEFAULT '[]',
    created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS institution_live_slots (
    id TEXT PRIMARY KEY,
    institution_id TEXT NOT NULL REFERENCES institutions(id),
    cohort_id TEXT REFERENCES cohorts(id),
    instructor_id TEXT REFERENCES users(id),
    start_at TEXT NOT NULL,
    end_at TEXT NOT NULL,
    timezone TEXT NOT NULL DEFAULT 'Europe/Paris',
    capacity INTEGER NOT NULL DEFAULT 1 CHECK (capacity > 0 AND capacity <= 200),
    location_type TEXT NOT NULL DEFAULT 'online' CHECK (location_type IN ('online', 'onsite')),
    meeting_url TEXT,
    notes TEXT,
    status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'closed', 'cancelled')),
    created_by TEXT REFERENCES users(id),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS institution_live_bookings (
    id TEXT PRIMARY KEY,
    slot_id TEXT NOT NULL REFERENCES institution_live_slots(id),
    learner_id TEXT NOT NULL REFERENCES users(id),
    institution_id TEXT NOT NULL REFERENCES institutions(id),
    cohort_id TEXT REFERENCES cohorts(id),
    status TEXT NOT NULL DEFAULT 'booked' CHECK (status IN ('booked', 'cancelled', 'completed', 'no_show')),
    booked_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    cancelled_at TEXT,
    completed_at TEXT,
    cancel_reason TEXT,
    coach_session_id TEXT REFERENCES coach_sessions(session_id),
    summary_path TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS user_live_slots (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id),
    start_at TEXT NOT NULL,
    end_at TEXT NOT NULL,
    timezone TEXT NOT NULL DEFAULT 'Europe/Paris',
    status TEXT NOT NULL DEFAULT 'available' CHECK (status IN ('available', 'booked', 'cancelled')),
    title TEXT,
    description TEXT,
    max_duration_min INTEGER DEFAULT 30,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS user_live_bookings (
    id TEXT PRIMARY KEY,
    slot_id TEXT NOT NULL REFERENCES user_live_slots(id),
    booker_id TEXT NOT NULL REFERENCES users(id),
    slot_owner_id TEXT NOT NULL REFERENCES users(id),
    speaker_id TEXT REFERENCES users(id),
    reviewer_id TEXT REFERENCES users(id),
    roles_swapped INTEGER NOT NULL DEFAULT 0,
    reviewer_level INTEGER NOT NULL DEFAULT 1 CHECK (reviewer_level >= 1 AND reviewer_level <= 10),
    reviewer_xp INTEGER NOT NULL DEFAULT 0 CHECK (reviewer_xp >= 0),
    reviewer_feedback TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'accepted', 'declined', 'cancelled', 'completed', 'no_show')),
    booking_reason TEXT,
    response_at TEXT,
    response_status TEXT,
    coach_session_id TEXT REFERENCES coach_sessions(session_id),
    session_started_at TEXT,
    session_ended_at TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
"""


def default_db_path() -> Path:
    raw = os.environ.get("PITCH_COACH_DB_PATH", "").strip()
    if raw:
        return Path(raw)
    return ROOT / "data" / "pitch_coach.db"


class Result:
    def __init__(self, data, count=None):
        self.data = data
        self.count = count


class NotProxy:
    def __init__(self, query: "Query"):
        self._query = query

    def is_(self, column: str, value: str) -> "Query":
        self._query._add_filter("not_is", column, value)
        return self._query


class Query:
    def __init__(self, db: "LocalDatabase", table: str):
        if table not in TABLES:
            raise ValueError(f"Unknown table: {table}")
        self._db = db
        self._table = table
        self._op = "select"
        self._columns = "*"
        self._count = None
        self._filters: list[tuple] = []
        self._order: tuple[str, bool] | None = None
        self._limit: int | None = None
        self._offset: int | None = None
        self._payload = None
        self._on_conflict: str | None = None
        self._single = False

    def select(self, columns: str = "*", count: str | None = None) -> "Query":
        self._op = "select"
        self._columns = columns or "*"
        self._count = count
        return self

    def insert(self, payload) -> "Query":
        self._op = "insert"
        self._payload = payload
        return self

    def update(self, payload: dict) -> "Query":
        self._op = "update"
        self._payload = payload
        return self

    def upsert(self, payload, on_conflict: str | None = None) -> "Query":
        self._op = "upsert"
        self._payload = payload
        self._on_conflict = on_conflict
        return self

    def delete(self) -> "Query":
        self._op = "delete"
        return self

    def eq(self, column: str, value) -> "Query":
        self._add_filter("eq", column, value)
        return self

    def neq(self, column: str, value) -> "Query":
        self._add_filter("neq", column, value)
        return self

    def gt(self, column: str, value) -> "Query":
        self._add_filter("gt", column, value)
        return self

    def gte(self, column: str, value) -> "Query":
        self._add_filter("gte", column, value)
        return self

    def lt(self, column: str, value) -> "Query":
        self._add_filter("lt", column, value)
        return self

    def lte(self, column: str, value) -> "Query":
        self._add_filter("lte", column, value)
        return self

    def in_(self, column: str, values) -> "Query":
        self._add_filter("in", column, list(values))
        return self

    def is_(self, column: str, value: str) -> "Query":
        self._add_filter("is", column, value)
        return self

    def ilike(self, column: str, pattern: str) -> "Query":
        self._add_filter("ilike", column, pattern)
        return self

    @property
    def not_(self) -> NotProxy:
        return NotProxy(self)

    def order(self, column: str, desc: bool = False) -> "Query":
        _check_ident(column)
        self._order = (column, bool(desc))
        return self

    def limit(self, n: int) -> "Query":
        self._limit = int(n)
        return self

    def range(self, start: int, end: int) -> "Query":
        self._offset = int(start)
        self._limit = int(end) - int(start) + 1
        return self

    def single(self) -> "Query":
        self._single = True
        return self

    def execute(self) -> Result:
        with self._db._lock:
            conn = self._db._connect()
            try:
                if self._op == "select":
                    return self._exec_select(conn)
                if self._op == "insert":
                    return self._exec_write(conn, conflict=None)
                if self._op == "upsert":
                    return self._exec_write(conn, conflict=self._on_conflict)
                if self._op == "update":
                    return self._exec_update(conn)
                if self._op == "delete":
                    return self._exec_delete(conn)
                raise ValueError(f"Unsupported operation: {self._op}")
            finally:
                conn.close()

    def _add_filter(self, op: str, column: str, value) -> None:
        if "." in column:
            relation, _, field = column.partition(".")
            _check_ident(relation)
            _check_ident(field)
        else:
            _check_ident(column)
        self._filters.append((op, column, value))

    def _exec_select(self, conn: sqlite3.Connection) -> Result:
        own, embeds = _parse_select(self._columns)
        sql_filters = [item for item in self._filters if "." not in item[1]]
        post_filters = [item for item in self._filters if "." in item[1]]
        where, params = _where_sql(self._table, sql_filters)
        col_sql = "*" if own == ["*"] or not own else ", ".join(_quote(c) for c in own)
        sql = f"SELECT {col_sql} FROM {_quote(self._table)}{where}"
        if self._order:
            direction = "DESC" if self._order[1] else "ASC"
            sql += f" ORDER BY {_quote(self._order[0])} {direction}"
        if self._limit is not None:
            sql += " LIMIT ?"
            params.append(self._limit)
        if self._offset:
            sql += " OFFSET ?"
            params.append(self._offset)
        rows = [_decode_row(self._table, dict(row)) for row in conn.execute(sql, params)]
        for relation, columns, inner in embeds:
            rows = _attach(conn, self._table, rows, relation, columns, inner)
        rows = [row for row in rows if _post_match(row, post_filters)]
        count = len(rows) if self._count == "exact" else None
        if self._single:
            if len(rows) != 1:
                raise LookupError(f"{self._table} expected one row, found {len(rows)}")
            return Result(rows[0], count)
        return Result(rows, count)

    def _exec_write(self, conn: sqlite3.Connection, conflict: str | None) -> Result:
        rows_in = self._payload if isinstance(self._payload, list) else [self._payload]
        written = []
        for raw in rows_in:
            values = _prepare_write(self._table, dict(raw or {}))
            cols = list(values)
            placeholders = ", ".join("?" for _ in cols)
            sql = (
                f"INSERT INTO {_quote(self._table)} ({', '.join(_quote(c) for c in cols)}) "
                f"VALUES ({placeholders})"
            )
            params = [values[c] for c in cols]
            if conflict:
                _check_ident(conflict)
                updates = [c for c in cols if c != conflict]
                if updates:
                    assign = ", ".join(f"{_quote(c)}=excluded.{_quote(c)}" for c in updates)
                    sql += f" ON CONFLICT({_quote(conflict)}) DO UPDATE SET {assign}"
                else:
                    sql += f" ON CONFLICT({_quote(conflict)}) DO NOTHING"
            sql += " RETURNING *"
            row = conn.execute(sql, params).fetchone()
            if row is not None:
                written.append(_decode_row(self._table, dict(row)))
        conn.commit()
        return Result(written)

    def _exec_update(self, conn: sqlite3.Connection) -> Result:
        values = _prepare_write(self._table, dict(self._payload or {}), fill_defaults=False)
        if not values:
            return Result([])
        assign = ", ".join(f"{_quote(c)}=?" for c in values)
        where, params = _where_sql(self._table, self._filters)
        sql = f"UPDATE {_quote(self._table)} SET {assign}{where} RETURNING *"
        rows = [
            _decode_row(self._table, dict(row))
            for row in conn.execute(sql, [values[c] for c in values] + params)
        ]
        conn.commit()
        return Result(rows)

    def _exec_delete(self, conn: sqlite3.Connection) -> Result:
        where, params = _where_sql(self._table, self._filters)
        sql = f"DELETE FROM {_quote(self._table)}{where} RETURNING *"
        rows = [_decode_row(self._table, dict(row)) for row in conn.execute(sql, params)]
        conn.commit()
        return Result(rows)


class LocalDatabase:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path is not None else default_db_path()
        self.invite_code: str | None = None
        self.created_invite = False
        self._lock = threading.Lock()
        self._ready = False

    def table(self, name: str) -> Query:
        self.ensure()
        return Query(self, name)

    def ensure(self) -> "LocalDatabase":
        with self._lock:
            if self._ready:
                return self
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = self._connect()
            try:
                conn.executescript(SCHEMA)
                conn.commit()
                self._ensure_invite(conn)
            finally:
                conn.close()
            self._ready = True
            return self

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _ensure_invite(self, conn: sqlite3.Connection) -> None:
        invite_path = self.path.with_suffix(".invite")
        row = conn.execute("SELECT code FROM invitation_codes ORDER BY created_at LIMIT 1").fetchone()
        if row is not None:
            self.invite_code = row["code"]
            self.created_invite = False
            if not invite_path.exists():
                invite_path.write_text(self.invite_code + "\n", encoding="utf-8")
            return
        code = ""
        if invite_path.exists():
            code = invite_path.read_text(encoding="utf-8").strip()
        if not code:
            code = secrets.token_urlsafe(6)
            invite_path.write_text(code + "\n", encoding="utf-8")
            self.created_invite = True
        else:
            self.created_invite = False
        conn.execute("INSERT INTO invitation_codes (code) VALUES (?)", (code,))
        conn.commit()
        self.invite_code = code


_singleton: LocalDatabase | None = None
_singleton_lock = threading.Lock()


def ensure_local_db() -> LocalDatabase:
    global _singleton
    with _singleton_lock:
        if _singleton is None or _singleton.path != default_db_path():
            _singleton = LocalDatabase()
        return _singleton.ensure()


def _check_ident(name: str) -> None:
    if not _IDENT.match(name):
        raise ValueError(f"Invalid identifier: {name}")


def _quote(name: str) -> str:
    _check_ident(name)
    return f'"{name}"'


def _parse_select(spec: str) -> tuple[list[str], list[tuple[str, list[str], bool]]]:
    own: list[str] = []
    embeds: list[tuple[str, list[str], bool]] = []
    for part in _split_csv(spec):
        if not part or part == "*":
            if part == "*":
                own.append("*")
            continue
        matched = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)(?:!(inner|left))?\((.*)\)", part)
        if matched:
            relation, hint, inner_cols = matched.groups()
            columns = [c.strip() for c in _split_csv(inner_cols) if c.strip() and c.strip() != "*"]
            embeds.append((relation, columns, hint == "inner"))
            continue
        _check_ident(part)
        own.append(part)
    return own, embeds


def _split_csv(spec: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in spec:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _where_sql(table: str, filters: list[tuple]) -> tuple[str, list]:
    clauses: list[str] = []
    params: list = []
    for op, column, value in filters:
        quoted = _quote(column)
        if op == "eq":
            clauses.append(f"{quoted} = ?")
            params.append(_sql_value(table, column, value))
        elif op == "neq":
            clauses.append(f"({quoted} IS NULL OR {quoted} != ?)")
            params.append(_sql_value(table, column, value))
        elif op == "gt":
            clauses.append(f"{quoted} > ?")
            params.append(_sql_value(table, column, value))
        elif op == "gte":
            clauses.append(f"{quoted} >= ?")
            params.append(_sql_value(table, column, value))
        elif op == "lt":
            clauses.append(f"{quoted} < ?")
            params.append(_sql_value(table, column, value))
        elif op == "lte":
            clauses.append(f"{quoted} <= ?")
            params.append(_sql_value(table, column, value))
        elif op == "in":
            if not value:
                clauses.append("0")
            else:
                marks = ", ".join("?" for _ in value)
                clauses.append(f"{quoted} IN ({marks})")
                params.extend(_sql_value(table, column, item) for item in value)
        elif op == "is":
            if str(value) != "null":
                raise ValueError(f"Unsupported is_ value: {value}")
            clauses.append(f"{quoted} IS NULL")
        elif op == "not_is":
            if str(value) != "null":
                raise ValueError(f"Unsupported is_ value: {value}")
            clauses.append(f"{quoted} IS NOT NULL")
        elif op == "ilike":
            clauses.append(f"LOWER(COALESCE({quoted}, '')) LIKE LOWER(?)")
            params.append(value)
        else:
            raise ValueError(f"Unsupported filter: {op}")
    if not clauses:
        return "", params
    return " WHERE " + " AND ".join(clauses), params


def _post_match(row: dict, filters: list[tuple]) -> bool:
    for op, column, value in filters:
        relation, _, field = column.partition(".")
        nested = row.get(relation) or {}
        current = nested.get(field) if isinstance(nested, dict) else None
        if op == "not_is" and str(value) == "null":
            if current is None:
                return False
            continue
        if op == "is" and str(value) == "null":
            if current is not None:
                return False
            continue
        if op == "eq" and current != value:
            return False
    return True


def _attach(conn, table: str, rows: list[dict], relation: str, columns: list[str], inner: bool) -> list[dict]:
    link = RELATIONS.get((table, relation))
    if link is None:
        raise ValueError(f"No relation from {table} to {relation}")
    local_key, remote_key = link
    wanted = columns or None
    kept = []
    cache: dict = {}
    for row in rows:
        fk = row.get(local_key)
        related = None
        if fk is not None:
            if fk not in cache:
                found = conn.execute(
                    f"SELECT * FROM {_quote(relation)} WHERE {_quote(remote_key)} = ?",
                    (fk,),
                ).fetchone()
                cache[fk] = _decode_row(relation, dict(found)) if found is not None else None
            related = cache[fk]
            if related is not None and wanted is not None:
                related = {key: related.get(key) for key in wanted}
        if inner and related is None:
            continue
        row[relation] = related
        kept.append(row)
    return kept


def _prepare_write(table: str, values: dict, fill_defaults: bool = True) -> dict:
    prepared = {}
    for key, value in values.items():
        _check_ident(key)
        prepared[key] = _sql_value(table, key, value)
    if fill_defaults:
        column = UUID_COLUMNS.get(table)
        if column and not prepared.get(column):
            prepared[column] = str(uuid.uuid4())
    return prepared


def _sql_value(table: str, column: str, value):
    if isinstance(value, bool) or (table, column) in BOOL_COLUMNS and value is not None and not isinstance(value, (dict, list)):
        if isinstance(value, bool) or value in (0, 1):
            return int(bool(value)) if not isinstance(value, str) else value
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    return value


def _decode_row(table: str, row: dict) -> dict:
    decoded = {}
    for key, value in row.items():
        if (table, key) in BOOL_COLUMNS and value is not None:
            decoded[key] = bool(value)
        elif (table, key) in JSON_COLUMNS and isinstance(value, str):
            try:
                decoded[key] = json.loads(value)
            except json.JSONDecodeError:
                decoded[key] = value
        else:
            decoded[key] = value
    return decoded
