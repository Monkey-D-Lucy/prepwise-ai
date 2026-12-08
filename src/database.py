"""
src/database.py
---------------
SQLite persistence layer for PrepWise AI.
Auto-creates data/prepwise.db and all tables on first import.
"""

import json
import os
import sqlite3
from datetime import datetime

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATA_DIR = os.path.join(_PROJECT_ROOT, "data")
_DB_PATH = os.path.join(_DATA_DIR, "prepwise.db")


# ---------------------------------------------------------------------------
# Schema DDL
# ---------------------------------------------------------------------------

_DDL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT    NOT NULL,
    email      TEXT    UNIQUE,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS profiles (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id          INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    resume_text      TEXT,
    target_role      TEXT,
    experience_years INTEGER,
    skills_json      TEXT,
    updated_at       DATETIME
);

CREATE TABLE IF NOT EXISTS interview_sessions (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id        INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    role           TEXT,
    difficulty     TEXT,
    questions_json TEXT,
    answers_json   TEXT,
    scores_json    TEXT,
    overall_score  REAL,
    delivery_json  TEXT,
    created_at     DATETIME
);

CREATE TABLE IF NOT EXISTS roadmap_tasks (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id      INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    session_id   INTEGER REFERENCES interview_sessions(id) ON DELETE SET NULL,
    task_title   TEXT,
    resource_url TEXT,
    priority     TEXT CHECK(priority IN ('High', 'Medium', 'Low')),
    status       TEXT DEFAULT 'pending',
    due_date     DATE,
    estimated_days INTEGER,
    topic          TEXT
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type   TEXT,
    user_id      INTEGER,
    payload_hash TEXT,
    flagged      INTEGER DEFAULT 0,
    created_at   DATETIME
);

CREATE INDEX IF NOT EXISTS idx_sessions_user_id  ON interview_sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_roadmap_user_id   ON roadmap_tasks(user_id);
CREATE INDEX IF NOT EXISTS idx_audit_event_type  ON audit_logs(event_type);
"""


# ---------------------------------------------------------------------------
# Connection helper
# ---------------------------------------------------------------------------

def _connect() -> sqlite3.Connection:
    """Return a connection with Row factory and foreign-keys enabled."""
    os.makedirs(_DATA_DIR, exist_ok=True)
    conn = sqlite3.connect(_DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _row_to_dict(row: sqlite3.Row) -> dict:
    return dict(row) if row is not None else None


# ---------------------------------------------------------------------------
# Initialiser
# ---------------------------------------------------------------------------

def _run_migrations(conn: sqlite3.Connection) -> None:
    """Apply idempotent schema migrations to add missing columns."""
    # Check existing columns in roadmap_tasks
    cols = {row[1] for row in conn.execute("PRAGMA table_info(roadmap_tasks)").fetchall()}
    if "estimated_days" not in cols:
        conn.execute("ALTER TABLE roadmap_tasks ADD COLUMN estimated_days INTEGER")
    if "topic" not in cols:
        conn.execute("ALTER TABLE roadmap_tasks ADD COLUMN topic TEXT")

    # Delivery metrics (pace / fillers / pauses) were added after the first release.
    session_cols = {row[1] for row in conn.execute("PRAGMA table_info(interview_sessions)").fetchall()}
    if "delivery_json" not in session_cols:
        conn.execute("ALTER TABLE interview_sessions ADD COLUMN delivery_json TEXT")
    conn.commit()


def init_db() -> None:
    """Create data/prepwise.db and run all CREATE TABLE / INDEX statements."""
    os.makedirs(_DATA_DIR, exist_ok=True)
    conn = _connect()
    try:
        conn.executescript(_DDL)
        _run_migrations(conn)
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# CRUD helpers
# ---------------------------------------------------------------------------

def upsert_user(name: str, email: str) -> dict:
    """
    Insert a new user or update the name of existing user matched by email.
    Returns the user row as a dict.
    """
    conn = _connect()
    try:
        # Upsert: insert new user or update name on email conflict.
        conn.execute(
            """
            INSERT INTO users (name, email) VALUES (?, ?)
            ON CONFLICT(email) DO UPDATE SET name = excluded.name
            """,
            (name, email),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM users WHERE email = ?", (email,)
        ).fetchone()
        return _row_to_dict(row)
    finally:
        conn.close()


def get_user_by_email(email: str) -> dict | None:
    """
    Return the user row for *email*, or None if not found.
    """
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT * FROM users WHERE email = ?", (email.strip().lower(),)
        ).fetchone()
        return _row_to_dict(row)
    finally:
        conn.close()


def get_or_create_profile(user_id: int) -> dict:
    """
    Return the profile for *user_id*, creating an empty one if none exists.
    """
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT * FROM profiles WHERE user_id = ?", (user_id,)
        ).fetchone()
        if row is None:
            now = datetime.utcnow().isoformat()
            conn.execute(
                "INSERT INTO profiles (user_id, updated_at) VALUES (?, ?)",
                (user_id, now),
            )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM profiles WHERE user_id = ?", (user_id,)
            ).fetchone()
        return _row_to_dict(row)
    finally:
        conn.close()


def update_profile(
    user_id: int,
    resume_text: str = None,
    target_role: str = None,
    experience_years: int = None,
    skills: list = None,
) -> dict:
    """
    Upsert profile fields for *user_id*. Only supplied (non-None) fields are
    written. Returns the updated profile dict.
    """
    profile = get_or_create_profile(user_id)
    now = datetime.utcnow().isoformat()

    updates = {"updated_at": now}
    if resume_text is not None:
        updates["resume_text"] = resume_text
    if target_role is not None:
        updates["target_role"] = target_role
    if experience_years is not None:
        updates["experience_years"] = experience_years
    if skills is not None:
        updates["skills_json"] = json.dumps(skills)

    set_clause = ", ".join(f"{k} = ?" for k in updates)
    values = list(updates.values()) + [user_id]

    conn = _connect()
    try:
        conn.execute(
            f"UPDATE profiles SET {set_clause} WHERE user_id = ?", values
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM profiles WHERE user_id = ?", (user_id,)
        ).fetchone()
        return _row_to_dict(row)
    finally:
        conn.close()


def save_session(
    user_id: int,
    role: str,
    difficulty: str,
    questions: list,
    answers: list,
    scores: list,
    overall_score: float,
    delivery: dict = None,
) -> dict:
    """
    Persist a completed interview session. Returns the saved row as a dict.

    *delivery* is the optional session-level speaking summary produced by
    ``delivery.summarize()`` (pace, fillers, pauses).
    """
    now = datetime.utcnow().isoformat()
    conn = _connect()
    try:
        cursor = conn.execute(
            """
            INSERT INTO interview_sessions
                (user_id, role, difficulty, questions_json, answers_json,
                 scores_json, overall_score, delivery_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                role,
                difficulty,
                json.dumps(questions),
                json.dumps(answers),
                json.dumps(scores),
                overall_score,
                json.dumps(delivery) if delivery else None,
                now,
            ),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM interview_sessions WHERE id = ?", (cursor.lastrowid,)
        ).fetchone()
        return _row_to_dict(row)
    finally:
        conn.close()


def get_sessions_for_user(user_id: int) -> list:
    """Return all interview sessions for *user_id*, newest first."""
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT * FROM interview_sessions WHERE user_id = ? ORDER BY created_at DESC",
            (user_id,),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]
    finally:
        conn.close()


def save_roadmap_tasks(user_id: int, tasks: list, session_id: int = None) -> list:
    """
    Bulk-insert roadmap task dicts. Each dict should contain:
    task_title, resource_url, priority, due_date (optional),
    estimated_days (optional), topic (optional).
    Returns the inserted rows as a list of dicts.
    """
    conn = _connect()
    inserted_ids = []
    try:
        for task in tasks:
            cursor = conn.execute(
                """
                INSERT INTO roadmap_tasks
                    (user_id, session_id, task_title, resource_url, priority, status, due_date, estimated_days, topic)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    session_id,
                    task.get("task_title"),
                    task.get("resource_url"),
                    task.get("priority", "Medium"),
                    task.get("status", "pending"),
                    task.get("due_date"),
                    task.get("estimated_days"),
                    task.get("topic"),
                ),
            )
            inserted_ids.append(cursor.lastrowid)
        conn.commit()
        rows = conn.execute(
            f"SELECT * FROM roadmap_tasks WHERE id IN ({','.join('?' * len(inserted_ids))})",
            inserted_ids,
        ).fetchall()
        return [_row_to_dict(r) for r in rows]
    finally:
        conn.close()


def get_roadmap_for_user(user_id: int) -> list:
    """Return all roadmap tasks for *user_id*, ordered by priority then due_date."""
    conn = _connect()
    try:
        rows = conn.execute(
            """
            SELECT * FROM roadmap_tasks
            WHERE user_id = ?
            ORDER BY
                CASE priority WHEN 'High' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END,
                due_date ASC
            """,
            (user_id,),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]
    finally:
        conn.close()


def log_audit_event(
    event_type: str,
    user_id: int,
    payload_hash: str,
    flagged: bool = False,
) -> dict:
    """
    Append an audit event to the audit_logs table.
    Returns the inserted row as a dict.
    """
    now = datetime.utcnow().isoformat()
    conn = _connect()
    try:
        cursor = conn.execute(
            """
            INSERT INTO audit_logs (event_type, user_id, payload_hash, flagged, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (event_type, user_id, payload_hash, int(flagged), now),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM audit_logs WHERE id = ?", (cursor.lastrowid,)
        ).fetchone()
        return _row_to_dict(row)
    finally:
        conn.close()


def update_roadmap_task_status(task_id: int, status: str) -> dict | None:
    """
    Update the status of a single roadmap task.
    Returns the updated row as a dict, or None if not found.
    """
    conn = _connect()
    try:
        conn.execute(
            "UPDATE roadmap_tasks SET status = ? WHERE id = ?",
            (status, task_id),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM roadmap_tasks WHERE id = ?", (task_id,)
        ).fetchone()
        return _row_to_dict(row)
    finally:
        conn.close()


def get_latest_user_with_profile() -> dict | None:
    """
    Return the most recently created user with their profile merged in,
    or None if no users exist.
    """
    conn = _connect()
    try:
        row = conn.execute(
            """
            SELECT u.*, p.resume_text, p.target_role, p.experience_years,
                   p.skills_json, p.updated_at as profile_updated_at
            FROM users u
            LEFT JOIN profiles p ON p.user_id = u.id
            ORDER BY u.created_at DESC
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            return None
        data = _row_to_dict(row)
        # Parse skills JSON
        skills = data.pop("skills_json", None)
        if skills:
            try:
                data["skills"] = json.loads(skills)
            except Exception:
                data["skills"] = []
        else:
            data["skills"] = []
        return data
    finally:
        conn.close()