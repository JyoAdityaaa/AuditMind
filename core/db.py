"""
core/db.py — SQLite database layer for AuditMind auth system.

Tables:
  users        — accounts with scrypt-hashed passwords and roles
  sessions     — server-side session tokens (stored as sha256 hash)
  activity_log — immutable audit trail of auth and admin events

Design:
  - WAL mode + foreign keys + busy_timeout for safe concurrent access
  - One connection per request via context manager
  - Parameterised queries only — no string interpolation
  - Timestamps are UTC ISO 8601 strings ending in "Z"
"""

import os
import sqlite3
import logging
from contextlib import contextmanager
from datetime import datetime, timezone

logger = logging.getLogger("AuditMind_DB")

_DB_DIR  = os.path.join(os.path.dirname(os.path.dirname(__file__)), "db")
_DB_PATH = os.getenv("AUDITMIND_DB_PATH", os.path.join(_DB_DIR, "auditmind.db"))


def set_db_path(path: str) -> None:
    """Override database file path (useful for testing with temporary databases)."""
    global _DB_PATH, _DB_DIR
    _DB_PATH = path
    _DB_DIR = os.path.dirname(path) if os.path.dirname(path) else "."


def get_db_path() -> str:
    return _DB_PATH


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


@contextmanager
def get_conn():
    """Yield a configured sqlite3 connection; commits on clean exit, rolls back on error."""
    os.makedirs(_DB_DIR, exist_ok=True)
    conn = sqlite3.connect(_DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create tables and indexes if they do not already exist. Safe to call on every startup."""
    os.makedirs(_DB_DIR, exist_ok=True)
    with get_conn() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                username      TEXT    UNIQUE COLLATE NOCASE NOT NULL,
                password_hash TEXT    NOT NULL,
                role          TEXT    NOT NULL
                              CHECK(role IN ('admin','reviewer','user')),
                is_active     INTEGER NOT NULL DEFAULT 1,
                created_at    TEXT    NOT NULL,
                last_login_at TEXT
            );

            CREATE TABLE IF NOT EXISTS sessions (
                token_hash  TEXT    PRIMARY KEY,
                user_id     INTEGER NOT NULL
                            REFERENCES users(id) ON DELETE CASCADE,
                created_at  TEXT    NOT NULL,
                expires_at  TEXT    NOT NULL,
                ip_address  TEXT,
                user_agent  TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_sessions_user_id
                ON sessions(user_id);

            CREATE INDEX IF NOT EXISTS idx_sessions_expires_at
                ON sessions(expires_at);

            CREATE TABLE IF NOT EXISTS activity_log (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                event      TEXT    NOT NULL,
                user_id    INTEGER,
                username   TEXT,
                detail     TEXT,
                ip_address TEXT,
                created_at TEXT    NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_activity_created_at
                ON activity_log(created_at);

            CREATE TABLE IF NOT EXISTS answer_confirmations (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                response_id   TEXT,
                confirmed_by  INTEGER,
                confirmed_at  TEXT NOT NULL,
                level         TEXT,
                score         INTEGER,
                note          TEXT,
                question_hash TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_confirmations_response_id
                ON answer_confirmations(response_id);

            CREATE TABLE IF NOT EXISTS review_items (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                question         TEXT    NOT NULL,
                answer           TEXT    NOT NULL,
                citations_json   TEXT,
                confidence_level TEXT    NOT NULL,
                doc_ids          TEXT,
                status           TEXT    NOT NULL DEFAULT 'pending'
                                 CHECK(status IN ('pending', 'approved', 'rejected', 'revoked')),
                submitted_by     TEXT    NOT NULL,
                reviewed_by      TEXT,
                note             TEXT,
                created_at       TEXT    NOT NULL,
                decided_at       TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_review_items_status
                ON review_items(status);

            CREATE INDEX IF NOT EXISTS idx_review_items_created_at
                ON review_items(created_at);

            CREATE TABLE IF NOT EXISTS pending_responses (
                id          TEXT    PRIMARY KEY,
                user_id     INTEGER NOT NULL DEFAULT 0,
                payload_json TEXT   NOT NULL,
                created_at  REAL    NOT NULL,
                expires_at  REAL    NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_pending_responses_expires_at
                ON pending_responses(expires_at);

            CREATE TABLE IF NOT EXISTS chat_history (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id     INTEGER NOT NULL DEFAULT 0,
                session_key TEXT    NOT NULL DEFAULT 'default',
                entry_json  TEXT    NOT NULL,
                created_at  REAL    NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_chat_history_user_session
                ON chat_history(user_id, session_key);

            CREATE TABLE IF NOT EXISTS ingest_jobs (
                job_id        TEXT    PRIMARY KEY,
                user_id       INTEGER NOT NULL DEFAULT 0,
                filename      TEXT    NOT NULL,
                status        TEXT    NOT NULL DEFAULT 'queued'
                              CHECK(status IN ('queued', 'running', 'done', 'failed')),
                stage         TEXT    NOT NULL DEFAULT 'queued',
                pages_done    INTEGER NOT NULL DEFAULT 0,
                pages_total   INTEGER NOT NULL DEFAULT 0,
                warnings_json TEXT,
                error         TEXT,
                created_at    REAL    NOT NULL,
                updated_at    REAL    NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_ingest_jobs_user_id
                ON ingest_jobs(user_id);

            CREATE INDEX IF NOT EXISTS idx_ingest_jobs_status
                ON ingest_jobs(status);

            CREATE TABLE IF NOT EXISTS pending_qdrant_cleanups (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                cleanup_kind TEXT    NOT NULL
                             CHECK(cleanup_kind IN ('job', 'doc', 'stale')),
                filename     TEXT    NOT NULL,
                doc_id       TEXT    NOT NULL,
                job_id       TEXT    NOT NULL DEFAULT '',
                attempts     INTEGER NOT NULL DEFAULT 1,
                last_error   TEXT,
                created_at   REAL    NOT NULL,
                updated_at   REAL    NOT NULL,
                UNIQUE(cleanup_kind, filename, job_id)
            );
        """)
    logger.info("DB initialised at %s", _DB_PATH)


def get_user_by_username(username: str) -> sqlite3.Row | None:
    with get_conn() as conn:
        return conn.execute(
            "SELECT * FROM users WHERE username = ? COLLATE NOCASE",
            (username,)
        ).fetchone()


def get_user_by_id(user_id: int) -> sqlite3.Row | None:
    with get_conn() as conn:
        return conn.execute(
            "SELECT * FROM users WHERE id = ?",
            (user_id,)
        ).fetchone()


def create_user(username: str, password_hash: str, role: str) -> int:
    """Insert a new user and return the new id."""
    now = _utcnow()
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO users (username, password_hash, role, is_active, created_at) "
            "VALUES (?, ?, ?, 1, ?)",
            (username, password_hash, role, now)
        )
        return cur.lastrowid


def update_user_password(user_id: int, new_hash: str) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (new_hash, user_id)
        )


def update_user_last_login(user_id: int) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE users SET last_login_at = ? WHERE id = ?",
            (_utcnow(), user_id)
        )


def set_user_active(user_id: int, is_active: bool) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE users SET is_active = ? WHERE id = ?",
            (1 if is_active else 0, user_id)
        )


def set_user_role(user_id: int, role: str) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE users SET role = ? WHERE id = ?",
            (role, user_id)
        )


def list_users() -> list:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, username, role, is_active, created_at, last_login_at "
            "FROM users ORDER BY id"
        ).fetchall()
        return [dict(r) for r in rows]


def count_active_admins() -> int:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT COUNT(*) FROM users WHERE role='admin' AND is_active=1"
        ).fetchone()
        return row[0]


def users_table_empty() -> bool:
    with get_conn() as conn:
        row = conn.execute("SELECT COUNT(*) FROM users").fetchone()
        return row[0] == 0


# ── Sessions ─────────────────────────────────────────────────────────────────

def create_session(token_hash: str, user_id: int, expires_at: str,
                   ip_address: str | None, user_agent: str | None) -> None:
    now = _utcnow()
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO sessions (token_hash, user_id, created_at, expires_at, ip_address, user_agent) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (token_hash, user_id, now, expires_at, ip_address, user_agent)
        )


def get_session(token_hash: str) -> sqlite3.Row | None:
    with get_conn() as conn:
        return conn.execute(
            "SELECT s.*, u.username, u.role, u.is_active "
            "FROM sessions s JOIN users u ON s.user_id = u.id "
            "WHERE s.token_hash = ?",
            (token_hash,)
        ).fetchone()


def delete_session(token_hash: str) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))


def delete_sessions_for_user(user_id: int, exclude_token_hash: str | None = None) -> None:
    """Delete all sessions for a user, optionally keeping one (for change-password flow)."""
    with get_conn() as conn:
        if exclude_token_hash:
            conn.execute(
                "DELETE FROM sessions WHERE user_id = ? AND token_hash != ?",
                (user_id, exclude_token_hash)
            )
        else:
            conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))


def delete_expired_sessions() -> None:
    now = _utcnow()
    with get_conn() as conn:
        conn.execute("DELETE FROM sessions WHERE expires_at < ?", (now,))


# ── Activity log ─────────────────────────────────────────────────────────────

def log_activity(event: str, user_id: int | None, username: str | None,
                 detail: str | None, ip_address: str | None) -> None:
    """
    Append an activity record. Never pass question text or answer text as detail —
    those are private to the user.
    """
    now = _utcnow()
    try:
        with get_conn() as conn:
            conn.execute(
                "INSERT INTO activity_log (event, user_id, username, detail, ip_address, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (event, user_id, username, detail, ip_address, now)
            )
    except Exception as exc:
        logger.warning("activity_log write failed: %s", exc)


def get_recent_activity(limit: int = 100) -> list:
    limit = min(limit, 500)
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, event, user_id, username, detail, ip_address, created_at "
            "FROM activity_log ORDER BY id DESC LIMIT ?",
            (limit,)
        ).fetchall()
        return [dict(r) for r in rows]


def record_answer_confirmation(
    response_id: str,
    confirmed_by: int | None,
    level: str | None,
    score: int | None,
    note: str | None,
    question: str,
) -> None:
    """Record an answer confirmation in SQLite. Stores sha256 of question, never raw text."""
    import hashlib
    q_hash = hashlib.sha256(question.encode("utf-8")).hexdigest() if question else None
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO answer_confirmations (
                response_id, confirmed_by, confirmed_at, level, score, note, question_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (response_id, confirmed_by, _utcnow(), level, score, note, q_hash),
        )

