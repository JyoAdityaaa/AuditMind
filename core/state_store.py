"""
core/state_store.py — SQLite-backed state store for AuditMind.

Replaces the in-memory dicts in main.py so that all Gunicorn workers share
the same state via the existing SQLite database.

Tables (created by core/db.py init_db()):
  pending_responses — short-lived entries awaiting cache confirmation (TTL 6 h)
  chat_history      — per-user, per-session Q&A history (up to 200 entries)

Design:
  - Every write is wrapped in try/except; failures are logged, never re-raised
    to callers (chat requests must never crash because of storage errors).
  - purge_expired() removes stale pending rows; called at startup and at most
    once every 10 minutes during normal request handling (via maybe_purge()).
  - The 'embeddings' key inside a pending entry holds a live Python model object
    and cannot be serialised to JSON.  It is stripped on write and re-injected
    from get_embedding_model() on read, so callers receive a fully usable dict.
"""

import json
import logging
import time
from typing import Any, Dict, List, Optional

from core.db import get_conn

logger = logging.getLogger("AuditMind_StateStore")

# ── Purge throttle ────────────────────────────────────────────────────────────
_LAST_PURGE_TS: float = 0.0
_PURGE_INTERVAL: int = 600          # 10 minutes
_PENDING_TTL: int = 21600           # 6 hours  (matches original in-memory logic)
_HISTORY_KEEP: int = 200            # entries per user/session


def _json_default(obj: Any) -> Any:
    """Handle non-serialisable objects (numpy arrays/scalars, datetimes, etc.)."""
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return str(obj)


# ── Pending responses ─────────────────────────────────────────────────────────

def save_pending(
    id: str,
    user_id: int,
    payload: Dict[str, Any],
    ttl_seconds: int = _PENDING_TTL,
) -> None:
    """Persist a pending response entry.  The 'embeddings' key is excluded
    because it holds a live Python object that cannot be JSON-serialised."""
    now = time.time()
    expires_at = now + ttl_seconds
    # Strip the non-serialisable embeddings model object
    safe_payload = {k: v for k, v in payload.items() if k != "embeddings"}
    try:
        payload_json = json.dumps(safe_payload, default=_json_default)
    except (TypeError, ValueError) as exc:
        logger.warning("state_store.save_pending: JSON serialisation failed for id=%s: %s", id, exc)
        return
    try:
        with get_conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO pending_responses
                    (id, user_id, payload_json, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (id, user_id, payload_json, now, expires_at),
            )
    except Exception as exc:
        logger.warning("state_store.save_pending: DB write failed for id=%s: %s", id, exc)


def get_pending(id: str) -> Optional[Dict[str, Any]]:
    """Return the pending entry for *id*, or None if not found / already expired.
    Re-injects the embedding model so callers can use the entry transparently."""
    try:
        with get_conn() as conn:
            row = conn.execute(
                "SELECT payload_json, expires_at FROM pending_responses WHERE id = ?",
                (id,),
            ).fetchone()
    except Exception as exc:
        logger.warning("state_store.get_pending: DB read failed for id=%s: %s", id, exc)
        return None

    if row is None:
        return None
    if row["expires_at"] < time.time():
        # Lazily delete the expired row
        delete_pending(id)
        return None

    try:
        entry = json.loads(row["payload_json"])
    except (TypeError, ValueError) as exc:
        logger.warning("state_store.get_pending: JSON parse failed for id=%s: %s", id, exc)
        return None

    # Re-inject the embedding model so confirm_cache() can call save_to_cache()
    try:
        from core.search import get_embedding_model
        entry["embeddings"] = get_embedding_model()
    except Exception as exc:
        logger.warning("state_store.get_pending: could not inject embedding model: %s", exc)

    return entry


def delete_pending(id: str) -> None:
    """Remove a single pending entry (after confirmation or submission)."""
    try:
        with get_conn() as conn:
            conn.execute("DELETE FROM pending_responses WHERE id = ?", (id,))
    except Exception as exc:
        logger.warning("state_store.delete_pending: DB delete failed for id=%s: %s", id, exc)


def clear_all_pending() -> None:
    """Delete all pending entries from the database (useful in test teardown)."""
    try:
        with get_conn() as conn:
            conn.execute("DELETE FROM pending_responses")
    except Exception as exc:
        logger.warning("state_store.clear_all_pending: failed: %s", exc)


def purge_expired() -> None:
    """Delete all expired pending entries.  Safe to call from multiple workers
    concurrently — SQLite WAL mode and busy_timeout handle contention."""
    global _LAST_PURGE_TS
    now = time.time()
    try:
        with get_conn() as conn:
            deleted = conn.execute(
                "DELETE FROM pending_responses WHERE expires_at < ?", (now,)
            ).rowcount
        if deleted:
            logger.info("state_store.purge_expired: removed %d expired pending entries", deleted)
    except Exception as exc:
        logger.warning("state_store.purge_expired: failed to purge pending: %s", exc)

    # Also trim very old chat_history rows (> 90 days) to prevent unbounded growth
    cutoff = now - 90 * 86400
    try:
        with get_conn() as conn:
            conn.execute("DELETE FROM chat_history WHERE created_at < ?", (cutoff,))
    except Exception as exc:
        logger.warning("state_store.purge_expired: failed to trim old chat_history: %s", exc)

    _LAST_PURGE_TS = now


def maybe_purge() -> None:
    """Call purge_expired() at most once every 10 minutes."""
    global _LAST_PURGE_TS
    if time.time() - _LAST_PURGE_TS >= _PURGE_INTERVAL:
        purge_expired()


# ── Chat history ──────────────────────────────────────────────────────────────

def append_history(
    user_id: int,
    session_key: str,
    entry: Dict[str, Any],
) -> None:
    """Append one Q&A entry to chat_history and trim to keep_last rows."""
    now = time.time()
    try:
        entry_json = json.dumps(entry)
    except (TypeError, ValueError) as exc:
        logger.warning("state_store.append_history: JSON serialisation failed for user=%s: %s", user_id, exc)
        return
    try:
        with get_conn() as conn:
            conn.execute(
                """
                INSERT INTO chat_history (user_id, session_key, entry_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (user_id, session_key, entry_json, now),
            )
    except Exception as exc:
        logger.warning("state_store.append_history: DB insert failed for user=%s: %s", user_id, exc)
        return
    # Trim inline after insert to bound table size
    trim_history(user_id, session_key, keep_last=_HISTORY_KEEP)


def get_history(
    user_id: int,
    session_key: str = "default",
    limit: int = _HISTORY_KEEP,
) -> List[Dict[str, Any]]:
    """Return the most recent *limit* history entries in insertion order."""
    try:
        with get_conn() as conn:
            rows = conn.execute(
                """
                SELECT entry_json FROM (
                    SELECT id, entry_json
                    FROM chat_history
                    WHERE user_id = ? AND session_key = ?
                    ORDER BY id DESC
                    LIMIT ?
                ) ORDER BY id ASC
                """,
                (user_id, session_key, limit),
            ).fetchall()
    except Exception as exc:
        logger.warning("state_store.get_history: DB read failed for user=%s: %s", user_id, exc)
        return []

    result = []
    for row in rows:
        try:
            result.append(json.loads(row["entry_json"]))
        except (TypeError, ValueError) as exc:
            logger.warning("state_store.get_history: JSON parse error: %s", exc)
    return result


def trim_history(
    user_id: int,
    session_key: str = "default",
    keep_last: int = _HISTORY_KEEP,
) -> None:
    """Delete rows beyond the keep_last count for the given user/session."""
    try:
        with get_conn() as conn:
            conn.execute(
                """
                DELETE FROM chat_history
                WHERE user_id = ? AND session_key = ?
                  AND id NOT IN (
                      SELECT id FROM chat_history
                      WHERE user_id = ? AND session_key = ?
                      ORDER BY id DESC
                      LIMIT ?
                  )
                """,
                (user_id, session_key, user_id, session_key, keep_last),
            )
    except Exception as exc:
        logger.warning("state_store.trim_history: DB trim failed for user=%s: %s", user_id, exc)


def clear_all_history() -> None:
    """Delete every chat_history row (called when all documents are deleted)."""
    try:
        with get_conn() as conn:
            conn.execute("DELETE FROM chat_history")
        logger.info("state_store.clear_all_history: chat_history cleared")
    except Exception as exc:
        logger.warning("state_store.clear_all_history: failed: %s", exc)
