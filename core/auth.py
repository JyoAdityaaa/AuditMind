"""
core/auth.py — Authentication helpers for AuditMind.

Provides:
  - scrypt password hashing / verification (stdlib only)
  - server-side session creation and lookup (token stored as sha256 hash)
  - in-process login throttle (5 failures per (username, ip) in 15 min → 429)
  - bootstrap admin creation from env on first startup
  - dummy-hash timing equalisation for unknown usernames
  - activity logging wrappers (never log passwords or question text)
"""

import os
import hashlib
import hmac
import secrets
import logging
from collections import defaultdict
from datetime import datetime, timezone, timedelta

from core.db import (
    get_user_by_username, get_user_by_id, create_user,
    update_user_password, update_user_last_login,
    create_session as db_create_session,
    get_session as db_get_session,
    delete_session as db_delete_session,
    delete_sessions_for_user,
    delete_expired_sessions,
    users_table_empty,
    log_activity,
)

logger = logging.getLogger("AuditMind_Auth")

# ── Constants ─────────────────────────────────────────────────────────────────
_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_SALT_BYTES = 16

_THROTTLE_MAX_FAILURES = 5
_THROTTLE_WINDOW_SECS  = 15 * 60   # 15 minutes

# In-memory throttle state: (username_lower, ip) → list of failure timestamps
_throttle_failures: dict[tuple, list] = defaultdict(list)

# A dummy hash stored once at module import time for timing equalisation
# (we call verify on this for unknown usernames so the response time is the same)
_DUMMY_HASH: str = ""


def _make_dummy_hash() -> None:
    global _DUMMY_HASH
    _DUMMY_HASH = hash_password("__dummy_password_AuditMind__")


# ── Password hashing ─────────────────────────────────────────────────────────

def hash_password(password: str) -> str:
    """Return a portable string of the form  scrypt$N$r$p$<salt_b64>$<hash_b64>."""
    salt = secrets.token_bytes(_SALT_BYTES)
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    import base64
    salt_b64 = base64.b64encode(salt).decode()
    hash_b64  = base64.b64encode(dk).decode()
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt_b64}${hash_b64}"


def verify_password(stored_hash: str, provided_password: str) -> bool:
    """Constant-time comparison against stored scrypt hash."""
    import base64
    try:
        parts = stored_hash.split("$")
        if len(parts) != 6 or parts[0] != "scrypt":
            return False
        _, n, r, p, salt_b64, hash_b64 = parts
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(hash_b64)
        actual = hashlib.scrypt(
            provided_password.encode("utf-8"),
            salt=salt,
            n=int(n), r=int(r), p=int(p),
            dklen=len(expected),
        )
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


# ── Session TTL ───────────────────────────────────────────────────────────────

def get_session_ttl_hours() -> int:
    try:
        return max(1, int(os.getenv("SESSION_TTL_HOURS", "12")))
    except ValueError:
        return 12


def _session_expires_at() -> str:
    exp = datetime.now(timezone.utc) + timedelta(hours=get_session_ttl_hours())
    return exp.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _now_utc_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


# ── Token helpers ─────────────────────────────────────────────────────────────

def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


# ── Throttle ──────────────────────────────────────────────────────────────────

def _prune_failures(key: tuple) -> None:
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=_THROTTLE_WINDOW_SECS)
    _throttle_failures[key] = [
        ts for ts in _throttle_failures[key]
        if ts > cutoff
    ]


def check_throttle(username: str, ip: str) -> bool:
    """Return True if the account+ip is currently throttled (too many failures)."""
    key = (username.lower(), ip)
    _prune_failures(key)
    return len(_throttle_failures[key]) >= _THROTTLE_MAX_FAILURES


def record_failure(username: str, ip: str) -> None:
    key = (username.lower(), ip)
    _throttle_failures[key].append(datetime.now(timezone.utc))


def clear_failures(username: str, ip: str) -> None:
    key = (username.lower(), ip)
    _throttle_failures.pop(key, None)


# ── Login ─────────────────────────────────────────────────────────────────────

def authenticate_user(username: str, password: str, ip: str):
    """
    Validate credentials.

    Returns (user_row, error_str, http_status).
    error_str is None on success.
    Never reveals whether username exists (always returns the same generic error).
    """
    # Throttle check
    if check_throttle(username, ip):
        return None, "Too many failed login attempts. Please wait 15 minutes.", 429

    user = get_user_by_username(username)

    if user is None:
        # Equalise timing: hash anyway so attacker cannot time username existence
        verify_password(_DUMMY_HASH, password)
        record_failure(username, ip)
        return None, "Invalid username or password.", 401

    if not verify_password(user["password_hash"], password):
        record_failure(username, ip)
        return None, "Invalid username or password.", 401

    if not user["is_active"]:
        return None, "Account is disabled. Contact an administrator.", 403

    clear_failures(username, ip)
    update_user_last_login(user["id"])
    return user, None, 200


# ── Session CRUD ──────────────────────────────────────────────────────────────

def create_session(user_id: int, ip: str | None, user_agent: str | None) -> str:
    """Generate a new session token, store its hash, and return the raw token."""
    delete_expired_sessions()
    token = secrets.token_urlsafe(32)
    token_hash = _hash_token(token)
    expires_at = _session_expires_at()
    db_create_session(token_hash, user_id, expires_at, ip, user_agent)
    return token


def get_user_from_token(token: str):
    """
    Look up a session by its raw token value.
    Returns the joined session+user row, or None if missing / expired / inactive.
    """
    token_hash = _hash_token(token)
    row = db_get_session(token_hash)
    if row is None:
        return None
    # Check expiry
    now = _now_utc_str()
    if row["expires_at"] < now:
        db_delete_session(token_hash)
        return None
    # Check user is still active
    if not row["is_active"]:
        return None
    return row


def logout_session(token: str) -> None:
    db_delete_session(_hash_token(token))


def invalidate_other_sessions(user_id: int, current_token: str) -> None:
    delete_sessions_for_user(user_id, exclude_token_hash=_hash_token(current_token))


# ── Bootstrap admin ───────────────────────────────────────────────────────────

def bootstrap_admin() -> None:
    """
    If the users table is empty, create an admin from ADMIN_USERNAME / ADMIN_PASSWORD env vars.
    Called once at startup from main.py lifespan.
    """
    if not users_table_empty():
        return

    admin_username = os.getenv("ADMIN_USERNAME", "").strip()
    admin_password = os.getenv("ADMIN_PASSWORD", "").strip()

    if not admin_username or not admin_password:
        logger.warning(
            "No users exist and ADMIN_USERNAME/ADMIN_PASSWORD are not set. "
            "Set these env vars and restart to create the first admin account."
        )
        return

    if len(admin_password) < 10:
        logger.warning(
            "ADMIN_PASSWORD must be at least 10 characters. Bootstrap skipped."
        )
        return

    hashed = hash_password(admin_password)
    uid = create_user(admin_username, hashed, "admin")
    log_activity("bootstrap_admin", uid, admin_username, "First admin created at startup", None)
    logger.info("Bootstrap admin '%s' created (id=%d).", admin_username, uid)


# ── API key (service principal) ───────────────────────────────────────────────

def check_api_key(provided: str | None) -> bool:
    """
    Constant-time compare provided key against API_KEY env var.
    Returns True iff API_KEY is set and provided value matches.
    """
    api_key = os.getenv("API_KEY", "")
    if not api_key:
        return False
    if not provided:
        return False
    return hmac.compare_digest(api_key.encode(), provided.encode())


# ── Module init ───────────────────────────────────────────────────────────────
_make_dummy_hash()

