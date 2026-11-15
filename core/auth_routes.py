"""
core/auth_routes.py — Authentication and admin API router.

Mounts under prefix /api (registered in main.py with app.include_router).

Public endpoints (no auth required — allowed in middleware whitelist):
  POST /api/auth/login

Authenticated endpoints (any role):
  POST /api/auth/logout
  GET  /api/auth/me
  POST /api/auth/change-password

Admin-only endpoints:
  GET   /api/admin/users
  POST  /api/admin/users
  PATCH /api/admin/users/{id}
  GET   /api/admin/activity

Page routes (HTML delivery):
  GET /login   → static/login.html
  GET /admin   → static/admin.html
"""

import os
import logging
from fastapi import APIRouter, Request, Response, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from typing import Optional

from core.db import (
    list_users, create_user, get_user_by_id,
    update_user_password, set_user_active, set_user_role,
    count_active_admins, get_recent_activity, log_activity,
)
from core.auth import (
    authenticate_user, create_session, logout_session,
    hash_password, verify_password, invalidate_other_sessions,
    get_user_from_token,
)

logger = logging.getLogger("AuditMind_AuthRoutes")
router = APIRouter(prefix="/api")

_COOKIE_NAME   = "auditmind_session"
_STATIC_DIR    = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")


def _cookie_secure() -> bool:
    return os.getenv("COOKIE_SECURE", "false").lower() == "true"


def _set_session_cookie(response: Response, token: str) -> None:
    from core.auth import get_session_ttl_hours
    max_age = get_session_ttl_hours() * 3600
    response.set_cookie(
        key=_COOKIE_NAME,
        value=token,
        max_age=max_age,
        httponly=True,
        samesite="lax",
        secure=_cookie_secure(),
        path="/",
    )


def _clear_session_cookie(response: Response) -> None:
    response.delete_cookie(key=_COOKIE_NAME, path="/", samesite="lax")


def _get_ip(request: Request) -> str:
    xff = request.headers.get("X-Forwarded-For")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _require_auth(request: Request, min_role: str | None = None):
    """
    Read the current user from request.state (set by middleware).
    Raises 401 if not authenticated, 403 if role is insufficient.
    Returns the user row dict.
    """
    user = getattr(request.state, "user", None)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    if min_role == "admin" and user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin access required.")
    if min_role == "reviewer" and user["role"] not in ("admin", "reviewer"):
        raise HTTPException(status_code=403, detail="Reviewer or admin access required.")
    return user


# ── Page routes ───────────────────────────────────────────────────────────────

@router.get("/login", include_in_schema=False)
async def serve_login():
    return FileResponse(os.path.join(_STATIC_DIR, "login.html"))


@router.get("/admin", include_in_schema=False)
async def serve_admin(request: Request):
    _require_auth(request, min_role="admin")
    return FileResponse(os.path.join(_STATIC_DIR, "admin.html"))


# ── Auth endpoints ────────────────────────────────────────────────────────────

class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=150)
    password: str = Field(..., min_length=1, max_length=256)


@router.post("/auth/login")
async def login(payload: LoginRequest, request: Request):
    ip = _get_ip(request)
    user_agent = request.headers.get("User-Agent", "")

    user, error_msg, status_code = authenticate_user(
        payload.username, payload.password, ip
    )

    if error_msg:
        log_activity("login_failed", None, payload.username, error_msg, ip)
        raise HTTPException(status_code=status_code, detail=error_msg)

    token = create_session(user["id"], ip, user_agent)
    log_activity("login", user["id"], user["username"], None, ip)

    response = JSONResponse(content={
        "username": user["username"],
        "role":     user["role"],
    })
    _set_session_cookie(response, token)
    return response


@router.post("/auth/logout")
async def logout(request: Request, response: Response):
    token = request.cookies.get(_COOKIE_NAME)
    user  = getattr(request.state, "user", None)

    user_id = None
    username = None

    if user:
        user_id = user.get("user_id") or user.get("id")
        username = user.get("username")
    elif token:
        try:
            from core.auth import _hash_token
            from core.db import get_session as db_get_session
            token_hash = _hash_token(token)
            row = db_get_session(token_hash)
            if row:
                user_id = row["user_id"]
                username = row["username"]
        except Exception:
            pass

    if token:
        try:
            logout_session(token)
        except Exception:
            pass

    if user_id or username:
        try:
            log_activity("logout", user_id, username, None, _get_ip(request))
        except Exception:
            pass

    resp = JSONResponse(content={"ok": True, "status": "logged_out"})
    _clear_session_cookie(resp)
    return resp


@router.get("/auth/me")
async def me(request: Request):
    user = _require_auth(request)
    return {"username": user["username"], "role": user["role"], "user_id": user["user_id"]}


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=256)
    new_password:     str = Field(..., min_length=10, max_length=256)


@router.post("/auth/change-password")
async def change_password(payload: ChangePasswordRequest, request: Request):
    user = _require_auth(request)
    full_user = get_user_by_id(user["user_id"])
    if not verify_password(full_user["password_hash"], payload.current_password):
        raise HTTPException(status_code=400, detail="Current password is incorrect.")
    new_hash = hash_password(payload.new_password)
    update_user_password(user["user_id"], new_hash)
    # Invalidate all other sessions (keep the current one)
    current_token = request.cookies.get(_COOKIE_NAME, "")
    if current_token:
        try:
            invalidate_other_sessions(user["user_id"], current_token)
        except Exception:
            pass
    log_activity("password_change", user["user_id"], user["username"], "user changed password", _get_ip(request))
    return {"status": "password_changed"}


# ── Admin endpoints ───────────────────────────────────────────────────────────

@router.get("/admin/users")
async def admin_list_users(request: Request):
    _require_auth(request, min_role="admin")
    return list_users()


class CreateUserRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=150)
    password: str = Field(..., min_length=10, max_length=256)
    role:     str = Field(..., pattern="^(admin|reviewer|user)$")


@router.post("/admin/users", status_code=201)
async def admin_create_user(payload: CreateUserRequest, request: Request):
    admin = _require_auth(request, min_role="admin")
    # Check username uniqueness (DB enforces it, but give a friendly error)
    from core.db import get_user_by_username
    if get_user_by_username(payload.username):
        raise HTTPException(status_code=409, detail="Username already exists.")
    pw_hash = hash_password(payload.password)
    new_id  = create_user(payload.username, pw_hash, payload.role)
    log_activity(
        "user_create", admin["user_id"], admin["username"],
        f"created user '{payload.username}' role={payload.role}", _get_ip(request)
    )
    return {"id": new_id, "username": payload.username, "role": payload.role}


class PatchUserRequest(BaseModel):
    role:         Optional[str] = Field(None, pattern="^(admin|reviewer|user)$")
    is_active:    Optional[bool] = None
    new_password: Optional[str] = Field(None, min_length=10, max_length=256)


@router.patch("/admin/users/{user_id}")
async def admin_patch_user(user_id: int, payload: PatchUserRequest, request: Request):
    admin = _require_auth(request, min_role="admin")

    target = get_user_by_id(user_id)
    if target is None:
        raise HTTPException(status_code=404, detail="User not found.")

    changes = []

    # Last-admin protection
    if payload.role is not None and payload.role != "admin" and target["role"] == "admin":
        if count_active_admins() <= 1:
            raise HTTPException(
                status_code=403,
                detail="Cannot demote the last active admin."
            )
        set_user_role(user_id, payload.role)
        changes.append(f"role={payload.role}")
        log_activity("role_change", admin["user_id"], admin["username"], f"demoted user_id={user_id} to {payload.role}", _get_ip(request))

    if payload.is_active is not None and not payload.is_active:
        if target["role"] == "admin" and count_active_admins() <= 1:
            raise HTTPException(
                status_code=403,
                detail="Cannot deactivate the last active admin."
            )
        set_user_active(user_id, False)
        changes.append("is_active=0")
        log_activity("deactivate", admin["user_id"], admin["username"], f"deactivated user_id={user_id}", _get_ip(request))
    elif payload.is_active is True:
        set_user_active(user_id, True)
        changes.append("is_active=1")
        log_activity("activate", admin["user_id"], admin["username"], f"activated user_id={user_id}", _get_ip(request))

    if payload.role == "admin" and target["role"] != "admin":
        set_user_role(user_id, "admin")
        changes.append("role=admin")
        log_activity("role_change", admin["user_id"], admin["username"], f"promoted user_id={user_id} to admin", _get_ip(request))

    if payload.new_password:
        new_hash = hash_password(payload.new_password)
        update_user_password(user_id, new_hash)
        # Invalidate all sessions for the target user
        from core.db import delete_sessions_for_user
        delete_sessions_for_user(user_id)
        changes.append("password_reset")
        log_activity("password_change", admin["user_id"], admin["username"], f"admin reset password for user_id={user_id}", _get_ip(request))

    detail = "; ".join(changes) if changes else "no_changes"
    log_activity(
        "admin_patch_user", admin["user_id"], admin["username"],
        f"patched user_id={user_id}: {detail}", _get_ip(request)
    )
    return {"status": "updated", "user_id": user_id, "changes": changes}


@router.get("/admin/activity")
async def admin_activity(request: Request, limit: int = 100):
    _require_auth(request, min_role="admin")
    limit = max(1, min(limit, 500))
    return get_recent_activity(limit)

