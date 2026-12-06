"""
tests/test_review_routes.py — Comprehensive tests for review routes and permissions.

Test Coverage:
1. Full role matrix (anonymous -> 401, user, reviewer, admin) for all 5 routes.
2. Submit uses server-side data from pending_responses (tampered question in body ignored).
3. Ownership check on submit: user cannot submit another user's pending response; admin can.
4. Confidence level restrictions: no_evidence and verified refused with 400.
5. No cache write after submit or reject.
6. Exactly one cache write after approve.
7. Multi-document item approval refused with 400 and clear error message.
8. Revoke removes entry from cache and marks item revoked in DB.
9. Queue returns pending items with badge diagnostic reasons.
"""

import os
import sys
import tempfile
import uuid
from typing import Dict, List, Any

# Ensure project root is in sys.path and disable background model warming for tests
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["TESTING"] = "1"

_temp_dir = tempfile.mkdtemp()
_temp_db = os.path.join(_temp_dir, "test_review_routes.db")
os.environ["AUDITMIND_DB_PATH"] = _temp_db

from core.db import set_db_path, init_db, create_user, create_session, get_user_by_username, _utcnow
set_db_path(_temp_db)
init_db()

import json
from core.auth import hash_password
from core.review import set_cache_handlers, get_review_item, submit_for_review
import main
from main import app, pending_responses, auth_enforcement
from core.review_routes import (
    submit_review, get_queue, approve_item, reject_item, revoke_item,
    ReviewSubmitRequest, ReviewApproveRequest, ReviewRejectRequest,
)
from starlette.requests import Request
from fastapi import HTTPException
from fastapi.responses import JSONResponse
import re


class TestResponse:
    def __init__(self, status_code: int, content: Any = None, text: str = ""):
        self.status_code = status_code
        self._content = content
        self.text = text or (json.dumps(content) if content is not None else "")

    def json(self):
        if self._content is not None:
            return self._content
        try:
            return json.loads(self.text)
        except Exception:
            return self.text


class DirectClient:
    def __init__(self, app_instance):
        self.app = app_instance

    def request(self, method: str, path: str, json_data: Any = None, cookies: Dict[str, str] = None) -> TestResponse:
        headers = [(b"host", b"testserver")]
        if cookies:
            cookie_header = "; ".join(f"{k}={v}" for k, v in cookies.items())
            headers.append((b"cookie", cookie_header.encode("utf-8")))
        if json_data is not None:
            body_bytes = json.dumps(json_data).encode("utf-8")
            headers.append((b"content-type", b"application/json"))
        else:
            body_bytes = b""

        scope = {
            "type": "http",
            "method": method.upper(),
            "path": path,
            "raw_path": path.encode("utf-8"),
            "query_string": b"",
            "headers": headers,
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 80),
        }

        async def receive():
            return {"type": "http.request", "body": body_bytes, "more_body": False}

        req = Request(scope, receive)

        async def downstream(request: Request):
            m_submit = (path == "/review/submit" and method == "POST")
            m_queue = (path == "/review/queue" and method == "GET")
            m_approve = re.match(r"^/review/(\d+)/approve$", path) and method == "POST"
            m_reject = re.match(r"^/review/(\d+)/reject$", path) and method == "POST"
            m_revoke = re.match(r"^/review/(\d+)/revoke$", path) and method == "POST"

            try:
                if m_submit:
                    payload = ReviewSubmitRequest(**(json_data or {}))
                    res = submit_review(payload, request)
                    return JSONResponse(status_code=200, content=res)
                elif m_queue:
                    res = get_queue(request)
                    return JSONResponse(status_code=200, content=res)
                elif m_approve:
                    item_id = int(re.match(r"^/review/(\d+)/approve$", path).group(1))
                    payload = ReviewApproveRequest(**(json_data or {}))
                    res = approve_item(item_id, payload, request)
                    return JSONResponse(status_code=200, content=res)
                elif m_reject:
                    item_id = int(re.match(r"^/review/(\d+)/reject$", path).group(1))
                    payload = ReviewRejectRequest(**(json_data or {}))
                    res = reject_item(item_id, payload, request)
                    return JSONResponse(status_code=200, content=res)
                elif m_revoke:
                    item_id = int(re.match(r"^/review/(\d+)/revoke$", path).group(1))
                    res = revoke_item(item_id, request)
                    return JSONResponse(status_code=200, content=res)
                else:
                    return JSONResponse(status_code=404, content={"detail": "Not Found"})
            except HTTPException as exc:
                return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

        coro = auth_enforcement(req, downstream)
        try:
            coro.send(None)
            raise RuntimeError("auth_enforcement did not complete immediately")
        except StopIteration as e:
            raw_resp = e.value
            body = getattr(raw_resp, "body", b"")
            text = body.decode("utf-8") if isinstance(body, bytes) else str(body)
            try:
                data = json.loads(text)
            except Exception:
                data = text
            return TestResponse(status_code=raw_resp.status_code, content=data, text=text)

    def get(self, path: str, cookies: Dict[str, str] = None) -> TestResponse:
        return self.request("GET", path, cookies=cookies)

    def post(self, path: str, json: Any = None, cookies: Dict[str, str] = None) -> TestResponse:
        return self.request("POST", path, json_data=json, cookies=cookies)


client = DirectClient(app)

# Stub cache tracking
stub_cache: Dict[str, str] = {}
save_calls: List[Dict[str, Any]] = []
delete_calls: List[Dict[str, Any]] = []


def stub_save(embeddings, query_text, response_text, document_filter=None, top_score=None):
    save_calls.append({
        "query": query_text,
        "response": response_text,
        "document_filter": document_filter,
        "top_score": top_score,
    })
    stub_cache[query_text] = response_text


def stub_delete(embeddings, query_text, document_filter=None):
    delete_calls.append({
        "query": query_text,
        "document_filter": document_filter,
    })
    stub_cache.pop(query_text, None)


# User session tokens
tokens = {
    "admin": "",
    "reviewer": "",
    "user_a": "",
    "user_b": "",
}
user_ids = {
    "admin": 0,
    "reviewer": 0,
    "user_a": 0,
    "user_b": 0,
}


def setup_module():
    """Initialize isolated test database, seed users & sessions, and install cache stubs."""
    temp_dir = tempfile.mkdtemp()
    temp_db = os.path.join(temp_dir, "test_review_routes.db")
    set_db_path(temp_db)
    init_db()

    # Seed test users
    pw_hash = hash_password("test_password_123")
    user_ids["admin"] = create_user("admin_test", pw_hash, "admin")
    user_ids["reviewer"] = create_user("reviewer_test", pw_hash, "reviewer")
    user_ids["user_a"] = create_user("user_a_test", pw_hash, "user")
    user_ids["user_b"] = create_user("user_b_test", pw_hash, "user")

    # Create sessions (token stored as sha256 hash in DB, raw token sent in cookie)
    import hashlib
    for role, uid in user_ids.items():
        raw_tok = f"tok_{role}_{uuid.uuid4().hex}"
        tok_hash = hashlib.sha256(raw_tok.encode("utf-8")).hexdigest()
        expires = "2099-12-31T23:59:59.000Z"
        create_session(tok_hash, uid, expires, "127.0.0.1", "test-client")
        tokens[role] = raw_tok

    # Install cache stub
    set_cache_handlers(save_fn=stub_save, delete_fn=stub_delete)


def reset_test_state():
    """Clear stub cache, logs, and pending_responses between checks."""
    stub_cache.clear()
    save_calls.clear()
    delete_calls.clear()
    pending_responses.clear()


def auth_cookies(role: str) -> Dict[str, str]:
    if role == "anon":
        return {}
    return {"auditmind_session": tokens[role]}


# ── Tests ───────────────────────────────────────────────────────────────────

def check_01_role_matrix_submit():
    reset_test_state()

    # 1. Anonymous -> 401
    resp = client.post("/review/submit", json={"pending_id": "nonexistent"}, cookies=auth_cookies("anon"))
    assert resp.status_code == 401, f"Expected 401, got {resp.status_code}"

    # Setup pending entries for user, reviewer, admin
    for role in ("user_a", "reviewer", "admin"):
        pid = f"pid_{role}"
        pending_responses[pid] = {
            "question": f"Question by {role}",
            "response": f"Answer by {role} [1].",
            "confidence_level": "medium",
            "user_id": user_ids[role],
            "document_filter": "doc1",
        }
        resp = client.post("/review/submit", json={"pending_id": pid}, cookies=auth_cookies(role))
        assert resp.status_code == 200, f"Role {role} submit failed: {resp.text}"
        assert resp.json()["status"] == "submitted"


def check_02_role_matrix_queue():
    reset_test_state()

    # 1. Anonymous -> 401
    resp = client.get("/review/queue", cookies=auth_cookies("anon"))
    assert resp.status_code == 401, f"Expected 401, got {resp.status_code}"

    # 2. Regular user -> 403 (Users must NEVER see any review queue)
    resp = client.get("/review/queue", cookies=auth_cookies("user_a"))
    assert resp.status_code == 403, f"Expected 403 for user, got {resp.status_code}"

    # 3. Reviewer -> 200
    resp = client.get("/review/queue", cookies=auth_cookies("reviewer"))
    assert resp.status_code == 200, f"Expected 200 for reviewer, got {resp.status_code}"
    assert isinstance(resp.json(), list)

    # 4. Admin -> 200
    resp = client.get("/review/queue", cookies=auth_cookies("admin"))
    assert resp.status_code == 200, f"Expected 200 for admin, got {resp.status_code}"
    assert isinstance(resp.json(), list)


def check_03_role_matrix_approve():
    reset_test_state()
    # Create a pending item to test
    item_id = submit_for_review("user_a_test", "Q approve test", "A approve test [1].", confidence_level="medium", doc_ids=["doc1"])

    # 1. Anonymous -> 401
    resp = client.post(f"/review/{item_id}/approve", json={}, cookies=auth_cookies("anon"))
    assert resp.status_code == 401, f"Expected 401, got {resp.status_code}"

    # 2. Regular user -> 403
    resp = client.post(f"/review/{item_id}/approve", json={}, cookies=auth_cookies("user_a"))
    assert resp.status_code == 403, f"Expected 403 for user, got {resp.status_code}"

    # 3. Reviewer -> 200
    resp = client.post(f"/review/{item_id}/approve", json={"note": "Approved by reviewer"}, cookies=auth_cookies("reviewer"))
    assert resp.status_code == 200, f"Expected 200 for reviewer, got {resp.status_code}"
    assert resp.json()["status"] == "approved"

    # Create another item for admin approval
    item2 = submit_for_review("user_a_test", "Q admin approve", "A admin approve [1].", confidence_level="high", doc_ids=["doc1"])
    resp = client.post(f"/review/{item2}/approve", json={}, cookies=auth_cookies("admin"))
    assert resp.status_code == 200, f"Expected 200 for admin, got {resp.status_code}"


def check_04_role_matrix_reject():
    reset_test_state()
    item_id = submit_for_review("user_a_test", "Q reject test", "A reject test.", confidence_level="medium")

    # 1. Anonymous -> 401
    resp = client.post(f"/review/{item_id}/reject", json={"note": "Note is at least 10 chars."}, cookies=auth_cookies("anon"))
    assert resp.status_code == 401, f"Expected 401, got {resp.status_code}"

    # 2. Regular user -> 403
    resp = client.post(f"/review/{item_id}/reject", json={"note": "Note is at least 10 chars."}, cookies=auth_cookies("user_a"))
    assert resp.status_code == 403, f"Expected 403 for user, got {resp.status_code}"

    # 3. Reviewer -> 200
    resp = client.post(f"/review/{item_id}/reject", json={"note": "Unsupported numbers in answer."}, cookies=auth_cookies("reviewer"))
    assert resp.status_code == 200, f"Expected 200 for reviewer, got {resp.status_code}"
    assert resp.json()["status"] == "rejected"

    # Admin reject
    item2 = submit_for_review("user_a_test", "Q admin reject", "A admin reject.", confidence_level="medium")
    resp = client.post(f"/review/{item2}/reject", json={"note": "Off-topic query submitted."}, cookies=auth_cookies("admin"))
    assert resp.status_code == 200, f"Expected 200 for admin, got {resp.status_code}"


def check_05_role_matrix_revoke():
    reset_test_state()
    item_id = submit_for_review("user_a_test", "Q revoke test", "A revoke test [1].", confidence_level="high", doc_ids=["doc1"])
    # Approve first
    client.post(f"/review/{item_id}/approve", json={}, cookies=auth_cookies("reviewer"))

    # 1. Anonymous -> 401
    resp = client.post(f"/review/{item_id}/revoke", cookies=auth_cookies("anon"))
    assert resp.status_code == 401, f"Expected 401, got {resp.status_code}"

    # 2. Regular user -> 403
    resp = client.post(f"/review/{item_id}/revoke", cookies=auth_cookies("user_a"))
    assert resp.status_code == 403, f"Expected 403 for user, got {resp.status_code}"

    # 3. Reviewer -> 403 (Revoke is ADMIN ONLY)
    resp = client.post(f"/review/{item_id}/revoke", cookies=auth_cookies("reviewer"))
    assert resp.status_code == 403, f"Expected 403 for reviewer, got {resp.status_code}"

    # 4. Admin -> 200
    resp = client.post(f"/review/{item_id}/revoke", cookies=auth_cookies("admin"))
    assert resp.status_code == 200, f"Expected 200 for admin, got {resp.status_code}"
    assert resp.json()["status"] == "revoked"


def check_06_submit_uses_server_side_data_tampering_ignored():
    reset_test_state()
    pid = "server_pid_123"
    pending_responses[pid] = {
        "question": "What is the certified EBITDA?",
        "response": "EBITDA was 142 crore [1].",
        "confidence_level": "medium",
        "user_id": user_ids["user_a"],
        "document_filter": "doc_ebitda_report",
    }

    # Attempt to send client-supplied tampered question and answer in body
    tampered_body = {
        "pending_id": pid,
        "question": "TAMPERED HACKED QUESTION",
        "answer": "TAMPERED ANSWER 99999",
        "confidence_level": "high",
    }
    resp = client.post("/review/submit", json=tampered_body, cookies=auth_cookies("user_a"))
    assert resp.status_code == 200
    item_id = resp.json()["item_id"]

    # Verify database has server-side question and answer, NOT the tampered text
    item = get_review_item(item_id)
    assert item["question"] == "What is the certified EBITDA?", f"Question was tampered: {item['question']}"
    assert item["answer"] == "EBITDA was 142 crore [1].", f"Answer was tampered: {item['answer']}"
    assert item["confidence_level"] == "medium"


def check_07_ownership_check():
    reset_test_state()
    pid = "user_a_private_response"
    pending_responses[pid] = {
        "question": "Confidential audit query?",
        "response": "Confidential result.",
        "confidence_level": "medium",
        "user_id": user_ids["user_a"],
    }

    # User B tries to submit User A's response -> 403
    resp_b = client.post("/review/submit", json={"pending_id": pid}, cookies=auth_cookies("user_b"))
    assert resp_b.status_code == 403, f"Expected 403 for non-owner, got {resp_b.status_code}"
    assert "own responses" in resp_b.text

    # Admin CAN submit User A's response -> 200
    resp_admin = client.post("/review/submit", json={"pending_id": pid}, cookies=auth_cookies("admin"))
    assert resp_admin.status_code == 200, f"Admin submission failed: {resp_admin.text}"


def check_08_refuse_no_evidence_and_verified():
    reset_test_state()
    # 1. Refuse no_evidence
    pid_no_ev = "pid_no_evidence"
    pending_responses[pid_no_ev] = {
        "question": "Question without evidence?",
        "response": "I do not have relevant information to answer this.",
        "confidence_level": "no_evidence",
        "user_id": user_ids["user_a"],
    }
    resp_no_ev = client.post("/review/submit", json={"pending_id": pid_no_ev}, cookies=auth_cookies("user_a"))
    assert resp_no_ev.status_code == 400
    assert "no_evidence" in resp_no_ev.text

    # 2. Refuse verified
    pid_ver = "pid_verified"
    pending_responses[pid_ver] = {
        "question": "Already verified question?",
        "response": "Verified answer.",
        "confidence_level": "verified",
        "user_id": user_ids["user_a"],
    }
    resp_ver = client.post("/review/submit", json={"pending_id": pid_ver}, cookies=auth_cookies("user_a"))
    assert resp_ver.status_code == 400
    assert "verified" in resp_ver.text


def check_09_no_cache_write_after_submit_or_reject():
    reset_test_state()
    pid = "pid_cache_test"
    pending_responses[pid] = {
        "question": "What is the net asset value?",
        "response": "NAV is 52.4 [1].",
        "confidence_level": "medium",
        "user_id": user_ids["user_a"],
    }

    # Submit
    resp_sub = client.post("/review/submit", json={"pending_id": pid}, cookies=auth_cookies("user_a"))
    assert resp_sub.status_code == 200
    item_id = resp_sub.json()["item_id"]

    # Verify zero cache writes after submit
    assert len(save_calls) == 0, f"Expected 0 cache writes after submit, got {len(save_calls)}"
    assert len(stub_cache) == 0

    # Reject
    resp_rej = client.post(
        f"/review/{item_id}/reject",
        json={"note": "Rejected because figures require re-audit."},
        cookies=auth_cookies("reviewer"),
    )
    assert resp_rej.status_code == 200

    # Verify zero cache writes after reject
    assert len(save_calls) == 0, f"Expected 0 cache writes after reject, got {len(save_calls)}"
    assert len(stub_cache) == 0


def check_10_one_cache_write_after_approve():
    reset_test_state()
    pid = "pid_approve_cache"
    pending_responses[pid] = {
        "question": "What was the final dividend per share?",
        "response": "Final dividend recommended was 3.50 per share [1].",
        "confidence_level": "high",
        "user_id": user_ids["user_a"],
        "document_filter": "doc_dividend_2026",
    }
    resp_sub = client.post("/review/submit", json={"pending_id": pid}, cookies=auth_cookies("user_a"))
    assert resp_sub.status_code == 200
    item_id = resp_sub.json()["item_id"]

    # Approve
    resp_app = client.post(f"/review/{item_id}/approve", json={}, cookies=auth_cookies("reviewer"))
    assert resp_app.status_code == 200

    # Exactly one cache write
    assert len(save_calls) == 1, f"Expected exactly 1 save call, got {len(save_calls)}"
    assert "What was the final dividend per share?" in stub_cache
    assert stub_cache["What was the final dividend per share?"] == "Final dividend recommended was 3.50 per share [1]."
    assert save_calls[0]["document_filter"] == "doc_dividend_2026"


def check_11_multi_document_item_approval_refused():
    reset_test_state()
    # Create item spanning multiple documents
    multi_doc_id = submit_for_review(
        user="user_a_test",
        question="Compare revenue across 2024 and 2025?",
        answer="2024 revenue was 711 crore [1], 2025 revenue was 842 crore [2].",
        confidence_level="medium",
        doc_ids=["doc_report_2024", "doc_report_2025"],
    )

    # Reviewer attempts approval -> must be refused with 400 and clear error message
    resp = client.post(f"/review/{multi_doc_id}/approve", json={}, cookies=auth_cookies("reviewer"))
    assert resp.status_code == 400, f"Expected 400 for multi-doc approval, got {resp.status_code}"
    err_msg = resp.json().get("detail", "")
    assert "multiple documents" in err_msg.lower() or "spans multiple" in err_msg.lower(), f"Unexpected error detail: {err_msg}"
    assert "2 documents" in err_msg

    # Cache must NOT have been written
    assert len(save_calls) == 0, "Multi-doc approval must not write to cache"
    assert len(stub_cache) == 0


def check_12_revoke_removes_entry():
    reset_test_state()
    pid = "pid_revoke_test"
    pending_responses[pid] = {
        "question": "What is the statutory auditor name?",
        "response": "Sharma Associates [1].",
        "confidence_level": "high",
        "user_id": user_ids["user_a"],
        "document_filter": "doc_statutory",
    }
    resp_sub = client.post("/review/submit", json={"pending_id": pid}, cookies=auth_cookies("user_a"))
    item_id = resp_sub.json()["item_id"]

    # Approve
    client.post(f"/review/{item_id}/approve", json={}, cookies=auth_cookies("reviewer"))
    assert "What is the statutory auditor name?" in stub_cache

    # Admin revokes
    resp_rev = client.post(f"/review/{item_id}/revoke", cookies=auth_cookies("admin"))
    assert resp_rev.status_code == 200
    assert resp_rev.json()["status"] == "revoked"

    # Verify evicted from stub cache
    assert "What is the statutory auditor name?" not in stub_cache
    assert len(delete_calls) == 1
    assert delete_calls[0]["query"] == "What is the statutory auditor name?"
    assert delete_calls[0]["document_filter"] == "doc_statutory"


def check_13_queue_returns_badge_reasons():
    reset_test_state()
    # Submit an item with citation marker [1]
    item_id = submit_for_review(
        user="user_a_test",
        question="What was net profit?",
        answer="Net profit was 96 crore [1].",
        citations={"1": {"text": "Net profit was 96 crore."}},
        confidence_level="high",
        doc_ids=["doc_profit"],
    )

    resp = client.get("/review/queue", cookies=auth_cookies("reviewer"))
    assert resp.status_code == 200
    items = resp.json()
    assert len(items) >= 1

    target = [it for it in items if it["id"] == item_id][0]
    assert "reasons" in target, "Queue item must contain diagnostic badge reasons"
    assert isinstance(target["reasons"], list)


CHECKS = [
    (1, "Role matrix: POST /review/submit", check_01_role_matrix_submit),
    (2, "Role matrix: GET /review/queue", check_02_role_matrix_queue),
    (3, "Role matrix: POST /review/{id}/approve", check_03_role_matrix_approve),
    (4, "Role matrix: POST /review/{id}/reject", check_04_role_matrix_reject),
    (5, "Role matrix: POST /review/{id}/revoke", check_05_role_matrix_revoke),
    (6, "Submit uses server-side data (tampered question ignored)", check_06_submit_uses_server_side_data_tampering_ignored),
    (7, "Ownership check: user cannot submit another user's response; admin can", check_07_ownership_check),
    (8, "Confidence level restrictions: refuse no_evidence and verified", check_08_refuse_no_evidence_and_verified),
    (9, "No cache write after submit or reject", check_09_no_cache_write_after_submit_or_reject),
    (10, "One cache write after approve", check_10_one_cache_write_after_approve),
    (11, "Multi-document item approval refused with clear error", check_11_multi_document_item_approval_refused),
    (12, "Revoke removes entry from cache and marks item revoked", check_12_revoke_removes_entry),
    (13, "Queue returns badge diagnostic reasons", check_13_queue_returns_badge_reasons),
]


def main():
    setup_module()
    passed = 0
    failed = 0

    print("=" * 70, flush=True)
    print(f"AuditMind Review Routes & Permissions Test Suite ({len(CHECKS)} Checks)", flush=True)
    print("=" * 70, flush=True)

    for num, name, fn in CHECKS:
        try:
            fn()
            print(f"PASS - Check {num:02d}: {name}", flush=True)
            passed += 1
        except Exception as exc:
            print(f"FAIL - Check {num:02d}: {name}", flush=True)
            print(f"       Error: {type(exc).__name__}: {exc}", flush=True)
            import traceback
            traceback.print_exc()
            failed += 1

    print("=" * 70, flush=True)
    print(f"Summary: {passed} passed, {failed} failed out of {len(CHECKS)} checks.", flush=True)
    print("=" * 70, flush=True)

    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
