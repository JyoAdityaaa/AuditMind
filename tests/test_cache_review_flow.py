"""
tests/test_cache_review_flow.py — Multi-worker state loss verification.

Simulates two separate Gunicorn workers (worker1 and worker2) using two
independent DirectClient instances connected to the same SQLite database.

Covers:
  1. worker1 handles /ask -> creates pending response_id in SQLite.
  2. worker2 handles /cache/confirm using that response_id -> succeeds.
  3. worker1 handles /ask -> creates a new pending response_id.
  4. worker2 handles /review/submit using that response_id -> succeeds.
"""

import hashlib
import json
import os
import sys
import tempfile
from typing import Dict, Any
from unittest.mock import MagicMock, patch

import pytest
from starlette.requests import Request
from starlette.responses import JSONResponse
from fastapi import HTTPException

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["TESTING"] = "1"

import core.db as db_mod
from core.auth import hash_password
from core.db import init_db, set_db_path, create_user, create_session
from core.review_routes import submit_review, ReviewSubmitRequest
import main
from main import app, auth_enforcement, QueryRequest, CacheConfirmRequest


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
    """
    In-process request dispatcher simulating an independent server worker.
    Executes route logic and middleware without triggering Windows loopback sockets.
    """
    def __init__(self, app_instance, worker_id: str = "worker"):
        self.app = app_instance
        self.worker_id = worker_id

    def post(self, path: str, json: Any = None, cookies: Dict[str, str] = None) -> TestResponse:
        headers = [(b"host", b"testserver")]
        if cookies:
            cookie_header = "; ".join(f"{k}={v}" for k, v in cookies.items())
            headers.append((b"cookie", cookie_header.encode("utf-8")))
        if json is not None:
            body_bytes = (main.json.dumps(json) if hasattr(main, "json") else str(json)).encode("utf-8")
            headers.append((b"content-type", b"application/json"))
        else:
            body_bytes = b""

        scope = {
            "type": "http",
            "method": "POST",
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
            try:
                if path == "/ask":
                    payload = QueryRequest(**(json or {}))
                    res = main.ask_question(payload, request)
                    return JSONResponse(status_code=200, content=res.model_dump() if hasattr(res, "model_dump") else res.dict())
                elif path == "/cache/confirm":
                    payload = CacheConfirmRequest(**(json or {}))
                    res = main.confirm_cache(payload, request)
                    return JSONResponse(status_code=200, content=res)
                elif path == "/review/submit":
                    payload = ReviewSubmitRequest(**(json or {}))
                    res = submit_review(payload, request)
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
                data = main.json.loads(text) if hasattr(main, "json") else text
            except Exception:
                data = text
            return TestResponse(status_code=raw_resp.status_code, content=data, text=text)


@pytest.fixture
def multi_worker_env(tmp_path, monkeypatch):
    """Set up an isolated SQLite database and return two DirectClient workers and auth cookies."""
    db_file = str(tmp_path / "shared_multi_worker.db")
    db_mod.set_db_path(db_file)
    db_mod.init_db()

    # Create a reviewer user so all endpoints (/ask, /cache/confirm, /review/submit) are authorized
    pw = hash_password("MultiWorkerSecret123")
    user_id = create_user("reviewer_mw", pw, "reviewer")

    raw_token = "mw_session_token_xyz"
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    create_session(token_hash, user_id, "2099-12-31T23:59:59.000Z", "127.0.0.1", "test-agent")

    cookies = {"auditmind_session": raw_token}

    # Stub embedding model and cache functions
    dummy_embeddings = MagicMock()
    monkeypatch.setattr("core.search.get_embedding_model", lambda: dummy_embeddings, raising=False)
    monkeypatch.setattr("main.get_embedding_model", lambda: dummy_embeddings, raising=False)
    monkeypatch.setattr("main.check_cache", lambda *args, **kwargs: (None, 0.0), raising=False)
    monkeypatch.setattr("main.save_to_cache", lambda *args, **kwargs: None, raising=False)

    # Stub the LangGraph agent pipeline
    mock_chunk_point = MagicMock()
    mock_chunk_point.payload = {
        "chunk_id": "chunk-mw-001",
        "doc_name": "AnnualReport_2026.pdf",
        "entity_name": "TestCorp Ltd",
        "fiscal_year": "2025-26",
        "source_file": "AnnualReport_2026.pdf",
        "page": 5,
        "text": "Total revenue for the year stood at 842 crore.",
        "bbox": [50, 50, 200, 200],
    }

    mock_state = {
        "response": "Total revenue for the year was 842 crore [1].",
        "logs": ["Retrieved financial schedule.", "Synthesized audit response."],
        "retrieval_status": "success",
        "retrieved_chunks": [(mock_chunk_point, 5.2)],
    }
    monkeypatch.setattr("main.agent_app.invoke", lambda *args, **kwargs: mock_state, raising=False)

    worker1 = DirectClient(app, worker_id="worker_1")
    worker2 = DirectClient(app, worker_id="worker_2")

    yield worker1, worker2, cookies, user_id

    # Restore default path
    default_db = os.path.join(os.path.dirname(os.path.dirname(db_mod.__file__)), "db", "auditmind.db")
    db_mod.set_db_path(default_db)


def test_ask_on_worker1_confirm_cache_on_worker2(multi_worker_env):
    """
    Test cross-worker /cache/confirm:
      Worker 1 generates the answer and stores pending response_id in SQLite.
      Worker 2 receives the confirm_cache request and confirms it successfully.
    """
    worker1, worker2, cookies, user_id = multi_worker_env

    # 1. Ask question on Worker 1
    resp1 = worker1.post(
        "/ask",
        json={"question": "What is the total revenue for FY 2025-26?"},
        cookies=cookies,
    )
    assert resp1.status_code == 200, f"/ask failed on worker1: {resp1.text}"
    data1 = resp1.json()
    response_id = data1.get("response_id")
    assert response_id is not None, "Expected response_id in /ask output"
    assert not data1["cached"]

    # 2. Confirm cache on Worker 2 (different client instance)
    resp2 = worker2.post(
        "/cache/confirm",
        json={"response_id": response_id},
        cookies=cookies,
    )
    assert resp2.status_code == 200, f"/cache/confirm failed on worker2: {resp2.text}"
    data2 = resp2.json()
    assert data2["status"] == "saved"
    assert data2["saved"] is True
    assert data2["response_id"] == response_id

    # 3. Confirming again from worker1 should return 404 (already consumed)
    resp3 = worker1.post(
        "/cache/confirm",
        json={"response_id": response_id},
        cookies=cookies,
    )
    assert resp3.status_code == 404


def test_ask_on_worker1_submit_review_on_worker2(multi_worker_env):
    """
    Test cross-worker /review/submit:
      Worker 1 generates the answer and stores pending response_id in SQLite.
      Worker 2 receives the submit_review request and files it for review.
    """
    worker1, worker2, cookies, user_id = multi_worker_env

    # 1. Ask question on Worker 1
    resp1 = worker1.post(
        "/ask",
        json={"question": "What were the total expenses?"},
        cookies=cookies,
    )
    assert resp1.status_code == 200, f"/ask failed on worker1: {resp1.text}"
    response_id = resp1.json().get("response_id")
    assert response_id is not None, "Expected response_id from /ask"

    # 2. Submit review on Worker 2
    resp2 = worker2.post(
        "/review/submit",
        json={"pending_id": response_id},
        cookies=cookies,
    )
    assert resp2.status_code == 200, f"/review/submit failed on worker2: {resp2.text}"
    data2 = resp2.json()
    assert data2["status"] == "submitted"
    assert data2["item_id"] > 0
    assert data2["review_id"] == data2["item_id"]

    # 3. Submitting again from worker1 should return 404 (already consumed)
    resp3 = worker1.post(
        "/review/submit",
        json={"pending_id": response_id},
        cookies=cookies,
    )
    assert resp3.status_code == 404
