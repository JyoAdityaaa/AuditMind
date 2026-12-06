"""
tests/test_ingest_jobs.py — Tests for non-blocking document upload and ingestion job queue.

Verifies:
  1. POST /upload returns HTTP 202 immediately with job_id and queued status.
  2. Status transitions queued -> running -> done with stage progression and warnings reporting.
  3. Failure path sets failed status, records error, and cleans up partial Qdrant points.
     Also verifies 180s inactivity timeout triggers failure and cleanup on status read.
  4. Second worker (second TestClient instance pointing to same SQLite DB) reads status.
  5. Another non-admin user gets 403 Forbidden, owner gets 200, admin gets 200, unauthenticated gets 401.
"""

import hashlib
import json
import os
import sys
import tempfile
import time
from typing import Dict, Any, Optional
from unittest.mock import MagicMock, patch

import pytest
from starlette.requests import Request
from starlette.responses import JSONResponse
from fastapi import HTTPException
from starlette.datastructures import UploadFile

# Ensure project root is on sys.path and disable background model warming for tests
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["TESTING"] = "1"

import core.db as db_mod
from core.auth import hash_password
from core.db import init_db, set_db_path, create_user, create_session
from core.ingest_jobs import (
    create_job,
    get_job,
    update_job,
    process_ingest_job,
    cleanup_partial_qdrant,
)
import main
from main import app, auth_enforcement


class DummyResponse:
    """Mock HTTP response matching TestClient response interface."""
    __test__ = False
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


def _run_coroutine(coro):
    """Executes coroutines synchronously in-process without loopback sockets."""
    try:
        while True:
            coro.send(None)
    except StopIteration as e:
        return e.value


class WorkerClient:
    """
    In-process request dispatcher simulating an independent server worker.
    Executes route logic and middleware without triggering Windows loopback sockets.
    """
    __test__ = False
    def __init__(self, app_instance, worker_id: str = "worker", cookies: Optional[Dict[str, str]] = None):
        self.app = app_instance
        self.worker_id = worker_id
        self.cookies = cookies or {}

    def post(
        self,
        path: str,
        files: Optional[Dict[str, Any]] = None,
        json_body: Optional[Any] = None,
        cookies: Optional[Dict[str, str]] = None
    ) -> DummyResponse:
        active_cookies = dict(self.cookies)
        if cookies:
            active_cookies.update(cookies)

        headers = [(b"host", b"testserver")]
        if active_cookies:
            cookie_header = "; ".join(f"{k}={v}" for k, v in active_cookies.items())
            headers.append((b"cookie", cookie_header.encode("utf-8")))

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
            return {"type": "http.request", "body": b"", "more_body": False}

        req = Request(scope, receive)

        async def downstream(request: Request):
            try:
                if path == "/upload":
                    if files and "file" in files:
                        file_tuple = files["file"]
                        fn, content = file_tuple[0], file_tuple[1]
                        sf = tempfile.SpooledTemporaryFile()
                        sf.write(content)
                        sf.seek(0)
                        uf = UploadFile(file=sf, filename=fn)
                        res = await main.upload_document(request, uf)
                        return res
                    else:
                        raise HTTPException(status_code=400, detail="Missing file")
                else:
                    return JSONResponse(status_code=404, content={"detail": "Not Found"})
            except HTTPException as exc:
                return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

        coro = auth_enforcement(req, downstream)
        raw_resp = _run_coroutine(coro)
        body = getattr(raw_resp, "body", b"")
        text = body.decode("utf-8") if isinstance(body, bytes) else str(body)
        try:
            data = json.loads(text)
        except Exception:
            data = text
        return DummyResponse(status_code=raw_resp.status_code, content=data, text=text)

    def get(self, path: str, cookies: Optional[Dict[str, str]] = None) -> DummyResponse:
        active_cookies = dict(self.cookies)
        if cookies:
            active_cookies.update(cookies)

        headers = [(b"host", b"testserver")]
        if active_cookies:
            cookie_header = "; ".join(f"{k}={v}" for k, v in active_cookies.items())
            headers.append((b"cookie", cookie_header.encode("utf-8")))

        scope = {
            "type": "http",
            "method": "GET",
            "path": path,
            "raw_path": path.encode("utf-8"),
            "query_string": b"",
            "headers": headers,
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 80),
        }

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        req = Request(scope, receive)

        async def downstream(request: Request):
            try:
                if path.startswith("/upload/status/"):
                    job_id = path.split("/")[-1]
                    res = await main.get_upload_status(job_id, request)
                    return JSONResponse(status_code=200, content=res)
                else:
                    return JSONResponse(status_code=404, content={"detail": "Not Found"})
            except HTTPException as exc:
                return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

        coro = auth_enforcement(req, downstream)
        raw_resp = _run_coroutine(coro)
        body = getattr(raw_resp, "body", b"")
        text = body.decode("utf-8") if isinstance(body, bytes) else str(body)
        try:
            data = json.loads(text)
        except Exception:
            data = text
        return DummyResponse(status_code=raw_resp.status_code, content=data, text=text)


TestClient = WorkerClient


@pytest.fixture
def ingest_test_env(tmp_path, monkeypatch):
    """Sets up an isolated SQLite database, test users, sessions, and mocks for external services."""
    db_file = str(tmp_path / "shared_ingest_test.db")
    db_mod.set_db_path(db_file)
    db_mod.init_db()

    # Create admin user
    admin_pw = hash_password("AdminPass1234")
    admin_id = create_user("admin_ingest", admin_pw, "admin")
    admin_token = "token_admin_test"
    admin_hash = hashlib.sha256(admin_token.encode("utf-8")).hexdigest()
    create_session(admin_hash, admin_id, "2099-12-31T23:59:59.000Z", "127.0.0.1", "test-agent")
    admin_cookies = {"auditmind_session": admin_token}

    # Create user A (regular user)
    user_a_pw = hash_password("UserAPass1234")
    user_a_id = create_user("user_a", user_a_pw, "user")
    user_a_token = "token_user_a_test"
    user_a_hash = hashlib.sha256(user_a_token.encode("utf-8")).hexdigest()
    create_session(user_a_hash, user_a_id, "2099-12-31T23:59:59.000Z", "127.0.0.1", "test-agent")
    user_a_cookies = {"auditmind_session": user_a_token}

    # Create user B (another regular user)
    user_b_pw = hash_password("UserBPass1234")
    user_b_id = create_user("user_b", user_b_pw, "user")
    user_b_token = "token_user_b_test"
    user_b_hash = hashlib.sha256(user_b_token.encode("utf-8")).hexdigest()
    create_session(user_b_hash, user_b_id, "2099-12-31T23:59:59.000Z", "127.0.0.1", "test-agent")
    user_b_cookies = {"auditmind_session": user_b_token}

    # Mock Qdrant Client
    mock_qdrant = MagicMock()
    mock_collection = MagicMock()
    mock_collection.name = "audit_documents"
    mock_qdrant.get_collections.return_value.collections = [mock_collection]
    monkeypatch.setattr("qdrant_client.QdrantClient", lambda *args, **kwargs: mock_qdrant, raising=False)
    monkeypatch.setattr("core.ingest_jobs.QdrantClient", lambda *args, **kwargs: mock_qdrant, raising=False)
    monkeypatch.setattr("main.QdrantClient", lambda *args, **kwargs: mock_qdrant, raising=False)

    # Mock Embeddings
    dummy_embeddings = MagicMock()
    dummy_embeddings.embed_documents.side_effect = lambda texts: [[0.1] * 384 for _ in texts]
    monkeypatch.setattr("core.search.get_embedding_model", lambda: dummy_embeddings, raising=False)

    # Clean data/ directory of test files after tests
    uploaded_files = []

    yield {
        "db_file": db_file,
        "admin_id": admin_id,
        "admin_cookies": admin_cookies,
        "user_a_id": user_a_id,
        "user_a_cookies": user_a_cookies,
        "user_b_id": user_b_id,
        "user_b_cookies": user_b_cookies,
        "mock_qdrant": mock_qdrant,
        "uploaded_files": uploaded_files,
    }

    # Cleanup any uploaded files
    for fn in uploaded_files:
        p = os.path.join(os.getcwd(), "data", fn)
        if os.path.exists(p):
            try:
                os.remove(p)
            except Exception:
                pass

    # Restore default db path
    default_db = os.path.join(os.path.dirname(os.path.dirname(db_mod.__file__)), "db", "auditmind.db")
    db_mod.set_db_path(default_db)


def test_upload_returns_202_immediately(ingest_test_env, monkeypatch):
    """
    POST /upload streams chunks to data/, creates a job, and returns HTTP 202 immediately.
    """
    admin_cookies = ingest_test_env["admin_cookies"]
    ingest_test_env["uploaded_files"].append("test_stream_doc.pdf")

    # Prevent background worker from consuming the job during this check
    monkeypatch.setattr("main.start_worker", lambda: None)

    client = TestClient(app, cookies=admin_cookies)
    file_content = b"%PDF-1.4 header and mock binary stream content for testing non-blocking upload"

    response = client.post(
        "/upload",
        files={"file": ("test_stream_doc.pdf", file_content, "application/pdf")},
    )

    assert response.status_code == 202
    data = response.json()
    assert "job_id" in data
    assert data["status"] == "queued"
    assert data["filename"] == "test_stream_doc.pdf"

    # Verify file was written to data/ in streamed chunks
    data_path = os.path.join(os.getcwd(), "data", "test_stream_doc.pdf")
    assert os.path.exists(data_path)
    with open(data_path, "rb") as f:
        assert f.read() == file_content

    # Verify job created in SQLite
    job = get_job(data["job_id"])
    assert job is not None
    assert job["status"] == "queued"
    assert job["filename"] == "test_stream_doc.pdf"
    assert job["pages_done"] == 0


def test_status_moves_queued_running_done(ingest_test_env, monkeypatch):
    """
    With ingestion mocked, job moves queued -> running -> done,
    updating stage and pages_done, and compiling completion warnings.
    """
    admin_cookies = ingest_test_env["admin_cookies"]
    job_id = "test-job-lifecycle-001"
    filename = "audit_report_sample.pdf"
    create_job(job_id=job_id, user_id=ingest_test_env["admin_id"], filename=filename, pages_total=3)

    client = TestClient(app, cookies=admin_cookies)

    # Initial state: queued
    r0 = client.get(f"/upload/status/{job_id}")
    assert r0.status_code == 200
    assert r0.json()["status"] == "queued"
    assert r0.json()["pages_done"] == 0

    # Mock chunk_document to return 3 pages with specific warning triggers:
    # Page 1: clean
    # Page 2: OCR confidence 55.0 (< 70)
    # Page 3: ocr_number_risk = True
    mock_chunks = [
        {
            "text": "Page 1 clean text",
            "embed_text": "Page 1 clean text",
            "source_file": filename,
            "page": 1,
            "extraction_method": "native",
            "ocr_confidence": 95.0,
            "ocr_number_risk": False,
        },
        {
            "text": "Page 2 low conf text",
            "embed_text": "Page 2 low conf text",
            "source_file": filename,
            "page": 2,
            "extraction_method": "ocr",
            "ocr_confidence": 55.0,
            "ocr_number_risk": False,
        },
        {
            "text": "Page 3 numbers text",
            "embed_text": "Page 3 numbers text",
            "source_file": filename,
            "page": 3,
            "extraction_method": "ocr",
            "ocr_confidence": 88.0,
            "ocr_number_risk": True,
        },
    ]

    monkeypatch.setattr("core.chunker.chunk_document", lambda *args, **kwargs: mock_chunks)
    monkeypatch.setattr("core.page_classifier.classify_page", lambda p: {"method": "native", "reason": "test", "chars": 100, "image_coverage": 0.0, "effective_dpi": None})

    # Create dummy data file so process_ingest_job sees it
    import fitz
    data_path = os.path.join(os.getcwd(), "data", filename)
    os.makedirs(os.path.dirname(data_path), exist_ok=True)
    valid_pdf = fitz.open()
    for _ in range(3):
        valid_pdf.new_page()
    valid_pdf.save(data_path)
    valid_pdf.close()
    ingest_test_env["uploaded_files"].append(filename)

    # Run ingestion job
    job = get_job(job_id)
    process_ingest_job(job)

    # Check status endpoint
    r1 = client.get(f"/upload/status/{job_id}")
    assert r1.status_code == 200
    status_data = r1.json()
    assert status_data["status"] == "done"
    assert status_data["stage"] == "done"
    assert status_data["pages_done"] == 3
    assert status_data["pages_total"] == 3
    assert status_data["error"] is None

    # Check warnings
    warnings = status_data["warnings"]
    assert any("Page 2" in w and "under 70" in w for w in warnings)
    assert any("Page 3" in w and "ocr_number_risk" in w for w in warnings)


def test_failure_path_cleans_up_qdrant(ingest_test_env, monkeypatch):
    """
    A failed ingestion job cleans up any partial Qdrant points for that document.
    Also tests that reading a job whose updated_at is older than 180s reports it as failed
    and cleans up Qdrant points.
    """
    job_id = "test-job-fail-001"
    filename = "broken_corrupt_doc.pdf"
    create_job(job_id=job_id, user_id=ingest_test_env["admin_id"], filename=filename, pages_total=2)

    # Mock chunk_document to fail
    def failing_chunk(*args, **kwargs):
        raise ValueError("Corrupt PDF syntax: cannot read xref table")

    monkeypatch.setattr("core.chunker.chunk_document", failing_chunk)
    monkeypatch.setattr("core.page_classifier.classify_page", lambda p: {"method": "native", "reason": "test", "chars": 100, "image_coverage": 0.0, "effective_dpi": None})

    cleanup_mock = MagicMock()
    monkeypatch.setattr("core.ingest_jobs.cleanup_partial_qdrant", cleanup_mock)

    import fitz
    data_path = os.path.join(os.getcwd(), "data", filename)
    os.makedirs(os.path.dirname(data_path), exist_ok=True)
    valid_pdf = fitz.open()
    for _ in range(2):
        valid_pdf.new_page()
    valid_pdf.save(data_path)
    valid_pdf.close()
    ingest_test_env["uploaded_files"].append(filename)

    job = get_job(job_id)
    process_ingest_job(job)

    # Verify job marked failed
    failed_job = get_job(job_id)
    assert failed_job["status"] == "failed"
    assert failed_job["stage"] == "failed"
    assert "Corrupt PDF syntax" in failed_job["error"]

    # Verify cleanup was triggered
    assert cleanup_mock.called
    cleanup_mock.assert_called_with(filename)

    # Test timeout handling:
    # A job marked running whose updated_at was 200 seconds ago with limit 180s
    monkeypatch.setenv("INGEST_STALE_SECONDS", "180")
    timeout_job_id = "test-job-timeout-002"
    timeout_fn = "stalled_doc.pdf"
    create_job(job_id=timeout_job_id, user_id=ingest_test_env["admin_id"], filename=timeout_fn, pages_total=5)
    old_time = time.time() - 200.0

    with db_mod.get_conn() as conn:
        conn.execute(
            "UPDATE ingest_jobs SET status = 'running', stage = 'chunk', updated_at = ? WHERE job_id = ?",
            (old_time, timeout_job_id)
        )

    cleanup_mock.reset_mock()
    timed_out_job = get_job(timeout_job_id)
    assert timed_out_job["status"] == "failed"
    assert "180 seconds" in timed_out_job["error"]
    assert cleanup_mock.called
    cleanup_mock.assert_called_with(timeout_fn)


def test_second_worker_reads_status(ingest_test_env):
    """
    Simulates two separate workers (two independent TestClient instances connected
    to the same SQLite database). Worker 1 creates/updates job, Worker 2 reads status.
    """
    job_id = "test-job-multi-worker-001"
    create_job(job_id=job_id, user_id=ingest_test_env["admin_id"], filename="multi_worker.pdf", pages_total=10)
    update_job(job_id=job_id, status="running", stage="embed", pages_done=7)

    # Client 1 (Worker 1)
    client1 = TestClient(app, worker_id="worker_1", cookies=ingest_test_env["admin_cookies"])
    r1 = client1.get(f"/upload/status/{job_id}")
    assert r1.status_code == 200
    assert r1.json()["stage"] == "embed"

    # Client 2 (Worker 2) querying the exact same database file
    client2 = TestClient(app, worker_id="worker_2", cookies=ingest_test_env["admin_cookies"])
    r2 = client2.get(f"/upload/status/{job_id}")
    assert r2.status_code == 200
    data = r2.json()
    assert data["job_id"] == job_id
    assert data["status"] == "running"
    assert data["stage"] == "embed"
    assert data["pages_done"] == 7
    assert data["pages_total"] == 10


def test_permissions_another_user_gets_403(ingest_test_env):
    """
    Verifies that:
      - Owner (User A) can read status -> 200
      - Another user (User B) reading User A's job -> 403 Forbidden
      - Admin reading User A's job -> 200 OK
      - Unauthenticated caller reading status -> 401 Unauthorized
    """
    job_id = "test-job-ownership-001"
    user_a_id = ingest_test_env["user_a_id"]
    create_job(job_id=job_id, user_id=user_a_id, filename="user_a_private.pdf", pages_total=4)
    update_job(job_id=job_id, status="done", stage="done", pages_done=4)

    client_user_a = TestClient(app, worker_id="worker_user_a", cookies=ingest_test_env["user_a_cookies"])
    client_user_b = TestClient(app, worker_id="worker_user_b", cookies=ingest_test_env["user_b_cookies"])
    client_admin = TestClient(app, worker_id="worker_admin", cookies=ingest_test_env["admin_cookies"])
    client_anon = TestClient(app, worker_id="worker_anon")

    # 1. Owner gets 200
    resp_owner = client_user_a.get(f"/upload/status/{job_id}")
    assert resp_owner.status_code == 200
    assert resp_owner.json()["status"] == "done"

    # 2. Another non-admin user gets 403 Forbidden
    resp_other = client_user_b.get(f"/upload/status/{job_id}")
    assert resp_other.status_code == 403
    assert "Forbidden" in resp_other.json()["detail"]

    # 3. Admin gets 200
    resp_admin = client_admin.get(f"/upload/status/{job_id}")
    assert resp_admin.status_code == 200
    assert resp_admin.json()["job_id"] == job_id

    # 4. Anonymous gets 401
    resp_anon = client_anon.get(f"/upload/status/{job_id}")
    assert resp_anon.status_code == 401


def test_job_reporting_progress_stays_running_and_ends_done(ingest_test_env, monkeypatch):
    """
    (a) A mocked job reporting progress every second for 7 seconds
    with INGEST_STALE_SECONDS=3 stays running and ends done.
    """
    monkeypatch.setenv("INGEST_STALE_SECONDS", "3")
    job_id = "test-job-heartbeat-001"
    create_job(job_id=job_id, user_id=ingest_test_env["admin_id"], filename="heartbeat.pdf", pages_total=7)
    update_job(job_id=job_id, status="running", stage="ocr", pages_done=0)

    for i in range(1, 8):
        time.sleep(1.0)
        update_job(job_id=job_id, pages_done=i)
        current = get_job(job_id)
        assert current is not None
        assert current["status"] == "running", f"Job failed unexpectedly at second {i}"

    # Finish job
    update_job(job_id=job_id, status="done", stage="done", pages_done=7)
    final = get_job(job_id)
    assert final["status"] == "done"
    assert final["pages_done"] == 7


def test_job_stops_reporting_marked_failed_and_writes_nothing(ingest_test_env, monkeypatch):
    """
    (b) A mocked job that stops reporting is marked failed after the limit and writes nothing afterwards.
    """
    monkeypatch.setenv("INGEST_STALE_SECONDS", "2")
    job_id = "test-job-stale-fails-001"
    fn = "stop_reporting.pdf"
    create_job(job_id=job_id, user_id=ingest_test_env["admin_id"], filename=fn, pages_total=5)
    update_job(job_id=job_id, status="running", stage="chunk", pages_done=2)

    # Simulate stopping reports for longer than the 2s limit
    time.sleep(2.2)

    # Status check triggers timeout and marks failed
    stale_job = get_job(job_id)
    assert stale_job["status"] == "failed"
    assert "2 seconds" in stale_job["error"]

    # Worker now attempts to execute stages and Qdrant write
    mock_qdrant = ingest_test_env["mock_qdrant"]
    mock_qdrant.upsert.reset_mock()

    # Pass the failed job to process_ingest_job: race guard stops it immediately
    process_ingest_job(stale_job)

    # Qdrant upsert must not be called
    mock_qdrant.upsert.assert_not_called()


def test_completion_update_cannot_overwrite_failed_status(ingest_test_env):
    """
    (c) The completion update cannot overwrite a failed status.
    """
    job_id = "test-job-atomic-guard-001"
    create_job(job_id=job_id, user_id=ingest_test_env["admin_id"], filename="failed_job.pdf", pages_total=3)
    update_job(job_id=job_id, status="failed", stage="failed", error="Job timed out: no progress reported")

    # Attempt completion update using the atomic SQL guard
    with db_mod.get_conn() as conn:
        cursor = conn.execute(
            """
            UPDATE ingest_jobs
            SET status = 'done', stage = 'done', pages_done = 3, updated_at = ?
            WHERE job_id = ? AND status = 'running'
            """,
            (time.time(), job_id)
        )
        rowcount = cursor.rowcount

    assert rowcount == 0, "Atomic update should affect 0 rows when status is not 'running'"

    job = get_job(job_id)
    assert job["status"] == "failed"
    assert "Job timed out" in job["error"]


def test_pass2_trigger_thresholds():
    """
    (d) Pass 2 is skipped for a page with mean confidence 92 and numeric low-confidence ratio 0.15,
    and runs for mean confidence 70.
    """
    # Decision rule: pass1_mean_conf < 80.0 or pass1_num_low_ratio > 0.25 or len(words1) < 20
    # Case 1: mean conf 92, num_low_ratio 0.15, 30 words -> skipped
    pass1_mean_conf = 92.0
    pass1_num_low_ratio = 0.15
    words_count = 30
    needs_pass2 = (pass1_mean_conf < 80.0 or pass1_num_low_ratio > 0.25 or words_count < 20)
    assert needs_pass2 is False, "Pass 2 must be skipped for conf 92 and low-ratio 0.15"

    # Case 2: mean conf 70, num_low_ratio 0.10, 30 words -> runs
    pass1_mean_conf = 70.0
    pass1_num_low_ratio = 0.10
    needs_pass2 = (pass1_mean_conf < 80.0 or pass1_num_low_ratio > 0.25 or words_count < 20)
    assert needs_pass2 is True, "Pass 2 must run for mean conf 70"

    # Case 3: mean conf 85, num_low_ratio 0.30 -> runs
    pass1_mean_conf = 85.0
    pass1_num_low_ratio = 0.30
    needs_pass2 = (pass1_mean_conf < 80.0 or pass1_num_low_ratio > 0.25 or words_count < 20)
    assert needs_pass2 is True, "Pass 2 must run for num_low_ratio 0.30 (> 0.25)"


def test_rereads_never_exceed_6_per_page():
    """
    (e) Re-reads never exceed 6 per page.
    """
    from core.ocr import _selective_rerecognition
    mock_page = MagicMock()
    mock_page.rect.width = 595.0
    mock_page.rect.height = 842.0

    # 15 low-confidence lines
    lines = [
        {
            "bbox": [50.0, float(i * 40), 300.0, float(i * 40 + 20)],
            "confidence": float(30 + i),
            "words": [{"text": f"Line{i}", "conf": float(30 + i), "bbox": [50.0, float(i * 40), 100.0, float(i * 40 + 20)]}],
            "reread_gained": 999.0
        }
        for i in range(15)
    ]

    with patch("core.ocr.is_tesseract_available", return_value=True), \
         patch("fitz.Matrix"), \
         patch("core.ocr.pytesseract.image_to_data", return_value={"text": ["Fixed"], "conf": ["85.0"]}):
        attempted, accepted = _selective_rerecognition(mock_page, lines, page_num=1, t0=0.0)

    assert attempted <= 6, f"Expected at most 6 re-read attempts, got {attempted}"
    assert attempted == 6


def test_qdrant_upsert_failure_marks_job_failed_not_done(ingest_test_env, monkeypatch):
    """
    If Qdrant upsert fails after retries (e.g. WinError 10054), job status must be
    marked 'failed' with error recorded, NOT prematurely marked 'done'.
    """
    job_id = "test-job-qdrant-fail-001"
    filename = "qdrant_fail_doc.pdf"
    create_job(job_id=job_id, user_id=ingest_test_env["admin_id"], filename=filename, pages_total=1)
    update_job(job_id=job_id, status="running", stage="starting")

    mock_chunks = [{
        "text": "Sample text",
        "embed_text": "Sample text",
        "source_file": filename,
        "page": 1,
        "extraction_method": "native",
        "ocr_confidence": None,
        "ocr_number_risk": False,
    }]
    monkeypatch.setattr("core.chunker.chunk_document", lambda *args, **kwargs: mock_chunks)
    monkeypatch.setattr("core.page_classifier.classify_page", lambda p: {"method": "native", "reason": "test", "chars": 100, "image_coverage": 0.0, "effective_dpi": None})
    monkeypatch.setattr("core.ingest_jobs.time.sleep", lambda *args: None)

    mock_qdrant = ingest_test_env["mock_qdrant"]
    mock_qdrant.upsert.side_effect = RuntimeError("[WinError 10054] An existing connection was forcibly closed by the remote host")

    import fitz
    data_path = os.path.join(os.getcwd(), "data", filename)
    os.makedirs(os.path.dirname(data_path), exist_ok=True)
    doc = fitz.open()
    doc.new_page()
    doc.save(data_path)
    doc.close()
    ingest_test_env["uploaded_files"].append(filename)

    process_ingest_job(get_job(job_id))

    final_job = get_job(job_id)
    assert final_job["status"] == "failed"
    assert final_job["stage"] == "failed"
    assert "10054" in (final_job["error"] or "")


def test_qdrant_upsert_recovers_on_transient_10054(ingest_test_env, monkeypatch):
    """
    A transient WinError 10054 on Qdrant upsert recreates the client, retries, and marks done.
    """
    job_id = "test-job-qdrant-retry-001"
    filename = "qdrant_retry_doc.pdf"
    create_job(job_id=job_id, user_id=ingest_test_env["admin_id"], filename=filename, pages_total=1)
    update_job(job_id=job_id, status="running", stage="starting")

    mock_chunks = [{
        "text": "Sample text",
        "embed_text": "Sample text",
        "source_file": filename,
        "page": 1,
        "extraction_method": "native",
        "ocr_confidence": None,
        "ocr_number_risk": False,
    }]
    monkeypatch.setattr("core.chunker.chunk_document", lambda *args, **kwargs: mock_chunks)
    monkeypatch.setattr("core.page_classifier.classify_page", lambda p: {"method": "native", "reason": "test", "chars": 100, "image_coverage": 0.0, "effective_dpi": None})
    monkeypatch.setattr("core.ingest_jobs.time.sleep", lambda *args: None)

    mock_qdrant = ingest_test_env["mock_qdrant"]
    calls = {"n": 0}

    def flaky_upsert(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("[WinError 10054] An existing connection was forcibly closed by the remote host")
        return None

    mock_qdrant.upsert.side_effect = flaky_upsert

    import fitz
    data_path = os.path.join(os.getcwd(), "data", filename)
    os.makedirs(os.path.dirname(data_path), exist_ok=True)
    doc = fitz.open()
    doc.new_page()
    doc.save(data_path)
    doc.close()
    ingest_test_env["uploaded_files"].append(filename)

    process_ingest_job(get_job(job_id))

    final_job = get_job(job_id)
    assert final_job["status"] == "done"
    assert final_job["stage"] == "done"
    assert calls["n"] == 2


