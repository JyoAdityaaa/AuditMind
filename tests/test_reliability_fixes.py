"""
Offline tests for reliability fixes on branch fix/reliability-1:
  1. POST /query must never write to the shared semantic cache or pending responses.
  2. POST /api/chat/stream must save chat history using the exact same arguments and
     fields as POST /ask (via one shared helper), on both cache miss and cache hit.
  3. Stream failures must emit a safe SSE error event with no internal details and must
     not write to chat history, pending responses, or semantic cache. Cancelled streams
     must likewise write nothing.
  4. Chat history save failures must be logged as warnings and must still return/yield
     the complete answer.
"""

import asyncio
import hashlib
import json
import logging
import os
import socket
import sys
import threading
import time
import types
import uuid
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock, patch

import httpx
import pytest

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Prevent python-dotenv from loading live secrets and block external I/O.
os.environ["TESTING"] = "1"
os.environ["QDRANT_URL"] = "http://127.0.0.1:1"
os.environ["QDRANT_API_KEY"] = "offline-test-key"
os.environ["GEMINI_API_KEY"] = "offline-test-key"
os.environ["GROQ_API_KEY"] = "offline-test-key"


class _NullFileHandler(logging.NullHandler):
    """Redirect FileHandler during test imports so logs/auditmind.log stays untouched."""

    def __init__(self, *args, **kwargs):
        super().__init__()


with patch("logging.FileHandler", _NullFileHandler), patch(
    "qdrant_client.QdrantClient", return_value=MagicMock()
):
    import core.db as db_mod
    from core.auth import hash_password
    from core.db import create_session, create_user, get_conn, init_db, set_db_path
    import main


def _parse_sse_events(raw_text: str) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for line in raw_text.splitlines():
        if line.startswith("data: "):
            payload = line[6:].strip()
            if payload:
                events.append(json.loads(payload))
    return events


def _pending_row_count() -> int:
    with get_conn() as conn:
        row = conn.execute("SELECT COUNT(*) FROM pending_responses").fetchone()
        return int(row[0])


def _history_row_count(user_id: int) -> int:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT COUNT(*) FROM chat_history WHERE user_id = ?", (user_id,)
        ).fetchone()
        return int(row[0])


@pytest.fixture
def isolated_app_env(tmp_path, monkeypatch):
    """Provide a temp SQLite database, test user session cookies, and mocked Qdrant/LLM."""
    prev_db = db_mod.get_db_path()
    db_file = str(tmp_path / "reliability_test.db")
    set_db_path(db_file)
    init_db()

    pw = hash_password("TestSecretPassword123")
    user_id = create_user("user_test", pw, "user")
    raw_token = "rel_test_session_token"
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    create_session(token_hash, user_id, "2099-12-31T23:59:59.000Z", "127.0.0.1", "pytest")
    cookies = {"auditmind_session": raw_token}

    dummy_embeddings = MagicMock()
    save_cache_mock = MagicMock()

    mock_chunk_point = MagicMock()
    mock_chunk_point.payload = {
        "chunk_id": "chunk-rel-001",
        "doc_name": "AuditReport_FY26.pdf",
        "entity_name": "Acme Industries Ltd",
        "fiscal_year": "2025-26",
        "source_file": "AuditReport_FY26.pdf",
        "page": 12,
        "text": "Operating revenue for FY 2025-26 was INR 842.50 crore.",
        "bbox": [40, 80, 300, 140],
    }

    mock_state = {
        "response": "Operating revenue for FY 2025-26 was INR 842.50 crore [1].",
        "logs": ["Planner decomposed query.", "Synthesized grounded response."],
        "retrieval_status": "success",
        "retrieved_chunks": [(mock_chunk_point, 4.75)],
    }

    monkeypatch.setattr("core.search.get_embedding_model", lambda: dummy_embeddings, raising=False)
    monkeypatch.setattr("main.get_embedding_model", lambda: dummy_embeddings, raising=False)
    monkeypatch.setattr("main.check_cache", lambda *args, **kwargs: (None, 0.0), raising=False)
    monkeypatch.setattr("main.save_to_cache", save_cache_mock, raising=False)
    monkeypatch.setattr("core.semantic_cache.save_to_cache", save_cache_mock, raising=False)
    monkeypatch.setattr("main.agent_app.invoke", lambda *args, **kwargs: mock_state, raising=False)

    orig_connect = socket.socket.connect

    def _guard_external_connect(self, address):
        host = address[0] if isinstance(address, tuple) and address else None
        if host not in ("127.0.0.1", "::1", "localhost", None):
            raise RuntimeError(f"Blocked external network connection during test: {address!r}")
        return orig_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", _guard_external_connect)

    try:
        import core.state_store as live_state_store

        yield {
            "user_id": user_id,
            "cookies": cookies,
            "save_cache_mock": save_cache_mock,
            "mock_state": mock_state,
            "mock_chunk_point": mock_chunk_point,
            "state_store": live_state_store,
        }
    finally:
        set_db_path(prev_db)


def _async_post(path: str, json_body: Dict[str, Any], cookies: Dict[str, str]):
    async def _run():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver", cookies=cookies
        ) as client:
            return await client.post(path, json=json_body)

    return asyncio.run(_run())


def _async_get(path: str, cookies: Dict[str, str]):
    async def _run():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver", cookies=cookies
        ) as client:
            return await client.get(path)

    return asyncio.run(_run())


def test_query_endpoint_never_writes_to_shared_cache(isolated_app_env):
    """POST /query must return answer and contexts without writing cache or pending state."""
    user_id = isolated_app_env["user_id"]
    cookies = isolated_app_env["cookies"]
    save_cache_mock = isolated_app_env["save_cache_mock"]

    resp = _async_post(
        "/query",
        {"question": "What was the operating revenue?", "document_id": "AuditReport_FY26.pdf"},
        cookies,
    )

    assert resp.status_code == 200
    data = resp.json()
    assert data["answer"] == "Operating revenue for FY 2025-26 was INR 842.50 crore [1]."
    assert data["contexts"] == ["Operating revenue for FY 2025-26 was INR 842.50 crore."]
    save_cache_mock.assert_not_called()
    assert _pending_row_count() == 0
    assert _history_row_count(user_id) == 0


def test_stream_cache_miss_saves_history_same_as_ask(isolated_app_env, monkeypatch):
    """POST /api/chat/stream must pass identical arguments and entry fields as POST /ask."""
    user_id = isolated_app_env["user_id"]
    cookies = isolated_app_env["cookies"]
    state_store_mod = isolated_app_env["state_store"]
    question = "What was the operating revenue for FY 2025-26?"

    recorded_calls: List[Tuple[int, str, Dict[str, Any]]] = []
    real_append_history = state_store_mod.append_history

    def spy_append_history(uid: int, session_key: str, entry: Dict[str, Any]) -> None:
        recorded_calls.append((uid, session_key, dict(entry)))
        real_append_history(uid, session_key, entry)

    monkeypatch.setattr(state_store_mod, "append_history", spy_append_history)

    ask_resp = _async_post("/ask", {"question": question}, cookies)
    assert ask_resp.status_code == 200
    ask_json = ask_resp.json()

    stream_resp = _async_post("/api/chat/stream", {"question": question}, cookies)
    assert stream_resp.status_code == 200
    events = _parse_sse_events(stream_resp.text)
    result_events = [e for e in events if e.get("type") == "result"]
    assert len(result_events) == 1
    stream_result = result_events[0]

    assert len(recorded_calls) == 2
    ask_uid, ask_session_key, ask_entry = recorded_calls[0]
    stream_uid, stream_session_key, stream_entry = recorded_calls[1]

    assert ask_uid == stream_uid == user_id
    assert ask_session_key == stream_session_key == "default"
    assert set(ask_entry.keys()) == set(stream_entry.keys())
    assert set(ask_entry.keys()) == {
        "id",
        "question",
        "response",
        "cached",
        "citations_map",
        "logs",
        "confidence",
    }
    assert uuid.UUID(ask_entry["id"]) != uuid.UUID(stream_entry["id"])
    assert ask_entry["question"] == stream_entry["question"] == question
    assert ask_entry["response"] == stream_entry["response"] == ask_json["response"] == stream_result["response"]
    assert ask_entry["cached"] is False and stream_entry["cached"] is False
    assert ask_entry["citations_map"] == stream_entry["citations_map"]
    assert ask_entry["logs"] == stream_entry["logs"]
    assert ask_entry["confidence"] == stream_entry["confidence"]

    history_resp = _async_get("/history", cookies)
    assert history_resp.status_code == 200
    history_items = history_resp.json()
    assert isinstance(history_items, list)
    assert len(history_items) == 2
    assert history_items[0]["response"] == history_items[1]["response"]

    persisted_items = state_store_mod.get_history(user_id)
    assert len(persisted_items) == 2
    assert set(persisted_items[0].keys()) == set(persisted_items[1].keys())
    assert persisted_items[0]["confidence"] == persisted_items[1]["confidence"]


def test_stream_cache_hit_saves_history_same_as_ask(isolated_app_env, monkeypatch):
    """On a semantic cache hit, /api/chat/stream and /ask must save identical history entries."""
    user_id = isolated_app_env["user_id"]
    cookies = isolated_app_env["cookies"]
    state_store_mod = isolated_app_env["state_store"]
    save_cache_mock = isolated_app_env["save_cache_mock"]
    question = "Summarize the audit opinion."
    cached_text = "Unmodified audit opinion for FY 2025-26."

    monkeypatch.setattr("main.check_cache", lambda *args, **kwargs: (cached_text, 0.96))

    recorded_calls: List[Tuple[int, str, Dict[str, Any]]] = []
    real_append_history = state_store_mod.append_history

    def spy_append_history(uid: int, session_key: str, entry: Dict[str, Any]) -> None:
        recorded_calls.append((uid, session_key, dict(entry)))
        real_append_history(uid, session_key, entry)

    monkeypatch.setattr(state_store_mod, "append_history", spy_append_history)

    ask_resp = _async_post("/ask", {"question": question}, cookies)
    assert ask_resp.status_code == 200
    assert ask_resp.json()["cached"] is True

    stream_resp = _async_post("/api/chat/stream", {"question": question}, cookies)
    assert stream_resp.status_code == 200
    events = _parse_sse_events(stream_resp.text)
    cached_events = [e for e in events if e.get("type") == "cached"]
    assert len(cached_events) == 1

    assert len(recorded_calls) == 2
    ask_uid, ask_session_key, ask_entry = recorded_calls[0]
    stream_uid, stream_session_key, stream_entry = recorded_calls[1]

    assert ask_uid == stream_uid == user_id
    assert ask_session_key == stream_session_key == "default"
    assert set(ask_entry.keys()) == set(stream_entry.keys())
    assert set(ask_entry.keys()) == {"id", "question", "response", "cached", "confidence"}
    assert ask_entry["question"] == stream_entry["question"] == question
    assert ask_entry["response"] == stream_entry["response"] == cached_text
    assert ask_entry["cached"] is True and stream_entry["cached"] is True
    assert ask_entry["confidence"] == stream_entry["confidence"]
    save_cache_mock.assert_not_called()
    assert _pending_row_count() == 0


@pytest.mark.parametrize("failure_stage", ["agent_invoke", "embedding_model"])
def test_stream_failure_emits_safe_error_and_writes_nothing(
    isolated_app_env, monkeypatch, failure_stage
):
    """A failed stream must send a safe SSE error event and persist nothing."""
    user_id = isolated_app_env["user_id"]
    cookies = isolated_app_env["cookies"]
    state_store_mod = isolated_app_env["state_store"]
    save_cache_mock = isolated_app_env["save_cache_mock"]

    internal_secret = "SECRET_POSTGRES_URI=postgres://admin:topsecret@internal:5432/db"
    if failure_stage == "agent_invoke":
        def failing_invoke(*args, **kwargs):
            raise RuntimeError(f"LLM backend exploded: {internal_secret}")

        monkeypatch.setattr("main.agent_app.invoke", failing_invoke)
    else:
        def failing_embeddings():
            raise RuntimeError(f"Model load error at C:\\secret\\weights: {internal_secret}")

        monkeypatch.setattr("main.get_embedding_model", failing_embeddings)

    resp = _async_post("/api/chat/stream", {"question": "Check related party balances."}, cookies)
    assert resp.status_code == 200

    events = _parse_sse_events(resp.text)
    error_events = [e for e in events if e.get("type") == "error"]
    assert len(error_events) == 1
    assert not any(e.get("type") in ("result", "cached") for e in events)

    err_msg = error_events[0].get("message", "")
    assert err_msg
    assert "SECRET_" not in resp.text
    assert "postgres://" not in resp.text
    assert "RuntimeError" not in resp.text
    assert "exploded" not in err_msg
    assert "weights" not in err_msg

    assert _history_row_count(user_id) == 0
    assert state_store_mod.get_history(user_id) == []
    assert _pending_row_count() == 0
    save_cache_mock.assert_not_called()


def test_stream_cancellation_writes_nothing(isolated_app_env, monkeypatch):
    """A cancelled/aborted stream must not write history, pending responses, or cache."""
    user_id = isolated_app_env["user_id"]
    save_cache_mock = isolated_app_env["save_cache_mock"]
    invoke_mock = MagicMock(side_effect=AssertionError("Should not invoke after cancel"))
    monkeypatch.setattr("main.agent_app.invoke", invoke_mock)

    fake_req = types.SimpleNamespace(state=types.SimpleNamespace(user={"user_id": user_id}))
    payload = main.QueryRequest(question="Cancel after first step.")

    async def _run_aclose_after_step_one():
        streaming_resp = await main.chat_stream(payload, fake_req)
        gen = streaming_resp.body_iterator
        first_chunk = await gen.__anext__()
        first_event = _parse_sse_events(first_chunk)[0]
        assert first_event["type"] == "step"
        await gen.aclose()

    asyncio.run(_run_aclose_after_step_one())

    async def _cancel_sleep(*args, **kwargs):
        raise asyncio.CancelledError()

    monkeypatch.setattr(main.asyncio, "sleep", _cancel_sleep)

    async def _run_cancelled_error():
        streaming_resp = await main.chat_stream(payload, fake_req)
        emitted: List[Dict[str, Any]] = []
        with pytest.raises(asyncio.CancelledError):
            async for chunk in streaming_resp.body_iterator:
                emitted.extend(_parse_sse_events(chunk))
        return emitted

    emitted_events = asyncio.run(_run_cancelled_error())
    assert [e["type"] for e in emitted_events] == ["step"]

    invoke_mock.assert_not_called()
    save_cache_mock.assert_not_called()
    assert _history_row_count(user_id) == 0
    assert _pending_row_count() == 0


def test_history_save_failure_logged_and_still_returns_answer(
    isolated_app_env, monkeypatch, caplog
):
    """If history saving fails, both /ask and /api/chat/stream must log a warning and still succeed."""
    cookies = isolated_app_env["cookies"]
    state_store_mod = isolated_app_env["state_store"]

    def failing_append_history(*args, **kwargs):
        raise RuntimeError("simulated sqlite write failure")

    monkeypatch.setattr(state_store_mod, "append_history", failing_append_history)

    with caplog.at_level(logging.WARNING, logger="AuditMind_API"):
        ask_resp = _async_post(
            "/ask", {"question": "What was operating revenue in FY26?"}, cookies
        )
        stream_resp = _async_post(
            "/api/chat/stream", {"question": "What was operating revenue in FY26?"}, cookies
        )

    assert ask_resp.status_code == 200
    assert "842.50 crore" in ask_resp.json()["response"]

    assert stream_resp.status_code == 200
    stream_events = _parse_sse_events(stream_resp.text)
    result_events = [e for e in stream_events if e.get("type") == "result"]
    assert len(result_events) == 1
    assert "842.50 crore" in result_events[0]["response"]

    warning_messages = [
        rec.getMessage() for rec in caplog.records if rec.levelno >= logging.WARNING
    ]
    assert sum("append_history failed" in msg for msg in warning_messages) >= 2


@pytest.mark.parametrize(
    "slow_stage",
    ["check_cache", "embedding_load", "db_save", "agent_invoke"],
)
def test_slow_stream_does_not_block_concurrent_requests(
    isolated_app_env, monkeypatch, slow_stage
):
    """
    A 5s slow blocking operation in /api/chat/stream must NOT block another request
    on the single event loop (and check_cache must not serialize other streams).
    """
    cookies = isolated_app_env["cookies"]
    state_store_mod = isolated_app_env["state_store"]
    mock_state = isolated_app_env["mock_state"]

    slow_seconds = 5.0
    entered_evt = threading.Event()
    finished_evt = threading.Event()
    t_trigger: List[float] = [0.0]

    async def _run_concurrent_check():
        loop = asyncio.get_running_loop()
        transport = httpx.ASGITransport(app=main.app)

        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver", cookies=cookies
        ) as client:
            req2_results: Dict[str, Any] = {}
            req2_future: Dict[str, asyncio.Task] = {}

            async def _second_request():
                resp2 = await client.get("/history")
                req2_results["status"] = resp2.status_code
                req2_results["elapsed"] = time.perf_counter() - t_trigger[0]
                req2_results["still_running"] = not finished_evt.is_set()

            def _schedule_req2():
                req2_future["task"] = loop.create_task(_second_request())

            def _block_once():
                t_trigger[0] = time.perf_counter()
                entered_evt.set()
                loop.call_soon_threadsafe(_schedule_req2)
                time.sleep(slow_seconds)
                finished_evt.set()

            if slow_stage == "check_cache":
                first_call = True

                def slow_check_cache(*args, **kwargs):
                    nonlocal first_call
                    if first_call:
                        first_call = False
                        _block_once()
                    return (None, 0.0)

                monkeypatch.setattr("main.check_cache", slow_check_cache)
            elif slow_stage == "embedding_load":
                dummy = MagicMock()
                first_call = True

                def slow_get_embeddings():
                    nonlocal first_call
                    if first_call:
                        first_call = False
                        _block_once()
                    return dummy

                monkeypatch.setattr("main.get_embedding_model", slow_get_embeddings)
            elif slow_stage == "db_save":
                real_save_pending = state_store_mod.save_pending
                first_call = True

                def slow_save_pending(*args, **kwargs):
                    nonlocal first_call
                    if first_call:
                        first_call = False
                        _block_once()
                    return real_save_pending(*args, **kwargs)

                monkeypatch.setattr(state_store_mod, "save_pending", slow_save_pending)
            elif slow_stage == "agent_invoke":
                first_call = True

                def slow_invoke(*args, **kwargs):
                    nonlocal first_call
                    if first_call:
                        first_call = False
                        _block_once()
                    return mock_state

                monkeypatch.setattr("main.agent_app.invoke", slow_invoke)

            req1_task = asyncio.create_task(
                client.post(
                    "/api/chat/stream",
                    json={"question": f"Slow {slow_stage} concurrency test"},
                )
            )

            deadline = time.perf_counter() + 8.0
            while "task" not in req2_future and time.perf_counter() < deadline:
                await asyncio.sleep(0.01)

            assert "task" in req2_future, "Second request was never scheduled"
            await req2_future["task"]

            # Wait for slow first stream to finish cleanly before teardown
            resp1 = await req1_task
            assert resp1.status_code == 200
            return req2_results

    metrics = asyncio.run(_run_concurrent_check())
    print(
        f"[METRIC] second_request_elapsed={metrics['elapsed']:.4f}s "
        f"(slow_stage={slow_stage}, still_running={metrics['still_running']})"
    )
    assert metrics["status"] == 200
    assert metrics["still_running"] is True
    assert metrics["elapsed"] < 1.0


def test_concurrent_check_cache_does_not_queue_other_stream(isolated_app_env, monkeypatch):
    """
    Two concurrent /api/chat/stream requests must not queue behind a lock in check_cache.
    If request 1 stalls for 2.0s in check_cache, request 2's stream completes concurrently.
    """
    cookies = isolated_app_env["cookies"]
    req1_entered = threading.Event()
    release_req1 = threading.Event()

    def gated_check_cache(_embs, query, **kwargs):
        if "First slow stream" in query:
            req1_entered.set()
            release_req1.wait(timeout=5.0)
            return ("Cached slow answer", 0.95)
        return ("Cached fast answer", 0.97)

    monkeypatch.setattr("main.check_cache", gated_check_cache)

    async def _run():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver", cookies=cookies
        ) as client:
            t1 = asyncio.create_task(
                client.post("/api/chat/stream", json={"question": "First slow stream"})
            )
            deadline = time.perf_counter() + 2.0
            while not req1_entered.is_set() and time.perf_counter() < deadline:
                await asyncio.sleep(0.01)
            assert req1_entered.is_set(), "First stream blocked event loop before check_cache"

            t2_start = time.perf_counter()
            resp2 = await client.post(
                "/api/chat/stream", json={"question": "Second fast stream"}
            )
            t2_elapsed = time.perf_counter() - t2_start
            assert resp2.status_code == 200
            assert "Cached fast answer" in resp2.text
            assert not t1.done(), "Second stream queued until first finished"
            assert t2_elapsed < 1.0

            release_req1.set()
            resp1 = await t1
            assert resp1.status_code == 200

    asyncio.run(_run())


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
def test_real_asgi_disconnect_during_generation_saves_nothing(
    isolated_app_env, monkeypatch, spec_version
):
    """
    Sending a real ASGI http.disconnect message while agent_app.invoke runs must prevent
    writing history, pending responses, or cache even when the background work finishes later,
    for both ASGI spec < 2.4 and >= 2.4.
    """
    user_id = isolated_app_env["user_id"]
    raw_token = isolated_app_env["cookies"]["auditmind_session"]
    save_cache_mock = isolated_app_env["save_cache_mock"]
    mock_state = isolated_app_env["mock_state"]

    agent_started = threading.Event()
    allow_agent_finish = threading.Event()
    agent_finished = threading.Event()

    def slow_background_invoke(*args, **kwargs):
        agent_started.set()
        allow_agent_finish.wait(timeout=5.0)
        try:
            return mock_state
        finally:
            agent_finished.set()

    monkeypatch.setattr("main.agent_app.invoke", slow_background_invoke)

    async def _run_asgi_stream():
        receive_queue: asyncio.Queue = asyncio.Queue()
        await receive_queue.put(
            {
                "type": "http.request",
                "body": json.dumps({"question": "Generate audit report then disconnect"}).encode("utf-8"),
                "more_body": False,
            }
        )
        sent_messages: List[Dict[str, Any]] = []

        async def send(message: Dict[str, Any]) -> None:
            sent_messages.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": spec_version},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/chat/stream",
            "raw_path": b"/api/chat/stream",
            "query_string": b"",
            "headers": [
                (b"host", b"testserver"),
                (b"content-type", b"application/json"),
                (b"cookie", f"auditmind_session={raw_token}".encode("utf-8")),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 80),
        }

        app_task = asyncio.create_task(main.app(scope, receive_queue.get, send))

        deadline = time.perf_counter() + 5.0
        while not agent_started.is_set() and time.perf_counter() < deadline:
            await asyncio.sleep(0.01)
        assert agent_started.is_set(), "agent_app.invoke did not start in background thread"

        # Send a real ASGI disconnect event while background work is still running
        await receive_queue.put({"type": "http.disconnect"})
        await asyncio.sleep(0.05)

        # Let the background agent invocation finish AFTER client disconnect
        allow_agent_finish.set()
        await asyncio.wait_for(app_task, timeout=5.0)
        return sent_messages

    sent = asyncio.run(_run_asgi_stream())
    assert agent_finished.wait(timeout=5.0), "Background thread failed to complete"

    start_msg = next(m for m in sent if m.get("type") == "http.response.start")
    assert start_msg["status"] == 200
    full_body = b"".join(m.get("body", b"") for m in sent if m.get("type") == "http.response.body")
    assert b'"type": "result"' not in full_body

    assert _history_row_count(user_id) == 0
    assert _pending_row_count() == 0
    save_cache_mock.assert_not_called()


def test_real_asgi_disconnect_during_cache_check_saves_nothing(isolated_app_env, monkeypatch):
    """
    Disconnect during check_cache on ASGI >= 2.4 must skip saving cache-hit history.
    """
    user_id = isolated_app_env["user_id"]
    raw_token = isolated_app_env["cookies"]["auditmind_session"]
    save_cache_mock = isolated_app_env["save_cache_mock"]

    cache_started = threading.Event()
    allow_cache_finish = threading.Event()
    cache_finished = threading.Event()

    def slow_cache_hit(*args, **kwargs):
        cache_started.set()
        allow_cache_finish.wait(timeout=5.0)
        try:
            return ("Cached audit answer", 0.96)
        finally:
            cache_finished.set()

    monkeypatch.setattr("main.check_cache", slow_cache_hit)

    async def _run_asgi_cache_disconnect():
        receive_queue: asyncio.Queue = asyncio.Queue()
        await receive_queue.put(
            {
                "type": "http.request",
                "body": json.dumps({"question": "Cached disconnect check"}).encode("utf-8"),
                "more_body": False,
            }
        )
        sent_messages: List[Dict[str, Any]] = []

        async def send(message: Dict[str, Any]) -> None:
            sent_messages.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/chat/stream",
            "raw_path": b"/api/chat/stream",
            "query_string": b"",
            "headers": [
                (b"host", b"testserver"),
                (b"content-type", b"application/json"),
                (b"cookie", f"auditmind_session={raw_token}".encode("utf-8")),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 80),
        }

        app_task = asyncio.create_task(main.app(scope, receive_queue.get, send))
        deadline = time.perf_counter() + 5.0
        while not cache_started.is_set() and time.perf_counter() < deadline:
            await asyncio.sleep(0.01)
        assert cache_started.is_set()

        await receive_queue.put({"type": "http.disconnect"})
        await asyncio.sleep(0.02)
        allow_cache_finish.set()
        await asyncio.wait_for(app_task, timeout=5.0)
        return sent_messages

    sent = asyncio.run(_run_asgi_cache_disconnect())
    assert cache_finished.wait(timeout=5.0)
    full_body = b"".join(m.get("body", b"") for m in sent if m.get("type") == "http.response.body")
    assert b'"type": "cached"' not in full_body
    assert _history_row_count(user_id) == 0
    assert _pending_row_count() == 0
    save_cache_mock.assert_not_called()


def test_app_html_guards_pdfjs_worker_init():
    """app.html must guard pdfjsLib.GlobalWorkerOptions when CDN assets fail to load."""
    app_html_path = os.path.join(os.path.dirname(__file__), "..", "static", "app.html")
    with open(app_html_path, "r", encoding="utf-8") as f:
        html = f.read()
    assert "GlobalWorkerOptions.workerSrc" in html
    assert "typeof window.pdfjsLib !== 'undefined'" in html
