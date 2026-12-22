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
import sys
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
os.environ["OCR_CACHE_DISABLED"] = "1"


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
