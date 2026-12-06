"""
tests/test_state_store.py — Unit tests for core/state_store.py

Design:
  - Each test runs against a fresh temporary SQLite database (via set_db_path +
    init_db) so it never touches the production DB.
  - Only core.state_store and core.db are imported — main.py is NOT imported,
    avoiding the network/model initialisation that caused the previous hang.
  - The 'embeddings' key injected by get_pending() is skipped because
    get_embedding_model() would trigger a heavy model download in CI.
    We monkey-patch core.search.get_embedding_model to return a sentinel object.
"""

import json
import os
import sys
import time
import types

import pytest

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    """Redirect all DB operations to a fresh temp file for every test."""
    db_file = str(tmp_path / "test_state.db")

    # Import db first so set_db_path exists before state_store is used
    import core.db as db_mod
    db_mod.set_db_path(db_file)
    db_mod.init_db()

    # Stub out get_embedding_model in core.search so get_pending() does not
    # try to load a 400 MB model during tests.  We always inject into
    # sys.modules directly (bypasses monkeypatch.setattr dotted-path lookup
    # which trips over core.__init__ not re-exporting submodules).
    sentinel = object()
    fake_search = types.ModuleType("core.search")
    fake_search.get_embedding_model = lambda: sentinel
    # Save old module (may be real core.search if previously imported)
    old_search = sys.modules.get("core.search")
    sys.modules["core.search"] = fake_search

    # Re-import state_store fresh (clear from sys.modules so it picks up new DB path)
    sys.modules.pop("core.state_store", None)

    yield db_file

    # Teardown: restore sys.modules and default DB path
    if old_search is None:
        sys.modules.pop("core.search", None)
    else:
        sys.modules["core.search"] = old_search

    sys.modules.pop("core.state_store", None)

    default_db = os.path.join(
        os.path.dirname(os.path.dirname(db_mod.__file__)), "db", "auditmind.db"
    )
    db_mod.set_db_path(default_db)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _ss():
    """Return a freshly imported state_store module (picks up current DB path)."""
    import importlib
    import core.state_store as ss
    return ss


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_save_and_fetch_pending():
    """save_pending() persists and get_pending() returns the entry with correct fields."""
    ss = _ss()

    payload = {
        "question": "What is revenue?",
        "response": "Revenue is ...",
        "document_filter": "doc_a",
        "top_score": 0.95,
        "user_id": 7,
        "confidence_level": "high",
        "confidence_score": 90,
        "embeddings": object(),  # will be stripped by save_pending
    }
    ss.save_pending("test-id-001", user_id=7, payload=payload, ttl_seconds=3600)

    # Simulate a different "worker" by clearing the module-level cache (none exists)
    # and fetching fresh — same SQLite file, different call.
    result = ss.get_pending("test-id-001")

    assert result is not None, "get_pending returned None after save_pending"
    assert result["question"] == "What is revenue?"
    assert result["response"] == "Revenue is ..."
    assert result["user_id"] == 7
    assert result["confidence_level"] == "high"
    # embeddings key should have been re-injected (sentinel object from stub)
    assert "embeddings" in result


def test_expired_pending_returns_none():
    """An entry saved with ttl_seconds=1 must return None after 2 seconds."""
    ss = _ss()

    ss.save_pending("test-id-expired", user_id=0, payload={"question": "q"}, ttl_seconds=1)
    time.sleep(2)

    result = ss.get_pending("test-id-expired")
    assert result is None, f"Expected None for expired entry, got: {result}"


def test_history_order():
    """append_history() stores entries; get_history() returns them in insertion order."""
    ss = _ss()

    for i in range(3):
        ss.append_history(user_id=1, session_key="default", entry={
            "id": f"h-{i}",
            "question": f"Q{i}",
            "response": f"A{i}",
            "cached": False,
        })

    hist = ss.get_history(user_id=1, session_key="default")
    assert len(hist) == 3
    assert hist[0]["id"] == "h-0"
    assert hist[1]["id"] == "h-1"
    assert hist[2]["id"] == "h-2"


def test_history_trimming():
    """trim_history() keeps only the most recent keep_last entries."""
    ss = _ss()

    for i in range(5):
        ss.append_history(user_id=2, session_key="default", entry={
            "id": f"t-{i}", "question": f"Q{i}", "response": f"A{i}", "cached": False,
        })

    ss.trim_history(user_id=2, session_key="default", keep_last=3)

    hist = ss.get_history(user_id=2, session_key="default")
    assert len(hist) == 3
    # The last 3 entries should be t-2, t-3, t-4
    ids = [h["id"] for h in hist]
    assert "t-2" in ids
    assert "t-3" in ids
    assert "t-4" in ids
    assert "t-0" not in ids
    assert "t-1" not in ids


def test_purge_removes_only_expired():
    """purge_expired() deletes expired rows but leaves non-expired rows intact."""
    ss = _ss()

    # Save one entry that expires immediately (ttl=1) and one that doesn't (ttl=3600)
    ss.save_pending("will-expire", user_id=0, payload={"question": "old"}, ttl_seconds=1)
    ss.save_pending("will-stay", user_id=0, payload={"question": "new"}, ttl_seconds=3600)

    time.sleep(2)

    ss.purge_expired()

    assert ss.get_pending("will-expire") is None, "Expired entry should be purged"
    result = ss.get_pending("will-stay")
    assert result is not None, "Non-expired entry should survive purge"
    assert result["question"] == "new"


def test_delete_pending():
    """delete_pending() removes exactly the targeted entry."""
    ss = _ss()

    ss.save_pending("del-me", user_id=0, payload={"question": "gone"}, ttl_seconds=3600)
    ss.save_pending("keep-me", user_id=0, payload={"question": "here"}, ttl_seconds=3600)

    ss.delete_pending("del-me")

    assert ss.get_pending("del-me") is None
    assert ss.get_pending("keep-me") is not None


def test_clear_all_history():
    """clear_all_history() removes every row regardless of user."""
    ss = _ss()

    for uid in (1, 2, 3):
        ss.append_history(uid, "default", {"id": f"uid{uid}", "question": "q", "response": "a", "cached": False})

    ss.clear_all_history()

    for uid in (1, 2, 3):
        assert ss.get_history(uid, "default") == []
