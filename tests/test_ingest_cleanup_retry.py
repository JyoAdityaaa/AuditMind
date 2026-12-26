import logging
import os
import sys
import uuid
from unittest.mock import MagicMock

import pytest
from qdrant_client import QdrantClient, models

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import core.db as db_mod
import core.ingest_jobs as ingest_jobs_mod
import core.search as search_mod


@pytest.fixture
def isolated_cleanup_env(tmp_path, monkeypatch):
    db_file = tmp_path / "cleanup_test.db"
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(db_mod, "_DB_PATH", str(db_file))
    monkeypatch.setenv("AUDITMIND_DB_PATH", str(db_file))
    monkeypatch.setenv("QDRANT_URL", "http://localhost:6333")
    monkeypatch.setenv("QDRANT_API_KEY", "test-key")
    monkeypatch.chdir(tmp_path)
    db_mod.init_db()

    qc = QdrantClient(":memory:")
    qc.create_collection(
        collection_name=ingest_jobs_mod.QDRANT_COLLECTION,
        vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE),
    )
    monkeypatch.setattr(search_mod, "client", qc)
    monkeypatch.setattr("core.ingest_jobs.time.sleep", lambda *a, **k: None)
    return {"db": db_file, "data_dir": data_dir, "qdrant": qc}


def test_ensure_payload_indexes_includes_ingest_job_id(monkeypatch):
    mock_qc = MagicMock()
    monkeypatch.setattr(search_mod, "qdrant_url", "http://localhost:6333")
    monkeypatch.setattr(search_mod, "qdrant_api_key", "test-key")

    search_mod.ensure_payload_indexes(mock_qc)

    calls = [
        (kw.get("field_name"), kw.get("field_schema"))
        for _, kw in mock_qc.create_payload_index.call_args_list
    ]
    assert ("ingest_job_id", "keyword") in calls
    for expected_kw in ("doc_id", "doc_name", "source_file", "source_type", "report_type", "group_id"):
        assert (expected_kw, "keyword") in calls
    assert ("page", "integer") in calls


def test_partial_cleanup_failure_logs_error_and_retries_on_recovery(isolated_cleanup_env, monkeypatch, caplog):
    qc = isolated_cleanup_env["qdrant"]
    good_jid = "good-job-1"
    bad_jid = "bad-job-1"

    ingest_jobs_mod.create_job(good_jid, 1, "good.pdf", pages_total=1)
    ingest_jobs_mod.update_job(good_jid, status="done", stage="done", pages_done=1)
    ingest_jobs_mod.create_job(bad_jid, 1, "bad.pdf", pages_total=2)
    ingest_jobs_mod.update_job(bad_jid, status="failed", stage="failed", error="boom")

    qc.upsert(
        collection_name=ingest_jobs_mod.QDRANT_COLLECTION,
        points=[
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector=[0.1, 0.2, 0.3, 0.4],
                payload={"doc_id": "good", "source_file": "good.pdf", "ingest_job_id": good_jid, "text": "keep"},
            ),
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector=[0.5, 0.5, 0.1, 0.2],
                payload={"doc_id": "bad", "source_file": "bad.pdf", "ingest_job_id": bad_jid, "text": "partial"},
            ),
        ],
    )

    class _FailingClient:
        def delete(self, *args, **kwargs):
            raise RuntimeError("simulated Qdrant 503 failure")

    monkeypatch.setattr("qdrant_client.QdrantClient", lambda *a, **k: _FailingClient())
    caplog.set_level(logging.ERROR, logger="AuditMind_IngestJobs")

    ingest_jobs_mod._cleanup_partial_for_job("bad.pdf", bad_jid)

    # Error must be logged (never silently skipped) and queued for retry
    assert any(
        rec.levelno == logging.ERROR and "bad-job-1" in rec.getMessage()
        for rec in caplog.records
    )
    with db_mod.get_conn() as conn:
        pending = [dict(r) for r in conn.execute("SELECT * FROM pending_qdrant_cleanups").fetchall()]
    assert len(pending) == 1
    assert pending[0]["cleanup_kind"] == "job"
    assert pending[0]["job_id"] == bad_jid
    assert pending[0]["attempts"] == 1

    # Partial point still exists before retry
    before_pts, _ = qc.scroll(ingest_jobs_mod.QDRANT_COLLECTION, limit=20, with_payload=True)
    assert len(before_pts) == 2

    # Subsequent retry via recover_interrupted_jobs clears pending cleanup & partial points
    monkeypatch.setattr("qdrant_client.QdrantClient", lambda *a, **k: qc)
    rec = ingest_jobs_mod.recover_interrupted_jobs()
    assert len(rec["retried_cleanups"]["succeeded"]) == 1
    assert rec["retried_cleanups"]["failed"] == []

    after_pts, _ = qc.scroll(ingest_jobs_mod.QDRANT_COLLECTION, limit=20, with_payload=True)
    assert len(after_pts) == 1
    assert after_pts[0].payload["ingest_job_id"] == good_jid

    with db_mod.get_conn() as conn:
        rem = conn.execute("SELECT COUNT(*) FROM pending_qdrant_cleanups").fetchone()[0]
    assert rem == 0


def test_stale_cleanup_retry_preserves_newest_done_job(isolated_cleanup_env, monkeypatch):
    qc = isolated_cleanup_env["qdrant"]
    fn = "report.pdf"
    j1, j2, j3 = "job-v1", "job-v2", "job-v3"

    for jid in (j1, j2, j3):
        ingest_jobs_mod.create_job(jid, 1, fn, pages_total=1)
        ingest_jobs_mod.update_job(jid, status="done", stage="done", pages_done=1)

    qc.upsert(
        collection_name=ingest_jobs_mod.QDRANT_COLLECTION,
        points=[
            models.PointStruct(id=str(uuid.uuid4()), vector=[0.1, 0.1, 0.1, 0.1], payload={"doc_id": "report", "source_file": fn, "ingest_job_id": j1, "text": "v1"}),
            models.PointStruct(id=str(uuid.uuid4()), vector=[0.2, 0.2, 0.2, 0.2], payload={"doc_id": "report", "source_file": fn, "ingest_job_id": j2, "text": "v2"}),
            models.PointStruct(id=str(uuid.uuid4()), vector=[0.3, 0.3, 0.3, 0.3], payload={"doc_id": "report", "source_file": fn, "ingest_job_id": j3, "text": "v3"}),
        ],
    )

    # Queue stale cleanup recorded against j2, while j3 subsequently completed later
    ingest_jobs_mod._queue_pending_cleanup("stale", fn, "report", j2, "transient failure")
    monkeypatch.setattr("qdrant_client.QdrantClient", lambda *a, **k: qc)

    res = ingest_jobs_mod.retry_pending_qdrant_cleanups()
    assert len(res["succeeded"]) == 1
    assert res["failed"] == []

    after_pts, _ = qc.scroll(ingest_jobs_mod.QDRANT_COLLECTION, limit=20, with_payload=True)
    assert [p.payload["ingest_job_id"] for p in after_pts] == [j3]


def test_execute_qdrant_delete_self_heals_missing_ingest_job_id_index(monkeypatch):
    calls = {"del": 0, "idx": 0}

    class _IndexRepairClient:
        def delete(self, *args, **kwargs):
            calls["del"] += 1
            if calls["del"] == 1:
                raise RuntimeError('400 Bad request: Index required for "ingest_job_id"')
            return {"status": "ok"}

    monkeypatch.setattr(
        search_mod,
        "ensure_payload_indexes",
        lambda c=None: calls.__setitem__("idx", calls["idx"] + 1),
    )
    f = ingest_jobs_mod._build_qdrant_cleanup_filter("job", "x.pdf", "x", "jid-1")
    err = ingest_jobs_mod._execute_qdrant_delete(_IndexRepairClient(), "audit_documents", f, "http://x", "k")
    assert err is None
    assert calls["idx"] == 1
    assert calls["del"] == 2
