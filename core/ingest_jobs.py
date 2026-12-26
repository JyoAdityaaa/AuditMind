"""
core/ingest_jobs.py — Non-blocking document ingestion job queue and worker.

Manages the ingest_jobs table in SQLite, background worker execution,
incremental progress reporting across stages (classify, ocr, chunk, embed, index),
warning collection, 180s timeout handling, and partial Qdrant cleanup on failure.
"""

import gc
import json
import logging
import os
import re
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

from core.db import get_conn
from core.search import QDRANT_COLLECTION

logger = logging.getLogger("AuditMind_IngestJobs")

_worker_lock = threading.Lock()
_worker_thread_handle: Optional[threading.Thread] = None
_cleanup_ctx = threading.local()


def get_backup_file_path(data_dir: str, job_id: str, filename: str) -> str:
    """Return deterministic path for the backup of a pre-existing file being replaced by job_id."""
    return os.path.join(data_dir, f".backup_{job_id}_{filename}")


def _restore_file_backup(filename: str, job_id: Optional[str]) -> None:
    """Restore an existing good copy in data/ if a replacement upload failed."""
    if not job_id:
        return
    data_dir = os.path.join(os.getcwd(), "data")
    backup_path = get_backup_file_path(data_dir, job_id, filename)
    target_path = os.path.join(data_dir, filename)
    if os.path.exists(backup_path):
        last_exc: Optional[Exception] = None
        for attempt in range(5):
            try:
                os.replace(backup_path, target_path)
                logger.info("Restored existing file '%s' from backup after failed job %s.", filename, job_id)
                return
            except PermissionError as exc:
                last_exc = exc
                gc.collect()
                threading.Event().wait(0.05 * (attempt + 1))
            except Exception as exc:
                last_exc = exc
                break
        logger.warning("Failed to restore backup for '%s' (job %s): %s", filename, job_id, last_exc)


def _discard_file_backup(filename: str, job_id: Optional[str]) -> None:
    """Remove temporary pre-existing file backup once replacement succeeds."""
    if not job_id:
        return
    data_dir = os.path.join(os.getcwd(), "data")
    backup_path = get_backup_file_path(data_dir, job_id, filename)
    if os.path.exists(backup_path):
        try:
            os.remove(backup_path)
        except Exception as exc:
            logger.debug("Failed to remove temporary backup '%s': %s", backup_path, exc)


def create_job(job_id: str, user_id: int, filename: str, pages_total: int = 0) -> str:
    """Creates a new queued ingestion job in SQLite."""
    now = time.time()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO ingest_jobs (
                job_id, user_id, filename, status, stage,
                pages_done, pages_total, warnings_json, error,
                created_at, updated_at
            ) VALUES (?, ?, ?, 'queued', 'queued', 0, ?, NULL, NULL, ?, ?)
            """,
            (job_id, user_id, filename, pages_total, now, now)
        )
    logger.info("Created ingest job %s for file '%s' (user_id=%d)", job_id, filename, user_id)
    return job_id


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    """
    Retrieves job status from SQLite.
    If the job is 'running' and updated_at is older than INGEST_STALE_SECONDS (default 300),
    marks it failed with a clear message and cleans up partial Qdrant points.
    """
    timed_out_now = False
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM ingest_jobs WHERE job_id = ?", (job_id,)).fetchone()
        if not row:
            return None
        job = dict(row)

        now = time.time()
        stale_limit = float(os.getenv("INGEST_STALE_SECONDS", "300"))
        # timeout check while running
        if job["status"] == "running" and (now - job["updated_at"] > stale_limit):
            err_msg = f"Job timed out: no progress reported for over {int(stale_limit)} seconds."
            logger.warning("Job %s timed out after %.1fs of inactivity (limit %.1fs)", job_id, now - job["updated_at"], stale_limit)
            conn.execute(
                """
                UPDATE ingest_jobs
                SET status = 'failed', stage = 'failed', error = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (err_msg, now, job_id)
            )
            timed_out_now = True
            job["status"] = "failed"
            job["stage"] = "failed"
            job["error"] = err_msg
            job["updated_at"] = now

    if timed_out_now:
        _cleanup_partial_for_job(job["filename"], job_id)
        _restore_file_backup(job["filename"], job_id)

    if job.get("warnings_json"):
        try:
            job["warnings"] = json.loads(job["warnings_json"])
        except Exception:
            job["warnings"] = []
    else:
        job["warnings"] = []

    return job


def update_job(
    job_id: str,
    status: Optional[str] = None,
    stage: Optional[str] = None,
    pages_done: Optional[int] = None,
    pages_total: Optional[int] = None,
    warnings: Optional[List[str]] = None,
    error: Optional[str] = None
) -> None:
    """Updates job fields and sets updated_at = time.time()."""
    now = time.time()
    fields = ["updated_at = ?"]
    params = [now]

    if status is not None:
        fields.append("status = ?")
        params.append(status)
    if stage is not None:
        fields.append("stage = ?")
        params.append(stage)
    if pages_done is not None:
        fields.append("pages_done = ?")
        params.append(pages_done)
    if pages_total is not None:
        fields.append("pages_total = ?")
        params.append(pages_total)
    if warnings is not None:
        fields.append("warnings_json = ?")
        params.append(json.dumps(warnings))
    if error is not None:
        fields.append("error = ?")
        params.append(error)

    params.append(job_id)
    with get_conn() as conn:
        conn.execute(
            f"UPDATE ingest_jobs SET {', '.join(fields)} WHERE job_id = ?",
            tuple(params)
        )


def _is_transient_qdrant_error(exc: Exception) -> bool:
    """Return True if exc looks like a transient Qdrant network/TLS socket error."""
    msg = str(exc).lower()
    markers = (
        "10054", "10053", "10060", "forcibly closed", "connection reset",
        "connection aborted", "connection error", "connecterror",
        "responsehandlingexception", "socket", "getaddrinfo", "11001", "11002",
        "timeout", "timed out", "remoteprotocolerror", "remotepathreset", "broken pipe",
    )
    return any(m in msg for m in markers)


def _cleanup_partial_for_job(filename: str, job_id: Optional[str]) -> None:
    """Invoke cleanup_partial_qdrant scoped to job_id so existing good documents are never deleted."""
    prev = getattr(_cleanup_ctx, "job_id", None)
    _cleanup_ctx.job_id = job_id
    try:
        cleanup_partial_qdrant(filename)
    finally:
        _cleanup_ctx.job_id = prev


def _has_completed_job_for_file(filename: str) -> bool:
    """Return True if SQLite already records a completed ('done') ingestion for filename."""
    try:
        with get_conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM ingest_jobs WHERE filename = ? AND status = 'done' LIMIT 1",
                (filename,),
            ).fetchone()
            return bool(row)
    except Exception:
        return False


def _ensure_pending_cleanups_table(conn) -> None:
    """Create pending_qdrant_cleanups if opened against a DB created prior to init_db."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS pending_qdrant_cleanups (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            cleanup_kind TEXT    NOT NULL CHECK(cleanup_kind IN ('job', 'doc', 'stale')),
            filename     TEXT    NOT NULL,
            doc_id       TEXT    NOT NULL,
            job_id       TEXT    NOT NULL DEFAULT '',
            attempts     INTEGER NOT NULL DEFAULT 1,
            last_error   TEXT,
            created_at   REAL    NOT NULL,
            updated_at   REAL    NOT NULL,
            UNIQUE(cleanup_kind, filename, job_id)
        )
        """
    )


def _queue_pending_cleanup(
    cleanup_kind: str,
    filename: str,
    doc_id: str,
    job_id: Optional[str],
    error_text: str,
) -> None:
    """Persist a failed Qdrant cleanup in SQLite so startup or later worker cycles retry it."""
    now = time.time()
    norm_jid = job_id or ""
    with get_conn() as conn:
        _ensure_pending_cleanups_table(conn)
        conn.execute(
            """
            INSERT INTO pending_qdrant_cleanups (
                cleanup_kind, filename, doc_id, job_id, attempts, last_error, created_at, updated_at
            ) VALUES (?, ?, ?, ?, 1, ?, ?, ?)
            ON CONFLICT(cleanup_kind, filename, job_id) DO UPDATE SET
                attempts = pending_qdrant_cleanups.attempts + 1,
                last_error = excluded.last_error,
                updated_at = excluded.updated_at
            """,
            (cleanup_kind, filename, doc_id, norm_jid, error_text, now, now),
        )


def _clear_pending_cleanup_for(cleanup_kind: str, filename: str, job_id: Optional[str] = None) -> None:
    """Remove resolved pending cleanup entries after a later deletion succeeds."""
    with get_conn() as conn:
        _ensure_pending_cleanups_table(conn)
        if job_id is None:
            conn.execute(
                "DELETE FROM pending_qdrant_cleanups WHERE cleanup_kind = ? AND filename = ?",
                (cleanup_kind, filename),
            )
        else:
            conn.execute(
                "DELETE FROM pending_qdrant_cleanups WHERE cleanup_kind = ? AND filename = ? AND job_id = ?",
                (cleanup_kind, filename, job_id),
            )


def _build_qdrant_cleanup_filter(cleanup_kind: str, filename: str, doc_id: str, job_id: str):
    """Build the Qdrant filter selector matching a job, orphaned doc, or stale prior chunks."""
    from qdrant_client import models

    if cleanup_kind == "job":
        return models.Filter(
            must=[models.FieldCondition(key="ingest_job_id", match=models.MatchValue(value=job_id))]
        )
    doc_match = models.Filter(
        should=[
            models.FieldCondition(key="source_file", match=models.MatchValue(value=filename)),
            models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
        ]
    )
    if cleanup_kind == "stale":
        return models.Filter(
            must=[doc_match],
            must_not=[models.FieldCondition(key="ingest_job_id", match=models.MatchValue(value=job_id))],
        )
    return doc_match


def _execute_qdrant_delete(
    client,
    collection_name: str,
    points_filter,
    qdrant_url: Optional[str],
    qdrant_api_key: Optional[str],
) -> Optional[Exception]:
    """
    Delete points matching points_filter with transient retries and automatic index self-heal.
    Returns None on success or the final Exception on failure.
    """
    from qdrant_client import QdrantClient, models

    last_err: Optional[Exception] = None
    index_repaired = False
    for attempt in range(3):
        try:
            client.delete(
                collection_name=collection_name,
                points_selector=models.FilterSelector(filter=points_filter),
            )
            return None
        except Exception as del_err:
            last_err = del_err
            err_lower = str(del_err).lower()
            if ("index required" in err_lower or "ingest_job_id" in err_lower) and not index_repaired:
                index_repaired = True
                try:
                    from core.search import ensure_payload_indexes
                    ensure_payload_indexes(client)
                    client.delete(
                        collection_name=collection_name,
                        points_selector=models.FilterSelector(filter=points_filter),
                    )
                    return None
                except Exception as retry_idx_err:
                    last_err = retry_idx_err
            if _is_transient_qdrant_error(last_err) and attempt < 2:
                time.sleep(0.5 * (2 ** attempt))
                client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
            else:
                break
    return last_err


def cleanup_partial_qdrant(filename: str) -> None:
    """
    Cleans up partial Qdrant points written by the failing/aborted job.
    When scoped to an active job_id, deletes ONLY points tagged with that ingest_job_id
    so any previously indexed good copy of the document remains untouched.
    Any cleanup failure is logged as an error and queued in SQLite for retry.
    """
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    collection_name = QDRANT_COLLECTION
    doc_id = os.path.splitext(filename)[0]
    target_job_id = getattr(_cleanup_ctx, "job_id", None)

    if not target_job_id and _has_completed_job_for_file(filename):
        logger.info("Skipping broad Qdrant cleanup for '%s' to protect existing indexed copy.", filename)
        return

    cleanup_kind = "job" if target_job_id else "doc"
    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        points_filter = _build_qdrant_cleanup_filter(cleanup_kind, filename, doc_id, target_job_id or "")
        del_err = _execute_qdrant_delete(client, collection_name, points_filter, qdrant_url, qdrant_api_key)
        if del_err is None:
            _clear_pending_cleanup_for(cleanup_kind, filename, target_job_id or "")
            if target_job_id:
                logger.info("Cleaned up partial Qdrant points for '%s' (job=%s).", filename, target_job_id)
            else:
                logger.info("Cleaned up partial Qdrant points for '%s'.", filename)
            return

        logger.error(
            "Qdrant %s cleanup failed for '%s' (job=%s); queued for retry: %s",
            cleanup_kind, filename, target_job_id or "-", del_err,
        )
        _queue_pending_cleanup(cleanup_kind, filename, doc_id, target_job_id, str(del_err))
    except Exception as e:
        logger.error(
            "Qdrant %s cleanup error for '%s' (job=%s); queued for retry: %s",
            cleanup_kind, filename, target_job_id or "-", e,
        )
        _queue_pending_cleanup(cleanup_kind, filename, doc_id, target_job_id, str(e))


def retry_pending_qdrant_cleanups() -> Dict[str, Any]:
    """
    Retry any previously failed Qdrant cleanups recorded in pending_qdrant_cleanups.
    Returns counts/lists of succeeded and still-failing entries.
    """
    with get_conn() as conn:
        _ensure_pending_cleanups_table(conn)
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM pending_qdrant_cleanups ORDER BY created_at ASC"
            ).fetchall()
        ]

    if not rows:
        return {"succeeded": [], "failed": []}

    succeeded: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    collection_name = QDRANT_COLLECTION

    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
    except Exception as init_err:
        logger.error("Retry pending Qdrant cleanups failed to initialize client (%d pending): %s", len(rows), init_err)
        now = time.time()
        with get_conn() as conn:
            for row in rows:
                conn.execute(
                    "UPDATE pending_qdrant_cleanups SET attempts = attempts + 1, last_error = ?, updated_at = ? WHERE id = ?",
                    (str(init_err), now, row["id"]),
                )
                failed.append({"id": row["id"], "kind": row["cleanup_kind"], "filename": row["filename"], "job_id": row["job_id"], "error": str(init_err)})
        return {"succeeded": succeeded, "failed": failed}

    for row in rows:
        rid = row["id"]
        kind = row["cleanup_kind"]
        fn = row["filename"]
        doc_id = row["doc_id"]
        jid = row["job_id"]
        drop_without_delete = False
        effective_jid = jid

        with get_conn() as conn:
            if kind == "job":
                j_row = conn.execute("SELECT status FROM ingest_jobs WHERE job_id = ?", (jid,)).fetchone()
                if j_row and j_row["status"] == "done":
                    drop_without_delete = True
            elif kind == "doc":
                if _has_completed_job_for_file(fn):
                    drop_without_delete = True
            elif kind == "stale":
                latest_done = conn.execute(
                    "SELECT job_id FROM ingest_jobs WHERE filename = ? AND status = 'done' ORDER BY updated_at DESC LIMIT 1",
                    (fn,),
                ).fetchone()
                if not latest_done:
                    drop_without_delete = True
                else:
                    effective_jid = latest_done["job_id"]

        if drop_without_delete:
            with get_conn() as conn:
                conn.execute("DELETE FROM pending_qdrant_cleanups WHERE id = ?", (rid,))
            succeeded.append({"id": rid, "kind": kind, "filename": fn, "job_id": effective_jid, "dropped": True})
            continue

        points_filter = _build_qdrant_cleanup_filter(kind, fn, doc_id, effective_jid)
        del_err = _execute_qdrant_delete(client, collection_name, points_filter, qdrant_url, qdrant_api_key)
        if del_err is None:
            with get_conn() as conn:
                conn.execute("DELETE FROM pending_qdrant_cleanups WHERE id = ?", (rid,))
            logger.info("Retried Qdrant %s cleanup succeeded for '%s' (job=%s).", kind, fn, effective_jid or "-")
            succeeded.append({"id": rid, "kind": kind, "filename": fn, "job_id": effective_jid})
        else:
            now = time.time()
            logger.error(
                "Retried Qdrant %s cleanup failed for '%s' (job=%s, attempt=%d): %s",
                kind, fn, effective_jid or "-", int(row.get("attempts", 1)) + 1, del_err,
            )
            with get_conn() as conn:
                conn.execute(
                    "UPDATE pending_qdrant_cleanups SET attempts = attempts + 1, last_error = ?, updated_at = ? WHERE id = ?",
                    (str(del_err), now, rid),
                )
            failed.append({"id": rid, "kind": kind, "filename": fn, "job_id": effective_jid, "error": str(del_err)})

    return {"succeeded": succeeded, "failed": failed}


def start_worker() -> None:
    """Spawns the background ingestion worker thread if not already running."""
    global _worker_thread_handle
    if _worker_lock.acquire(blocking=False):
        try:
            _worker_thread_handle = threading.Thread(
                target=_worker_loop,
                daemon=True,
                name="AuditMind_IngestWorker"
            )
            _worker_thread_handle.start()
        except Exception:
            _worker_lock.release()
            raise


def _worker_loop() -> None:
    """Single-worker loop per process. Processes queued jobs one at a time."""
    try:
        while True:
            job = None
            with get_conn() as conn:
                row = conn.execute(
                    "SELECT * FROM ingest_jobs WHERE status = 'queued' ORDER BY created_at ASC LIMIT 1"
                ).fetchone()
                if row:
                    job = dict(row)
                    conn.execute(
                        "UPDATE ingest_jobs SET status = 'running', stage = 'starting', updated_at = ? WHERE job_id = ?",
                        (time.time(), job["job_id"])
                    )

            if not job:
                break

            process_ingest_job(job)
        try:
            retry_pending_qdrant_cleanups()
        except Exception as retry_err:
            logger.error("Pending Qdrant cleanup retry failed in worker loop: %s", retry_err)
    finally:
        _worker_lock.release()


def is_job_running(job_id: str) -> bool:
    """Reads current job status directly from SQLite."""
    with get_conn() as conn:
        row = conn.execute("SELECT status FROM ingest_jobs WHERE job_id = ?", (job_id,)).fetchone()
        return bool(row and row["status"] == "running")


def _guard_running(job_id: str, filename: str) -> bool:
    """
    Race guard: reads job status from SQLite.
    If not running, stops, deletes any points this job wrote, restores backup if any, and returns False.
    """
    if not is_job_running(job_id):
        logger.warning("Race guard: Job %s is no longer running. Stopping worker and cleaning up.", job_id)
        _cleanup_partial_for_job(filename, job_id)
        _restore_file_backup(filename, job_id)
        return False
    return True


def process_ingest_job(job: Dict[str, Any]) -> None:
    """
    Executes the ingestion pipeline for a single job:
    classify -> ocr -> chunk -> embed -> index -> done.
    Updates pages_done and updated_at after every page and stage.
    """
    job_id = job["job_id"]
    filename = job["filename"]
    data_dir = os.path.join(os.getcwd(), "data")
    file_path = os.path.join(data_dir, filename)

    logger.info("Starting ingestion processing for job %s ('%s')", job_id, filename)

    pages_total = 1
    try:
        is_pdf = filename.lower().endswith(".pdf")

        # If already marked failed or cancelled before starting, stop immediately
        with get_conn() as conn:
            row = conn.execute("SELECT status FROM ingest_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row and row["status"] != "running" and row["status"] != "queued":
                logger.warning("Job %s is not running or queued (status=%s). Stopping worker.", job_id, row["status"])
                _cleanup_partial_for_job(filename, job_id)
                _restore_file_backup(filename, job_id)
                return

        # Stage 1: Classify (always close fitz handle before later stages or rollback)
        if is_pdf:
            import fitz
            from core.page_classifier import classify_page
            with fitz.open(file_path) as doc:
                pages_total = max(1, len(doc))
            update_job(job_id, status="running", stage="classify", pages_total=pages_total, pages_done=0)
            if not _guard_running(job_id, filename):
                return
            with fitz.open(file_path) as doc:
                for idx in range(pages_total):
                    classify_page(doc[idx])
                    update_job(job_id, stage="classify", pages_done=idx + 1)
        else:
            update_job(job_id, status="running", stage="classify", pages_total=pages_total, pages_done=0)
            if not _guard_running(job_id, filename):
                return
            update_job(job_id, stage="classify", pages_done=pages_total)

        def ocr_progress_cb(done: int, total: int) -> None:
            update_job(job_id, stage="ocr", pages_done=done, pages_total=pages_total)

        # Stage 2/3: Chunk (sole OCR pass runs inside chunk_document via ocr_progress_cb)
        if not _guard_running(job_id, filename):
            return
        update_job(job_id, stage="chunk", pages_done=0)
        from core.chunker import chunk_document, IncompleteExtractionError
        chunks = chunk_document(file_path, max_chars=1200, overlap_chars=200, ocr_progress_callback=ocr_progress_cb)

        content_chunks = [c for c in (chunks or []) if c.get("source_type") != "document_card"]
        if not chunks or not content_chunks:
            raise IncompleteExtractionError(
                f"Incomplete extraction: uploaded file '{filename}' yielded no readable content (0 of {pages_total} pages processed).",
                pages_processed=0,
                pages_total=pages_total,
            )

        update_job(job_id, stage="chunk", pages_done=pages_total)

        # Stage 4: Embed
        if not _guard_running(job_id, filename):
            return
        update_job(job_id, stage="embed", pages_done=pages_total)
        from core.search import get_embedding_model
        embed_model = get_embedding_model()
        texts_to_embed = [c["embed_text"] for c in chunks]
        vectors = []
        for i in range(0, len(texts_to_embed), 20):
            if not _guard_running(job_id, filename):
                return
            batch = texts_to_embed[i:i + 20]
            batch_vecs = embed_model.embed_documents(batch)
            vectors.extend(batch_vecs)
            update_job(job_id, stage="embed", pages_done=pages_total)

        # Stage 5: Index (Qdrant)
        if not _guard_running(job_id, filename):
            return
        update_job(job_id, stage="index", pages_done=pages_total)
        from qdrant_client import QdrantClient, models
        qdrant_url = os.getenv("QDRANT_URL")
        qdrant_api_key = os.getenv("QDRANT_API_KEY")
        collection_name = QDRANT_COLLECTION

        def _make_qdrant_client():
            return QdrantClient(url=qdrant_url, api_key=qdrant_api_key)

        qdrant_client = _make_qdrant_client()
        doc_id = chunks[0].get("doc_id") if chunks else os.path.splitext(filename)[0]

        def _with_qdrant_retry(op_name: str, fn):
            nonlocal qdrant_client
            last_err = None
            for attempt in range(3):
                try:
                    return fn(qdrant_client)
                except Exception as exc:
                    last_err = exc
                    if _is_transient_qdrant_error(exc) and attempt < 2:
                        wait = 1.0 * (2 ** attempt)
                        logger.warning(
                            "Qdrant %s transient error (attempt %d/3): %s. Recreating client in %.1fs...",
                            op_name, attempt + 1, exc, wait,
                        )
                        time.sleep(wait)
                        qdrant_client = _make_qdrant_client()
                    else:
                        raise
            raise last_err

        # Upsert all new points first (tagged with ingest_job_id) BEFORE replacing any old copy.
        points = []
        for index, chunk_dict in enumerate(chunks):
            point = models.PointStruct(
                id=str(uuid.uuid4()),
                vector=vectors[index],
                payload={
                    "text": chunk_dict["text"],
                    "embed_text": chunk_dict["embed_text"],
                    "source_file": chunk_dict["source_file"],
                    "doc_id": chunk_dict.get("doc_id", doc_id),
                    "doc_name": chunk_dict.get("doc_name", filename),
                    "entity_name": chunk_dict.get("entity_name", "Unknown Entity"),
                    "fiscal_year": chunk_dict.get("fiscal_year", "N/A"),
                    "report_type": chunk_dict.get("report_type", "Auditor's Report"),
                    "page_count": chunk_dict.get("page_count", 1),
                    "upload_timestamp": chunk_dict.get("upload_timestamp", ""),
                    "chunk_index": index,
                    "section": chunk_dict.get("section", ""),
                    "page": chunk_dict.get("page", 1),
                    "chunk_id": chunk_dict.get("chunk_id", ""),
                    "bbox": chunk_dict.get("bbox", []),
                    "source_type": chunk_dict.get("source_type", "prose"),
                    "table_title": chunk_dict.get("table_title", ""),
                    "group_id": chunk_dict.get("group_id", ""),
                    "extraction_method": chunk_dict.get("extraction_method", "native"),
                    "ocr_confidence": chunk_dict.get("ocr_confidence", None),
                    "ocr_number_risk": chunk_dict.get("ocr_number_risk", False),
                    "ocr_corrections": chunk_dict.get("ocr_corrections", 0),
                    "ocr_row_verified": chunk_dict.get("ocr_row_verified", False),
                    "has_columns": chunk_dict.get("has_columns", False),
                    "unreadable_text": chunk_dict.get("unreadable_text", ""),
                    "unreadable_bboxes": chunk_dict.get("unreadable_bboxes", []),
                    "ocr_unreadable_ratio": chunk_dict.get("ocr_unreadable_ratio", 0.0),
                    "ocr_identifier_risk": chunk_dict.get("ocr_identifier_risk", False),
                    "ingest_job_id": job_id,
                }
            )
            points.append(point)

        # Ensure collection exists
        try:
            existing = [c.name for c in _with_qdrant_retry("get_collections", lambda c: c.get_collections().collections)]
        except Exception:
            existing = []

        if collection_name not in existing:
            try:
                _with_qdrant_retry(
                    "create_collection",
                    lambda c: c.create_collection(
                        collection_name=collection_name,
                        vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE)
                    ),
                )
            except Exception as col_err:
                logger.debug("Collection create skipped for '%s': %s", collection_name, col_err)

        # Compile warnings:
        warnings: List[str] = []
        page_chunks: Dict[int, List[Dict[str, Any]]] = {}
        for c in chunks:
            p = c.get("page", 1)
            page_chunks.setdefault(p, []).append(c)

        for p in range(1, pages_total + 1):
            p_chunk_list = page_chunks.get(p, [])
            if not p_chunk_list:
                warnings.append(f"Page {p}: zero words read")
                continue

            # Check mean OCR confidence
            ocr_confs = [c["ocr_confidence"] for c in p_chunk_list if c.get("ocr_confidence") is not None]
            if ocr_confs:
                m_conf = sum(ocr_confs) / len(ocr_confs)
                if m_conf < 70.0:
                    warnings.append(f"Page {p}: mean OCR confidence under 70 ({m_conf:.1f}%)")

            # Check ocr_number_risk
            if any(c.get("ocr_number_risk", False) for c in p_chunk_list):
                vision_raw = os.getenv("VISION_FALLBACK_PAGES", "").strip()
                vision_pages = [int(x.strip()) for x in vision_raw.split(",") if x.strip().isdigit()]
                if p in vision_pages:
                    warnings.append(f"Page {p}: table recovered with vision")
                else:
                    warnings.append(f"Page {p}: numbers flagged unreliable (ocr_number_risk)")

        # Race guard: immediately before Qdrant write
        if not _guard_running(job_id, filename):
            return

        for i in range(0, len(points), 20):
            if not _guard_running(job_id, filename):
                return
            batch_points = points[i:i + 20]
            _with_qdrant_retry(
                "upsert",
                lambda c, bp=batch_points: c.upsert(collection_name=collection_name, points=bp),
            )
            update_job(job_id, pages_done=pages_total)

        # Completion guard: set status done ONLY after ALL new Qdrant batches succeed.
        # If 0 rows change (e.g. job timed out while writing), roll back ONLY this job's Qdrant points.
        now = time.time()
        done_updated = False
        with get_conn() as conn:
            cursor = conn.execute(
                """
                UPDATE ingest_jobs
                SET status = 'done', stage = 'done', pages_done = ?, warnings_json = ?, updated_at = ?
                WHERE job_id = ? AND status = 'running'
                """,
                (pages_total, json.dumps(warnings), now, job_id)
            )
            done_updated = cursor.rowcount > 0

        if not done_updated:
            logger.warning("Completion guard: Job %s is no longer running (0 rows updated). Cleaning up Qdrant.", job_id)
            _cleanup_partial_for_job(filename, job_id)
            _restore_file_backup(filename, job_id)
            return

        # Only after the new copy is committed & verified done, remove stale older chunks for this doc.
        try:
            _with_qdrant_retry(
                "delete_stale",
                lambda c: c.delete(
                    collection_name=collection_name,
                    points_selector=models.FilterSelector(
                        filter=models.Filter(
                            must=[
                                models.Filter(
                                    should=[
                                        models.FieldCondition(key="source_file", match=models.MatchValue(value=filename)),
                                        models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
                                    ]
                                )
                            ],
                            must_not=[
                                models.FieldCondition(key="ingest_job_id", match=models.MatchValue(value=job_id)),
                            ],
                        )
                    ),
                ),
            )
            _clear_pending_cleanup_for("stale", filename)
        except Exception as stale_err:
            logger.error(
                "Stale Qdrant chunk cleanup failed for '%s' (keeping job=%s); queued for retry: %s",
                filename, job_id, stale_err,
            )
            _queue_pending_cleanup("stale", filename, doc_id, job_id, str(stale_err))

        try:
            from core.semantic_cache import clear_cache
            clear_cache(document_filter=filename)
            clear_cache(document_filter=doc_id)
        except Exception as cache_err:
            logger.debug("Semantic cache clear skipped for '%s': %s", filename, cache_err)

        try:
            from core.search import ensure_payload_indexes
            ensure_payload_indexes(qdrant_client)
        except Exception as idx_err:
            logger.debug("Payload index check skipped for '%s': %s", filename, idx_err)

        try:
            from core.agent_graph import invalidate_catalog_cache
            invalidate_catalog_cache()
        except Exception as cat_err:
            logger.debug("Catalog cache invalidation skipped for '%s': %s", filename, cat_err)

        _discard_file_backup(filename, job_id)
        logger.info("Ingest job %s completed successfully (%d chunks, %d warnings)", job_id, len(chunks), len(warnings))

    except Exception as e:
        logger.exception("Ingest job %s failed: %s", job_id, e)
        _cleanup_partial_for_job(filename, job_id)
        _restore_file_backup(filename, job_id)
        err_pages_done = getattr(e, "pages_processed", None)
        err_pages_total = getattr(e, "pages_total", None) or pages_total
        err_text = str(e)
        with get_conn() as conn:
            if err_pages_done is None:
                row = conn.execute("SELECT pages_done FROM ingest_jobs WHERE job_id = ?", (job_id,)).fetchone()
                err_pages_done = int(row["pages_done"]) if row and row["pages_done"] is not None else 0
            conn.execute(
                "UPDATE ingest_jobs SET status = 'failed', stage = 'failed', pages_done = ?, pages_total = ?, error = ?, updated_at = ? WHERE job_id = ? AND status = 'running'",
                (err_pages_done, err_pages_total, err_text, time.time(), job_id)
            )


def recover_interrupted_jobs() -> Dict[str, Any]:
    """
    Recover safely on server startup after an abrupt mid-ingest process kill:
    1. Marks any stale 'running'/'queued' jobs from the previous process as 'failed'.
    2. Deletes partial Qdrant points tagged with their ingest_job_id (preserving existing good chunks).
    3. Restores .backup_<job_id>_<filename> -> <filename> if not superseded by a newer 'done' job,
       and removes orphaned .upload_*.tmp / stale .backup_* files.
    """
    recovered_jobs: List[str] = []
    removed_tmp: List[str] = []
    restored_backups: List[str] = []
    discarded_backups: List[str] = []
    now = time.time()

    with get_conn() as conn:
        stale_rows = conn.execute(
            "SELECT job_id, filename, pages_done, pages_total FROM ingest_jobs WHERE status IN ('running', 'queued')"
        ).fetchall()

    for row in stale_rows:
        jid = row["job_id"]
        fn = row["filename"]
        p_done = int(row["pages_done"] or 0)
        p_total = int(row["pages_total"] or 0)
        _cleanup_partial_for_job(fn, jid)
        data_dir = os.path.join(os.getcwd(), "data")
        if os.path.exists(get_backup_file_path(data_dir, jid, fn)):
            _restore_file_backup(fn, jid)
            if not os.path.exists(get_backup_file_path(data_dir, jid, fn)):
                restored_backups.append(fn)
        err_msg = (
            f"Ingestion interrupted by server restart before completion "
            f"({p_done} of {p_total} pages processed)."
        )
        with get_conn() as conn:
            conn.execute(
                """
                UPDATE ingest_jobs
                SET status = 'failed', stage = 'failed', error = ?, updated_at = ?
                WHERE job_id = ? AND status IN ('running', 'queued')
                """,
                (err_msg, now, jid),
            )
        recovered_jobs.append(jid)
        logger.warning("Recovered interrupted ingest job %s ('%s') on startup.", jid, fn)

    # Clean up orphaned staging .upload_*.tmp files and any leftover .backup_* files
    data_dir = os.path.join(os.getcwd(), "data")
    if os.path.isdir(data_dir):
        backup_re = re.compile(r"^\.backup_([0-9a-fA-F-]+)_(.+)$")
        for entry in sorted(os.listdir(data_dir)):
            full_p = os.path.join(data_dir, entry)
            if entry.startswith(".upload_") and entry.endswith(".tmp") and os.path.isfile(full_p):
                try:
                    os.remove(full_p)
                    removed_tmp.append(entry)
                except Exception as exc:
                    logger.warning("Failed to remove orphaned temp upload '%s': %s", entry, exc)
                continue

            m = backup_re.match(entry)
            if m and os.path.isfile(full_p):
                b_jid, b_fn = m.group(1), m.group(2)
                restore_backup = False
                with get_conn() as conn:
                    j_row = conn.execute(
                        "SELECT status, created_at FROM ingest_jobs WHERE job_id = ?",
                        (b_jid,),
                    ).fetchone()
                    if j_row and j_row["status"] == "done":
                        restore_backup = False
                    else:
                        j_created = float(j_row["created_at"]) if j_row else 0.0
                        newer_done = conn.execute(
                            "SELECT 1 FROM ingest_jobs WHERE filename = ? AND status = 'done' AND updated_at > ? LIMIT 1",
                            (b_fn, j_created),
                        ).fetchone()
                        restore_backup = not bool(newer_done)

                if restore_backup:
                    _restore_file_backup(b_fn, b_jid)
                    if not os.path.exists(full_p):
                        restored_backups.append(b_fn)
                else:
                    _discard_file_backup(b_fn, b_jid)
                    if not os.path.exists(full_p):
                        discarded_backups.append(entry)

    retried_cleanups = retry_pending_qdrant_cleanups()

    return {
        "recovered_jobs": recovered_jobs,
        "removed_tmp": removed_tmp,
        "restored_backups": restored_backups,
        "discarded_backups": discarded_backups,
        "retried_cleanups": retried_cleanups,
    }
