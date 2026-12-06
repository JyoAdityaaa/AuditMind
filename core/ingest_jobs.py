"""
core/ingest_jobs.py — Non-blocking document ingestion job queue and worker.

Manages the ingest_jobs table in SQLite, background worker execution,
incremental progress reporting across stages (classify, ocr, chunk, embed, index),
warning collection, 180s timeout handling, and partial Qdrant cleanup on failure.
"""

import json
import logging
import os
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

from core.db import get_conn
from core.search import QDRANT_COLLECTION

logger = logging.getLogger("AuditMind_IngestJobs")

_worker_lock = threading.Lock()
_worker_thread_handle: Optional[threading.Thread] = None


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
            cleanup_partial_qdrant(job["filename"])
            job["status"] = "failed"
            job["stage"] = "failed"
            job["error"] = err_msg
            job["updated_at"] = now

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


def cleanup_partial_qdrant(filename: str) -> None:
    """Cleans up partial points for a document in Qdrant."""
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    collection_name = QDRANT_COLLECTION
    doc_id = os.path.splitext(filename)[0]

    try:
        from qdrant_client import QdrantClient, models
        client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        client.delete(
            collection_name=collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    should=[
                        models.FieldCondition(key="source_file", match=models.MatchValue(value=filename)),
                        models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
                    ]
                )
            )
        )
        logger.info("Cleaned up partial Qdrant points for '%s'.", filename)
    except Exception as e:
        logger.info("Qdrant cleanup for '%s' completed or skipped: %s", filename, e)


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
    If not running, stops, deletes any points this job wrote, and returns False.
    """
    if not is_job_running(job_id):
        logger.warning("Race guard: Job %s is no longer running. Stopping worker and cleaning up.", job_id)
        cleanup_partial_qdrant(filename)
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

    try:
        is_pdf = filename.lower().endswith(".pdf")
        pages_total = 1

        if is_pdf:
            import fitz
            doc = fitz.open(file_path)
            pages_total = max(1, len(doc))
        else:
            doc = None

        # If already marked failed or cancelled before starting, stop immediately
        with get_conn() as conn:
            row = conn.execute("SELECT status FROM ingest_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row and row["status"] != "running" and row["status"] != "queued":
                logger.warning("Job %s is not running or queued (status=%s). Stopping worker.", job_id, row["status"])
                cleanup_partial_qdrant(filename)
                return

        update_job(job_id, status="running", stage="classify", pages_total=pages_total, pages_done=0)

        # Stage 1: Classify
        if not _guard_running(job_id, filename):
            return

        pages_to_ocr = []
        effective_dpis = {}
        if is_pdf and doc:
            from core.page_classifier import classify_page
            for idx in range(pages_total):
                dec = classify_page(doc[idx])
                if dec.get("method") == "ocr":
                    pages_to_ocr.append(idx)
                    effective_dpis[idx] = dec.get("effective_dpi")
                update_job(job_id, stage="classify", pages_done=idx + 1)
        else:
            update_job(job_id, stage="classify", pages_done=pages_total)

        def ocr_progress_cb(done: int, total: int) -> None:
            update_job(job_id, stage="ocr", pages_done=done, pages_total=pages_total)

        # Stage 2: OCR (if PDF)
        if not _guard_running(job_id, filename):
            return
        update_job(job_id, stage="ocr", pages_done=0)

        if is_pdf and doc and pages_to_ocr:
            from core.ocr import ocr_document
            ocr_document(
                doc=doc,
                pages_to_ocr=pages_to_ocr,
                effective_dpis=effective_dpis,
                progress_callback=ocr_progress_cb
            )
        update_job(job_id, stage="ocr", pages_done=pages_total)

        # Stage 3: Chunk
        if not _guard_running(job_id, filename):
            return
        update_job(job_id, stage="chunk", pages_done=pages_total)
        from core.chunker import chunk_document
        chunks = chunk_document(file_path, max_chars=1200, overlap_chars=200, ocr_progress_callback=ocr_progress_cb)

        if not chunks:
            raise ValueError("Uploaded file is empty or could not be parsed.")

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

        # Clean existing chunks
        try:
            _with_qdrant_retry(
                "delete",
                lambda c: c.delete(
                    collection_name=collection_name,
                    points_selector=models.FilterSelector(
                        filter=models.Filter(
                            should=[
                                models.FieldCondition(key="source_file", match=models.MatchValue(value=filename)),
                                models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
                            ]
                        )
                    )
                ),
            )
        except Exception as del_err:
            logger.debug("Pre-index delete skipped for '%s': %s", filename, del_err)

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

        # Completion guard: set status done ONLY after Qdrant upsert succeeds.
        # If 0 rows change (e.g. job timed out while writing), roll back Qdrant points.
        now = time.time()
        with get_conn() as conn:
            cursor = conn.execute(
                """
                UPDATE ingest_jobs
                SET status = 'done', stage = 'done', pages_done = ?, warnings_json = ?, updated_at = ?
                WHERE job_id = ? AND status = 'running'
                """,
                (pages_total, json.dumps(warnings), now, job_id)
            )
            if cursor.rowcount == 0:
                logger.warning("Completion guard: Job %s is no longer running (0 rows updated). Cleaning up Qdrant.", job_id)
                cleanup_partial_qdrant(filename)
                return

        logger.info("Ingest job %s completed successfully (%d chunks, %d warnings)", job_id, len(chunks), len(warnings))

    except Exception as e:
        logger.exception("Ingest job %s failed: %s", job_id, e)
        cleanup_partial_qdrant(filename)
        with get_conn() as conn:
            conn.execute(
                "UPDATE ingest_jobs SET status = 'failed', stage = 'failed', error = ?, updated_at = ? WHERE job_id = ? AND status = 'running'",
                (str(e), time.time(), job_id)
            )
