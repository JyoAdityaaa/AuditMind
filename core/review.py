"""
core/review.py — Storage and workflow logic for human answer review.

Design:
- review_items table in SQLite holds review lifecycle:
  status in ('pending', 'approved', 'rejected', 'revoked')
- Pending and rejected answers live only in SQLite.
- Only approved answers are written to the shared semantic cache via save_to_cache.
- Revoked answers are evicted from the shared semantic cache via delete_cache_entry.
- Guardrails prevent caching errors, empty responses, or low-quality table answers.
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional

from core.db import get_conn, _utcnow, log_activity
from core.semantic_cache import save_to_cache, delete_cache_entry

logger = logging.getLogger("AuditMind_Review")


class ReviewError(ValueError):
    """Raised when review operations violate validation rules or state transitions."""
    pass


# ── Lazy Embeddings Proxy ───────────────────────────────────────────────────

class _LazyEmbeddingsProxy:
    """Proxy object so embedding model is only loaded if real cache operations are invoked."""
    def __init__(self):
        self._model = None

    def _get_model(self):
        if self._model is None:
            from core.search import get_embedding_model
            self._model = get_embedding_model()
        return self._model

    def embed_query(self, text: str):
        return self._get_model().embed_query(text)

    def embed_documents(self, texts: List[str]):
        return self._get_model().embed_documents(texts)


_embeddings_proxy = _LazyEmbeddingsProxy()


def _get_embeddings_proxy():
    return _embeddings_proxy


# ── Hookable Cache Handlers (for dependency injection / testing) ────────────

_save_to_cache_fn = save_to_cache
_delete_cache_entry_fn = delete_cache_entry


def set_cache_handlers(save_fn=None, delete_fn=None) -> None:
    """
    Configure custom or stub handlers for cache writes and removals.
    Useful for tests to avoid touching real Qdrant cluster.
    """
    global _save_to_cache_fn, _delete_cache_entry_fn
    if save_fn is not None:
        _save_to_cache_fn = save_fn
    else:
        _save_to_cache_fn = save_to_cache

    if delete_fn is not None:
        _delete_cache_entry_fn = delete_fn
    else:
        _delete_cache_entry_fn = delete_cache_entry


# ── Semantic Cache Guardrail Validator ──────────────────────────────────────

def check_cache_guardrails(
    question: str,
    response: str,
    top_score: Optional[float] = None
) -> Optional[str]:
    """
    Check if a question-response pair passes semantic cache guardrails.
    Returns refusal reason string if blocked, or None if acceptable.

    Note: There was no existing standalone/importable validator function for
    cache guardrails (they were embedded in save_to_cache and inline in /cache/confirm),
    so this is implemented once here in core/review.py for clean reuse.
    """
    if not response or not response.strip():
        return "Empty response text, skipping cache save."

    fallback_phrases = [
        "cannot find",
        "no relevant source",
        "i cannot find the answer",
        "no answer could be generated",
        "an error occurred",
    ]
    resp_lower = response.lower()
    if any(phrase in resp_lower for phrase in fallback_phrases):
        return "Response contains fallback or error phrase, skipping cache save."

    if top_score is not None and top_score < -4.0:
        return f"Top retrieval score ({top_score}) below confidence threshold (-4.0), skipping cache save."

    # Dynamic Fallback Ratio Check for Markdown Tables
    quoted_phrases = re.findall(r'["\']([^"\']{3,50})["\']', question or "")
    user_fallbacks = [p.lower() for p in quoted_phrases if any(w in p.lower() for w in ["not found", "n/a", "not available", "none", "no"])]
    user_fallbacks.extend(["not found in the document", "not found", "n/a", "not available"])

    table_lines = [
        line for line in response.splitlines()
        if line.strip().startswith("|") and "|---" not in line and "| :-" not in line
    ]
    if len(table_lines) > 2:
        total_cells = 0
        fallback_cells = 0
        for line in table_lines[1:]:
            cells = [c.strip() for c in line.split("|")[1:-1]]
            for cell in cells:
                if not cell:
                    continue
                total_cells += 1
                if any(fb in cell.lower() for fb in user_fallbacks):
                    fallback_cells += 1
        if total_cells > 0 and (fallback_cells / total_cells) > 0.35:
            ratio = fallback_cells / total_cells
            return f"High fallback cell ratio ({ratio:.1%} > 35%) in table response, skipping cache save."

    return None


def _extract_single_doc_id(doc_ids: Any) -> Optional[str]:
    """Helper to extract a single document filter identifier if present."""
    if not doc_ids:
        return None
    if isinstance(doc_ids, list):
        return doc_ids[0] if len(doc_ids) == 1 else None
    if isinstance(doc_ids, str):
        s = doc_ids.strip()
        if not s:
            return None
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return parsed[0] if len(parsed) == 1 else None
            if isinstance(parsed, str):
                return parsed
        except Exception:
            return s
    return None


# ── Core Review Functions ───────────────────────────────────────────────────

def submit_for_review(
    user: str,
    question: str,
    answer: str,
    citations: Any = None,
    confidence_level: str = "unscored",
    doc_ids: Any = None,
) -> int:
    """
    Submit a generated answer for human review.
    Refuses confidence levels 'no_evidence' and 'verified'.
    Returns the new review item integer id.
    """
    if not user or not str(user).strip():
        raise ReviewError("A valid user name is required to submit for review.")
    if not question or not str(question).strip():
        raise ReviewError("Question cannot be empty.")
    if not answer or not str(answer).strip():
        raise ReviewError("Answer cannot be empty.")

    norm_level = str(confidence_level).strip().lower() if confidence_level else "unscored"
    if norm_level in ("no_evidence", "verified"):
        raise ReviewError(
            f"Answers with confidence level '{confidence_level}' cannot be submitted for review."
        )

    # Format citations
    citations_json = None
    if citations is not None:
        if isinstance(citations, str):
            citations_json = citations
        else:
            citations_json = json.dumps(citations)

    # Format doc_ids
    doc_ids_str = None
    if doc_ids is not None:
        if isinstance(doc_ids, list):
            doc_ids_str = json.dumps(doc_ids)
        else:
            doc_ids_str = str(doc_ids)

    now = _utcnow()
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO review_items (
                question, answer, citations_json, confidence_level, doc_ids,
                status, submitted_by, created_at
            ) VALUES (?, ?, ?, ?, ?, 'pending', ?, ?)
            """,
            (
                question.strip(),
                answer.strip(),
                citations_json,
                norm_level,
                doc_ids_str,
                user.strip(),
                now,
            ),
        )
        item_id = cur.lastrowid

    logger.info("Review item %d submitted by %s with level=%s", item_id, user, norm_level)
    return item_id


def get_review_item(item_id: int) -> Optional[Dict[str, Any]]:
    """Retrieve a single review item by ID as a dictionary, or None if not found."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM review_items WHERE id = ?",
            (item_id,),
        ).fetchone()
        return dict(row) if row else None


def list_queue(status: Optional[str] = "pending") -> List[Dict[str, Any]]:
    """
    List review items in queue order:
    Weakest confidence first (low, unscored, medium, high), then oldest first.
    Filters by status ('pending', 'approved', 'rejected', 'revoked'), or all if None.
    """
    query = """
        SELECT * FROM review_items
        WHERE (? IS NULL OR status = ?)
        ORDER BY
            CASE LOWER(confidence_level)
                WHEN 'low' THEN 1
                WHEN 'unscored' THEN 2
                WHEN 'medium' THEN 3
                WHEN 'high' THEN 4
                ELSE 5
            END ASC,
            created_at ASC,
            id ASC
    """
    with get_conn() as conn:
        rows = conn.execute(query, (status, status)).fetchall()
        return [dict(r) for r in rows]


def approve(
    item_id: int,
    reviewer: str,
    edited_answer: Optional[str] = None,
    note: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Approve a pending review item.
    - Deciding an item that is not pending raises ReviewError.
    - An explanatory note of >= 10 chars is required for low or unscored items.
    - Writes the (edited) answer to the shared cache via existing save_to_cache function.
    - Updates item status to 'approved' in SQLite.
    Returns the updated item dictionary.
    """
    if not reviewer or not str(reviewer).strip():
        raise ReviewError("Reviewer username is required to approve.")

    item = get_review_item(item_id)
    if not item:
        raise ReviewError(f"Review item {item_id} not found.")

    if item["status"] != "pending":
        raise ReviewError(
            f"Cannot decide item {item_id}: status is '{item['status']}', expected 'pending'."
        )

    norm_level = (item.get("confidence_level") or "").strip().lower()
    clean_note = (note or "").strip()
    if norm_level in ("low", "unscored"):
        if len(clean_note) < 10:
            raise ReviewError(
                f"A note of at least 10 characters is required for {norm_level} items (got {len(clean_note)} chars)."
            )

    final_answer = (
        edited_answer.strip()
        if (edited_answer and edited_answer.strip())
        else item["answer"]
    )

    guardrail_err = check_cache_guardrails(item["question"], final_answer)
    if guardrail_err:
        raise ReviewError(f"Cannot approve: {guardrail_err}")

    # Refuse approval if answer spans multiple documents
    doc_ids_raw = item.get("doc_ids")
    if doc_ids_raw:
        parsed_docs = None
        if isinstance(doc_ids_raw, list):
            parsed_docs = doc_ids_raw
        elif isinstance(doc_ids_raw, str):
            try:
                p = json.loads(doc_ids_raw)
                if isinstance(p, list):
                    parsed_docs = p
            except Exception:
                pass
        if parsed_docs and len(parsed_docs) > 1:
            raise ReviewError(
                f"Cannot approve review item {item_id}: answer spans multiple documents "
                f"({len(parsed_docs)} documents: {', '.join(str(d) for d in parsed_docs)}). "
                "Semantic cache only supports single-document answers."
            )

    # Write to shared semantic cache using existing function
    doc_filter = _extract_single_doc_id(item["doc_ids"])
    _save_to_cache_fn(
        _get_embeddings_proxy(),
        item["question"],
        final_answer,
        document_filter=doc_filter,
    )

    now = _utcnow()
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE review_items
            SET answer = ?, status = 'approved', reviewed_by = ?, note = ?, decided_at = ?
            WHERE id = ?
            """,
            (
                final_answer,
                reviewer.strip(),
                clean_note if clean_note else None,
                now,
                item_id,
            ),
        )

    logger.info("Review item %d approved by %s", item_id, reviewer)
    return get_review_item(item_id)


def reject(item_id: int, reviewer: str, note: str) -> Dict[str, Any]:
    """
    Reject a pending review item.
    - Deciding an item that is not pending raises ReviewError.
    - An explanatory note of >= 10 chars is required.
    - Writes nothing to the cache.
    - Updates item status to 'rejected' in SQLite.
    Returns the updated item dictionary.
    """
    if not reviewer or not str(reviewer).strip():
        raise ReviewError("Reviewer username is required to reject.")

    item = get_review_item(item_id)
    if not item:
        raise ReviewError(f"Review item {item_id} not found.")

    if item["status"] != "pending":
        raise ReviewError(
            f"Cannot decide item {item_id}: status is '{item['status']}', expected 'pending'."
        )

    clean_note = (note or "").strip()
    if len(clean_note) < 10:
        raise ReviewError(
            f"A note of at least 10 characters is required to reject an item (got {len(clean_note)} chars)."
        )

    now = _utcnow()
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE review_items
            SET status = 'rejected', reviewed_by = ?, note = ?, decided_at = ?
            WHERE id = ?
            """,
            (reviewer.strip(), clean_note, now, item_id),
        )

    logger.info("Review item %d rejected by %s", item_id, reviewer)
    return get_review_item(item_id)


def revoke(item_id: int, admin: str) -> Dict[str, Any]:
    """
    Revoke a previously approved review item.
    - Only approved items can be revoked; otherwise raises ReviewError.
    - Removes the cache entry from shared cache using existing delete_cache_entry function.
    - Updates item status to 'revoked' in SQLite.
    - Writes one activity log line without the question text.
    Returns the updated item dictionary.
    """
    if not admin or not str(admin).strip():
        raise ReviewError("Admin username is required to revoke.")

    item = get_review_item(item_id)
    if not item:
        raise ReviewError(f"Review item {item_id} not found.")

    if item["status"] != "approved":
        raise ReviewError(
            f"Only approved items can be revoked (item {item_id} has status: '{item['status']}')."
        )

    # Evict from shared semantic cache using existing function
    doc_filter = _extract_single_doc_id(item["doc_ids"])
    _delete_cache_entry_fn(
        _get_embeddings_proxy(),
        item["question"],
        document_filter=doc_filter,
    )

    now = _utcnow()
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE review_items
            SET status = 'revoked', decided_at = ?
            WHERE id = ?
            """,
            (now, item_id),
        )

    # Log activity record without question or answer text
    log_activity(
        event="revoke_review_item",
        user_id=None,
        username=admin.strip(),
        detail=f"item_id={item_id}",
        ip_address=None,
    )

    logger.info("Review item %d revoked by admin %s", item_id, admin)
    return get_review_item(item_id)
