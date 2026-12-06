"""
core/review_routes.py â€” FastAPI routes for the answer review workflow.

Routes:
- POST /review/submit: user, reviewer, admin. Takes pending_id, uses server-side data from pending_responses.
- GET /review/queue: reviewer, admin. Returns pending items weakest first, with badge reasons.
- POST /review/{id}/approve: reviewer, admin. Approves item, refuses multi-document answers.
- POST /review/{id}/reject: reviewer, admin. Rejects item with required note.
- POST /review/{id}/revoke: admin only. Evicts from cache and marks item revoked.
"""

import json
import logging
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from core.db import log_activity
from core.confidence import compute_confidence
from core.review import (
    submit_for_review,
    list_queue,
    approve,
    reject,
    revoke,
    get_review_item,
    ReviewError,
)

logger = logging.getLogger("AuditMind_ReviewRoutes")

router = APIRouter(prefix="/review", tags=["Review"])


# â”€â”€ Request Models â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class ReviewSubmitRequest(BaseModel):
    pending_id: str


class ReviewApproveRequest(BaseModel):
    edited_answer: Optional[str] = None
    note: Optional[str] = None


class ReviewRejectRequest(BaseModel):
    note: str


# â”€â”€ Helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _get_pending_responses() -> None:
    """Deprecated: use state_store.get_pending() directly."""
    pass

def _log_review_action(request: Request, event: str, detail: Optional[str] = None):
    """Log review event without question or answer text."""
    user = getattr(request.state, "user", None)
    uid = user.get("user_id") if user else None
    uname = user.get("username") if user else None
    ip = request.headers.get("X-Forwarded-For")
    if ip:
        ip = ip.split(",")[0].strip()
    else:
        ip = request.client.host if request.client else None
    log_activity(event, uid, uname, detail, ip)


def _parse_doc_ids_list(doc_ids_raw: Any) -> List[str]:
    """Parse doc_ids value into a list of strings."""
    if not doc_ids_raw:
        return []
    if isinstance(doc_ids_raw, list):
        return [str(d) for d in doc_ids_raw if d]
    if isinstance(doc_ids_raw, str):
        s = doc_ids_raw.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(d) for d in parsed if d]
            if isinstance(parsed, str):
                return [parsed]
        except Exception:
            return [d.strip() for d in s.split(",") if d.strip()]
    return [str(doc_ids_raw)]


# â”€â”€ Routes â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

@router.post("/submit")
def submit_review(payload: ReviewSubmitRequest, request: Request):
    """
    Submit a pending response for human review.
    Available to roles: user, reviewer, admin.
    Pulls question, answer, citations, confidence level, and document ids
    strictly from server-side pending_responses, never from the request body.
    """
    requester = getattr(request.state, "user", None)
    if not requester:
        raise HTTPException(status_code=401, detail="Authentication required. Please log in.")

    from core.state_store import get_pending
    entry = get_pending(payload.pending_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Pending response ID not found.")

    # Ownership check: users can only submit their own responses; admins can submit any
    if requester.get("role") != "admin":
        owner_id = entry.get("user_id")
        if owner_id is not None and owner_id != requester.get("user_id"):
            raise HTTPException(status_code=403, detail="You can only submit your own responses for review.")

    # Confidence level validation: refuse no_evidence and verified
    conf_level = entry.get("confidence_level")
    if not conf_level and isinstance(entry.get("confidence"), dict):
        conf_level = entry["confidence"].get("level")
    conf_level = (conf_level or "unscored").strip().lower()

    if conf_level in ("no_evidence", "verified"):
        raise HTTPException(
            status_code=400,
            detail=f"Answers with confidence level '{conf_level}' cannot be submitted for review."
        )

    # Server-side data extraction only
    question = entry.get("question") or ""
    answer = entry.get("response") or entry.get("answer") or ""
    citations = entry.get("citations") or entry.get("citations_map")

    # Document IDs extraction
    doc_ids = entry.get("doc_ids") or entry.get("selected_doc_ids")
    if not doc_ids and entry.get("document_filter"):
        doc_ids = [entry.get("document_filter")]

    try:
        item_id = submit_for_review(
            user=requester.get("username", "unknown"),
            question=question,
            answer=answer,
            citations=citations,
            confidence_level=conf_level,
            doc_ids=doc_ids,
        )
    except ReviewError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Remove from pending responses store once submitted
    from core.state_store import delete_pending
    delete_pending(payload.pending_id)

    _log_review_action(request, "review_submit", f"item_id={item_id}, pending_id={payload.pending_id}")

    return {
        "status": "submitted",
        "item_id": item_id,
        "review_id": item_id,
        "confidence_level": conf_level,
    }


@router.get("/queue")
def get_queue(request: Request):
    """
    List pending review items ordered weakest confidence first, then oldest first.
    Available to roles: reviewer, admin.
    Returns items with badge diagnostic reasons computed from saved confidence data.
    """
    requester = getattr(request.state, "user", None)
    if not requester:
        raise HTTPException(status_code=401, detail="Authentication required. Please log in.")
    if requester.get("role") not in ("admin", "reviewer"):
        raise HTTPException(status_code=403, detail="Reviewer or admin access required.")

    items = list_queue(status="pending")
    results = []

    for item in items:
        item_dict = dict(item)

        # Parse citations if available
        citations_map = None
        if item_dict.get("citations_json"):
            try:
                parsed_c = json.loads(item_dict["citations_json"])
                if isinstance(parsed_c, dict):
                    citations_map = parsed_c
            except Exception:
                pass

        # Recompute badge reasons from saved data
        try:
            conf = compute_confidence(
                answer=item_dict.get("answer", ""),
                question=item_dict.get("question", ""),
                citations_map=citations_map,
                scores=None,
                cached=False,
            )
            item_dict["reasons"] = conf.get("reasons", [])
            item_dict["badge_reasons"] = conf.get("reasons", [])
            item_dict["confidence_score"] = conf.get("score")
        except Exception as exc:
            logger.debug("Failed to recompute confidence for item %s: %s", item_dict.get("id"), exc)
            item_dict["reasons"] = []
            item_dict["badge_reasons"] = []

        results.append(item_dict)

    return results


@router.post("/{id}/approve")
def approve_item(id: int, payload: ReviewApproveRequest, request: Request):
    """
    Approve a pending review item and write to the shared semantic cache.
    Available to roles: reviewer, admin.
    Refuses approval if the answer spans more than one document id.
    """
    requester = getattr(request.state, "user", None)
    if not requester:
        raise HTTPException(status_code=401, detail="Authentication required. Please log in.")
    if requester.get("role") not in ("admin", "reviewer"):
        raise HTTPException(status_code=403, detail="Reviewer or admin access required.")

    item = get_review_item(id)
    if not item:
        raise HTTPException(status_code=404, detail=f"Review item {id} not found.")

    if item.get("status") != "pending":
        raise HTTPException(
            status_code=400,
            detail=f"Cannot decide item {id}: status is '{item.get('status')}', expected 'pending'."
        )

    # Refuse approval when the item has more than one document id
    doc_list = _parse_doc_ids_list(item.get("doc_ids"))
    if len(doc_list) > 1:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Cannot approve review item {id}: answer spans multiple documents "
                f"({len(doc_list)} documents: {', '.join(doc_list)}). "
                "Semantic cache only supports single-document answers."
            ),
        )

    try:
        updated = approve(
            item_id=id,
            reviewer=requester.get("username", "unknown"),
            edited_answer=payload.edited_answer,
            note=payload.note,
        )
    except ReviewError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    _log_review_action(request, "review_approve", f"item_id={id}, edited={bool(payload.edited_answer)}")

    return {
        "status": "approved",
        "item": updated,
    }


@router.post("/{id}/reject")
def reject_item(id: int, payload: ReviewRejectRequest, request: Request):
    """
    Reject a pending review item.
    Available to roles: reviewer, admin.
    Requires an explanatory note of at least 10 characters; writes nothing to cache.
    """
    requester = getattr(request.state, "user", None)
    if not requester:
        raise HTTPException(status_code=401, detail="Authentication required. Please log in.")
    if requester.get("role") not in ("admin", "reviewer"):
        raise HTTPException(status_code=403, detail="Reviewer or admin access required.")

    item = get_review_item(id)
    if not item:
        raise HTTPException(status_code=404, detail=f"Review item {id} not found.")

    if item.get("status") != "pending":
        raise HTTPException(
            status_code=400,
            detail=f"Cannot decide item {id}: status is '{item.get('status')}', expected 'pending'."
        )

    try:
        updated = reject(
            item_id=id,
            reviewer=requester.get("username", "unknown"),
            note=payload.note,
        )
    except ReviewError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    _log_review_action(request, "review_reject", f"item_id={id}, note_len={len(payload.note.strip())}")

    return {
        "status": "rejected",
        "item": updated,
    }


@router.post("/{id}/revoke")
def revoke_item(id: int, request: Request):
    """
    Revoke an approved review item.
    Available to role: admin only.
    Evicts the entry from the shared cache and marks the item revoked.
    """
    requester = getattr(request.state, "user", None)
    if not requester:
        raise HTTPException(status_code=401, detail="Authentication required. Please log in.")
    if requester.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin access required.")

    item = get_review_item(id)
    if not item:
        raise HTTPException(status_code=404, detail=f"Review item {id} not found.")

    if item.get("status") != "approved":
        raise HTTPException(
            status_code=400,
            detail=f"Only approved items can be revoked (item {id} has status: '{item.get('status')}')."
        )

    try:
        updated = revoke(
            item_id=id,
            admin=requester.get("username", "admin"),
        )
    except ReviewError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Activity log is written inside revoke() without question text
    return {
        "status": "revoked",
        "item": updated,
    }

