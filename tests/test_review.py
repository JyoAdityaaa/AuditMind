"""
tests/test_review.py — Unit and integration tests for core/review.py.

Verifies:
1. submit then approve writes to the stub once.
2. reject writes nothing to the cache.
3. revoke calls the removal function, updates status to revoked, and logs activity without question text.
4. low or unscored without note of at least 10 chars is refused.
5. double approve and deciding non-pending items are refused.
6. submit_for_review refuses 'no_evidence' and 'verified'.
7. queue order: weakest first (low, unscored, medium, high), then oldest first.
8. leak test: submit 10 items, approve 4 -> only those 4 questions are in the stub cache and none of the other 6.
9. approve supports edited_answer and updates both SQLite and cache.
"""

import os
import sys
import tempfile
import time
from typing import Dict, List, Any

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.db import set_db_path, init_db, get_recent_activity
from core.review import (
    submit_for_review,
    list_queue,
    approve,
    reject,
    revoke,
    get_review_item,
    set_cache_handlers,
    check_cache_guardrails,
    ReviewError,
)

# In-memory stub cache and call logs
stub_cache: Dict[str, str] = {}
save_calls: List[Dict[str, Any]] = []
delete_calls: List[Dict[str, Any]] = []


def stub_save(embeddings, query_text, response_text, document_filter=None, top_score=None):
    save_calls.append({
        "query": query_text,
        "response": response_text,
        "document_filter": document_filter,
        "top_score": top_score,
    })
    stub_cache[query_text] = response_text


def stub_delete(embeddings, query_text, document_filter=None):
    delete_calls.append({
        "query": query_text,
        "document_filter": document_filter,
    })
    stub_cache.pop(query_text, None)


def reset_test_env():
    """Create a clean isolated temporary database and reset stub cache for each test."""
    temp_dir = tempfile.mkdtemp()
    temp_db = os.path.join(temp_dir, "test_auditmind.db")
    set_db_path(temp_db)
    init_db()

    stub_cache.clear()
    save_calls.clear()
    delete_calls.clear()
    set_cache_handlers(save_fn=stub_save, delete_fn=stub_delete)


# ── Individual Test Checks ──────────────────────────────────────────────────

def check_01_submit_then_approve_writes_to_stub_once():
    reset_test_env()
    item_id = submit_for_review(
        user="analyst1",
        question="What is the total revenue for FY 2025-26?",
        answer="Total revenue is 842 crore [1].",
        citations=[{"source": "doc1", "text": "842 crore"}],
        confidence_level="high",
        doc_ids=["doc_annual_report_1"],
    )
    assert item_id > 0, "Expected a valid positive item_id"

    # Queue should have 1 pending item
    queue = list_queue(status="pending")
    assert len(queue) == 1
    assert queue[0]["id"] == item_id

    # Approve
    res = approve(item_id, reviewer="senior_auditor")
    assert res["status"] == "approved"
    assert res["reviewed_by"] == "senior_auditor"
    assert res["decided_at"] is not None

    # Stub cache verified
    assert len(save_calls) == 1, f"Expected exactly 1 save call, got {len(save_calls)}"
    assert "What is the total revenue for FY 2025-26?" in stub_cache
    assert stub_cache["What is the total revenue for FY 2025-26?"] == "Total revenue is 842 crore [1]."
    assert save_calls[0]["document_filter"] == "doc_annual_report_1"

    # Queue should now have 0 pending items
    assert len(list_queue(status="pending")) == 0


def check_02_reject_writes_nothing():
    reset_test_env()
    item_id = submit_for_review(
        user="analyst2",
        question="What were the total expenses in FY 2025-26?",
        answer="Expenses were 100 crore.",
        confidence_level="medium",
    )

    res = reject(
        item_id,
        reviewer="senior_auditor",
        note="The expense figure is unsupported by citations.",
    )
    assert res["status"] == "rejected"
    assert res["reviewed_by"] == "senior_auditor"
    assert res["note"] == "The expense figure is unsupported by citations."

    # Stub cache must not be touched
    assert len(save_calls) == 0, "Reject must write nothing to cache"
    assert len(stub_cache) == 0
    assert len(list_queue(status="pending")) == 0


def check_03_revoke_calls_removal():
    reset_test_env()
    item_id = submit_for_review(
        user="analyst3",
        question="Who is the statutory auditor of Savani Financials?",
        answer="Sharma Associates [1].",
        confidence_level="high",
        doc_ids=["doc_savani_1"],
    )
    approve(item_id, reviewer="senior_auditor")
    assert "Who is the statutory auditor of Savani Financials?" in stub_cache
    assert len(delete_calls) == 0

    # Revoke as admin
    res = revoke(item_id, admin="admin_user")
    assert res["status"] == "revoked"
    assert len(delete_calls) == 1
    assert delete_calls[0]["query"] == "Who is the statutory auditor of Savani Financials?"
    assert delete_calls[0]["document_filter"] == "doc_savani_1"
    assert "Who is the statutory auditor of Savani Financials?" not in stub_cache

    # Check activity log was written and does NOT contain the question text
    activity = get_recent_activity(limit=10)
    revoke_logs = [a for a in activity if a.get("event") == "revoke_review_item"]
    assert len(revoke_logs) >= 1, "Expected activity log for revoke_review_item"
    latest_log = revoke_logs[0]
    assert latest_log["username"] == "admin_user"
    assert f"item_id={item_id}" in (latest_log["detail"] or "")
    # Strict verification: question text must NOT appear anywhere in the log entry
    assert "Who is the statutory auditor" not in str(latest_log)
    assert "Savani Financials" not in str(latest_log)


def check_04_low_or_unscored_without_note_refused():
    reset_test_env()

    # 1. Low confidence approval requires >= 10 char note
    item_low = submit_for_review(
        user="user1",
        question="What was contingent liabilities?",
        answer="Contingent liabilities were 22.4 crore [1].",
        confidence_level="low",
    )
    # No note
    try:
        approve(item_low, reviewer="reviewer1", note=None)
        assert False, "Expected error when approving low item with no note"
    except (ReviewError, ValueError) as exc:
        assert "at least 10 characters" in str(exc)

    # Short note (< 10 chars)
    try:
        approve(item_low, reviewer="reviewer1", note="ok good")
        assert False, "Expected error when approving low item with note < 10 chars"
    except (ReviewError, ValueError) as exc:
        assert "at least 10 characters" in str(exc)

    # Valid note (>= 10 chars) succeeds
    res_low = approve(
        item_low,
        reviewer="reviewer1",
        note="Verified against physical Annexure 4 on page 32.",
    )
    assert res_low["status"] == "approved"

    # 2. Unscored confidence approval requires >= 10 char note
    item_unscored = submit_for_review(
        user="user1",
        question="What was net profit?",
        answer="Net profit was 96 crore [1].",
        confidence_level="unscored",
    )
    try:
        approve(item_unscored, reviewer="reviewer1", note="too short")
        assert False, "Expected error when approving unscored item with note < 10 chars"
    except (ReviewError, ValueError) as exc:
        assert "at least 10 characters" in str(exc)

    res_unscored = approve(
        item_unscored,
        reviewer="reviewer1",
        note="Confirmed against balance sheet statement.",
    )
    assert res_unscored["status"] == "approved"

    # 3. Reject requires >= 10 char note regardless of confidence level
    item_rej = submit_for_review(
        user="user1",
        question="Random question?",
        answer="Random answer.",
        confidence_level="high",
    )
    try:
        reject(item_rej, reviewer="reviewer1", note="no")
        assert False, "Expected error when rejecting item with note < 10 chars"
    except (ReviewError, ValueError) as exc:
        assert "at least 10 characters" in str(exc)

    res_rej = reject(
        item_rej,
        reviewer="reviewer1",
        note="Rejected because question is off-topic for audit.",
    )
    assert res_rej["status"] == "rejected"


def check_05_double_approve_and_non_pending_decisions_refused():
    reset_test_env()
    item_id = submit_for_review(
        user="user1",
        question="Question 1?",
        answer="Answer 1.",
        confidence_level="high",
    )
    approve(item_id, reviewer="reviewer1")

    # Double approve on already approved item must fail
    try:
        approve(item_id, reviewer="reviewer2")
        assert False, "Expected error on double approve"
    except (ReviewError, ValueError) as exc:
        assert "not pending" in str(exc) or "expected 'pending'" in str(exc)

    # Rejecting an already approved item must fail
    try:
        reject(item_id, reviewer="reviewer2", note="Attempting to reject approved item.")
        assert False, "Expected error rejecting approved item"
    except (ReviewError, ValueError) as exc:
        assert "not pending" in str(exc) or "expected 'pending'" in str(exc)

    # Submit second item and reject it
    item2 = submit_for_review(
        user="user1",
        question="Question 2?",
        answer="Answer 2.",
        confidence_level="medium",
    )
    reject(item2, reviewer="reviewer1", note="Valid rejection note of sufficient length.")

    # Approving a rejected item must fail
    try:
        approve(item2, reviewer="reviewer1")
        assert False, "Expected error approving rejected item"
    except (ReviewError, ValueError) as exc:
        assert "not pending" in str(exc) or "expected 'pending'" in str(exc)

    # Revoking a non-approved (rejected) item must fail
    try:
        revoke(item2, admin="admin1")
        assert False, "Expected error revoking non-approved item"
    except (ReviewError, ValueError) as exc:
        assert "Only approved items" in str(exc)


def check_06_refuse_no_evidence_and_verified():
    reset_test_env()
    # Refuse 'no_evidence'
    try:
        submit_for_review(
            user="user1",
            question="Where is document?",
            answer="I do not have relevant information to answer this.",
            confidence_level="no_evidence",
        )
        assert False, "Expected submit_for_review to refuse 'no_evidence'"
    except (ReviewError, ValueError) as exc:
        assert "no_evidence" in str(exc)

    # Refuse 'verified'
    try:
        submit_for_review(
            user="user1",
            question="What is 2+2?",
            answer="4.",
            confidence_level="verified",
        )
        assert False, "Expected submit_for_review to refuse 'verified'"
    except (ReviewError, ValueError) as exc:
        assert "verified" in str(exc)


def check_07_queue_order_weakest_first():
    reset_test_env()
    # Submit in arbitrary order: high, medium, unscored, low
    id_high = submit_for_review("u1", "Q High", "A", confidence_level="high")
    time.sleep(0.01)
    id_med = submit_for_review("u1", "Q Med", "A", confidence_level="medium")
    time.sleep(0.01)
    id_unsc = submit_for_review("u1", "Q Unscored", "A", confidence_level="unscored")
    time.sleep(0.01)
    id_low1 = submit_for_review("u1", "Q Low Oldest", "A", confidence_level="low")
    time.sleep(0.01)
    id_low2 = submit_for_review("u1", "Q Low Newer", "A", confidence_level="low")

    queue = list_queue(status="pending")
    assert len(queue) == 5

    # Order must be: low (oldest first), unscored, medium, high
    expected_order = [id_low1, id_low2, id_unsc, id_med, id_high]
    actual_order = [item["id"] for item in queue]
    assert actual_order == expected_order, f"Expected order {expected_order}, got {actual_order}"

    levels = [item["confidence_level"] for item in queue]
    assert levels == ["low", "low", "unscored", "medium", "high"]


def check_08_leak_test_submit_10_approve_4():
    reset_test_env()
    item_ids = []
    # Submit 10 distinct items
    for i in range(1, 11):
        iid = submit_for_review(
            user=f"user_{i}",
            question=f"Question number {i}?",
            answer=f"Answer number {i}.",
            confidence_level="medium",
        )
        item_ids.append(iid)

    # Approve 4 items (items 1, 3, 7, 9 -> indices 0, 2, 6, 8)
    approved_indices = [0, 2, 6, 8]
    approved_questions = [f"Question number {i+1}?" for i in approved_indices]
    for idx in approved_indices:
        approve(item_ids[idx], reviewer="reviewer_qa")

    # Reject 3 items (items 2, 4, 6 -> indices 1, 3, 5)
    rejected_indices = [1, 3, 5]
    for idx in rejected_indices:
        reject(
            item_ids[idx],
            reviewer="reviewer_qa",
            note=f"Rejected question {idx+1} due to quality policy.",
        )

    # Items 5, 8, 10 (indices 4, 7, 9) remain pending

    # Leak test assertions:
    # 1. Exactly the 4 approved questions are in the stub cache
    assert len(stub_cache) == 4, f"Expected exactly 4 items in cache, found {len(stub_cache)}"
    for q in approved_questions:
        assert q in stub_cache, f"Approved question '{q}' missing from stub cache"

    # 2. None of the other 6 questions are in the stub cache
    non_approved_indices = [1, 3, 4, 5, 7, 9]
    for idx in non_approved_indices:
        non_q = f"Question number {idx+1}?"
        assert non_q not in stub_cache, f"Leak detected! Non-approved question '{non_q}' found in stub cache"

    # 3. Exactly 3 pending items remain in the queue
    pending_queue = list_queue(status="pending")
    assert len(pending_queue) == 3
    pending_ids = [it["id"] for it in pending_queue]
    assert sorted(pending_ids) == sorted([item_ids[4], item_ids[7], item_ids[9]])


def check_09_edited_answer_on_approve():
    reset_test_env()
    item_id = submit_for_review(
        user="analyst",
        question="What was the EBITDA margin?",
        answer="EBITDA margin was approx 18%.",
        confidence_level="medium",
    )

    res = approve(
        item_id,
        reviewer="senior_auditor",
        edited_answer="EBITDA margin for FY 2025-26 was exactly 18.4% [1].",
        note="Corrected precision to one decimal place.",
    )

    # Database updated with edited answer
    assert res["answer"] == "EBITDA margin for FY 2025-26 was exactly 18.4% [1]."
    db_item = get_review_item(item_id)
    assert db_item["answer"] == "EBITDA margin for FY 2025-26 was exactly 18.4% [1]."

    # Cache written with edited answer
    assert stub_cache["What was the EBITDA margin?"] == "EBITDA margin for FY 2025-26 was exactly 18.4% [1]."


def check_10_guardrail_refuses_error_or_fallback_answer():
    reset_test_env()
    # Guardrail check function directly
    assert check_cache_guardrails("Q", "cannot find anything in the text") is not None
    assert check_cache_guardrails("Q", "No answer could be generated") is not None
    assert check_cache_guardrails("Q", "Valid audit response.") is None

    # When approving an answer that fails guardrails, approve must raise ReviewError
    item_id = submit_for_review(
        user="analyst",
        question="What is the dividend?",
        answer="I cannot find the answer in the document.",
        confidence_level="medium",
    )
    try:
        approve(item_id, reviewer="rev1")
        assert False, "Expected approve to refuse fallback answer via guardrail"
    except (ReviewError, ValueError) as exc:
        assert "fallback or error phrase" in str(exc) or "Guardrail" in str(exc)


CHECKS = [
    (1, "submit then approve writes to the stub once", check_01_submit_then_approve_writes_to_stub_once),
    (2, "reject writes nothing to cache", check_02_reject_writes_nothing),
    (3, "revoke calls the removal and logs activity without question text", check_03_revoke_calls_removal),
    (4, "low or unscored without note of >= 10 chars refused", check_04_low_or_unscored_without_note_refused),
    (5, "double approve and deciding non-pending items refused", check_05_double_approve_and_non_pending_decisions_refused),
    (6, "refuse no_evidence and verified confidence levels", check_06_refuse_no_evidence_and_verified),
    (7, "queue order: weakest first (low, unscored, medium, high), then oldest first", check_07_queue_order_weakest_first),
    (8, "leak test: submit 10 items, approve 4 -> only those 4 in cache and none of other 6", check_08_leak_test_submit_10_approve_4),
    (9, "edited_answer on approve updates both SQLite and cache", check_09_edited_answer_on_approve),
    (10, "cache guardrail refuses fallback or error responses", check_10_guardrail_refuses_error_or_fallback_answer),
]


def main():
    passed = 0
    failed = 0

    print("=" * 70)
    print(f"AuditMind Review Storage & Logic Test Suite ({len(CHECKS)} Checks)")
    print("=" * 70)

    for num, name, fn in CHECKS:
        try:
            fn()
            print(f"PASS - Check {num:02d}: {name}")
            passed += 1
        except Exception as exc:
            print(f"FAIL - Check {num:02d}: {name}")
            print(f"       Error: {type(exc).__name__}: {exc}")
            import traceback
            traceback.print_exc()
            failed += 1

    print("=" * 70)
    print(f"Summary: {passed} passed, {failed} failed out of {len(CHECKS)} checks.")
    print("=" * 70)

    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
