import os
import sys
import json
from typing import Dict, Any, List

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from eval_snapshot.make_snapshot import ensure_vector_store, run_retrieval_for_question

def compare_snapshots():
    ensure_vector_store()

    baseline_path = os.path.join(os.path.dirname(__file__), "baseline.json")
    if not os.path.exists(baseline_path):
        print(f"Error: Baseline snapshot not found at {baseline_path}. Run make_snapshot.py first.")
        sys.exit(1)

    with open(baseline_path, "r", encoding="utf-8") as f:
        baseline = json.load(f)

    questions_path = os.path.join(os.path.dirname(__file__), "snapshot_questions.json")
    with open(questions_path, "r", encoding="utf-8") as f:
        questions = json.load(f)

    pass_count = 0
    warn_count = 0
    fail_count = 0

    results = []

    print("\nComparing live retrieval against baseline snapshot...")
    print("=" * 80)
    print(f"{'ID':<4} {'Type':<32} {'Expected':<10} {'Top Page':<10} {'Status':<8} {'Details'}")
    print("-" * 80)

    for q in questions:
        q_id = str(q["id"])
        base_data = baseline.get(q_id, {})
        base_chunks = base_data.get("retrieved_chunks", [])
        base_ids = [c["chunk_id"] for c in base_chunks]

        current_chunks = run_retrieval_for_question(q)
        current_ids = [c["chunk_id"] for c in current_chunks]

        top_page = str(current_chunks[0]["page"]) if current_chunks else "None"
        expected_page = str(q.get("expected_page")) if q.get("expected_page") is not None else "None"

        if current_ids == base_ids:
            status = "PASS"
            pass_count += 1
            details = f"Identical ordered chunks ({len(current_ids)})"
        elif set(current_ids) == set(base_ids):
            status = "WARN"
            warn_count += 1
            details = f"Same set ({len(current_ids)}), order differs"
        else:
            status = "FAIL"
            fail_count += 1
            details = f"Chunk set mismatch (Base: {len(base_ids)}, Live: {len(current_ids)})"

        results.append({
            "id": q["id"],
            "type": q["type"],
            "expected_page": expected_page,
            "top_page": top_page,
            "status": status,
            "details": details
        })

        print(f"{q['id']:<4} {q['type']:<32} {expected_page:<10} {top_page:<10} {status:<8} {details}")

    print("=" * 80)
    print(f"Summary: PASS={pass_count}, WARN={warn_count}, FAIL={fail_count} (Total={len(questions)})\n")

    if fail_count > 0:
        print(f"FAILED: {fail_count} question(s) failed retrieval snapshot comparison.")
        sys.exit(1)
    else:
        print("SUCCESS: All questions passed or warned repeatable retrieval verification.")
        sys.exit(0)

if __name__ == "__main__":
    compare_snapshots()

