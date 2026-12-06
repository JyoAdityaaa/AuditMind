"""
tests/test_rerank_batching.py — Tests for mini-batch ONNX reranker and fallback.
Uses fake scorers and no real models or network calls.
"""
import os
import sys
import json
import pytest
from unittest.mock import MagicMock, patch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.rerank import (
    rerank_candidates,
    _score_pairs_in_batches,
    RerankResult,
)


class DummyPoint:
    def __init__(self, point_id: str, text: str):
        self.id = point_id
        self.payload = {"text": text, "chunk_id": point_id}


class FakeCrossEncoder:
    """Predicts a deterministic score based on the chunk text content."""
    def __init__(self):
        self.call_count = 0
        self.batch_sizes = []

    def predict(self, pairs):
        self.call_count += 1
        self.batch_sizes.append(len(pairs))
        # Deterministic scoring: score based on content of chunk text alone
        # Independent of batch position or batch size, matching real model behavior.
        return [float(sum(ord(c) for c in p[1]) % 500) for p in pairs]


# ── Test 1: Mini-batch scoring equals single-batch scoring ───────────────────

def test_minibatch_scoring_equals_single_batch():
    """Verify that mini-batch scoring produces identical scores to single-batch scoring."""
    model = FakeCrossEncoder()
    query = "What is the audit procedure?"
    pairs = [
        [query, f"Document chunk passage {i} with some specific text"]
        for i in range(25)
    ]

    # Single-batch baseline
    baseline_scores = model.predict(pairs)

    # Mini-batch runs with various batch sizes
    for b_size in [1, 4, 8, 10, 16]:
        b_model = FakeCrossEncoder()
        batch_scores = _score_pairs_in_batches(b_model, pairs, batch_size=b_size)
        assert len(batch_scores) == len(baseline_scores)
        assert batch_scores == baseline_scores


def test_rerank_candidates_minibatch_equals_single_batch(monkeypatch):
    """Final scores and ordering in rerank_candidates equal single-batch scoring."""
    candidates = [
        (DummyPoint(f"pt_{i}", f"Text chunk content number {i} " * (i + 1)), 0.1 * i)
        for i in range(12)
    ]
    query = "audit report"

    # 1. Run with default batch size 8
    fake_model_8 = FakeCrossEncoder()
    monkeypatch.setattr("core.rerank.get_reranker_model", lambda: fake_model_8)
    monkeypatch.setenv("RERANK_BATCH_SIZE", "8")
    results_8 = rerank_candidates(query, candidates, top_n=5)

    # 2. Run with batch size 3
    fake_model_3 = FakeCrossEncoder()
    monkeypatch.setattr("core.rerank.get_reranker_model", lambda: fake_model_3)
    monkeypatch.setenv("RERANK_BATCH_SIZE", "3")
    results_3 = rerank_candidates(query, candidates, top_n=5)

    # 3. Verify ordering and scores match exactly
    assert len(results_8) == len(results_3)
    for (pt_8, sc_8), (pt_3, sc_3) in zip(results_8, results_3):
        assert pt_8.id == pt_3.id
        assert sc_8 == sc_3
    assert results_8.rerank_fallback is False
    assert results_3.rerank_fallback is False


# ── Test 2: Forced failure retries then falls back to fused RRF order ────────

def test_forced_failure_retries_and_falls_back_without_raising(monkeypatch):
    """When scoring fails on both initial attempt and retry, falls back to fused RRF order."""
    candidates = [
        (DummyPoint("p1", "First candidate in RRF order"), 0.95),
        (DummyPoint("p2", "Second candidate in RRF order"), 0.85),
        (DummyPoint("p3", "Third candidate in RRF order"), 0.75),
        (DummyPoint("p4", "Fourth candidate in RRF order"), 0.65),
    ]
    query = "test query"

    call_history = []

    class AlwaysFailingModel:
        def predict(self, pairs):
            call_history.append(len(pairs))
            raise RuntimeError("ONNX Runtime error: out of memory allocating 2GB")

    monkeypatch.setattr("core.rerank.get_reranker_model", lambda: AlwaysFailingModel())
    monkeypatch.setenv("RERANK_BATCH_SIZE", "8")

    # Must NOT raise any exception
    results = rerank_candidates(query, candidates, top_n=3)

    # Should have attempted batch size 8 (or min(len, 8)), then retried with batch size 2
    assert len(call_history) >= 2
    assert call_history[1] <= 2

    # Result must be in fused (RRF) order
    assert isinstance(results, RerankResult)
    assert results.rerank_fallback is True
    assert len(results) == 3
    assert results[0][0].id == "p1"
    assert results[1][0].id == "p2"
    assert results[2][0].id == "p3"
    assert results[0][1] == 0.95


def test_retry_with_batch_size_2_succeeds(monkeypatch):
    """If initial batch fails, retry with batch size 2 succeeds and returns normal results."""
    candidates = [
        (DummyPoint("c1", "First chunk"), 0.5),
        (DummyPoint("c2", "Second chunk"), 0.4),
        (DummyPoint("c3", "Third chunk"), 0.3),
    ]
    query = "test query"

    class FailOnceThenSucceedModel:
        def __init__(self):
            self.attempt = 0

        def predict(self, pairs):
            self.attempt += 1
            if len(pairs) > 2:
                raise MemoryError("Out of memory on large batch")
            return [10.0 + idx for idx in range(len(pairs))]

    model = FailOnceThenSucceedModel()
    monkeypatch.setattr("core.rerank.get_reranker_model", lambda: model)
    monkeypatch.setenv("RERANK_BATCH_SIZE", "8")

    results = rerank_candidates(query, candidates, top_n=3)

    assert isinstance(results, RerankResult)
    assert results.rerank_fallback is False
    assert len(results) > 0


# ── Test 3: run_golden.py saves exception type and message in error row ─────

def test_run_golden_saves_exception_type_and_message(tmp_path, monkeypatch):
    """When a question errors in run_golden.py, exception type and message are saved."""
    from eval_snapshot.run_golden import run_single_question, run_evaluation

    mock_app = MagicMock()
    mock_app.invoke.side_effect = ZeroDivisionError("division by zero in custom transformer")

    q_item = {
        "id": "T5",
        "type": "table",
        "question": "Provident fund contribution?",
        "gold_answers": ["1639106"],
        "gold_page": 41,
        "answerable": True
    }

    res = run_single_question(q_item, doc_id="test", agent_app=mock_app)

    assert res["status"] == "error_other"
    assert res["error_type"] == "ZeroDivisionError"
    assert "division by zero" in res["error_message"]
    assert "[ZeroDivisionError]" in res["error"]

    # Also test that run_evaluation writes this error row to errors_path
    results_file = tmp_path / "golden_results.jsonl"
    errors_file = tmp_path / "golden_errors.jsonl"
    set_file = tmp_path / "golden_set.json"
    set_file.write_text(json.dumps([q_item]), encoding="utf-8")

    run_evaluation(
        golden_doc="test.pdf",
        batch_size=1,
        skip_preflight=True,
        agent_app=mock_app,
        results_path=str(results_file),
        errors_path=str(errors_file),
        golden_set_path=str(set_file),
    )

    assert errors_file.exists()
    err_lines = [json.loads(line) for line in errors_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(err_lines) >= 1
    assert err_lines[0]["id"] == "T5"
    assert err_lines[0]["error_type"] == "ZeroDivisionError"
    assert "division by zero" in err_lines[0]["error_message"]


# ── Test 4: Wide vs default cut & score cutoff ──────────────────────────────

def test_rerank_candidates_wide_path_and_cutoff(monkeypatch):
    """
    Wide path returns up to 10, default path returns up to 5,
    and score cutoff still applies.
    """
    from core.rerank import RERANK_TOP_N, RERANK_TOP_N_WIDE, rerank_candidates
    assert RERANK_TOP_N == 5
    assert RERANK_TOP_N_WIDE == 10

    # 1. 15 candidates with high scores that all pass cutoff
    candidates = [
        (DummyPoint(f"c{i}", f"Document text {i}"), 0.5)
        for i in range(15)
    ]
    query = "test query"

    class HighScoreModel:
        def predict(self, pairs):
            return [10.0 - (0.1 * i) for i in range(len(pairs))]

    monkeypatch.setattr("core.rerank.get_reranker_model", lambda: HighScoreModel())

    # Default path (top_n=None or top_n=RERANK_TOP_N): returns up to 5
    res_default = rerank_candidates(query, candidates)
    assert len(res_default) == 5

    res_default_explicit = rerank_candidates(query, candidates, top_n=RERANK_TOP_N)
    assert len(res_default_explicit) == 5

    # Wide path (top_n=RERANK_TOP_N_WIDE): returns up to 10
    res_wide = rerank_candidates(query, candidates, top_n=RERANK_TOP_N_WIDE)
    assert len(res_wide) == 10

    # 2. Score cutoff still applies: best score 10.0, only 3 within 8.0 margin
    class CutoffModel:
        def predict(self, pairs):
            scores = []
            for p in pairs:
                idx = int(p[1].split()[-1])
                if idx < 3:
                    scores.append(10.0 - idx)  # 10.0, 9.0, 8.0 (>= 10.0 - 8.0 = 2.0)
                else:
                    scores.append(1.0)         # 1.0 < 2.0 (filtered out)
            return scores

    monkeypatch.setattr("core.rerank.get_reranker_model", lambda: CutoffModel())

    # Even with wide path requesting 10, only 3 pass cutoff
    res_cutoff_wide = rerank_candidates(query, candidates, top_n=RERANK_TOP_N_WIDE)
    assert len(res_cutoff_wide) == 3


def test_agent_graph_retrieval_limits_and_top_n():
    """Verify get_retrieval_limits mapping to wide (10) vs default (5) path."""
    from core.agent_graph import get_retrieval_limits
    from core.rerank import RERANK_TOP_N, RERANK_TOP_N_WIDE

    # multi-hop / list queries -> 50 candidates -> wide path
    limit_wide, _ = get_retrieval_limits("list all statutory dues")
    assert limit_wide == 50
    target_top_n = RERANK_TOP_N_WIDE if limit_wide == 50 else RERANK_TOP_N
    assert target_top_n == 10

    # simple query -> 30 candidates -> default path
    limit_simple, _ = get_retrieval_limits("who is the auditor?")
    assert limit_simple == 30
    target_top_n_simple = RERANK_TOP_N_WIDE if limit_simple == 50 else RERANK_TOP_N
    assert target_top_n_simple == 5


def test_run_golden_records_retries_from_logs():
    """Verify run_golden.py captures retries and waited seconds from logs."""
    import logging
    from eval_snapshot.run_golden import run_single_question

    logger = logging.getLogger("AuditMind")
    logger.setLevel(logging.DEBUG)

    class RetryApp:
        def invoke(self, state):
            logger.info("Calling Groq API (openai/gpt-oss-120b) for grounded generation... (Attempt 1)")
            logger.warning("Retrying request to /chat/completions in 2.0s due to 429 rate limit")
            logger.info("Calling Groq API (openai/gpt-oss-120b) for grounded generation... (Attempt 2)")
            pt = DummyPoint("c1", "Discrepancy of 711605 found on page 5")
            return {
                "response": "Answer is 7,11,605 [c1].",
                "retrieved_chunks": [(pt, 0.95)],
                "retrieval_status": "ok",
            }

    q_item = {
        "id": "T1",
        "type": "number",
        "question": "What is the discrepancy?",
        "answerable": True,
        "gold_answers": ["711605"],
        "gold_page": 5,
    }

    res = run_single_question(q_item, "doc1", RetryApp())
    assert res["status"] == "ok"
    assert res["retries"] >= 1
    assert res["seconds_waited"] >= 2.0
