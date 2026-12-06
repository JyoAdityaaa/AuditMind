"""
Tests for golden evaluation runner and offline scorer.
All external calls (pipeline, sleep, Groq, Qdrant) are mocked.
"""
import sys
import os
import json
import pytest
from unittest.mock import MagicMock, patch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval_snapshot.run_golden import (
    run_single_question,
    run_evaluation,
    migrate_existing_results,
    classify_legacy_row,
)
from eval_snapshot.score_golden import (
    normalize,
    check_answer_correct,
    check_unanswerable,
    score_results,
)


# ── Test 1: Daily 429 stops the run and saves progress ───────────────────────

def test_daily_429_stops_run_and_saves_progress(tmp_path, monkeypatch):
    """A daily 429 stops the whole run, prints message, and exits with code 3."""
    results_file = tmp_path / "golden_results.jsonl"
    errors_file = tmp_path / "golden_errors.jsonl"
    set_file = tmp_path / "golden_set.json"

    # 2 questions
    q_data = [
        {"id": "Q1", "type": "single_fact", "question": "What is A?", "gold_answers": ["ansA"], "gold_page": 1, "answerable": True},
        {"id": "Q2", "type": "single_fact", "question": "What is B?", "gold_answers": ["ansB"], "gold_page": 2, "answerable": True},
    ]
    set_file.write_text(json.dumps(q_data), encoding="utf-8")

    # Mock agent app: Q1 succeeds, Q2 raises daily 429
    mock_app = MagicMock()

    class Daily429Exception(Exception):
        status_code = 429

    def side_effect(payload):
        if payload["question"] == "What is A?":
            return {"response": "ansA here", "retrieved_chunks": [], "retrieval_status": "success"}
        raise Daily429Exception("429 Too Many Requests - tokens per day (TPD) limit exceeded. Please wait 24h.")

    mock_app.invoke.side_effect = side_effect

    monkeypatch.setattr("time.sleep", lambda s: None)

    with pytest.raises(SystemExit) as exc_info:
        run_evaluation(
            golden_doc="test.pdf",
            batch_size=10,
            skip_preflight=True,
            agent_app=mock_app,
            results_path=str(results_file),
            errors_path=str(errors_file),
            golden_set_path=str(set_file),
        )

    assert exc_info.value.code == 3

    # Check progress saved: Q1 was written before exit!
    assert results_file.exists()
    lines = [json.loads(line) for line in results_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    assert lines[0]["id"] == "Q1"
    assert lines[0]["status"] == "ok"
    assert lines[0]["answer"] == "ansA here"


# ── Test 2: Per-minute 429 waits and retries ────────────────────────────────

def test_per_minute_429_waits_and_retries(tmp_path, monkeypatch):
    """Per-minute 429 waits Retry-After / backoff, retries up to 4 times, then succeeds."""
    mock_app = MagicMock()

    class PerMin429Exception(Exception):
        status_code = 429

    call_count = 0

    def side_effect(payload):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise PerMin429Exception("Rate limit reached. Retry-After: 15")
        return {"response": "Success after retry", "retrieved_chunks": [], "retrieval_status": "success"}

    mock_app.invoke.side_effect = side_effect

    slept_times = []
    monkeypatch.setattr("time.sleep", lambda s: slept_times.append(s))

    q_item = {"id": "Q1", "type": "single_fact", "question": "What is X?", "gold_answers": ["X"], "gold_page": 1, "answerable": True}
    res = run_single_question(q_item, doc_id="test", agent_app=mock_app)

    assert res["status"] == "ok"
    assert res["answer"] == "Success after retry"
    assert res["retries"] == 1
    assert len(slept_times) == 1
    assert slept_times[0] == 15.0
    assert res["seconds_waited"] == 15.0


# ── Test 3: Network error is never stored as an answer ───────────────────────

def test_network_error_never_stored_as_answer(monkeypatch):
    """A network error retries 3 times, records status error_network, and stores answer = ''."""
    mock_app = MagicMock()
    mock_app.invoke.side_effect = Exception("[Errno 11001] getaddrinfo failed - network unreachable")

    slept_times = []
    monkeypatch.setattr("time.sleep", lambda s: slept_times.append(s))

    q_item = {"id": "Q1", "type": "single_fact", "question": "What is X?", "gold_answers": ["X"], "gold_page": 1, "answerable": True}
    res = run_single_question(q_item, doc_id="test", agent_app=mock_app)

    assert res["status"] == "error_network"
    assert res["answer"] == ""  # NEVER stored as an answer!
    assert "getaddrinfo" in res["error"]
    assert res["retries"] == 3
    assert len(slept_times) == 3
    assert all(t == 10.0 for t in slept_times)


# ── Test 4: A rerun skips only ok rows ───────────────────────────────────────

def test_rerun_skips_only_ok_rows(tmp_path, monkeypatch):
    """On rerun, only 'ok' rows are preserved in results; non-ok rows move to errors and are rerun."""
    results_file = tmp_path / "golden_results.jsonl"
    errors_file = tmp_path / "golden_errors.jsonl"
    set_file = tmp_path / "golden_set.json"

    # 3 questions
    q_data = [
        {"id": "S1", "type": "single_fact", "question": "Q1", "gold_answers": ["A1"], "gold_page": 1, "answerable": True},
        {"id": "S2", "type": "single_fact", "question": "Q2", "gold_answers": ["A2"], "gold_page": 2, "answerable": True},
        {"id": "S3", "type": "single_fact", "question": "Q3", "gold_answers": ["A3"], "gold_page": 3, "answerable": True},
    ]
    set_file.write_text(json.dumps(q_data), encoding="utf-8")

    # Initial results: S1 is ok, S2 is error_network, S3 is error_rate_limit
    initial_rows = [
        {"id": "S1", "status": "ok", "question": "Q1", "answer": "Answer A1", "type": "single_fact", "answerable": True, "gold_answers": ["A1"], "gold_page": 1},
        {"id": "S2", "status": "error_network", "question": "Q2", "answer": "", "error": "getaddrinfo failed", "type": "single_fact", "answerable": True, "gold_answers": ["A2"], "gold_page": 2},
        {"id": "S3", "status": "error_rate_limit", "question": "Q3", "answer": "", "error": "429 rate limit", "type": "single_fact", "answerable": True, "gold_answers": ["A3"], "gold_page": 3},
    ]
    results_file.write_text("\n".join(json.dumps(r) for r in initial_rows) + "\n", encoding="utf-8")

    # Mock agent app: only S2 and S3 should be called!
    invoked_questions = []
    mock_app = MagicMock()
    mock_app.invoke.side_effect = lambda payload: (
        invoked_questions.append(payload["question"]) or
        {"response": f"Rerun {payload['question']}", "retrieved_chunks": [], "retrieval_status": "success"}
    )

    monkeypatch.setattr("time.sleep", lambda s: None)

    run_evaluation(
        golden_doc="test.pdf",
        batch_size=10,
        skip_preflight=True,
        agent_app=mock_app,
        results_path=str(results_file),
        errors_path=str(errors_file),
        golden_set_path=str(set_file),
    )

    # Verify S1 was skipped, S2 and S3 were executed
    assert invoked_questions == ["Q2", "Q3"]

    # Verify errors file received the failed S2 & S3 rows
    assert errors_file.exists()
    err_lines = [json.loads(line) for line in errors_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(err_lines) == 2
    assert {e["id"] for e in err_lines} == {"S2", "S3"}

    # Verify results file now has all 3 as 'ok'
    final_lines = [json.loads(line) for line in results_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(final_lines) == 3
    assert all(r["status"] == "ok" for r in final_lines)


# ── Test 5: The scorer accepts "Rs. 37.77 lakh" for gold "37.77 lakh" ────────

def test_scorer_accepts_lakh_formatting():
    """Scorer accepts 'Rs. 37.77 lakh', 'Rs. 37.77 lakhs', '37.77 lacs', and '.00' formatting."""
    # Direct normalization checks
    gold = "37.77 lakh"
    assert normalize("Rs. 37.77 lakh") == normalize(gold)
    assert normalize("Rs. 37.77 lakhs") == normalize(gold)
    assert normalize("Rs 37.77 lacs") == normalize(gold)
    assert normalize("37.77 lac") == normalize(gold)

    # Scorer check on sentence
    system_answer = "Rs 37.77 lakh was withdrawn from the Old Age Pension account without issuing a cheque."
    assert check_answer_correct(
        qid="S10",
        gold_answers=["37.77 lakh", "3777500"],
        answer=system_answer,
        answerable=True
    ) is True

    # Crores matching
    assert normalize("64.66 crore") == normalize("64.66 crores")
    assert check_answer_correct(
        qid="S5",
        gold_answers=["64.66 crore"],
        answer="The total balance was Rs. 64.66 crores.",
        answerable=True
    ) is True

    # Trailing .00 and comma removal
    assert normalize("3,777,500.00") == "3777500"
    assert check_answer_correct(
        qid="S10",
        gold_answers=["37.77 lakh", "3777500"],
        answer="Amount withdrawn was Rs. 3,777,500.00.",
        answerable=True
    ) is True


# ── Test 6: A blank answer is retried ────────────────────────────────────────

def test_blank_answer_is_retried(tmp_path, monkeypatch):
    """A blank answer or empty timestamp answer is classified as error_other and retried on rerun."""
    results_file = tmp_path / "golden_results.jsonl"
    errors_file = tmp_path / "golden_errors.jsonl"
    set_file = tmp_path / "golden_set.json"

    q_data = [
        {"id": "L3", "type": "list", "question": "Chart of accounts codes?", "gold_answers": ["Fund Code"], "gold_page": 8, "answerable": True},
    ]
    set_file.write_text(json.dumps(q_data), encoding="utf-8")

    # Initial result has only timestamp (blank substantive answer)
    initial_row = {
        "id": "L3",
        "question": "Chart of accounts codes?",
        "answer": "\n\n*Generated at: 2026-11-23 01:10:03 PM IST*",
        "type": "list",
        "answerable": True,
        "gold_answers": ["Fund Code"],
        "gold_page": 8,
    }
    results_file.write_text(json.dumps(initial_row) + "\n", encoding="utf-8")

    invoked = []
    mock_app = MagicMock()
    mock_app.invoke.side_effect = lambda payload: (
        invoked.append(payload["question"]) or
        {"response": "Fund Code, Function Code", "retrieved_chunks": [], "retrieval_status": "success"}
    )

    monkeypatch.setattr("time.sleep", lambda s: None)

    run_evaluation(
        golden_doc="test.pdf",
        batch_size=10,
        skip_preflight=True,
        agent_app=mock_app,
        results_path=str(results_file),
        errors_path=str(errors_file),
        golden_set_path=str(set_file),
    )

    # Verify L3 was NOT skipped — it was retried!
    assert len(invoked) == 1
    assert invoked[0] == "Chart of accounts codes?"

    # Verify errors file received the blank answer row as error_other
    assert errors_file.exists()
    err_lines = [json.loads(line) for line in errors_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(err_lines) == 1
    assert err_lines[0]["id"] == "L3"
    assert err_lines[0]["status"] == "error_other"


# ── Test 7: --lite selects exactly the 12 IDs, in order, and fails on missing ──

def test_lite_preset_selection_and_missing_id(tmp_path, monkeypatch):
    """--lite selects exactly the 12 IDs in order and fails clearly on a missing ID."""
    results_file = tmp_path / "golden_results.jsonl"
    errors_file = tmp_path / "golden_errors.jsonl"
    set_file = tmp_path / "golden_set.json"
    lite_file = tmp_path / "golden_lite_ids.json"

    expected_lite_ids = ["T3", "M3", "T4", "T5", "L2", "L3", "T6", "S10", "T1", "M1", "U4", "S1"]
    lite_file.write_text(json.dumps(expected_lite_ids), encoding="utf-8")

    # Create full set with all 12 lite IDs plus extra questions in arbitrary order
    all_q_ids = [
        "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10",
        "T1", "T2", "T3", "T4", "T5", "T6", "L1", "L2", "L3",
        "M1", "M2", "M3", "U1", "U2", "U3", "U4"
    ]
    full_q_data = [
        {"id": qid, "type": "single_fact", "question": f"Question {qid}", "gold_answers": [f"ans_{qid}"], "gold_page": 1, "answerable": True}
        for qid in all_q_ids
    ]
    set_file.write_text(json.dumps(full_q_data), encoding="utf-8")

    invoked_qids = []
    mock_app = MagicMock()
    mock_app.invoke.side_effect = lambda payload: (
        invoked_qids.append(payload["question"].replace("Question ", "")) or
        {"response": "sample answer", "retrieved_chunks": [], "retrieval_status": "success"}
    )

    monkeypatch.setattr("time.sleep", lambda s: None)

    # 1. Test selection of exactly the 12 IDs in order
    run_evaluation(
        golden_doc="test.pdf",
        batch_size=20,
        skip_preflight=True,
        lite=True,
        agent_app=mock_app,
        results_path=str(results_file),
        errors_path=str(errors_file),
        golden_set_path=str(set_file),
        lite_ids_path=str(lite_file),
    )

    assert invoked_qids == expected_lite_ids

    # 2. Test failure when an ID from lite set is missing from golden_set.json
    incomplete_q_data = [q for q in full_q_data if q["id"] != "U4"]
    missing_set_file = tmp_path / "golden_set_missing.json"
    missing_set_file.write_text(json.dumps(incomplete_q_data), encoding="utf-8")

    with pytest.raises(ValueError) as exc_info:
        run_evaluation(
            golden_doc="test.pdf",
            batch_size=20,
            skip_preflight=True,
            lite=True,
            agent_app=mock_app,
            results_path=str(tmp_path / "res_missing.jsonl"),
            errors_path=str(tmp_path / "err_missing.jsonl"),
            golden_set_path=str(missing_set_file),
            lite_ids_path=str(lite_file),
        )

    assert "U4" in str(exc_info.value)
    assert "missing" in str(exc_info.value).lower()


# ── Test 8: Preflight differentiates import errors from connection errors ───

def test_preflight_missing_module_reports_import_error(monkeypatch):
    """Preflight with a missing module reports an import error, not 'Qdrant unreachable'."""
    from eval_snapshot.run_golden import run_preflight

    # Make importing qdrant_client raise ModuleNotFoundError
    real_import = __import__
    def fake_import(name, *args, **kwargs):
        if "qdrant_client" in name:
            raise ModuleNotFoundError(f"No module named '{name}'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", fake_import)

    with pytest.raises(RuntimeError) as exc_info:
        run_preflight()

    err_msg = str(exc_info.value)
    assert "Import error" in err_msg
    assert "ModuleNotFoundError" in err_msg
    assert "Qdrant unreachable" not in err_msg


def test_preflight_connection_error_reports_qdrant_unreachable(monkeypatch):
    """Real connection error reports 'Qdrant unreachable' and shows exception type."""
    from eval_snapshot.run_golden import run_preflight

    mock_qc_class = MagicMock()
    mock_instance = MagicMock()
    mock_instance.get_collections.side_effect = ConnectionError("Could not resolve host")
    mock_qc_class.return_value = mock_instance

    monkeypatch.setenv("QDRANT_URL", "https://mock.qdrant.io")
    monkeypatch.setenv("QDRANT_API_KEY", "mock-key")
    monkeypatch.setattr("qdrant_client.QdrantClient", mock_qc_class)

    with pytest.raises(RuntimeError) as exc_info:
        run_preflight()

    err_msg = str(exc_info.value)
    assert "Qdrant unreachable" in err_msg
    assert "ConnectionError" in err_msg
    assert "Import error" not in err_msg


def test_preflight_qdrant_timeout_and_no_args_to_get_collections(monkeypatch):
    """The preflight calls get_collections() with no arguments and creates the client with a timeout."""
    from eval_snapshot.run_golden import run_preflight

    mock_qc_class = MagicMock()
    mock_instance = MagicMock()
    mock_qc_class.return_value = mock_instance

    # Mock Groq to complete preflight cleanly
    mock_groq_class = MagicMock()
    mock_groq_instance = MagicMock()
    mock_groq_class.return_value = mock_groq_instance

    monkeypatch.setenv("QDRANT_URL", "https://mock.qdrant.io")
    monkeypatch.setenv("QDRANT_API_KEY", "mock-key")
    monkeypatch.setenv("GROQ_API_KEY", "mock-groq-key")
    monkeypatch.setattr("qdrant_client.QdrantClient", mock_qc_class)
    monkeypatch.setattr("groq.Groq", mock_groq_class)

    run_preflight(qdrant_timeout=25.0)

    # 1. Verify QdrantClient was instantiated with timeout=25.0
    mock_qc_class.assert_called_once()
    _, kwargs = mock_qc_class.call_args
    assert kwargs.get("timeout") == 25.0
    assert kwargs.get("url") == "https://mock.qdrant.io"
    assert kwargs.get("api_key") == "mock-key"

    # 2. Verify get_collections() was called with NO arguments
    mock_instance.get_collections.assert_called_once_with()


# ── Test 11: Number comma stripping, date parsing, and negative match ────────

def test_number_and_date_matching_rules():
    """Verify comma/space stripping, date parsing, and negative number matching."""
    from eval_snapshot.score_golden import match_item, check_answer_correct

    # '7,11,605' vs '711605' is a match
    assert match_item("7,11,605", "711605") is True
    assert match_item("711605", "7,11,605") is True
    assert check_answer_correct(
        qid="T6",
        gold_answers=["711605"],
        answer="The total unclaimed tax deducted at source is Rs 7,11,605.",
        answerable=True
    ) is True

    # '2 August 2017' vs '02.08.2017' is a match
    assert match_item("2 August 2017", "02.08.2017") is True
    assert match_item("02.08.2017", "2 August 2017") is True
    assert check_answer_correct(
        qid="S1",
        gold_answers=["02.08.2017"],
        answer="Report issue date: 2 August 2017",
        answerable=True
    ) is True

    # '3,777,500' vs '16,241,800' is not a match
    assert match_item("3,777,500", "16,241,800") is False
    assert match_item("16,241,800", "3,777,500") is False
    assert check_answer_correct(
        qid="T3",
        gold_answers=["16241800"],
        answer="The total Old Age Pension withdrawn was Rs. 3,777,500.00.",
        answerable=True
    ) is False


# ── Test 12: Confidence receives non-None scores from retrieved chunks ───────

def test_confidence_receives_non_none_scores(monkeypatch):
    """compute_confidence receives non-None, non-empty scores from retrieved chunks."""
    captured_kwargs = {}

    def mock_compute_confidence(**kwargs):
        captured_kwargs.update(kwargs)
        return {"level": "high", "score": 85}

    monkeypatch.setattr("core.confidence.compute_confidence", mock_compute_confidence)

    mock_app = MagicMock()
    mock_point = MagicMock()
    mock_point.payload = {"chunk_id": "test-c1", "page": 1, "text": "Report date: 02.08.2017"}
    mock_app.invoke.return_value = {
        "response": "The report date is 02.08.2017 [1].",
        "retrieved_chunks": [(mock_point, 0.88)],
        "retrieval_status": "success",
    }

    q_item = {"id": "S1", "type": "single_fact", "question": "Date?", "gold_answers": ["02.08.2017"], "gold_page": 1, "answerable": True}
    res = run_single_question(q_item, doc_id="test", agent_app=mock_app)

    assert captured_kwargs.get("scores") == [0.88]
    assert captured_kwargs.get("retrieval_status") == "success"
    assert res["conf_level"] == "high"
    assert res["conf_score"] == 85


# ── Test 13: Context and context_chunks are saved in result row ──────────────

def test_context_is_saved():
    """Each result row contains 'context' string and 'context_chunks' list of {id, page, text}."""
    mock_app = MagicMock()
    mock_point = MagicMock()
    mock_point.payload = {
        "chunk_id": "chunk-xyz",
        "page": 4,
        "text": "Audit was conducted by Sanjeet Patra.",
        "doc_name": "AuditReport.pdf"
    }
    mock_app.invoke.return_value = {
        "response": "Sanjeet Patra was the partner.",
        "retrieved_chunks": [(mock_point, 0.92)],
        "retrieval_status": "success",
    }

    q_item = {"id": "S2", "type": "single_fact", "question": "Partner?", "gold_answers": ["Sanjeet Patra"], "gold_page": 4, "answerable": True}
    res = run_single_question(q_item, doc_id="test", agent_app=mock_app)

    assert "context" in res
    assert isinstance(res["context"], str)
    assert "Sanjeet Patra" in res["context"]
    assert "chunk-xyz" in res["context"]
    assert "context_chunks" in res
    assert isinstance(res["context_chunks"], list)
    assert len(res["context_chunks"]) == 1
    assert res["context_chunks"][0] == {
        "id": "chunk-xyz",
        "page": 4,
        "text": "Audit was conducted by Sanjeet Patra."
    }


# ── Test 14: Synthesizer chunk ID pattern keeps 'doc-card-abc' whole ─────────

def test_synthesizer_chunk_id_pattern_keeps_doc_card_whole():
    """Regex pattern extracts whole IDs including 'doc-card-abc' and standard hex/UUIDs."""
    import re
    context_block = (
        "--- SOURCE 1 [Doc: PublicDoc.pdf | Entity: BMC | FY: 2017 | Page: N/A | Chunk ID: doc-card-abc] ---\n"
        "Document Card Summary\n"
        "--- SOURCE 2 [Doc: PublicDoc.pdf | Entity: BMC | FY: 2017 | Page: 1 | Chunk ID: 12345-6789-abcd] ---\n"
        "Source text here\n"
    )
    extracted = re.findall(r'Chunk ID:\s*([^\s\]]+)', context_block)
    assert extracted == ["doc-card-abc", "12345-6789-abcd"]
    assert "doc-card-abc" in extracted
    assert not any(x == "d" for x in extracted)


# ── Test 15: --force flag re-runs an OK row and backups prev results ─────────

def test_force_flag_reruns_ok_row(tmp_path, monkeypatch):
    """With --force and --only/--lite, OK rows are re-run and golden_results.prev.jsonl is created."""
    results_file = tmp_path / "golden_results.jsonl"
    prev_file = tmp_path / "golden_results.prev.jsonl"
    errors_file = tmp_path / "golden_errors.jsonl"
    set_file = tmp_path / "golden_set.json"

    # Seed results_file with an existing OK row for S1
    existing_row = {
        "id": "S1", "status": "ok", "type": "single_fact", "answerable": True,
        "question": "What is the date of issue?", "answer": "Old answer",
        "gold_answers": ["02.08.2017"], "gold_page": 1, "conf_level": "medium",
        "conf_score": 60, "model_used": "groq", "llm_call_count": 1,
        "retries": 0, "seconds_waited": 0.0, "elapsed_s": 1.0
    }
    results_file.write_text(json.dumps(existing_row) + "\n", encoding="utf-8")

    q_data = [
        {"id": "S1", "type": "single_fact", "question": "What is the date of issue?", "gold_answers": ["02.08.2017"], "gold_page": 1, "answerable": True}
    ]
    set_file.write_text(json.dumps(q_data), encoding="utf-8")

    mock_app = MagicMock()
    mock_app.invoke.return_value = {
        "response": "New forced answer 02.08.2017",
        "retrieved_chunks": [],
        "retrieval_status": "success"
    }

    run_evaluation(
        golden_doc="test.pdf",
        batch_size=5,
        only_ids=["S1"],
        skip_preflight=True,
        force=True,
        agent_app=mock_app,
        results_path=str(results_file),
        errors_path=str(errors_file),
        golden_set_path=str(set_file),
    )

    # 1. Verify golden_results.prev.jsonl was created and contains the old row
    assert prev_file.exists()
    prev_lines = [json.loads(line) for line in prev_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(prev_lines) == 1
    assert prev_lines[0]["answer"] == "Old answer"

    # 2. Verify agent_app was invoked to re-run S1
    assert mock_app.invoke.call_count == 1

    # 3. Verify results_file now contains the new run
    new_lines = [json.loads(line) for line in results_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(line["answer"] == "New forced answer 02.08.2017" for line in new_lines)


def test_subset_flag_selects_ids_in_order(tmp_path, monkeypatch):
    """--subset runs exactly the IDs in the JSON list in order and works with --force."""
    results_file = tmp_path / "golden_results.jsonl"
    prev_file = tmp_path / "golden_results.prev.jsonl"
    errors_file = tmp_path / "golden_errors.jsonl"
    set_file = tmp_path / "golden_set.json"
    subset_file = tmp_path / "subset_custom.json"

    all_ids = ["S1", "S5", "T1", "U2"]
    set_file.write_text(
        json.dumps([
            {"id": qid, "type": "single_fact", "question": f"Q {qid}", "gold_answers": [qid], "gold_page": 1, "answerable": True}
            for qid in all_ids
        ]),
        encoding="utf-8",
    )
    subset_file.write_text(json.dumps(["T1", "S5"]), encoding="utf-8")

    # Seed T1 as already OK to confirm --force + --subset re-runs it
    results_file.write_text(
        json.dumps({"id": "T1", "status": "ok", "answer": "Old T1"}) + "\n",
        encoding="utf-8",
    )

    seen = []
    mock_app = MagicMock()
    mock_app.invoke.side_effect = lambda payload: (
        seen.append(payload["question"].replace("Q ", "")) or
        {"response": "Answer", "retrieved_chunks": [], "retrieval_status": "success"}
    )
    monkeypatch.setattr("time.sleep", lambda s: None)

    run_evaluation(
        golden_doc="test.pdf",
        batch_size=10,
        skip_preflight=True,
        force=True,
        agent_app=mock_app,
        results_path=str(results_file),
        errors_path=str(errors_file),
        prev_path=str(prev_file),
        golden_set_path=str(set_file),
        subset_path=str(subset_file),
    )

    assert seen == ["T1", "S5"]
    assert prev_file.exists()


def test_retrieval_only_skips_synthesis_and_persists_ok(tmp_path, monkeypatch):
    """retrieval_only keeps blank answer as status='ok' on run and resume, and skips Groq preflight."""
    from eval_snapshot.run_golden import run_preflight
    import core.synthesizer as syn_mod

    # 1. Preflight with check_groq=False does not require GROQ_API_KEY
    mock_qc_class = MagicMock()
    monkeypatch.setenv("QDRANT_URL", "https://mock.qdrant.io")
    monkeypatch.setenv("QDRANT_API_KEY", "mock-key")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("qdrant_client.QdrantClient", mock_qc_class)
    run_preflight(check_groq=False)

    # 2. run_single_question patches synthesize_answer and saves retrieval_only='True' + status='ok'
    called_synth = []
    monkeypatch.setattr(syn_mod, "synthesize_answer", lambda *a, **kw: called_synth.append(True) or "SHOULD NOT RUN")

    mock_point = MagicMock()
    mock_point.payload = {"chunk_id": "c-ret", "page": 9, "text": "Balance 64.66 crore in 24 banks."}

    class RetApp:
        def invoke(self, payload):
            resp = syn_mod.synthesize_answer(payload["question"], [(mock_point, 0.9)], doc_catalog=[])
            return {"response": resp, "retrieved_chunks": [(mock_point, 0.9)], "retrieval_status": "success"}

    q_item = {"id": "S5", "type": "single_fact", "question": "Balance?", "gold_answers": ["64.66 crore"], "gold_page": 9, "answerable": True}
    res = run_single_question(q_item, doc_id="doc", agent_app=RetApp(), retrieval_only=True)

    assert called_synth == []
    assert res["status"] == "ok"
    assert res["answer"] == ""
    assert res["retrieval_only"] is True
    assert res["model_used"] == "retrieval_only"
    assert res["retrieval_hit"] is True

    # 3. migrate_existing_results preserves blank-answer retrieval_only ok row
    results_file = tmp_path / "ret_results.jsonl"
    errors_file = tmp_path / "ret_errors.jsonl"
    results_file.write_text(json.dumps(res) + "\n", encoding="utf-8")
    done_ids = migrate_existing_results(str(results_file), str(errors_file))
    assert done_ids == {"S5"}
    assert not errors_file.exists()


def test_module_not_found_stops_batch_immediately(tmp_path, monkeypatch):
    """ModuleNotFoundError fails fast without retrying within the question or across remaining questions."""
    results_file = tmp_path / "golden_results.jsonl"
    errors_file = tmp_path / "golden_errors.jsonl"
    set_file = tmp_path / "golden_set.json"

    set_file.write_text(
        json.dumps([
            {"id": "S1", "type": "single_fact", "question": "Q1", "gold_answers": ["A1"], "gold_page": 1, "answerable": True},
            {"id": "S2", "type": "single_fact", "question": "Q2", "gold_answers": ["A2"], "gold_page": 2, "answerable": True},
        ]),
        encoding="utf-8",
    )

    mock_app = MagicMock()
    mock_app.invoke.side_effect = ModuleNotFoundError("No module named 'timeout_helper'")
    monkeypatch.setattr("time.sleep", lambda s: None)

    with pytest.raises(SystemExit) as exc_info:
        run_evaluation(
            golden_doc="test.pdf",
            batch_size=10,
            skip_preflight=True,
            agent_app=mock_app,
            results_path=str(results_file),
            errors_path=str(errors_file),
            golden_set_path=str(set_file),
        )

    assert exc_info.value.code == 1
    assert mock_app.invoke.call_count == 1
    err_rows = [json.loads(line) for line in errors_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(err_rows) == 1
    assert err_rows[0]["id"] == "S1"
    assert err_rows[0]["error_type"] == "ModuleNotFoundError"


def test_score_results_retrieval_only_skips_answer_correctness(tmp_path):
    """score_results scores retrieval_hit and pages_hit while skipping answer correctness for retrieval_only=True."""
    set_file = tmp_path / "golden_set.json"
    results_file = tmp_path / "ret_results.jsonl"
    report_file = tmp_path / "ret_report.md"

    q_data = [
        {"id": "S5", "type": "single_fact", "question": "24 banks?", "gold_answers": ["64.66 crore"], "gold_page": 9, "answerable": True},
        {"id": "L1", "type": "list", "question": "Agencies?", "gold_answers": ["JAGRUTI", "PMR", "RAMKY"], "gold_page": 14, "answerable": True},
        {"id": "U2", "type": "unanswerable", "question": "Audit fee?", "gold_answers": [], "gold_page": None, "answerable": False},
    ]
    set_file.write_text(json.dumps(q_data), encoding="utf-8")

    rows = [
        {
            "id": "S5", "status": "ok", "type": "single_fact", "answerable": True,
            "retrieval_only": True, "answer": "",
            "gold_answers": ["64.66 crore"], "gold_page": 9, "pages_hit": [9, 10],
            "context": "The 24 banks balance is 64.66 crore.", "conf_level": "unscored", "elapsed_s": 4.0,
        },
        {
            "id": "L1", "status": "ok", "type": "list", "answerable": True,
            "retrieval_only": True, "answer": "",
            "gold_answers": ["JAGRUTI", "PMR", "RAMKY"], "gold_page": 14, "pages_hit": [1, 2],
            "context": "Only JAGRUTI and PMR are shown here.", "conf_level": "unscored", "elapsed_s": 6.0,
        },
        {
            "id": "U2", "status": "ok", "type": "unanswerable", "answerable": False,
            "retrieval_only": True, "answer": "",
            "gold_answers": [], "gold_page": None, "pages_hit": [3],
            "context": "Some other text.", "conf_level": "unscored", "elapsed_s": 2.0,
        },
    ]
    results_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    summary = score_results(
        results_path=str(results_file),
        golden_set_path=str(set_file),
        report_path=str(report_file),
    )

    assert summary["total_scored"] == 3
    assert summary["retrieval_only"] is True
    assert summary["correct"] is None
    assert summary["accuracy"] is None
    assert summary["retrieval_hits"] == 1
    assert summary["retrieval_eligible"] == 2
    assert summary["page_hits"] == 1
    assert summary["page_eligible"] == 2
    assert summary["avg_elapsed_s"] == 4.0
    assert summary["failures_count"] == 1  # only L1 retrieval miss; S5 succeeded and U2 is unanswerable

    report_text = report_file.read_text(encoding="utf-8")
    assert "Retrieval & Page Hit Rate" in report_text
    assert "Skipped in retrieval-only mode" in report_text
    assert "L1" in report_text


