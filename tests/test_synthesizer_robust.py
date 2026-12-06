import os
import pytest
from unittest.mock import MagicMock, patch
from core.synthesizer import synthesize_answer
from eval_snapshot.run_golden import run_single_question

class DummyChunkPoint:
    def __init__(self, chunk_id, text, page=1):
        self.payload = {
            "chunk_id": chunk_id,
            "text": text,
            "page": page,
            "doc_name": "TestDoc",
            "entity_name": "TestEntity",
            "fiscal_year": "2023-24"
        }

def make_mock_completion(content, finish_reason="stop", prompt_tokens=100, completion_tokens=50):
    completion = MagicMock()
    choice = MagicMock()
    choice.finish_reason = finish_reason
    choice.message.content = content
    completion.choices = [choice]
    completion.usage.prompt_tokens = prompt_tokens
    completion.usage.completion_tokens = completion_tokens
    completion.usage.completion_tokens_details.reasoning_tokens = 10
    return completion

def test_empty_content_triggers_retry_then_fallback():
    """
    1) Empty content on model 1 causes a retry on model 1,
       and if still empty, falls back to model 2.
    """
    chunks = [DummyChunkPoint("c1", "Sample audit text for testing")]
    
    comp_empty_1 = make_mock_completion("", finish_reason="stop")
    comp_empty_2 = make_mock_completion("", finish_reason="stop")
    comp_success_model2 = make_mock_completion("Valid answer from model 2 [c1]", finish_reason="stop")
    
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [
        comp_empty_1,
        comp_empty_2,
        comp_success_model2
    ]
    
    with patch.dict(os.environ, {"GROQ_API_KEY": "fake_key"}), \
         patch("groq.Groq", return_value=mock_client):
        ans = synthesize_answer("What is the discrepancy?", chunks)
        
        assert "Valid answer from model 2" in ans
        assert mock_client.chat.completions.create.call_count == 3
        calls = mock_client.chat.completions.create.call_args_list
        # Model 1 was called twice (initial + 1 retry)
        assert calls[0].kwargs["model"] == "openai/gpt-oss-120b"
        assert calls[1].kwargs["model"] == "openai/gpt-oss-120b"
        # Model 2 was called on fallback
        assert calls[2].kwargs["model"] == "openai/gpt-oss-20b"

def test_finish_reason_length_triggers_retry():
    """
    2) finish_reason 'length' triggers a retry on the same model.
    """
    chunks = [DummyChunkPoint("c1", "Sample audit text for testing")]
    
    comp_length = make_mock_completion("Truncated answer...", finish_reason="length")
    comp_success = make_mock_completion("Full answer after retry [c1]", finish_reason="stop")
    
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [
        comp_length,
        comp_success
    ]
    
    with patch.dict(os.environ, {"GROQ_API_KEY": "fake_key"}), \
         patch("groq.Groq", return_value=mock_client):
        ans = synthesize_answer("What is the discrepancy?", chunks)
        
        assert "Full answer after retry" in ans
        assert mock_client.chat.completions.create.call_count == 2
        calls = mock_client.chat.completions.create.call_args_list
        assert calls[0].kwargs["model"] == "openai/gpt-oss-120b"
        assert calls[1].kwargs["model"] == "openai/gpt-oss-120b"

def test_max_completion_tokens_defaults_to_1500():
    """
    3) max_completion_tokens defaults to 1500 and respects env var.
    """
    chunks = [DummyChunkPoint("c1", "Sample audit text for testing")]
    comp_success = make_mock_completion("Answer text [c1]", finish_reason="stop")
    
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = comp_success
    
    # Check default 1500
    with patch.dict(os.environ, {"GROQ_API_KEY": "fake_key"}, clear=False), \
         patch("groq.Groq", return_value=mock_client):
        if "GROQ_MAX_COMPLETION_TOKENS" in os.environ:
            del os.environ["GROQ_MAX_COMPLETION_TOKENS"]
        synthesize_answer("Query", chunks)
        calls = mock_client.chat.completions.create.call_args_list
        assert calls[0].kwargs["max_completion_tokens"] == 1500

    # Check custom value via env
    mock_client.reset_mock()
    with patch.dict(os.environ, {"GROQ_API_KEY": "fake_key", "GROQ_MAX_COMPLETION_TOKENS": "2500"}), \
         patch("groq.Groq", return_value=mock_client):
        synthesize_answer("Query", chunks)
        calls = mock_client.chat.completions.create.call_args_list
        assert calls[0].kwargs["max_completion_tokens"] == 2500

def test_runner_records_fallback_model():
    """
    4) Runner interceptor attaches to AuditMind and records the fallback model,
       groq_calls, retries, waited seconds, and finish_reason.
    """
    import logging
    logger = logging.getLogger("AuditMind")
    logger.setLevel(logging.DEBUG)

    class DummyApp:
        def invoke(self, state):
            # Simulate logs emitted by synthesizer during retry and fallback
            logger.info("Calling Groq API (openai/gpt-oss-120b) for grounded generation... (Attempt 1)")
            logger.warning("Groq response issue (empty content) on model openai/gpt-oss-120b. Retrying once on same model...")
            logger.info("Calling Groq API (openai/gpt-oss-120b) for grounded generation... (Attempt 2)")
            logger.warning("Groq response issue (empty content) persisted on model openai/gpt-oss-120b after retry. Falling back to next model...")
            logger.info("Calling Groq API (openai/gpt-oss-20b) for grounded generation... (Attempt 1)")
            logger.info("Groq API call completed: model=openai/gpt-oss-20b finish_reason=stop prompt_tokens=150 completion_tokens=60 reasoning_tokens=0")
            logger.info("  [STAGE 6] Remote Groq API Call (openai/gpt-oss-20b): 0.420 s")

            pt = DummyChunkPoint("c1", "Discrepancy of 711605 found on page 5", page=5)
            return {
                "response": "The physical count discrepancy is 7,11,605 [c1].",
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

    res = run_single_question(q_item, "doc1", DummyApp())

    assert res["status"] == "ok"
    assert res["actual_model_used"] == "openai/gpt-oss-20b"
    assert res["model_used"] == "openai/gpt-oss-20b"
    assert res["groq_calls"] == 3
    assert res["finish_reason"] == "stop"
    assert res["retries"] == 0
    assert res["seconds_waited"] == 0.0


def test_missing_tiktoken_falls_back_gracefully():
    """When tiktoken is missing, synthesize_answer falls back to len(s)//4 without crashing."""
    chunks = [DummyChunkPoint("c1", "Sample audit text for testing")]
    comp_success = make_mock_completion("Fallback answer [c1]", finish_reason="stop")
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = comp_success

    real_import = __import__

    def fake_import(name, *args, **kwargs):
        if name == "tiktoken":
            raise ModuleNotFoundError("No module named 'tiktoken'")
        return real_import(name, *args, **kwargs)

    with patch.dict(os.environ, {"GROQ_API_KEY": "fake_key"}), \
         patch("groq.Groq", return_value=mock_client), \
         patch("builtins.__import__", side_effect=fake_import):
        ans = synthesize_answer("What is the discrepancy?", chunks)

    assert "Fallback answer" in ans

