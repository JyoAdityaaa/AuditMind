import os
import pytest
from unittest.mock import MagicMock, patch
import fitz
from core.vision_fallback import (
    transcribe_page,
    process_vision_fallback_for_document,
    get_cache_key,
    is_vision_fallback_enabled,
    clean_vision_transcription,
)

@pytest.fixture
def sample_pdf(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text((50, 50), "Page 1 Content")
    p2 = doc.new_page()
    p2.insert_text((50, 50), "Page 2 Table Content")
    doc.save(str(pdf_path))
    doc.close()
    return str(pdf_path)

def test_cache_hit_skips_call(sample_pdf, tmp_path, monkeypatch):
    """Test that SQLite cache hit skips calling Gemini."""
    db_file = str(tmp_path / "cache_test.db")
    monkeypatch.setenv("SQLITE_DB_PATH", db_file)
    monkeypatch.setenv("GEMINI_API_KEY", "mock-gemini-key")

    mock_call = MagicMock(return_value="| Col1 | Col2 |\n|---|---|\n| Val1 | Val2 |")
    with patch("core.vision_fallback.call_gemini_vision", mock_call):
        res1 = transcribe_page(sample_pdf, page_index=1)
        assert res1 == "| Col1 | Col2 |\n|---|---|\n| Val1 | Val2 |"
        assert mock_call.call_count == 1

        res2 = transcribe_page(sample_pdf, page_index=1)
        assert res2 == res1
        assert mock_call.call_count == 1

def test_failure_returns_empty_string(sample_pdf, tmp_path, monkeypatch):
    """Test that final failure logs exception and returns empty string without crashing."""
    db_file = str(tmp_path / "fail_test.db")
    monkeypatch.setenv("SQLITE_DB_PATH", db_file)
    monkeypatch.setenv("GEMINI_API_KEY", "mock-gemini-key")

    mock_fail = MagicMock(side_effect=Exception("500 Internal Server Error"))
    with patch("core.vision_fallback.call_gemini_vision", mock_fail):
        res = transcribe_page(sample_pdf, page_index=0)
        assert res == ""

def test_disabled_when_list_empty(sample_pdf, tmp_path, monkeypatch):
    """Test that vision fallback is disabled when VISION_FALLBACK_PAGES is empty."""
    db_file = str(tmp_path / "disabled_test.db")
    monkeypatch.setenv("SQLITE_DB_PATH", db_file)
    monkeypatch.setenv("GEMINI_API_KEY", "mock-gemini-key")
    monkeypatch.setenv("VISION_FALLBACK_PAGES", "")

    assert is_vision_fallback_enabled() is False

    mock_call = MagicMock(return_value="markdown table")
    with patch("core.vision_fallback.call_gemini_vision", mock_call):
        initial_chunks = [{"chunk_id": "chunk-1", "text": "hello", "page": 1, "source": sample_pdf}]
        res_chunks = process_vision_fallback_for_document(
            file_path=sample_pdf,
            chunks=initial_chunks,
            meta={"doc_id": "sample", "doc_name": "sample.pdf"}
        )
        assert mock_call.call_count == 0
        assert len(res_chunks) == len(initial_chunks)

def test_preamble_and_fence_removal():
    """Test that conversational preamble sentences and markdown fences are removed."""
    raw = (
        "Here is the table transcribed from page 16:\n"
        "```markdown\n"
        "| Particulars | May 2017 | Total |\n"
        "|---|---|---|\n"
        "| Old Age Pension | 5400900 | 16241800 |\n"
        "```"
    )
    cleaned = clean_vision_transcription(raw)
    expected = (
        "| Particulars | May 2017 | Total |\n"
        "|---|---|---|\n"
        "| Old Age Pension | 5400900 | 16241800 |"
    )
    assert cleaned == expected

def test_header_and_source_file_format(sample_pdf, tmp_path, monkeypatch):
    """Test that text header format and bare source_file/section/table_title are properly set."""
    db_file = str(tmp_path / "format_test.db")
    monkeypatch.setenv("SQLITE_DB_PATH", db_file)
    monkeypatch.setenv("GEMINI_API_KEY", "mock-gemini-key")
    monkeypatch.setenv("VISION_FALLBACK_PAGES", "1")

    raw = "Here is the table:\n```markdown\n| Col A | Col B |\n|---|---|\n| 1 | 2 |\n```"
    with patch("core.vision_fallback.call_gemini_vision", MagicMock(return_value=raw)):
        chunks = process_vision_fallback_for_document(
            file_path=sample_pdf,
            chunks=[],
            meta={"doc_id": "test_doc", "doc_name": "test_doc.pdf"}
        )
        assert len(chunks) == 1
        c = chunks[0]
        bare_name = os.path.basename(sample_pdf)
        assert c["source_file"] == bare_name
        assert c["section"] == "Table"
        assert c["table_title"] == "Page 1 table"
        expected_header = f"[Document: {bare_name} | Section: Table | Page: 1]\n"
        assert c["text"].startswith(expected_header)
        assert "| Col A | Col B |" in c["text"]
        assert "Here is the table" not in c["text"]
        assert "```" not in c["text"]
        assert c["embed_text"] == c["text"]
