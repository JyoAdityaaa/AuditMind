import os
import sys
import subprocess

# 1. Update core/vision_fallback.py
with open("core/vision_fallback.py", "r", encoding="utf-8") as f:
    vf_content = f.read()

# Add clean_vision_transcription function if not present
if "def clean_vision_transcription" not in vf_content:
    clean_func = '''def clean_vision_transcription(raw_text: str) -> str:
    """
    Strips leading conversational preambles (e.g. 'Here is the table...')
    and markdown code block fences (```markdown / ```).
    """
    if not raw_text:
        return ""
    text = raw_text.strip()

    fence_match = re.search(r"```(?:markdown|md)?\\s*\\n(.*?)\\n```", text, re.DOTALL | re.IGNORECASE)
    if fence_match:
        content = fence_match.group(1).strip()
    else:
        content = re.sub(r"^```(?:markdown|md)?\\s*\\n", "", text, flags=re.IGNORECASE)
        content = re.sub(r"\\n```\\s*$", "", content).strip()

    lines = content.splitlines()
    start_idx = 0
    for idx, line in enumerate(lines):
        if line.strip().startswith("|"):
            start_idx = idx
            break
    if start_idx > 0:
        content = "\\n".join(lines[start_idx:]).strip()

    content = re.sub(r"```\\s*$", "", content).strip()
    return content

'''
    vf_content = clean_func + vf_content

# Update chunk builder inside process_vision_fallback_for_document
old_chunk_block = '''            vision_text = transcribe_page(file_path, page_index=p - 1)
            if vision_text and vision_text.strip():
                cache_key = get_cache_key(file_bytes, p)
                chunk_id = f"vision-{cache_key}"
                extra_chunk = {
                    "chunk_id": chunk_id,
                    "text": vision_text,
                    "embed_text": vision_text,
                    "source": file_path,
                    "source_file": file_path,
                    "doc_id": meta.get("doc_id", os.path.splitext(os.path.basename(file_path))[0]),
                    "doc_name": meta.get("doc_name", os.path.basename(file_path)),
                    "entity_name": meta.get("entity_name", "Unknown Entity"),
                    "fiscal_year": meta.get("fiscal_year", "N/A"),
                    "report_type": meta.get("report_type", "Auditor\'s Report"),
                    "page_count": meta.get("page_count", 1),
                    "upload_timestamp": meta.get("upload_timestamp", ""),
                    "page": p,
                    "source_type": "vision_fallback",
                    "extraction_method": "vision_fallback",
                    "ocr_confidence": 100.0,
                    "bbox": [],
                }
                updated_chunks.append(extra_chunk)'''

new_chunk_block = '''            vision_text = transcribe_page(file_path, page_index=p - 1)
            if vision_text and vision_text.strip():
                cache_key = get_cache_key(file_bytes, p)
                chunk_id = f"vision-{cache_key}"
                bare_file_name = os.path.basename(file_path)
                cleaned_table = clean_vision_transcription(vision_text)
                header = f"[Document: {bare_file_name} | Section: Table | Page: {p}]\\n"
                chunk_text = header + cleaned_table
                extra_chunk = {
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "embed_text": chunk_text,
                    "source": bare_file_name,
                    "source_file": bare_file_name,
                    "section": "Table",
                    "table_title": f"Page {p} table",
                    "doc_id": meta.get("doc_id", os.path.splitext(bare_file_name)[0]),
                    "doc_name": meta.get("doc_name", bare_file_name),
                    "entity_name": meta.get("entity_name", "Unknown Entity"),
                    "fiscal_year": meta.get("fiscal_year", "N/A"),
                    "report_type": meta.get("report_type", "Auditor\'s Report"),
                    "page_count": meta.get("page_count", 1),
                    "upload_timestamp": meta.get("upload_timestamp", ""),
                    "page": p,
                    "source_type": "vision_fallback",
                    "extraction_method": "vision_fallback",
                    "ocr_confidence": 100.0,
                    "bbox": [],
                }
                updated_chunks.append(extra_chunk)'''

if old_chunk_block in vf_content:
    vf_content = vf_content.replace(old_chunk_block, new_chunk_block)

with open("core/vision_fallback.py", "w", encoding="utf-8") as f:
    f.write(vf_content)
print("Updated core/vision_fallback.py")

# 2. Update core/search.py ensure_payload_indexes to add keyword index on 'group_id'
with open("core/search.py", "r", encoding="utf-8") as f:
    search_content = f.read()

target_kw = 'keyword_fields = ["doc_id", "doc_name", "source_file", "source_type", "report_type"]'
replacement_kw = 'keyword_fields = ["doc_id", "doc_name", "source_file", "source_type", "report_type", "group_id"]'

if target_kw in search_content:
    search_content = search_content.replace(target_kw, replacement_kw)
    with open("core/search.py", "w", encoding="utf-8") as f:
        f.write(search_content)
    print("Updated core/search.py with group_id keyword index.")
else:
    print("core/search.py already contains group_id in keyword_fields or target not matched.")

# 3. Update tests/test_vision_fallback.py with 2 new tests
test_file_content = '''import os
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

    mock_call = MagicMock(return_value="| Col1 | Col2 |\\n|---|---|\\n| Val1 | Val2 |")
    with patch("core.vision_fallback.call_gemini_vision", mock_call):
        res1 = transcribe_page(sample_pdf, page_index=1)
        assert res1 == "| Col1 | Col2 |\\n|---|---|\\n| Val1 | Val2 |"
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
        "Here is the table transcribed from page 16:\\n"
        "```markdown\\n"
        "| Particulars | May 2017 | Total |\\n"
        "|---|---|---|\\n"
        "| Old Age Pension | 5400900 | 16241800 |\\n"
        "```"
    )
    cleaned = clean_vision_transcription(raw)
    expected = (
        "| Particulars | May 2017 | Total |\\n"
        "|---|---|---|\\n"
        "| Old Age Pension | 5400900 | 16241800 |"
    )
    assert cleaned == expected

def test_header_and_source_file_format(sample_pdf, tmp_path, monkeypatch):
    """Test that text header format and bare source_file/section/table_title are properly set."""
    db_file = str(tmp_path / "format_test.db")
    monkeypatch.setenv("SQLITE_DB_PATH", db_file)
    monkeypatch.setenv("GEMINI_API_KEY", "mock-gemini-key")
    monkeypatch.setenv("VISION_FALLBACK_PAGES", "1")

    raw = "Here is the table:\\n```markdown\\n| Col A | Col B |\\n|---|---|\\n| 1 | 2 |\\n```"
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
        expected_header = f"[Document: {bare_name} | Section: Table | Page: 1]\\n"
        assert c["text"].startswith(expected_header)
        assert "| Col A | Col B |" in c["text"]
        assert "Here is the table" not in c["text"]
        assert "```" not in c["text"]
        assert c["embed_text"] == c["text"]
'''

with open("tests/test_vision_fallback.py", "w", encoding="utf-8") as f:
    f.write(test_file_content)
print("Updated tests/test_vision_fallback.py with 2 new tests.")

# 4. Create scripts/probe_vision_rank.py (DO NOT RUN IT)
probe_script = '''"""
scripts/probe_vision_rank.py — Probe fusion and rerank ranks for page 16 vision chunks (T3 & T4).
"""
import os
import json
from dotenv import load_dotenv

load_dotenv()

from core.search import hybrid_search
from core.rerank import (
    get_reranker_model,
    _score_pairs_in_batches,
    RERANK_TOP_N,
    RERANK_MARGIN,
    RERANK_FLOOR,
)


def get_queries():
    golden_path = os.path.join("eval_snapshot", "golden_set.json")
    t3_query = "What is the total Old Age Pension withdrawn from bank?"
    t4_query = "What was the pension withdrawn in May 2017?"
    if os.path.exists(golden_path):
        with open(golden_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            for item in data:
                if item.get("id") == "T3":
                    t3_query = item.get("question", t3_query)
                elif item.get("id") == "T4":
                    t4_query = item.get("question", t4_query)
    return [("T3", t3_query), ("T4", t4_query)]


def probe_query(qid: str, query: str):
    search_limit = 30
    candidates = hybrid_search(query, limit=search_limit)

    in_candidates = False
    fused_rank = None

    for rank, (cand, score) in enumerate(candidates, start=1):
        p = cand.payload or {}
        cid = str(p.get("chunk_id", ""))
        page = p.get("page")
        if (page == 16 or str(page) == "16") and cid.startswith("vision-"):
            in_candidates = True
            fused_rank = rank
            break

    model = get_reranker_model()
    flat_pairs = []
    pair_to_point_idx = []
    for idx, (point, _) in enumerate(candidates):
        chunk_text = point.payload.get("embed_text") or point.payload.get("text", "")
        char_len = len(chunk_text)
        if char_len > 1800:
            for start in range(0, char_len, 1600):
                flat_pairs.append([query, chunk_text[start:start+1800]])
                pair_to_point_idx.append(idx)
                if start + 1800 >= char_len:
                    break
        else:
            flat_pairs.append([query, chunk_text])
            pair_to_point_idx.append(idx)

    scores = _score_pairs_in_batches(model, flat_pairs, batch_size=8)
    max_scores = {}
    for pair_idx, score in enumerate(scores):
        pt_idx = pair_to_point_idx[pair_idx]
        if pt_idx not in max_scores or score > max_scores[pt_idx]:
            max_scores[pt_idx] = score

    scored_candidates = []
    for pt_idx, score in max_scores.items():
        scored_candidates.append((candidates[pt_idx][0], float(score)))

    scored_candidates.sort(key=lambda x: (x[1], str(x[0].id)), reverse=True)
    best_score = scored_candidates[0][1] if scored_candidates else 0.0

    reranked_cut = []
    for item in scored_candidates:
        pt, score = item
        if len(reranked_cut) == 0 or (score >= (best_score - RERANK_MARGIN) and score >= RERANK_FLOOR):
            reranked_cut.append(item)
    final_cut = reranked_cut[:RERANK_TOP_N]
    final_cut_ids = {pt.id for pt, _ in final_cut}

    rerank_rank = None
    rerank_score = None
    survives = False

    if in_candidates:
        for r_rank, (pt, sc) in enumerate(scored_candidates, start=1):
            p = pt.payload or {}
            cid = str(p.get("chunk_id", ""))
            page = p.get("page")
            if (page == 16 or str(page) == "16") and cid.startswith("vision-"):
                rerank_rank = r_rank
                rerank_score = sc
                survives = pt.id in final_cut_ids
                break

    return {
        "qid": qid,
        "in_candidates": "Yes" if in_candidates else "No",
        "fused_rank": str(fused_rank) if fused_rank is not None else "-",
        "rerank_rank": str(rerank_rank) if rerank_rank is not None else "-",
        "rerank_score": f"{rerank_score:.3f}" if rerank_score is not None else "-",
        "best_score": f"{best_score:.3f}",
        "survives": "Yes" if survives else "No",
    }


def main():
    queries = get_queries()
    rows = [probe_query(qid, q) for qid, q in queries]

    header = f"{'Query':<6} | {'In Candidates':<13} | {'Fused Rank':<10} | {'Rerank Rank':<11} | {'Score':<8} | {'Best Score':<10} | {'Survives Cut':<12}"
    sep = "-" * len(header)
    print(header)
    print(sep)
    for r in rows:
        print(f"{r['qid']:<6} | {r['in_candidates']:<13} | {r['fused_rank']:<10} | {r['rerank_rank']:<11} | {r['score']:<8} | {r['best_score']:<10} | {r['survives']:<12}")


if __name__ == "__main__":
    main()
'''

with open("scripts/probe_vision_rank.py", "w", encoding="utf-8") as f:
    f.write(probe_script)
print("Created scripts/probe_vision_rank.py (not executed).")

# 5. Run only tests/test_vision_fallback.py
res = subprocess.run([sys.executable, "-m", "pytest", "tests/test_vision_fallback.py", "-v"], capture_output=True, text=True)
print("PYTEST RESULTS:")
print(res.stdout)
if res.stderr:
    print(res.stderr)
sys.exit(res.returncode)
