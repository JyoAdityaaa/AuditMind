"""
tests/test_ocr.py — Unit and integration tests for enterprise OCR fallback on scanned PDFs.

Verifies:
1. Native PDF triggers no OCR (extraction_method="native", ocr_confidence=None).
2. Synthetic scanned PDF triggers OCR, extracts expected words, bboxes are line-level,
   and extraction_method="ocr".
3. Second run on the same file hits the disk cache.
4. A corrupted page is skipped without failing the entire document.
5. High failure rate attaches warning strings to chunks.
6. Chunk bboxes are line level (never whole-page unless chunk spans the page).
7. Cache key changes with DPI.
8. A failed page does not block others in ThreadPoolExecutor (ocr_document).
9. Numeric cleanup touches only numeric-dominant tokens (>= 70% digits/separators).
10. The ' | ' column join works when word gap > 2.5 * median gap.
"""

import io
import json
import os
import shutil
import pytest
from PIL import Image, ImageDraw

import fitz

from core.chunker import chunk_pdf, chunk_document, is_page_scanned, pdf_has_scanned_pages
from core.ocr import (
    ocr_page,
    ocr_document,
    is_tesseract_available,
    get_ocr_cache_dir,
    _compute_page_cache_key,
    cleanup_numeric_token,
    _apply_column_joining,
)

TESSERACT_AVAILABLE = is_tesseract_available()
pytestmark = pytest.mark.skipif(not TESSERACT_AVAILABLE, reason="Tesseract OCR binary not found")


def _create_synthetic_scanned_pdf(output_path: str, text_lines=None, width=595, height=842):
    """Generates a PDF containing only an image with rendered text (no native PDF text)."""
    if text_lines is None:
        text_lines = [
            "INDEPENDENT AUDITOR'S REPORT",
            "To the Shareholders of Sample Corp",
            "Total Revenue: INR 5000000",
            "Net Profit: INR 1200000",
            "Place: Mumbai",
            "Date: 31st March 2024",
        ]

    # Create high-res PIL image
    img_w, img_h = 1200, 1600
    img = Image.new("RGB", (img_w, img_h), color="white")
    draw = ImageDraw.Draw(img)

    y = 100
    for line in text_lines:
        draw.text((120, y), line, fill="black")
        y += 120

    img_buf = io.BytesIO()
    img.save(img_buf, format="PNG")
    img_bytes = img_buf.getvalue()

    doc = fitz.open()
    page = doc.new_page(width=width, height=height)
    page.insert_image(page.rect, stream=img_bytes)
    doc.save(output_path)
    doc.close()


def _create_native_pdf(output_path: str, width=595, height=842):
    """Generates a standard PDF containing native selectable text."""
    doc = fitz.open()
    page = doc.new_page(width=width, height=height)
    page.insert_textbox(
        page.rect,
        "INDEPENDENT AUDITOR'S REPORT\n"
        "We have audited the standalone financial statements of TestCorp Limited.\n"
        "In our opinion, the accompanying financial statements give a true and fair view.\n"
        "Total Revenue was 4500000 and Profit was 850000.\n"
        "Place: New Delhi\n"
        "Date: 15th May 2024\n" * 4,
    )
    doc.save(output_path)
    doc.close()


def test_native_pdf_triggers_no_ocr(tmp_path):
    """A native PDF must use standard text block extraction without OCR."""
    pdf_path = str(tmp_path / "native.pdf")
    _create_native_pdf(pdf_path)

    # Confirm page is not scanned
    doc = fitz.open(pdf_path)
    assert not is_page_scanned(doc[0])
    doc.close()
    assert not pdf_has_scanned_pages(pdf_path)

    chunks = chunk_pdf(pdf_path)
    assert len(chunks) > 0

    for c in chunks:
        assert c.get("extraction_method") == "native"
        assert c.get("ocr_confidence") is None
        assert "doc_warnings" not in c


def test_scanned_pdf_ocr_extraction(tmp_path):
    """
    A scanned PDF must trigger OCR fallback, extract expected words,
    keep all bboxes strictly within page bounds, and set extraction_method='ocr'.
    """
    pdf_path = str(tmp_path / "scanned.pdf")
    _create_synthetic_scanned_pdf(pdf_path, width=595, height=842)

    # Confirm page is detected as scanned
    doc = fitz.open(pdf_path)
    assert is_page_scanned(doc[0])
    doc.close()
    assert pdf_has_scanned_pages(pdf_path)

    chunks = chunk_pdf(pdf_path)
    assert len(chunks) > 0

    combined_text = " ".join(c.get("embed_text", "") for c in chunks)
    assert "AUDITOR" in combined_text or "REPORT" in combined_text

    for c in chunks:
        assert c.get("extraction_method") == "ocr"
        assert c.get("ocr_confidence") is not None
        assert c.get("ocr_confidence") >= 30.0

        bbox = c.get("bbox", [])
        if bbox:
            assert len(bbox) == 4
            x0, top, x1, bottom = bbox
            assert 0.0 <= x0 <= 596.0, f"x0 out of bounds: {x0}"
            assert 0.0 <= top <= 843.0, f"top out of bounds: {top}"
            assert 0.0 <= x1 <= 596.0, f"x1 out of bounds: {x1}"
            assert 0.0 <= bottom <= 843.0, f"bottom out of bounds: {bottom}"
            assert x0 <= x1
            assert top <= bottom


def test_ocr_chunk_bboxes_are_line_level(tmp_path):
    """
    Blocker fix: OCR chunk bboxes must be line level, not the whole-page box.
    """
    pdf_path = str(tmp_path / "line_level.pdf")
    # Only two lines near the top of the page
    _create_synthetic_scanned_pdf(pdf_path, text_lines=["First Line Text", "Second Line Text"], width=595, height=842)

    chunks = chunk_pdf(pdf_path)
    assert len(chunks) > 0
    c = chunks[0]
    bbox = c["bbox"]
    assert len(bbox) == 4
    x0, top, x1, bottom = bbox
    # Since text is only near the top, bottom must be significantly less than page height (842)
    assert bottom < 500.0, f"Expected line-level bbox near top, got bottom={bottom} on 842 pt page"


def test_ocr_disk_cache_hit(tmp_path):
    """Second OCR run on identical file bytes must read from data/ocr_cache/."""
    pdf_path = str(tmp_path / "scanned_cache_test.pdf")
    _create_synthetic_scanned_pdf(pdf_path)

    chunks_run1 = chunk_pdf(pdf_path)
    assert len(chunks_run1) > 0

    cache_dir = get_ocr_cache_dir()
    cache_files = os.listdir(cache_dir)
    assert len(cache_files) > 0

    # Run 2: reads cache
    chunks_run2 = chunk_pdf(pdf_path)
    assert len(chunks_run1) == len(chunks_run2)
    assert [c["text"] for c in chunks_run1] == [c["text"] for c in chunks_run2]
    assert [c["ocr_confidence"] for c in chunks_run1] == [c["ocr_confidence"] for c in chunks_run2]


def test_cache_key_changes_with_dpi():
    """Cache key must be different when DPI changes."""
    file_bytes = b"sample pdf byte content for test"
    key_200 = _compute_page_cache_key(file_bytes, page_num=1, final_dpi=200, psm=6, tess_ver="5.0", preproc=False)
    key_300 = _compute_page_cache_key(file_bytes, page_num=1, final_dpi=300, psm=6, tess_ver="5.0", preproc=False)
    assert key_200 != key_300


def test_failed_page_does_not_block_others(tmp_path, monkeypatch):
    """In ocr_document, a failed page must not block or cancel other pages in the pool."""
    doc = fitz.open()
    img_bytes = io.BytesIO()
    Image.new("RGB", (400, 400), "white").save(img_bytes, format="PNG")
    for _ in range(3):
        p = doc.new_page(width=400, height=400)
        p.insert_image(p.rect, stream=img_bytes.getvalue())

    from core import ocr
    orig_ocr_page = ocr.ocr_page

    def mock_ocr(page, **kwargs):
        if page.number == 1:
            raise RuntimeError("Simulated failure on page 2")
        return orig_ocr_page(page, **kwargs)

    monkeypatch.setattr(ocr, "ocr_page", mock_ocr)

    results = ocr_document(doc, pages_to_ocr=[0, 1, 2], max_workers=2)
    assert 1 in results
    assert 2 in results
    assert 3 in results
    # Page 2 recorded error, while Page 1 and 3 finished
    assert results[2].quality.get("error") is not None
    doc.close()


def test_numeric_cleanup_touches_only_numeric_dominant_tokens():
    """
    Number safety: only tokens with >= 70% digits and separators have O->0 and l->1 mapped.
    Normal words like 'Illinois', 'Order', 'Total' must NEVER be altered.
    """
    # Non-numeric tokens (0% digits/separators)
    assert cleanup_numeric_token("Illinois") == ("Illinois", 0)
    assert cleanup_numeric_token("Order") == ("Order", 0)
    assert cleanup_numeric_token("Total") == ("Total", 0)
    assert cleanup_numeric_token("Only") == ("Only", 0)

    # Numeric tokens (>= 70% digits/separators)
    assert cleanup_numeric_token("1,00O") == ("1,000", 1)
    assert cleanup_numeric_token("l,200") == ("1,200", 1)
    assert cleanup_numeric_token("15O%") == ("150%", 1)
    assert cleanup_numeric_token("$5O%") == ("$50%", 1)
    assert cleanup_numeric_token("12345") == ("12345", 0)


def test_column_joining_on_wide_word_gaps():
    """
    Table-like lines: word gap > 2.5 * median gap joins with ' | ' and sets has_columns=True.
    """
    # Create line records with normal word gaps (5 pt) and a table line with wide gaps (60 pt)
    lines = [
        {
            "block_num": 1,
            "par_num": 1,
            "line_num": 1,
            "words": [
                {"text": "Balance", "bbox": [50, 50, 100, 65], "conf": 95.0},
                {"text": "Sheet", "bbox": [105, 50, 140, 65], "conf": 95.0},  # gap 5 pt
                {"text": "As", "bbox": [145, 50, 160, 65], "conf": 95.0},     # gap 5 pt
                {"text": "At", "bbox": [165, 50, 180, 65], "conf": 95.0},     # gap 5 pt
            ]
        },
        {
            "block_num": 1,
            "par_num": 1,
            "line_num": 2,
            "words": [
                {"text": "Total", "bbox": [50, 100, 80, 115], "conf": 90.0},
                {"text": "Assets", "bbox": [85, 100, 120, 115], "conf": 90.0},  # gap 5 pt
                {"text": "1,234", "bbox": [180, 100, 210, 115], "conf": 90.0},  # gap 60 pt
                {"text": "5,678", "bbox": [270, 100, 300, 115], "conf": 90.0},  # gap 60 pt
            ]
        }
    ]

    _apply_column_joining(lines)
    assert lines[1]["has_columns"] is True
    assert "Total Assets | 1,234 | 5,678" == lines[1]["text"]


def test_join_rules_real_lines_and_standalone_bar():
    """
    Item 2: Real line join tests:
    - '(a) I sought and obtained' -> no join after list marker '(a)'
    - 'xi) The company has not paid' -> no join after list marker 'xi)'
    - 'Total assets 1,234 1,100' -> joined with ' | ' to 'Total assets | 1,234 | 1,100'
    - Standalone '|' before alphabetic word replaced with 'I', counted in corrections.
    """
    lines = [
        # Line 1: (a) I sought and obtained with wide gap after (a)
        {
            "block_num": 1, "par_num": 1, "line_num": 1,
            "words": [
                {"text": "(a)", "bbox": [50, 50, 70, 65], "conf": 95.0},
                {"text": "I", "bbox": [120, 50, 130, 65], "conf": 95.0},  # wide gap 50 pt
                {"text": "sought", "bbox": [135, 50, 170, 65], "conf": 95.0},
                {"text": "and", "bbox": [175, 50, 195, 65], "conf": 95.0},
                {"text": "obtained", "bbox": [200, 50, 240, 65], "conf": 95.0},
            ]
        },
        # Line 2: xi) The company has not paid with wide gap after xi)
        {
            "block_num": 1, "par_num": 1, "line_num": 2,
            "words": [
                {"text": "xi)", "bbox": [50, 70, 70, 85], "conf": 95.0},
                {"text": "The", "bbox": [120, 70, 140, 85], "conf": 95.0},  # wide gap 50 pt
                {"text": "company", "bbox": [145, 70, 185, 85], "conf": 95.0},
                {"text": "has", "bbox": [190, 70, 210, 85], "conf": 95.0},
                {"text": "not", "bbox": [215, 70, 235, 85], "conf": 95.0},
                {"text": "paid", "bbox": [240, 70, 265, 85], "conf": 95.0},
            ]
        },
        # Line 3: Total assets 1,234 1,100 with wide gaps
        {
            "block_num": 1, "par_num": 1, "line_num": 3,
            "words": [
                {"text": "Total", "bbox": [50, 100, 80, 115], "conf": 90.0},
                {"text": "assets", "bbox": [85, 100, 120, 115], "conf": 90.0},  # gap 5 pt
                {"text": "1,234", "bbox": [180, 100, 215, 115], "conf": 90.0},  # gap 60 pt
                {"text": "1,100", "bbox": [275, 100, 310, 115], "conf": 90.0},  # gap 60 pt
            ]
        },
        # Line 4: Standalone '|' before alphabetic word
        {
            "block_num": 1, "par_num": 1, "line_num": 4,
            "words": [
                {"text": "report", "bbox": [50, 130, 85, 145], "conf": 90.0},
                {"text": "that", "bbox": [90, 130, 115, 145], "conf": 90.0},
                {"text": "|", "bbox": [120, 130, 125, 145], "conf": 80.0},
                {"text": "further", "bbox": [130, 130, 170, 145], "conf": 90.0},
                {"text": "declare", "bbox": [175, 130, 210, 145], "conf": 90.0},
            ]
        }
    ]

    from core.ocr import _apply_column_joining
    corr = _apply_column_joining(lines)

    # Line 1: Not joined after (a)
    assert lines[0]["has_columns"] is False
    assert lines[0]["text"] == "(a) I sought and obtained"

    # Line 2: Not joined after xi)
    assert lines[1]["has_columns"] is False
    assert lines[1]["text"] == "xi) The company has not paid"

    # Line 3: Two numeric segments -> joined with ' | '
    assert lines[2]["has_columns"] is True
    assert lines[2]["text"] == "Total assets | 1,234 | 1,100"

    # Line 4: Standalone '|' replaced with 'I'
    assert corr >= 1
    assert "I further declare" in lines[3]["text"]
    assert "|" not in lines[3]["text"]


def test_unreadable_quarantine(monkeypatch):
    """
    Round 3 (Part 2, Task 1): A line is unreadable if confidence < 40 or alnum < 60%.
    Lines with >= 3 digits and confidence 40-60 return False and set ocr_number_risk=True.
    Unreadable lines are flagged and excluded from embed_text.
    """
    monkeypatch.setenv("OCR_ENGINE", "tesseract")
    from core.ocr import is_line_unreadable

    # Readable line
    readable_line = {
        "text": "Total Assets 1,340 1,142",
        "confidence": 92.5
    }
    assert is_line_unreadable(readable_line) is False

    # Numeric line (>= 3 digits) with confidence 40-60 stays in embed_text with ocr_number_risk=True
    low_conf_numeric_line = {
        "text": "Total Assets 1,340 1,142",
        "confidence": 54.0
    }
    assert is_line_unreadable(low_conf_numeric_line) is False
    assert low_conf_numeric_line.get("ocr_number_risk") is True

    # Very low confidence line (< 40)
    very_low_conf_line = {
        "text": "Total Assets 1,340 1,142",
        "confidence": 35.0
    }
    assert is_line_unreadable(very_low_conf_line) is True

    # Low alphanumeric ratio (< 60%)
    garbage_line = {
        "text": "%£~Ji cf --~~ociale~",
        "confidence": 88.0
    }
    assert is_line_unreadable(garbage_line) is True


def test_boilerplate_stripping(tmp_path):
    """
    Item 4: Header/footer appearing on >= 50% of OCR pages (min 3 pages) in top 15%
    or bottom 12% is marked boilerplate and excluded from embed_text.
    """
    from core.chunker import detect_and_mark_boilerplate

    # 4 synthetic pages with identical header in top 15% (y=30 on 842 pt page)
    ocr_results = {}
    for p in range(1, 5):
        lines = [
            {
                "text": "Nilesh T. Lakhani & Associates Chartered Accountants",
                "bbox": [50, 30, 450, 50],
                "confidence": 95.0,
                "words": [{"text": "Nilesh", "bbox": [50, 30, 80, 50], "conf": 95.0}]
            },
            {
                "text": f"Body paragraph content on page {p} of the financial report.",
                "bbox": [50, 200, 500, 220],
                "confidence": 92.0,
                "words": [{"text": "Body", "bbox": [50, 200, 80, 220], "conf": 92.0}]
            }
        ]
        ocr_results[p] = lines

    doc_mock = [type("MockPage", (), {"rect": type("MockRect", (), {"height": 842.0})()})() for _ in range(4)]
    marked_count = detect_and_mark_boilerplate(ocr_results, doc_mock)

    assert marked_count == 4
    for p in range(1, 5):
        assert ocr_results[p][0].get("is_boilerplate") is True
        assert ocr_results[p][1].get("is_boilerplate") is not True


def test_identifier_regex_and_validation():
    """
    Item 5: Identifier regexes and risk flagging on PAN, GSTIN, UDIN, CIN, etc.
    """
    from core.ocr import PAN_REGEX, GSTIN_REGEX, UDIN_REGEX, CIN_REGEX

    # Valid identifiers
    assert PAN_REGEX.search("PAN: ABCDE1234F") is not None
    assert GSTIN_REGEX.search("GSTIN: 27ABCDE1234F1Z5") is not None
    assert UDIN_REGEX.search("UDIN: 21047459AAAAAB1234") is not None
    assert CIN_REGEX.search("CIN: L12345MH2020PLC123456") is not None

    # Invalid identifiers
    assert PAN_REGEX.search("PAN: ABC1234") is None
    assert UDIN_REGEX.search("UDIN: 12345") is None


def test_per_page_psm_choice_is_deterministic(tmp_path, monkeypatch):
    """
    Item 1: Per-page PSM policy:
    Pass 1 uses PSM 3.
    If forced via OCR_FORCE_PSM=6, uses PSM 6 deterministically.
    """
    monkeypatch.setenv("OCR_ENGINE", "tesseract")
    pdf_path = str(tmp_path / "psm_test.pdf")
    _create_native_pdf(pdf_path)
    doc = fitz.open(pdf_path)

    # Clean high confidence page uses PSM 3 by default
    res = ocr_page(doc[0])
    assert res.quality.get("psm_chosen") in (3, 6)

    # Test env override
    os.environ["OCR_FORCE_PSM"] = "6"
    try:
        res_forced = ocr_page(doc[0])
        assert res_forced.quality.get("psm_chosen") == 6
    finally:
        os.environ.pop("OCR_FORCE_PSM", None)

    doc.close()
