"""
tests/test_ocr_rapid.py — Unit tests for RapidOCR backend integration.

Covers:
1. Line-record and chunk_pdf() schema completeness under OCR_ENGINE=rapid.
2. Lines with confidence below 50 are flagged (not dropped).
3. Vertical-overlap row grouping and proportional word splitting.
4. Forced error, empty output, and budget timeout fall back to Tesseract cleanly.
5. Rotated pages trigger 150-DPI OSD check and fall back to Tesseract.
6. Explicit OCR_ENGINE=tesseract preserves identical output on the 10-page synthetic corpus.
"""

import io
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import fitz
import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import core.ocr as ocr_mod
import core.ocr_rapid as ocr_rapid_mod
from core.chunker import chunk_pdf
from core.ocr import PageOCRResult, is_tesseract_available, ocr_page

REPO_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_10P_SCANNED = REPO_ROOT / "eval_snapshot" / "generated_10p_variants" / "variant_1_image_300dpi.pdf"
SYNTHETIC_10P_NATIVE = REPO_ROOT / "sample_docs" / "Synthetic_Audit_Corpus_10Page.pdf"


def _make_scanned_page_pdf(path: Path, lines=None, width: float = 595.0, height: float = 842.0) -> None:
    if lines is None:
        lines = [
            "TestCorp Technologies Limited",
            "Revenue from Operations 8452190 100000 8552190",
            "Firm Regn. No. 113817W",
            "Date: 31st March 2026",
        ]
    img = Image.new("RGB", (1200, 1600), color="white")
    draw = ImageDraw.Draw(img)
    y = 120
    for line in lines:
        draw.text((100, y), line, fill="black")
        y += 120
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    doc = fitz.open()
    page = doc.new_page(width=width, height=height)
    page.insert_image(page.rect, stream=buf.getvalue())
    doc.save(str(path))
    doc.close()


def test_word_splitting_and_row_grouping_keeps_reading_order():
    """Vertically overlapping boxes group into one row sorted left-to-right and split words by char count."""
    page_rect = fitz.Rect(0, 0, 595, 842)
    dpi = 200.0
    scale = dpi / 72.0

    # Two boxes on row 1 (slight vertical offset), one box on row 2
    boxes = [
        [[300, 102], [450, 102], [450, 128], [300, 128]],  # Right cell first in raw order
        [[50, 100], [220, 100], [220, 126], [50, 126]],    # Left cell second in raw order
        [[50, 180], [200, 180], [200, 206], [50, 206]],    # Second row
    ]
    txts = ["1,200 3,400", "Total Assets", "Net Profit"]
    scores = [0.91, 0.96, 0.88]

    lines, raw_count = ocr_rapid_mod._build_line_records(boxes, txts, scores, page_rect, dpi=dpi)
    assert raw_count == 3
    assert len(lines) == 2

    row1, row2 = lines[0], lines[1]
    assert (row1["block_num"], row1["par_num"], row1["line_num"]) == (1, 1, 1)
    assert (row2["block_num"], row2["par_num"], row2["line_num"]) == (1, 1, 2)
    assert [w["text"] for w in row1["words"]] == ["Total", "Assets", "1,200", "3,400"]

    # Check exact pixel -> PDF point conversion and bounding containment
    assert row1["words"][0]["bbox"][0] == pytest.approx(round(50.0 / scale, 2), abs=0.05)
    assert row1["words"][-1]["bbox"][2] == pytest.approx(round(450.0 / scale, 2), abs=0.05)
    assert row1["words"][0]["bbox"][2] < row1["words"][1]["bbox"][0]


def test_low_confidence_lines_below_50_flagged_not_dropped():
    """Lines with confidence under 50 must remain in output and be flagged."""
    page_rect = fitz.Rect(0, 0, 595, 842)
    boxes = [
        [[50, 100], [300, 100], [300, 130], [50, 130]],
        [[50, 200], [300, 200], [300, 230], [50, 230]],
    ]
    txts = ["Faint Scan 45", "Clear Text 99"]
    scores = [0.42, 0.95]

    lines, _ = ocr_rapid_mod._build_line_records(boxes, txts, scores, page_rect, dpi=200.0)
    assert len(lines) == 2
    assert lines[0]["confidence"] == 42.0
    assert lines[0].get("low_confidence") is True
    assert lines[1]["confidence"] == 95.0
    assert not lines[1].get("low_confidence")


def test_rapid_output_has_every_chunk_pdf_key(tmp_path, monkeypatch):
    """Under OCR_ENGINE=rapid, ocr_page() and chunk_pdf() emit every required line, quality, and chunk key."""
    monkeypatch.setenv("OCR_ENGINE", "rapid")
    monkeypatch.setenv("OCR_CACHE_DISABLED", "1")

    pdf_path = tmp_path / "rapid_sample.pdf"
    _make_scanned_page_pdf(pdf_path)

    doc = fitz.open(str(pdf_path))
    res = ocr_page(doc[0])
    doc.close()

    assert isinstance(res, PageOCRResult)
    assert res.quality.get("engine") == "rapid"
    assert res.quality.get("dpi_used") == 200
    assert len(res) > 0

    required_line_keys = {
        "block_num",
        "par_num",
        "line_num",
        "bbox",
        "confidence",
        "words",
        "text",
        "has_columns",
        "corrections",
        "identifier_risk",
        "ocr_row_verified",
        "is_unreadable",
    }
    for line in res:
        assert required_line_keys.issubset(line.keys())
        for word in line["words"]:
            assert {"text", "bbox", "conf"}.issubset(word.keys())

    chunks = chunk_pdf(str(pdf_path))
    assert len(chunks) > 0
    required_chunk_keys = {
        "chunk_id",
        "group_id",
        "text",
        "embed_text",
        "source_file",
        "section",
        "page",
        "bbox",
        "extraction_method",
        "ocr_confidence",
        "ocr_number_risk",
        "ocr_corrections",
        "ocr_row_verified",
        "has_columns",
        "unreadable_text",
        "unreadable_bboxes",
        "ocr_unreadable_ratio",
        "ocr_identifier_risk",
    }
    for chunk in chunks:
        assert required_chunk_keys.issubset(chunk.keys())
        assert chunk["extraction_method"] == "ocr"


def test_rapid_forced_error_empty_and_budget_fallback_to_tesseract(tmp_path, monkeypatch):
    """On error, zero lines, or exceeded time budget, OCR_ENGINE=rapid falls back to Tesseract cleanly."""
    monkeypatch.setenv("OCR_ENGINE", "rapid")
    monkeypatch.setenv("OCR_CACHE_DISABLED", "1")

    pdf_path = tmp_path / "fallback.pdf"
    _make_scanned_page_pdf(pdf_path)
    doc = fitz.open(str(pdf_path))
    page = doc[0]

    sentinel = PageOCRResult(
        [
            {
                "block_num": 1,
                "par_num": 1,
                "line_num": 1,
                "bbox": [10.0, 10.0, 100.0, 25.0],
                "confidence": 88.0,
                "words": [{"text": "Fallback", "bbox": [10.0, 10.0, 100.0, 25.0], "conf": 88.0}],
                "text": "Fallback",
                "has_columns": False,
                "corrections": 0,
                "identifier_risk": False,
                "ocr_row_verified": False,
                "is_unreadable": False,
            }
        ],
        {"page": 1, "mean_confidence": 88.0, "numeric_low_confidence_ratio": 0.0, "seconds": 0.1},
    )

    with patch.object(ocr_mod, "_ocr_page_tesseract", return_value=sentinel) as mock_tess:
        # 1. Forced exception in run_rapid_ocr_page
        with patch.object(ocr_rapid_mod, "run_rapid_ocr_page", side_effect=RuntimeError("boom")):
            res_err = ocr_page(page)
        assert res_err is sentinel
        assert mock_tess.call_count == 1

        # 2. Empty result from RapidOCR (and avoid OSD rescuing by returning 0 words on both)
        with patch.object(ocr_rapid_mod, "run_rapid_ocr_page", return_value=([], 0)):
            with patch.object(ocr_mod, "_detect_page_rotation_osd", return_value=(0, 0.0)):
                res_empty = ocr_page(page)
        assert res_empty is sentinel
        assert mock_tess.call_count == 2

        # 3. Exceeded time budget after RapidOCR pass
        non_empty_lines = [
            {
                "block_num": 1,
                "par_num": 1,
                "line_num": 1,
                "bbox": [10.0, 10.0, 100.0, 25.0],
                "confidence": 90.0,
                "words": [{"text": "Slow", "bbox": [10.0, 10.0, 100.0, 25.0], "conf": 90.0}],
            }
        ]
        times = iter([100.0, 125.0])  # t0=100, elapsed=25s > 20s budget (< 20 lines falls back)
        with patch.object(ocr_rapid_mod, "run_rapid_ocr_page", return_value=(non_empty_lines, 25)):
            with patch.object(ocr_mod.time, "time", side_effect=lambda: next(times, 125.0)):
                res_budget = ocr_page(page)
        assert res_budget is sentinel
        assert mock_tess.call_count == 3

        # 4. Drop 20s-budget fallback when RapidOCR yields >= 20 lines
        twenty_lines = [
            {
                "block_num": 1,
                "par_num": 1,
                "line_num": i + 1,
                "bbox": [10.0, float(10 + i * 20), 100.0, float(25 + i * 20)],
                "confidence": 92.0,
                "words": [{"text": f"Row{i}", "bbox": [10.0, float(10 + i * 20), 100.0, float(25 + i * 20)], "conf": 92.0}],
            }
            for i in range(20)
        ]
        times20 = iter([100.0, 125.0])
        with patch.object(ocr_rapid_mod, "run_rapid_ocr_page", return_value=(twenty_lines, 20)):
            with patch.object(ocr_mod.time, "time", side_effect=lambda: next(times20, 125.0)):
                res_no_fallback = ocr_page(page)
        assert res_no_fallback.quality.get("engine") == "rapid"
        assert len(res_no_fallback) == 20
        assert mock_tess.call_count == 3

    doc.close()


def test_rapid_env_defaults(monkeypatch):
    """Default rapid config matches RAPID_MAX_SIDE_LEN=1600, USE_CLS=false, ID_REREADS=true, DPI=200."""
    for k in ("RAPID_MAX_SIDE_LEN", "RAPID_USE_CLS", "RAPID_ID_REREADS", "RAPID_ONNX_THREADS", "RAPID_DPI"):
        monkeypatch.delenv(k, raising=False)
    msl, use_cls, threads = ocr_rapid_mod.get_rapid_runtime_config()
    assert msl == 1600
    assert use_cls is False
    assert threads == min(4, os.cpu_count() or 1)
    assert ocr_rapid_mod.is_rapid_id_rereads_enabled() is True
    assert ocr_rapid_mod.get_rapid_dpi() == 200.0


def test_rapid_engine_never_raises_on_internal_error(tmp_path, monkeypatch):
    """ocr_rapid.run_rapid_ocr_page catches internal errors and returns None."""
    monkeypatch.setattr(ocr_rapid_mod, "_get_rapid_engine", lambda: (_ for _ in ()).throw(RuntimeError("init boom")))
    pdf_path = tmp_path / "err.pdf"
    _make_scanned_page_pdf(pdf_path)
    doc = fitz.open(str(pdf_path))
    assert ocr_rapid_mod.run_rapid_ocr_page(doc[0]) is None
    doc.close()


@pytest.mark.skipif(not is_tesseract_available(), reason="Tesseract OCR binary not found")
def test_rapid_rotated_page_triggers_osd(tmp_path, monkeypatch):
    """Rotated page triggers 150-DPI OSD detection and falls back to Tesseract."""
    monkeypatch.setenv("OCR_ENGINE", "rapid")
    monkeypatch.setenv("OCR_CACHE_DISABLED", "1")

    doc_src = fitz.open()
    p_src = doc_src.new_page(width=600, height=800)
    p_src.insert_textbox(
        fitz.Rect(50, 50, 550, 750),
        "\n".join(
            [
                "INDEPENDENT AUDITOR'S REPORT",
                "TestCorp Technologies Limited",
                "Total Revenue: 84,52,190.00",
                "Net Profit: 21,22,387.87",
            ]
            * 4
        ),
        fontsize=12,
    )
    pix = p_src.get_pixmap(dpi=200)
    rot90_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples).rotate(270, expand=True)
    buf = io.BytesIO()
    rot90_img.save(buf, format="PNG")

    doc_rot = fitz.open()
    p_rot = doc_rot.new_page(width=800, height=600)
    p_rot.insert_image(p_rot.rect, stream=buf.getvalue())

    with (
        patch.object(ocr_mod, "_detect_page_rotation_osd", wraps=ocr_mod._detect_page_rotation_osd) as osd_spy,
        patch.object(ocr_mod, "_ocr_page_tesseract", wraps=ocr_mod._ocr_page_tesseract) as tess_spy,
    ):
        res = ocr_page(p_rot)

    assert osd_spy.called
    assert tess_spy.called
    assert res.quality.get("engine") in (None, "tesseract")
    assert res.quality.get("psm_chosen") in (3, 6)
    assert len(res) > 0
    for l in res:
        x0, top, x1, bottom = l["bbox"]
        assert 0.0 <= x0 <= x1 <= 800.1
        assert 0.0 <= top <= bottom <= 600.1

    doc_src.close()
    doc_rot.close()


@pytest.mark.skipif(not is_tesseract_available(), reason="Tesseract OCR binary not found")
def test_explicit_tesseract_unchanged_on_10page_synthetic_corpus(monkeypatch):
    """Explicit OCR_ENGINE=tesseract produces identical chunks across repeated runs and matches _ocr_page_tesseract."""
    corpus_path = SYNTHETIC_10P_SCANNED if SYNTHETIC_10P_SCANNED.exists() else SYNTHETIC_10P_NATIVE
    assert corpus_path.exists(), f"Missing synthetic 10-page corpus at {corpus_path}"

    monkeypatch.setenv("OCR_CACHE_DISABLED", "0")
    monkeypatch.setenv("OCR_ENGINE", "tesseract")
    chunks_first = chunk_pdf(str(corpus_path), force_ocr=True)

    monkeypatch.setenv("OCR_ENGINE", "tesseract")
    chunks_second = chunk_pdf(str(corpus_path), force_ocr=True)

    assert len(chunks_first) == len(chunks_second) > 0
    compare_fields = (
        "page",
        "text",
        "embed_text",
        "bbox",
        "extraction_method",
        "ocr_confidence",
        "ocr_number_risk",
        "ocr_corrections",
        "ocr_row_verified",
        "has_columns",
        "ocr_unreadable_ratio",
        "ocr_identifier_risk",
    )
    for c_first, c_sec in zip(chunks_first, chunks_second):
        for field in compare_fields:
            assert c_first.get(field) == c_sec.get(field), f"Mismatch in {field} on page {c_first.get('page')}"

    # Verify direct ocr_page() dispatches equivalently to _ocr_page_tesseract
    doc = fitz.open(str(corpus_path))
    p0 = doc[0]
    res_page = ocr_page(p0)
    res_direct = ocr_mod._ocr_page_tesseract(p0)
    assert [l.get("text") for l in res_page] == [l.get("text") for l in res_direct]
    assert res_page.quality.get("mean_confidence") == res_direct.quality.get("mean_confidence")
    doc.close()


def test_rapid_rotated_90_and_180_yields_readable_text(monkeypatch):
    """With OCR_ENGINE=rapid, pages rotated 90 and 180 degrees still yield readable text."""
    monkeypatch.setenv("OCR_ENGINE", "rapid")
    monkeypatch.setenv("OCR_CACHE_DISABLED", "1")

    doc_base = fitz.open()
    p_base = doc_base.new_page(width=600, height=800)
    sample_90_text = (
        "INDEPENDENT AUDITOR'S REPORT\n"
        "To the Members of TestCorp Technologies Limited\n"
        "Report on the Standalone Financial Statements\n"
        "We have audited the accompanying standalone financial statements of TestCorp.\n"
        "Revenue from Operations for the year ended 31st March 2026 was INR 85,20,150.00.\n"
        "Net Profit after tax stood at INR 27,61,456.80 showing strong growth.\n"
        "Total Assets recorded were INR 4,96,73,124.60 with healthy liquidity.\n"
        "Management is responsible for the preparation of these financial statements\n"
        "that give a true and fair view of the financial position and cash flows.\n"
        "In accordance with the accounting principles generally accepted in India,\n"
        "including the Accounting Standards specified under Section 133 of the Act.\n"
        "This responsibility also includes maintenance of adequate accounting records\n"
        "for safeguarding of the assets of the Company and preventing frauds.\n"
        "Our responsibility is to express an opinion on these financial statements.\n"
        "We conducted our audit in accordance with the Standards on Auditing.\n"
        "Those Standards require that we comply with ethical requirements and plan\n"
        "and perform the audit to obtain reasonable assurance about whether free from error.\n"
        "An audit involves performing procedures to obtain audit evidence about amounts.\n"
        "The procedures selected depend on the auditor's judgment and assessment of risk."
    )
    p_base.insert_textbox(fitz.Rect(50, 50, 550, 750), sample_90_text, fontsize=12)
    pix90_src = p_base.get_pixmap(dpi=300)
    img90_src = Image.frombytes("RGB", [pix90_src.width, pix90_src.height], pix90_src.samples)
    rot90_img = img90_src.rotate(270, expand=True)
    buf90 = io.BytesIO()
    rot90_img.save(buf90, format="PNG")

    doc90 = fitz.open()
    p90 = doc90.new_page(width=800, height=600)
    p90.insert_image(p90.rect, stream=buf90.getvalue())
    res90 = ocr_page(p90)
    text_90 = " ".join(l.get("text", "") for l in res90).lower()

    doc_180_src = fitz.open()
    p_180_src = doc_180_src.new_page(width=600, height=800)
    sample_180_text = (
        "NOTE 1: SIGNIFICANT ACCOUNTING POLICIES\n"
        "The financial statements are prepared under historical cost convention.\n"
        "Revenue is recognized upon transfer of control of promised goods.\n"
        "Depreciation is provided on straight-line method based on useful life.\n"
        "Provisions are recognized when the company has a present obligation."
    )
    p_180_src.insert_textbox(fitz.Rect(50, 50, 550, 500), sample_180_text, fontsize=11)
    pix180_src = p_180_src.get_pixmap(dpi=300)
    img180_src = Image.frombytes("RGB", [pix180_src.width, pix180_src.height], pix180_src.samples)
    rot180_img = img180_src.rotate(180, expand=True)
    buf180 = io.BytesIO()
    rot180_img.save(buf180, format="PNG")

    doc180 = fitz.open()
    p180 = doc180.new_page(width=600, height=800)
    p180.insert_image(p180.rect, stream=buf180.getvalue())
    res180 = ocr_page(p180)
    text_180 = " ".join(l.get("text", "") for l in res180).lower()

    doc_base.close()
    doc90.close()
    doc_180_src.close()
    doc180.close()

    ok_90 = len(res90) > 0 and "independent" in text_90 and "testcorp" in text_90 and "revenue" in text_90
    ok_180 = len(res180) > 0 and "accounting" in text_180 and "financial" in text_180 and "revenue" in text_180
    assert ok_90 and ok_180, (
        f"ok_90={ok_90} (rot={res90.quality.get('rotation')}, text={text_90[:160]!r}); "
        f"ok_180={ok_180} (rot={res180.quality.get('rotation')}, text={text_180[:160]!r})"
    )

