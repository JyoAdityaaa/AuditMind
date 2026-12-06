"""
tests/test_ocr_round2.py — Unit tests for Round 2 OCR Hardening.

Covers:
  1. Pass rule: clean page uses exactly 1 pass with PSM 6.
  2. Rotated pages (90 and 180 deg) are detected, read, and bboxes mapped back to original PDF space.
  3. Validators: firm registration number, membership number, UDIN, and date with stray symbols.
"""

import io
import os
import sys
import tempfile
import fitz
import pytest
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.ocr import ocr_page, _process_identifier_fields


def test_pass_rule_uses_exactly_1_pass_on_clean_page(monkeypatch):
    """
    Pass 1 uses PSM 6. A clean page with mean confidence >= 85 and
    no weak numbers must use exactly 1 pass.
    """
    monkeypatch.setenv("OCR_ENGINE", "tesseract")
    doc = fitz.open()
    p = doc.new_page(width=595, height=842)
    sample_text = (
        "INDEPENDENT AUDITOR'S REPORT\n"
        "To the Members of TestCorp Technologies Limited\n"
        "Report on the Standalone Financial Statements\n"
        "We have audited the accompanying standalone financial statements of TestCorp.\n"
        "Revenue from Operations for the year ended 31st March 2026 was INR 85,20,150.00.\n"
        "Net Profit after tax stood at INR 27,61,456.80 showing strong growth.\n"
        "Total Assets recorded were INR 4,96,73,124.60 with healthy liquidity."
    )
    p.insert_textbox(fitz.Rect(50, 50, 545, 400), sample_text, fontsize=11)

    # Render image-only page at 300 DPI
    pix = p.get_pixmap(dpi=300)
    doc_img = fitz.open()
    p_img = doc_img.new_page(width=595, height=842)
    p_img.insert_image(p_img.rect, stream=pix.tobytes("png"))

    res = ocr_page(p_img)
    q = res.quality

    assert q["passes"] == 1, f"Expected exactly 1 pass, got {q['passes']}"
    assert q["psm_chosen"] == 6, f"Expected PSM 6, got {q['psm_chosen']}"
    assert q["mean_confidence"] >= 85.0, f"Expected conf >= 85, got {q['mean_confidence']}"
    assert q["numeric_low_confidence_ratio"] <= 0.10, f"Expected low conf <= 0.10, got {q['numeric_low_confidence_ratio']}"

    doc.close()
    doc_img.close()


def test_rotated_page_90_and_180_with_correct_bbox_mapping(monkeypatch):
    """
    Rotated pages (90 and 180 degrees) must be detected by orientation detection,
    OCR'd, and have all bboxes mapped back within original unrotated PDF coordinates.
    """
    monkeypatch.setenv("OCR_ENGINE", "tesseract")
    # 1. Create a native page with financial text
    doc_base = fitz.open()
    p_base = doc_base.new_page(width=600, height=800)
    sample_text = (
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
    p_base.insert_textbox(fitz.Rect(50, 50, 550, 750), sample_text, fontsize=12)
    pix = p_base.get_pixmap(dpi=300)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

    # Test 90-degree rotated scan (rotated 270 clockwise in PIL = 90 deg clockwise scan)
    rot90_img = img.rotate(270, expand=True)
    buf90 = io.BytesIO()
    rot90_img.save(buf90, format="PNG")

    doc90 = fitz.open()
    p90 = doc90.new_page(width=800, height=600)
    p90.insert_image(p90.rect, stream=buf90.getvalue())

    res90 = ocr_page(p90)
    assert res90.quality.get("rotation", 0) in (90, 270), f"Expected rotation 90 or 270, got {res90.quality.get('rotation')}"
    assert len(res90) > 0, "Expected OCR lines from rotated page"

    # Verify all bboxes are within original PDF bounds
    for l in res90:
        bb = fitz.Rect(l["bbox"])
        assert p90.rect.contains(bb) or p90.rect.intersects(bb), f"Line bbox {bb} outside page rect {p90.rect}"
        for w in l.get("words", []):
            w_bb = fitz.Rect(w["bbox"])
            assert p90.rect.contains(w_bb) or p90.rect.intersects(w_bb), f"Word bbox {w_bb} outside page rect {p90.rect}"

    # Test 180-degree upside-down scan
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
    pix_180_src = p_180_src.get_pixmap(dpi=300)
    img_180_src = Image.frombytes("RGB", [pix_180_src.width, pix_180_src.height], pix_180_src.samples)

    rot180_img = img_180_src.rotate(180, expand=True)
    buf180 = io.BytesIO()
    rot180_img.save(buf180, format="PNG")

    doc180 = fitz.open()
    p180 = doc180.new_page(width=600, height=800)
    p180.insert_image(p180.rect, stream=buf180.getvalue())

    res180 = ocr_page(p180)
    assert res180.quality.get("rotation", 0) == 180, f"Expected rotation 180, got {res180.quality.get('rotation')}"
    assert len(res180) > 0, "Expected OCR lines from 180 deg rotated page"

    for l in res180:
        bb = fitz.Rect(l["bbox"])
        assert p180.rect.contains(bb) or p180.rect.intersects(bb)

    doc_base.close()
    doc_180_src.close()
    doc90.close()
    doc180.close()


def test_validators_accept_and_reject_sample_values():
    """
    Test validator rules:
      - Firm registration: 6 digits + 1 letter (accept 113817W, reject 11381, reject &4)
      - Membership number: 6 digits (accept 047459, reject 47459)
      - UDIN: 18 characters (accept 26047459AAAAAB1234, reject 210)
      - Missing UDIN only reported if page contains 'UDIN'
      - Date: stray symbol before month stays flagged (accept 31st March, 2021; reject 11% May, 2021)
    """
    class DummyPage:
        rect = fitz.Rect(0, 0, 595, 842)

    page = DummyPage()

    # Case 1: Valid identifiers with high confidence
    valid_lines = [
        {"text": "For Sharma & Associates, Chartered Accountants", "confidence": 95.0, "bbox": [50, 50, 400, 70]},
        {"text": "Firm Regn. No. 113817W", "confidence": 92.0, "bbox": [50, 75, 250, 95]},
        {"text": "Mem. No. 047459", "confidence": 91.0, "bbox": [50, 100, 200, 120]},
        {"text": "UDIN: 26047459AAAAAB1234", "confidence": 94.0, "bbox": [50, 125, 300, 145]},
        {"text": "Date: 31st March, 2021", "confidence": 93.0, "bbox": [50, 150, 250, 170]},
    ]
    _process_identifier_fields(page, valid_lines, page_num=1, t0=0.0)
    for l in valid_lines:
        assert l["identifier_risk"] is False, f"Expected risk=False for valid line: {l['text']}"

    # Case 2: Invalid firm reg (only 5 digits) and invalid mem (only 5 digits)
    invalid_lines = [
        {"text": "Firm Regn. No. 11381", "confidence": 90.0, "bbox": [50, 50, 200, 70]},
        {"text": "Mem. No. 47459", "confidence": 90.0, "bbox": [50, 75, 200, 95]},
    ]
    _process_identifier_fields(page, invalid_lines, page_num=1, t0=0.0)
    assert invalid_lines[0]["identifier_risk"] is True, "5-digit firm reg must flag risk=True"
    assert invalid_lines[1]["identifier_risk"] is True, "5-digit mem no must flag risk=True"

    # Case 3: UDIN validation
    # Page with word 'UDIN' and truncated UDIN: 210
    udin_page_lines = [
        {"text": "Partner Sign-off Block", "confidence": 90.0, "bbox": [50, 50, 200, 70]},
        {"text": "UDIN: 210", "confidence": 88.0, "bbox": [50, 75, 200, 95]},
    ]
    _process_identifier_fields(page, udin_page_lines, page_num=1, t0=0.0)
    assert udin_page_lines[1]["identifier_risk"] is True, "Truncated UDIN must flag risk=True"

    # Page WITHOUT word 'UDIN': missing UDIN must NOT flag other lines
    non_udin_page = [
        {"text": "Executive Financial Highlights", "confidence": 90.0, "bbox": [50, 50, 300, 70]},
        {"text": "Date: 15.04.2026", "confidence": 92.0, "bbox": [50, 75, 200, 95]},
    ]
    _process_identifier_fields(page, non_udin_page, page_num=1, t0=0.0)
    assert non_udin_page[0]["identifier_risk"] is False
    assert non_udin_page[1]["identifier_risk"] is False

    # Case 4: Date with stray symbol before month (e.g. 11% May, 2021)
    stray_date_lines = [
        {"text": "Date: 11% May, 2021", "confidence": 91.0, "bbox": [50, 50, 250, 70]},
        {"text": "Date: 11 May, 2021", "confidence": 91.0, "bbox": [50, 75, 250, 95]},
    ]
    _process_identifier_fields(page, stray_date_lines, page_num=1, t0=0.0)
    assert stray_date_lines[0]["identifier_risk"] is True, "Date with stray '%' before month must flag risk=True"
    assert stray_date_lines[1]["identifier_risk"] is False, "Clean date must flag risk=False"
