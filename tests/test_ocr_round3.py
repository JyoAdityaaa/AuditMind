"""
tests/test_ocr_round3.py — Unit tests for Round 3 OCR Hardening and Arithmetic Self-Checks.

Covers:
  1. "JAGRUTI 662044 62179617 9126000 71987661" is corrected to 682044.
  2. "Jun-17 541006 493319 1030325" is corrected to 1034325.
  3. Two candidate fixes lead to no change and ocr_number_risk=true.
  4. A line 5 percent away from balanced is untouched.
  5. A numeric line with confidence 50 stays in embed_text.
  6. Ruling-line removal returns an image of identical size.
"""

import os
import sys
import pytest
from PIL import Image
import numpy as np

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from core.ocr import is_line_unreadable
from core.number_check import (
    check_and_fix_line_text,
    check_and_fix_arithmetic_line,
    remove_ruling_lines
)


def test_jagruti_corrected_to_682044():
    """
    'JAGRUTI 662044 62179617 9126000 71987661' is corrected to 682044.
    """
    raw_text = "JAGRUTI 662044 62179617 9126000 71987661"
    new_text, changed, risk, corr = check_and_fix_line_text(raw_text)

    assert changed is True, "Expected arithmetic correction to succeed"
    assert "682044" in new_text, f"Expected 682044 in '{new_text}'"
    assert "662044" not in new_text, f"662044 should be replaced in '{new_text}'"
    assert new_text == "JAGRUTI 682044 62179617 9126000 71987661"
    assert corr == 1

    # Also test line record dictionary handling
    line_dict = {
        "text": raw_text,
        "words": [{"text": t, "conf": 85.0} for t in raw_text.split()],
        "corrections": 0
    }
    was_fixed = check_and_fix_arithmetic_line(line_dict, page_num=15)
    assert was_fixed is True
    assert line_dict["text"] == "JAGRUTI 682044 62179617 9126000 71987661"
    assert line_dict["ocr_row_verified"] is True
    assert line_dict["corrections"] == 1


def test_jun17_corrected_to_1034325():
    """
    'Jun-17 541006 493319 1030325' is corrected to 1034325.
    """
    raw_text = "Jun-17 541006 493319 1030325"
    new_text, changed, risk, corr = check_and_fix_line_text(raw_text)

    assert changed is True, "Expected total correction to succeed"
    assert "1034325" in new_text, f"Expected 1034325 in '{new_text}'"
    assert "1030325" not in new_text, f"1030325 should be replaced in '{new_text}'"
    assert new_text == "Jun-17 541006 493319 1034325"
    assert corr == 1


def test_two_candidate_fixes_lead_to_no_change_and_number_risk():
    """
    When several candidates balance, change nothing and set ocr_number_risk=true.
    """
    # 1000 + 2000 = 3000, last is 3010 (diff = 10 <= 2%).
    # Both 1000->1010 and 2000->2010 balance with identical single-digit change.
    ambiguous_text = "Item 1000 2000 3010"
    new_text, changed, risk, corr = check_and_fix_line_text(ambiguous_text)

    assert changed is False, "Ambiguous line must not be changed"
    assert risk is True, "Ambiguous line must set number_risk=True"
    assert new_text == ambiguous_text
    assert corr == 0

    # Test dictionary handler
    line_dict = {"text": ambiguous_text, "corrections": 0}
    check_and_fix_arithmetic_line(line_dict, page_num=1)
    assert line_dict.get("ocr_number_risk") is True
    assert line_dict.get("ocr_row_verified") is False
    assert line_dict["text"] == ambiguous_text


def test_line_five_percent_away_untouched():
    """
    A line 5 percent away from balanced is untouched (rule: <= 2%).
    """
    # 1000 + 2000 = 3000, last is 3150 (diff 150 = 4.76% ~ 5% away)
    unbalanced_text = "Row 1000 2000 3150"
    new_text, changed, risk, corr = check_and_fix_line_text(unbalanced_text)

    assert changed is False, "Line > 2% away from balanced must be untouched"
    assert new_text == unbalanced_text
    assert corr == 0


def test_numeric_line_with_confidence_50_stays_in_embed_text():
    """
    Quarantine rule: a line with 3 or more digits and confidence 40 to 60
    stays in embed_text (is_line_unreadable is False) and sets ocr_number_risk=True.
    """
    line = {
        "text": "Total Assets 12345 67890",
        "confidence": 50.0
    }
    unreadable = is_line_unreadable(line)

    assert unreadable is False, "Line with 3+ digits and conf 50 must not be quarantined"
    assert line.get("ocr_number_risk") is True, "Line with conf 50 must set ocr_number_risk=True"


def test_ruling_line_removal_returns_identical_size():
    """
    Ruling-line removal returns an image of identical size without cropping,
    rotating, or shifting.
    """
    w, h = 800, 600
    arr = np.full((h, w), 255, dtype=np.uint8)
    # Add horizontal and vertical dark lines >= 60 px
    arr[300, 100:300] = 0
    arr[100:400, 400] = 0

    img = Image.fromarray(arr)
    cleaned = remove_ruling_lines(img, min_run=60)

    assert cleaned.size == (w, h), f"Expected size {(w, h)}, got {cleaned.size}"
    cleaned_arr = np.array(cleaned)
    assert cleaned_arr.shape == (h, w)
    # Ruling lines should be whitened
    assert cleaned_arr[300, 200] == 255
    assert cleaned_arr[250, 400] == 255
