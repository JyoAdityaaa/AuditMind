"""
tests/test_page_classifier.py — Tests for deterministic page decision logic in core/page_classifier.py.

Verifies:
1. Native page (chars >= 200) -> method="native"
2. Scanned page (chars < 200 and image coverage >= 50%) -> method="ocr"
3. Blank page (chars < 30 and image coverage < 5%) -> method="blank"
4. Garbage text layer:
   - Contains "(cid:123)" -> method="ocr"
   - Replacement character ratio > 10% -> method="ocr"
5. Mixed document classification
6. Deterministic: the same page classified twice returns identical results.
"""

import io
import fitz
import pytest
from PIL import Image, ImageDraw

from core.page_classifier import classify_page


def _create_image_bytes(width=800, height=1100, color="white"):
    img = Image.new("RGB", (width, height), color=color)
    draw = ImageDraw.Draw(img)
    draw.text((50, 50), "SCANNED IMAGE TEXT", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_native_page():
    """Page with >= 200 characters of native text must be classified as 'native'."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    # Insert > 200 chars using textbox so text wraps properly
    long_text = "This is an independent auditor's report for the financial year ending March 31, 2024. " * 5
    page.insert_textbox(page.rect, long_text)

    decision = classify_page(page)
    assert decision["method"] == "native"
    assert "character count" in decision["reason"]
    assert decision["chars"] >= 200
    doc.close()


def test_scanned_page():
    """Page with < 200 characters and >= 50% image coverage must be classified as 'ocr'."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    img_bytes = _create_image_bytes()
    # Insert image covering 100% of the page
    page.insert_image(page.rect, stream=img_bytes)

    decision = classify_page(page)
    assert decision["method"] == "ocr"
    assert decision["image_coverage"] >= 0.50
    assert decision["chars"] < 200
    assert decision["effective_dpi"] is not None
    doc.close()


def test_blank_page():
    """Page with < 30 characters and < 5% image coverage must be classified as 'blank'."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    # No text, no images

    decision = classify_page(page)
    assert decision["method"] == "blank"
    assert decision["chars"] < 30
    assert decision["image_coverage"] < 0.05
    doc.close()


def test_garbage_text_layer_cid():
    """Page with '(cid:' in the text layer must be classified as 'ocr' even if chars >= 200."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    # Text contains corrupted font CID references
    garbage = "(cid:102)(cid:103)(cid:104) Corrupted font glyphs " * 10
    page.insert_text((50, 100), garbage)

    decision = classify_page(page)
    assert decision["method"] == "ocr"
    assert "(cid:" in decision["reason"]
    doc.close()


def test_garbage_text_layer_replacement_chars(monkeypatch):
    """Page with > 10% replacement characters must be classified as 'ocr'."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)

    # Simulate PDF extraction containing > 10% unicode replacement characters \ufffd
    fake_text = "Report data: " + "\ufffd" * 40 + " some standard trailing text"
    monkeypatch.setattr(page, "get_text", lambda *args, **kwargs: fake_text)

    decision = classify_page(page)
    assert decision["method"] == "ocr"
    assert "replacement char ratio" in decision["reason"]
    doc.close()


def test_mixed_document():
    """Document with mixed pages: odd native, even image-only."""
    doc = fitz.open()
    img_bytes = _create_image_bytes()

    # Page 1: Native
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 100), "Standard native report page text content. " * 8)

    # Page 2: Scanned Image
    p2 = doc.new_page(width=595, height=842)
    p2.insert_image(p2.rect, stream=img_bytes)

    # Page 3: Blank
    p3 = doc.new_page(width=595, height=842)

    dec1 = classify_page(doc[0])
    dec2 = classify_page(doc[1])
    dec3 = classify_page(doc[2])

    assert dec1["method"] == "native"
    assert dec2["method"] == "ocr"
    assert dec3["method"] == "blank"
    doc.close()


def test_deterministic_classification():
    """The same page classified multiple times must return the exact same dictionary."""
    doc = fitz.open()
    p = doc.new_page(width=595, height=842)
    p.insert_text((50, 100), "Testing deterministic classification consistency.")

    res1 = classify_page(p)
    res2 = classify_page(p)

    assert res1 == res2
    doc.close()
