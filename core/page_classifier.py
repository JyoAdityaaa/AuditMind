"""
core/page_classifier.py — Per-page classification and layout analysis for AuditMind.

Provides:
1. classify_page(page): Pure deterministic page decision returning:
   {method: "native"|"ocr"|"blank", reason, chars, image_coverage, effective_dpi}.
   First match wins:
     1. native extraction raises: ocr
     2. over 10% replacement characters or "(cid:" in text layer: ocr
     3. 200 or more characters: native
     4. under 200 characters and images cover >= 50% of page: ocr
     5. under 30 characters and image coverage < 5%: blank
     6. otherwise native
2. classify_page_layout(fitz_page, plumber_page, page_num): Layout profile
   (table_density, column_count, avg_font_size) for native chunking.
"""

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

try:
    import fitz
except ImportError:
    fitz = None

logger = logging.getLogger("AuditMind_Classifier")

# Named constants with environment overrides (Section A)
PAGE_DECISION_CHARS_NATIVE = int(os.getenv("PAGE_DECISION_CHARS_NATIVE", "200"))
PAGE_DECISION_IMAGE_COVERAGE_OCR = float(os.getenv("PAGE_DECISION_IMAGE_COVERAGE_OCR", "0.50"))
PAGE_DECISION_CHARS_BLANK = int(os.getenv("PAGE_DECISION_CHARS_BLANK", "30"))
PAGE_DECISION_IMAGE_COVERAGE_BLANK = float(os.getenv("PAGE_DECISION_IMAGE_COVERAGE_BLANK", "0.05"))
PAGE_DECISION_CID_OR_REPLACEMENT_RATIO = float(os.getenv("PAGE_DECISION_CID_OR_REPLACEMENT_RATIO", "0.10"))


def compute_rectangles_union_area(rects: List[Any]) -> float:
    """
    Computes exact union area of 2D axis-aligned rectangles.
    Runs in O(N^2) using 1D vertical interval decomposition.
    """
    if not rects:
        return 0.0
    if len(rects) == 1:
        r = rects[0]
        return max(0.0, float(r.width) * float(r.height))

    x_coords = sorted(list(set([float(r.x0) for r in rects] + [float(r.x1) for r in rects])))
    total_area = 0.0

    for i in range(len(x_coords) - 1):
        x_left = x_coords[i]
        x_right = x_coords[i + 1]
        width = x_right - x_left
        if width <= 0:
            continue

        # Collect y-intervals of rects covering [x_left, x_right]
        y_intervals = []
        for r in rects:
            if float(r.x0) <= x_left and float(r.x1) >= x_right:
                y_intervals.append((float(r.y0), float(r.y1)))

        if not y_intervals:
            continue

        y_intervals.sort()
        merged_y_len = 0.0
        cur_y0, cur_y1 = y_intervals[0]
        for y0, y1 in y_intervals[1:]:
            if y0 <= cur_y1:
                cur_y1 = max(cur_y1, y1)
            else:
                merged_y_len += max(0.0, cur_y1 - cur_y0)
                cur_y0, cur_y1 = y0, y1
        merged_y_len += max(0.0, cur_y1 - cur_y0)
        total_area += width * merged_y_len

    return total_area


def get_page_image_stats(page) -> Tuple[float, Optional[float]]:
    """
    Calculates (image_coverage, effective_dpi) for a PyMuPDF page.
    image_coverage: fraction of page area covered by embedded images in [0.0, 1.0].
    effective_dpi: largest embedded image pixel width divided by page width in inches, or None.
    """
    page_rect = page.rect
    page_width_pts = float(page_rect.width)
    page_height_pts = float(page_rect.height)
    page_area = page_width_pts * page_height_pts

    if page_area <= 0:
        return 0.0, None

    try:
        image_info = page.get_image_info(xrefs=True)
    except Exception:
        image_info = []

    if not image_info:
        return 0.0, None

    # Largest embedded image pixel width
    max_pixel_width = 0
    valid_rects = []
    for img in image_info:
        w = img.get("width", 0)
        if w > max_pixel_width:
            max_pixel_width = w
        bbox = img.get("bbox")
        if bbox:
            try:
                r = fitz.Rect(bbox) & page_rect
                if not r.is_empty and r.is_valid:
                    valid_rects.append(r)
            except Exception:
                pass

    effective_dpi = None
    if max_pixel_width > 0 and page_width_pts > 0:
        page_width_inches = page_width_pts / 72.0
        effective_dpi = round(max_pixel_width / page_width_inches, 1)

    union_img_area = compute_rectangles_union_area(valid_rects)
    image_coverage = round(min(1.0, max(0.0, union_img_area / page_area)), 3)

    return image_coverage, effective_dpi


def classify_page(page) -> Dict[str, Any]:
    """
    Pure deterministic page classifier. No OCR calls.
    Returns:
      {
        "method": "native" | "ocr" | "blank",
        "reason": str,
        "chars": int,
        "image_coverage": float,
        "effective_dpi": Optional[float]
      }

    First match wins:
      1. native extraction raises: ocr
      2. over 10% replacement characters or "(cid:" in text layer: ocr
      3. 200 or more characters: native
      4. under 200 characters and images cover 50% or more of page: ocr
      5. under 30 characters and image coverage under 5%: blank (skip, no OCR)
      6. otherwise native
    """
    page_num = getattr(page, "number", 0) + 1
    image_coverage, effective_dpi = get_page_image_stats(page)

    # 1. Native extraction raises: ocr
    try:
        text = page.get_text("text")
    except Exception as exc:
        res = {
            "method": "ocr",
            "reason": f"native extraction raised exception: {exc}",
            "chars": 0,
            "image_coverage": image_coverage,
            "effective_dpi": effective_dpi,
        }
        logger.info(
            "Page %d: method=%s, reason=%s, chars=%d, coverage=%.3f, effective_dpi=%s",
            page_num, res["method"], res["reason"], res["chars"], res["image_coverage"], res["effective_dpi"]
        )
        return res

    clean_text = text.strip()
    chars = len(clean_text)
    total_chars = len(text)

    # 2. Over 10% replacement characters or "(cid:" in text layer: ocr
    replacement_count = text.count("\ufffd")
    replacement_ratio = (replacement_count / total_chars) if total_chars > 0 else 0.0

    if "(cid:" in text or replacement_ratio > PAGE_DECISION_CID_OR_REPLACEMENT_RATIO:
        reason = "(cid: detected in text layer" if "(cid:" in text else (
            f"replacement char ratio {replacement_ratio:.1%} > {PAGE_DECISION_CID_OR_REPLACEMENT_RATIO:.1%}"
        )
        res = {
            "method": "ocr",
            "reason": reason,
            "chars": chars,
            "image_coverage": image_coverage,
            "effective_dpi": effective_dpi,
        }
        logger.info(
            "Page %d: method=%s, reason=%s, chars=%d, coverage=%.3f, effective_dpi=%s",
            page_num, res["method"], res["reason"], res["chars"], res["image_coverage"], res["effective_dpi"]
        )
        return res

    # 3. 200 or more characters: native
    if chars >= PAGE_DECISION_CHARS_NATIVE:
        res = {
            "method": "native",
            "reason": f"character count ({chars}) >= {PAGE_DECISION_CHARS_NATIVE}",
            "chars": chars,
            "image_coverage": image_coverage,
            "effective_dpi": effective_dpi,
        }
        logger.info(
            "Page %d: method=%s, reason=%s, chars=%d, coverage=%.3f, effective_dpi=%s",
            page_num, res["method"], res["reason"], res["chars"], res["image_coverage"], res["effective_dpi"]
        )
        return res

    # 4. Under 200 characters and images cover 50% or more of the page: ocr
    if chars < PAGE_DECISION_CHARS_NATIVE and image_coverage >= PAGE_DECISION_IMAGE_COVERAGE_OCR:
        res = {
            "method": "ocr",
            "reason": (
                f"chars ({chars}) < {PAGE_DECISION_CHARS_NATIVE} and "
                f"coverage ({image_coverage:.1%}) >= {PAGE_DECISION_IMAGE_COVERAGE_OCR:.1%}"
            ),
            "chars": chars,
            "image_coverage": image_coverage,
            "effective_dpi": effective_dpi,
        }
        logger.info(
            "Page %d: method=%s, reason=%s, chars=%d, coverage=%.3f, effective_dpi=%s",
            page_num, res["method"], res["reason"], res["chars"], res["image_coverage"], res["effective_dpi"]
        )
        return res

    # 5. Under 30 characters and image coverage under 5%: blank (skip, no OCR)
    if chars < PAGE_DECISION_CHARS_BLANK and image_coverage < PAGE_DECISION_IMAGE_COVERAGE_BLANK:
        res = {
            "method": "blank",
            "reason": (
                f"chars ({chars}) < {PAGE_DECISION_CHARS_BLANK} and "
                f"coverage ({image_coverage:.1%}) < {PAGE_DECISION_IMAGE_COVERAGE_BLANK:.1%}"
            ),
            "chars": chars,
            "image_coverage": image_coverage,
            "effective_dpi": effective_dpi,
        }
        logger.info(
            "Page %d: method=%s, reason=%s, chars=%d, coverage=%.3f, effective_dpi=%s",
            page_num, res["method"], res["reason"], res["chars"], res["image_coverage"], res["effective_dpi"]
        )
        return res

    # 6. Otherwise native
    res = {
        "method": "native",
        "reason": "fallback default (intermediate text/image density)",
        "chars": chars,
        "image_coverage": image_coverage,
        "effective_dpi": effective_dpi,
    }
    logger.info(
        "Page %d: method=%s, reason=%s, chars=%d, coverage=%.3f, effective_dpi=%s",
        page_num, res["method"], res["reason"], res["chars"], res["image_coverage"], res["effective_dpi"]
    )
    return res


# =============================================================================
# Layout profiling for chunker.py (table_density, column_count, avg_font_size)
# =============================================================================

@dataclass
class PageProfile:
    """Layout profile for a single PDF page."""
    page_num: int
    table_density: float = 0.0        # fraction of page area covered by table-like structures
    column_count: int = 1             # 1 or 2 (detected via gutter analysis)
    avg_font_size: float = 10.0
    has_table_candidate: bool = False  # Flag for regions with ruling lines/alignment


def classify_page_layout(fitz_page, plumber_page=None, page_num: int = 1) -> PageProfile:
    """
    Classifies page layout metrics for native chunking parameters.
    """
    profile = PageProfile(page_num=page_num)

    # --- avg_font_size from PyMuPDF dict output ---
    try:
        text_dict = fitz_page.get_text("dict")
        sizes = []
        for block in text_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    if span.get("text", "").strip():
                        sizes.append(span["size"])
        if sizes:
            profile.avg_font_size = round(sum(sizes) / len(sizes), 2)
    except Exception as e:
        logger.debug(f"Page {page_num}: font-size extraction failed: {e}")

    # --- table_density from PyMuPDF find_tables ---
    try:
        table_finder = fitz_page.find_tables()
        if table_finder.tables:
            profile.has_table_candidate = True

        page_rect = fitz_page.rect
        page_area = page_rect.width * page_rect.height
        if page_area > 0 and table_finder.tables:
            table_area = 0.0
            for table in table_finder.tables:
                tb = table.bbox
                table_area += (tb[2] - tb[0]) * (tb[3] - tb[1])
            profile.table_density = round(min(table_area / page_area, 1.0), 3)
    except Exception as e:
        logger.debug(f"Page {page_num}: table density detection failed: {e}")

    # --- column_count via gutter detection from pdfplumber chars ---
    if plumber_page:
        try:
            from core.chunker import group_chars_into_lines
            chars = getattr(plumber_page, "chars", None)
            if chars and len(chars) > 10:
                lines = group_chars_into_lines(chars, tolerance=3.0, page_num=page_num)
                if any(line.get("column") for line in lines):
                    profile.column_count = 2
        except Exception as e:
            logger.debug(f"Page {page_num}: column detection failed: {e}")

    return profile


def classify_pdf(fitz_doc, plumber_doc=None) -> List[PageProfile]:
    """Classifies all pages in a PDF document for layout profiles."""
    profiles = []
    num_pages = len(fitz_doc)

    for page_idx in range(num_pages):
        fitz_page = fitz_doc[page_idx]
        plumber_page = (
            plumber_doc.pages[page_idx]
            if plumber_doc and page_idx < len(plumber_doc.pages)
            else None
        )
        profiles.append(classify_page_layout(fitz_page, plumber_page, page_num=page_idx + 1))

    return profiles
