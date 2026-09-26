"""
Per-page layout classifier for AuditMind ingestion pipeline.
Produces a PageProfile for each page with table_density, column_count, and avg_font_size.
Scoped to digital-text PDFs only — no OCR/scanned-page detection.
"""
import logging
from dataclasses import dataclass
from typing import List

logger = logging.getLogger("AuditMind")


@dataclass
class PageProfile:
    """Layout profile for a single PDF page."""
    page_num: int
    table_density: float = 0.0       # fraction of page area covered by table-like structures
    column_count: int = 1            # 1 or 2 (detected via existing gutter analysis)
    avg_font_size: float = 10.0
    has_table_candidate: bool = False # Flag for regions with ruling lines/alignment


def classify_page(fitz_page, plumber_page, page_num: int) -> PageProfile:
    """
    Classifies a single page using PyMuPDF for text/font data and
    pdfplumber for char-level gutter detection.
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

    # --- column_count via existing gutter detection from pdfplumber chars ---
    if plumber_page:
        try:
            from core.chunker import group_chars_into_lines
            chars = plumber_page.chars
            if chars and len(chars) > 10:
                lines = group_chars_into_lines(chars, tolerance=3.0, page_num=page_num)
                if any(line.get("column") for line in lines):
                    profile.column_count = 2
        except Exception as e:
            logger.debug(f"Page {page_num}: column detection failed: {e}")

    return profile


def classify_pdf(fitz_doc, plumber_doc) -> List[PageProfile]:
    """Classifies all pages in a PDF document."""
    profiles = []
    num_pages = len(fitz_doc)

    for page_idx in range(num_pages):
        fitz_page = fitz_doc[page_idx]
        plumber_page = (
            plumber_doc.pages[page_idx]
            if plumber_doc and page_idx < len(plumber_doc.pages)
            else None
        )
        profiles.append(classify_page(fitz_page, plumber_page, page_num=page_idx + 1))

    return profiles
