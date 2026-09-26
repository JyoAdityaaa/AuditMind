"""
Multi-method table extraction with confidence scoring for AuditMind.
Runs PyMuPDF find_tables() and pdfplumber find_tables(), scores each
by row-count and column-alignment consistency, returns the
higher-confidence result per table region.
"""
import logging
from dataclasses import dataclass
from typing import List, Any, Optional

logger = logging.getLogger("AuditMind")


@dataclass
class ExtractedTable:
    """A table extracted from a PDF page with confidence metadata."""
    cells: List[List[str]]      # 2D grid of cell text
    bbox: List[float]           # [x0, y0, x1, y1]
    page_num: int
    method: str                 # "pymupdf" | "pdfplumber"
    confidence: float           # 0.0 – 1.0
    row_count: int
    col_count: int


def _score_table(cells_2d: List[List[Any]]) -> float:
    """
    Score a table extraction by row-count and column-alignment consistency.
    - Row count score:  min(row_count / 8, 1.0)  — tables with 8+ rows get full marks.
    - Column consistency: fraction of rows matching the modal column count.
    Combined 50/50.
    """
    if not cells_2d or len(cells_2d) < 2:
        return 0.0

    row_count = len(cells_2d)
    col_counts = [len(row) for row in cells_2d]
    modal_col_count = max(set(col_counts), key=col_counts.count) if col_counts else 0

    if modal_col_count == 0:
        return 0.0

    row_score = min(row_count / 8.0, 1.0)
    consistency = sum(1 for c in col_counts if c == modal_col_count) / len(col_counts)

    return round(0.5 * row_score + 0.5 * consistency, 3)


def _bboxes_overlap(bbox1: List[float], bbox2: List[float], threshold: float = 0.3) -> bool:
    """Check if bbox1 overlaps bbox2 by more than *threshold* of bbox1's area."""
    x0 = max(bbox1[0], bbox2[0])
    y0 = max(bbox1[1], bbox2[1])
    x1 = min(bbox1[2], bbox2[2])
    y1 = min(bbox1[3], bbox2[3])

    if x0 >= x1 or y0 >= y1:
        return False

    overlap_area = (x1 - x0) * (y1 - y0)
    bbox1_area = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])

    if bbox1_area <= 0:
        return False

    return (overlap_area / bbox1_area) >= threshold


def _extract_pymupdf_tables(fitz_page, page_num: int) -> List[ExtractedTable]:
    """Extract tables using PyMuPDF's built-in find_tables() (available since 1.23)."""
    results = []
    try:
        table_finder = fitz_page.find_tables()
        for table in table_finder.tables:
            cells_2d = table.extract()
            if not cells_2d:
                continue
            bbox = list(table.bbox)
            confidence = _score_table(cells_2d)
            results.append(ExtractedTable(
                cells=cells_2d,
                bbox=bbox,
                page_num=page_num,
                method="pymupdf",
                confidence=confidence,
                row_count=len(cells_2d),
                col_count=max((len(r) for r in cells_2d), default=0),
            ))
    except Exception as e:
        logger.debug(f"PyMuPDF table extraction failed on page {page_num}: {e}")
    return results


def _extract_pdfplumber_tables(plumber_page, page_num: int) -> List[ExtractedTable]:
    """Extract tables using pdfplumber's find_tables()."""
    results = []
    if plumber_page is None:
        return results
    try:
        tables = plumber_page.find_tables()
        for table in tables:
            cells_2d = table.extract()
            if not cells_2d:
                continue
            bbox = list(table.bbox)
            confidence = _score_table(cells_2d)
            results.append(ExtractedTable(
                cells=cells_2d,
                bbox=bbox,
                page_num=page_num,
                method="pdfplumber",
                confidence=confidence,
                row_count=len(cells_2d),
                col_count=max((len(r) for r in cells_2d), default=0),
            ))
    except Exception as e:
        logger.debug(f"pdfplumber table extraction failed on page {page_num}: {e}")
    return results


def _is_row_like_text(fitz_page, bbox: List[float]) -> bool:
    """
    Check if text inside the bbox looks row-like.
    (short lines, consistent left-indent, not full-width prose sentences).
    """
    text_dict = fitz_page.get_text("dict", clip=bbox)
    
    full_width_lines = 0
    total_lines = 0
    bbox_width = bbox[2] - bbox[0]
    if bbox_width <= 0:
        return False
        
    for block in text_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            l_width = line["bbox"][2] - line["bbox"][0]
            text = "".join(s["text"] for s in line.get("spans", []))
            if text.strip():
                total_lines += 1
                if l_width > bbox_width * 0.8 and len(text.strip()) > 60:
                    full_width_lines += 1
                    
    if total_lines == 0:
        return False
        
    # If more than 25% of lines are full-width prose lines, skip merge
    if full_width_lines / total_lines > 0.25:
        return False
        
    return True

def _extract_y_cluster_table(fitz_page, bbox: List[float], page_num: int) -> Optional[ExtractedTable]:
    """
    Fallback method: row-boundary detection via Y-coordinate clustering of text lines 
    within a candidate table bbox. Used when traditional engines merge all rows into 1.
    """
    words = fitz_page.get_text("words", clip=bbox)
    if not words:
        return None
        
    # Build column boundaries by detecting significant horizontal gaps between words.
    # Sort all word X-intervals, merge overlapping/touching ones (≤2pt gap = same word),
    # then treat gaps > COL_GAP_THRESHOLD as column separators.
    COL_GAP_THRESHOLD = 12.0  # pts — gaps wider than this are column dividers
    intervals = sorted([[w[0], w[2]] for w in words], key=lambda x: x[0])
    merged_intervals = []
    for iv in intervals:
        if not merged_intervals:
            merged_intervals.append(iv[:])
        else:
            last = merged_intervals[-1]
            if iv[0] <= last[1] + 2.0:   # merge words that touch or nearly touch
                last[1] = max(last[1], iv[1])
            else:
                merged_intervals.append(iv[:])

    # Find gaps > threshold and split merged_intervals into col_bounds
    col_bounds = []
    if merged_intervals:
        col_start = merged_intervals[0][0]
        col_end = merged_intervals[0][1]
        for mi in merged_intervals[1:]:
            gap = mi[0] - col_end
            if gap > COL_GAP_THRESHOLD:
                col_bounds.append([col_start, col_end])
                col_start = mi[0]
                col_end = mi[1]
            else:
                col_end = max(col_end, mi[1])
        col_bounds.append([col_start, col_end])

    if not col_bounds:
        return None

    words.sort(key=lambda w: (w[1], w[0]))
    
    rows_words = []
    current_row = []
    for w in words:
        if not current_row:
            current_row.append(w)
            continue
            
        row_y1 = max(cw[3] for cw in current_row)
        if w[1] <= row_y1 - 2.0:
            current_row.append(w)
        else:
            rows_words.append(current_row)
            current_row = [w]
            
    if current_row:
        rows_words.append(current_row)
        
    cells_2d = []
    for r_words in rows_words:
        row_cells = [""] * len(col_bounds)
        for w in r_words:
            w_center = (w[0] + w[2]) / 2.0
            for i, cb in enumerate(col_bounds):
                if cb[0] - 5 <= w_center <= cb[1] + 5:
                    if row_cells[i]:
                        row_cells[i] += " " + w[4]
                    else:
                        row_cells[i] = w[4]
                    break
        cells_2d.append(row_cells)
        
    confidence = _score_table(cells_2d)
    
    return ExtractedTable(
        cells=cells_2d,
        bbox=bbox,
        page_num=page_num,
        method="y_cluster",
        confidence=confidence,
        row_count=len(cells_2d),
        col_count=len(col_bounds)
    )

def extract_tables(fitz_page, plumber_page, page_num: int, has_table_candidate: bool = False) -> List[ExtractedTable]:
    """
    Run PyMuPDF and pdfplumber table extraction on a page.
    Group overlapping candidate regions and keep the highest confidence result.
    If best result has <= 1 row, fallback to Y-coordinate clustering.
    Discard any table with confidence < 0.3.
    """
    pymupdf_tables = _extract_pymupdf_tables(fitz_page, page_num)
    plumber_tables = _extract_pdfplumber_tables(plumber_page, page_num)

    all_tables = pymupdf_tables + plumber_tables

    candidate_regions = []
    for t in pymupdf_tables + plumber_tables:
        matched = False
        for reg in candidate_regions:
            reg_bbox = reg['bbox']
            tb = t.bbox
            
            # Check horizontal alignment (X overlap)
            x_overlap = max(0, min(reg_bbox[2], tb[2]) - max(reg_bbox[0], tb[0]))
            min_width = min(reg_bbox[2] - reg_bbox[0], tb[2] - tb[0])
            # Distance in Y
            y_gap = max(0, max(reg_bbox[1], tb[1]) - min(reg_bbox[3], tb[3]))
            
            # Merge if they overlap significantly, OR if they are vertically stacked and aligned
            if _bboxes_overlap(tb, reg_bbox, threshold=0.3) or (x_overlap >= 0.5 * min_width and y_gap < 30):
                reg['bbox'] = [
                    min(reg['bbox'][0], tb[0]),
                    min(reg['bbox'][1], tb[1]),
                    max(reg['bbox'][2], tb[2]),
                    max(reg['bbox'][3], tb[3]),
                ]
                reg['tables'].append(t)
                matched = True
                break
        if not matched:
            candidate_regions.append({'bbox': list(t.bbox), 'tables': [t]})
            
    # Sort regions by Y coordinate so we know their order
    candidate_regions.sort(key=lambda r: r['bbox'][1])
            
    merged: List[ExtractedTable] = []
    
    for i, reg in enumerate(candidate_regions):
        best = max(reg['tables'], key=lambda x: x.confidence)
        
        # Apply Y-cluster fallback for 1-row tables (e.g. borderless tables where only the header was found)
        if best.row_count <= 1:
            # Expand the bbox downwards to capture the borderless rows
            expanded_bbox = list(reg['bbox'])
            # Expand X to full page width to avoid clipping wide rows below a narrow header
            expanded_bbox[0] = 0
            expanded_bbox[2] = fitz_page.rect.width
            
            if i + 1 < len(candidate_regions):
                # Expand down to just above the next table
                expanded_bbox[3] = candidate_regions[i+1]['bbox'][1] - 5
            else:
                # Expand down to the bottom margin of the page
                expanded_bbox[3] = fitz_page.rect.height * 0.92
                
            y_table = _extract_y_cluster_table(fitz_page, expanded_bbox, page_num)
            if y_table and y_table.confidence > best.confidence:
                best = y_table
                
        if best.confidence >= 0.3:
            merged.append(best)

    # Final Fallback: if we know there's a table candidate but no tables were parsed 
    # (e.g. all_tables was empty, or all regions failed confidence thresholds)
    if has_table_candidate and not merged:
        page_rect = fitz_page.rect
        full_bbox = [0, page_rect.height * 0.08, page_rect.width, page_rect.height * 0.92]
        if _is_row_like_text(fitz_page, full_bbox):
            y_table = _extract_y_cluster_table(fitz_page, full_bbox, page_num)
            if y_table and y_table.confidence >= 0.3:
                logger.debug(f"Page {page_num}: Final Y-Cluster fallback parsed full page into {y_table.row_count}x{y_table.col_count} table.")
                merged.append(y_table)

    if merged:
        logger.debug(
            f"Page {page_num}: {len(merged)} table(s) kept "
            f"(pymupdf={len(pymupdf_tables)}, pdfplumber={len(plumber_tables)})"
        )

    return merged
