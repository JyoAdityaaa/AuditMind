import re
import os
import uuid
import logging
import collections
import difflib
import math
from typing import List, Dict, Any, Optional, Tuple

import datetime

logger = logging.getLogger("AuditMind")

try:
    import fitz
except ImportError:
    fitz = None

try:
    import pypdf
except ImportError:
    pypdf = None

try:
    import pdfplumber
except ImportError:
    pdfplumber = None

from core.ocr import ocr_page, ocr_document, is_tesseract_available, OCR_MAX_PAGES
from core.page_classifier import classify_page, classify_page_layout, get_page_image_stats


class IncompleteExtractionError(ValueError):
    """Raised when document extraction is incomplete, exceeds OCR limits, or yields no content."""

    def __init__(
        self,
        message: str,
        *,
        reason: Optional[str] = None,
        pages_processed: int = 0,
        pages_total: int = 0,
        failed_pages: Optional[List[int]] = None,
    ):
        super().__init__(message)
        self.reason = reason or message
        self.pages_processed = int(pages_processed)
        self.pages_total = int(pages_total)
        self.failed_pages = list(failed_pages or [])

def is_page_scanned(page, min_chars_threshold: int = 30) -> bool:
    """
    Return True if a PDF page is classified as needing OCR by classify_page.
    """
    if page is None:
        return False
    try:
        dec = classify_page(page)
        return dec.get("method") == "ocr"
    except Exception:
        return False


def pdf_has_scanned_pages(file_path: str, min_chars_threshold: int = 30) -> bool:
    """
    Fast check to determine if a PDF contains any scanned or image-only pages.
    Returns True if at least one page is classified as 'ocr'.
    """
    if not file_path.lower().endswith(".pdf") or not os.path.exists(file_path):
        return False
    if fitz is None:
        return False
    try:
        doc = fitz.open(file_path)
        for page in doc:
            dec = classify_page(page)
            if dec.get("method") == "ocr":
                doc.close()
                return True
        doc.close()
        return False
    except Exception as e:
        logger.warning(f"PyMuPDF page inspection failed on {file_path}: {e}")
        return False

from core.page_classifier import classify_page
from core.table_extractor import extract_tables, _bboxes_overlap

def extract_document_metadata(file_path: str) -> Dict[str, Any]:
    """
    Extracts high-level document metadata (entity_name, fiscal_year, report_type, page_count)
    from PDF/TXT file content and filename.
    """
    filename = os.path.basename(file_path)
    base_name = os.path.splitext(filename)[0]
    
    page_count = 1
    sample_text = ""
    
    if file_path.lower().endswith('.pdf'):
        if fitz:
            try:
                with fitz.open(file_path) as pdf:
                    page_count = len(pdf)
                    pages_to_read = min(3, page_count)
                    sample_text = "\n".join([pdf[i].get_text() or "" for i in range(pages_to_read)])
            except Exception as e:
                logger.debug(f"Metadata extraction failed (fitz): {e}")
        if not sample_text and pypdf:
            try:
                with open(file_path, "rb") as _pf:
                    reader = pypdf.PdfReader(_pf)
                    page_count = len(reader.pages)
                    pages_to_read = min(3, page_count)
                    sample_text = "\n".join([reader.pages[i].extract_text() or "" for i in range(pages_to_read)])
            except Exception as e:
                logger.debug(f"Metadata extraction failed (pypdf): {e}")
    else:
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                sample_text = f.read(5000)
        except Exception:
            pass
            
    # 1. Entity Name Extraction
    entity_name = None
    # Regex pattern for legal entity names (e.g. Acme Corporation Limited)
    entity_match = re.search(r'([A-Z][A-Za-z0-9\s\,\\\&\.]{2,40}\s+(?:Limited|Ltd|Corporation|Corp|Inc|Pvt\s+Ltd|LLP|Services))', sample_text)
    if entity_match:
        entity_name = entity_match.group(1).strip()
    else:
        entity_name = base_name.replace('_', ' ').replace('-', ' ').title()

    # 2. Fiscal Year Extraction
    fy_match = re.search(r'\b(FY\s*20\d\d(?:\s*[-–\xad]\s*\d\d|\s*[-–\xad]\s*20\d\d)?|20\d\d[-–\xad]\d\d|20\d\d[-–\xad]20\d\d)\b', sample_text + " " + base_name, re.IGNORECASE)
    if fy_match:
        fiscal_year = fy_match.group(1).strip()
    else:
        year_match = re.search(r'\b(20[12]\d)\b', sample_text + " " + base_name)
        fiscal_year = f"FY {year_match.group(1)}" if year_match else "N/A"

    # 3. Report Type Extraction
    report_type = "Auditor's Report"
    st_lower = (sample_text + " " + base_name).lower()
    if "consolidated" in st_lower:
        report_type = "Consolidated Report"
    elif "standalone" in st_lower:
        report_type = "Standalone Report"
    elif "caro" in st_lower:
        report_type = "CARO Report"
    elif "annual report" in st_lower:
        report_type = "Annual Report"
    elif "internal audit" in st_lower:
        report_type = "Internal Audit Report"
    elif "tax audit" in st_lower:
        report_type = "Tax Audit Report"
    elif "compliance certificate" in st_lower:
        report_type = "Compliance Certificate"
    elif "management letter" in st_lower:
        report_type = "Management Letter"

    return {
        "doc_id": base_name,
        "doc_name": filename,
        "entity_name": entity_name,
        "fiscal_year": fiscal_year,
        "report_type": report_type,
        "page_count": page_count,
        "upload_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat()
    }


def table_to_markdown(table: List[List[Any]]) -> str:
    """
    Converts a 2D list table into a clean Markdown table string.
    """
    if not table or not table[0]:
        return ""
    
    # Clean up cell values: remove newlines, strip spaces
    headers = [str(cell or "").strip().replace("\n", " ") for cell in table[0]]
    md_rows = []
    
    # Header line
    md_rows.append("| " + " | ".join(headers) + " |")
    # Alignment separator
    md_rows.append("| " + " | ".join(["---"] * len(headers)) + " |")
    
    # Data lines
    for row in table[1:]:
        # Align row columns with header count
        cells = [str(cell or "").strip().replace("\n", " ") for cell in row]
        if len(cells) < len(headers):
            cells += [""] * (len(headers) - len(cells))
        elif len(cells) > len(headers):
            cells = cells[:len(headers)]
        md_rows.append("| " + " | ".join(cells) + " |")
        
    return "\n".join(md_rows)

# =============================================================================
# STRATEGY 1 — ENUMERATED SECTION DETECTION & LABELED PROPOSITION SPLITTING
# Fixes: adjacent paragraphs (Para 2 vs Para 3) getting conflated at LLM time
#        because their chunk text had no explicit source-paragraph label.
# =============================================================================

def reconstruct_signature_block(text: str) -> str:
    """
    Detects flattened horizontal signature blocks and pivots them into a markdown table.
    """
    lines = text.split('\n')
    
    ca_count = sum(1 for line in lines if line.strip() == "Chartered Accountants")
    sd_count = sum(1 for line in lines if line.strip() == "Sd/-")
    
    if ca_count < 2 or sd_count < 2 or ca_count != sd_count:
        return text
        
    n = ca_count
    firms, reg_nos, names, m_nos, udins = [], [], [], [], []
    
    first_ca_idx = -1
    for i, l in enumerate(lines):
        if l.strip() == "Chartered Accountants":
            first_ca_idx = i
            break
            
    if first_ca_idx != -1:
        i = first_ca_idx - 1
        collected_firms = []
        while i >= 0 and len(collected_firms) < n:
            l = lines[i].strip()
            if l:
                collected_firms.append(l)
            i -= 1
        firms = collected_firms[::-1]
        
    for i, l in enumerate(lines):
        l = l.strip()
        if not l: continue
        
        if l.startswith("Firm Regn"):
            reg_nos.append(l)
        elif l == "Sd/-":
            name_idx = i + 1
            while name_idx < len(lines) and not lines[name_idx].strip():
                name_idx += 1
            if name_idx < len(lines):
                names.append(lines[name_idx].strip())
        elif l.startswith("M. No.") or l.startswith("M.No.") or l.startswith("Membership No"):
            m_nos.append(l)
        elif l.startswith("UDIN"):
            udins.append(l)
            
    firms = (firms + [""] * n)[:n]
    reg_nos = (reg_nos + [""] * n)[:n]
    names = (names + [""] * n)[:n]
    m_nos = (m_nos + [""] * n)[:n]
    udins = (udins + [""] * n)[:n]
    
    md_lines = []
    md_lines.append("| Firm Name | Firm Registration | Partner Name | Membership No. | UDIN |")
    md_lines.append("|---|---|---|---|---|")
    for i in range(n):
        r_firm = firms[i].replace("|", "")
        r_reg = reg_nos[i].replace("|", "")
        r_name = names[i].replace("|", "")
        r_mno = m_nos[i].replace("|", "")
        r_udin = udins[i].replace("|", "")
        md_lines.append(f"| {r_firm} | {r_reg} | {r_name} | {r_mno} | {r_udin} |")
        
    table_str = "\n".join(md_lines)
    
    last_udin_idx = -1
    for i in range(len(lines)-1, -1, -1):
        if lines[i].strip().startswith("UDIN"):
            last_udin_idx = i
            break
            
    if last_udin_idx == -1:
        for i in range(len(lines)-1, -1, -1):
            if lines[i].strip().startswith("M. No."):
                last_udin_idx = i
                break
                
    actual_prefix_end = first_ca_idx
    collected = 0
    while actual_prefix_end > 0 and collected < n:
        actual_prefix_end -= 1
        if lines[actual_prefix_end].strip():
            collected += 1
            
    prefix_text = "\n".join(lines[:actual_prefix_end]).strip()
    
    suffix_text = ""
    if last_udin_idx != -1 and last_udin_idx + 1 < len(lines):
        suffix_text = "\n".join(lines[last_udin_idx+1:]).strip()
        
    new_text = []
    if prefix_text:
        new_text.append(prefix_text)
    new_text.append("\n" + table_str + "\n")
    if suffix_text:
        new_text.append(suffix_text)
        
    return "\n".join(new_text)

def detect_enumerated_block(text: str) -> bool:
    """
    Returns True if a prose block contains adjacent numbered/lettered sub-clauses
    that risk being conflated during retrieval (e.g. 'Para 2' and 'Para 3').
    Only applied to sections with at least 2 distinct enumeration markers.
    """
    patterns = [
        r'\bPara\s+\d+',           # Para 1, Para 2, Para 3
        r'^\s*\d+\.\s+[A-Z]',      # 1. Statement...
        r'^\s*\([a-z]\)\s+',       # (a), (b), (c)
        r'^\s*\(i+v?\)\s+',        # (i), (ii), (iii), (iv)
    ]
    matches = sum(1 for p in patterns if re.search(p, text, re.IGNORECASE | re.MULTILINE))
    return matches >= 2


def split_labeled_propositions(
    text: str, section_label: str, max_chars: int, overlap_chars: int
) -> List[str]:
    """
    Splits prose with enumerated/numbered sub-clauses into labeled proposition chunks.
    Each chunk is prefixed with its sub-clause label DIRECTLY IN THE TEXT so the label
    survives into vector embeddings and into whatever text the LLM ultimately reads.

    REPLACES: plain split_text_recursively for enumerated sections only.
    Applied only when detect_enumerated_block() returns True.
    """
    # Split on enumeration boundaries
    split_pattern = r'(?=\bPara\s+\d+|^\s*\d+\.\s+[A-Z]|\([a-z]\)\s+|\(i+v?\s*\))'
    parts = re.split(split_pattern, text, flags=re.IGNORECASE | re.MULTILINE)

    labeled_chunks = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        # Extract the enumeration label from the start of this part
        label_match = re.match(
            r'^(Para\s+\d+|\d+\.\s*|\([a-z]\)|\(i+v?\s*\))',
            part, re.IGNORECASE
        )
        if label_match:
            label = label_match.group(0).strip().rstrip('.')
            prefixed = f"{section_label} — {label}: {part}"
        else:
            prefixed = f"{section_label}: {part}" if len(part) > 30 else part

        sub = split_text_recursively(prefixed, max_chars, overlap_chars)
        labeled_chunks.extend(sub)

    if not labeled_chunks:
        return split_text_recursively(f"{section_label}: {text}", max_chars, overlap_chars)
    return labeled_chunks


# =============================================================================
# STRATEGY 2 — TABLE ROW SERIALIZATION
# Fixes: structured tables (CARO 2020, financial coverage) never retrieved because
#        raw markdown pipe rows produce near-zero-variance embeddings.
# =============================================================================

def serialize_table_rows(headers: List[str], rows: List[List[Any]], table_title: str) -> List[str]:
    """
    Converts table data into natural-language sentences for high-quality embeddings.
    Dynamically built from column headers + cell values — not hardcoded per table.
    Handles both normal (entities as rows) and pivoted (entities as columns) tables.
    """
    if not headers or not rows:
        return []
    
    num_cols = len(headers)
    num_rows = len(rows)
    
    # Detection for pivoted table
    is_pivoted = False
    if num_rows < 15 and num_cols >= 2:
        proper_noun_count = 0
        for h in headers:
            h_str = str(h).strip()
            if any(k in h_str for k in ["& Co", "LLP", "Limited", "Pvt", "Associates"]):
                proper_noun_count += 1
            elif h_str.istitle() and len(h_str.split()) > 1:
                proper_noun_count += 1
        if proper_noun_count >= 2:
            is_pivoted = True

    sentences = []
    
    if is_pivoted:
        # Check if the first column is a label column or an entity column
        h0 = str(headers[0]).strip()
        is_first_col_label = not (
            any(k in h0 for k in ["& Co", "LLP", "Limited", "Pvt", "Associates"]) or 
            (h0.istitle() and len(h0.split()) > 1)
        )
        
        start_col = 1 if is_first_col_label else 0
        
        # Generate one sentence per entity column
        for col_idx in range(start_col, num_cols):
            entity = str(headers[col_idx]).strip()
            if not entity:
                continue
                
            pairs = []
            for row in rows:
                padded = (list(row) + [''] * num_cols)[:num_cols]
                padded = [str(c or '').strip().replace('\n', ' ') for c in padded]
                
                val = padded[col_idx]
                if not val:
                    continue
                    
                if is_first_col_label:
                    row_label = padded[0]
                    if row_label:
                        pairs.append(f"{row_label}: {val}")
                    else:
                        pairs.append(val)
                else:
                    pairs.append(val)
                
            sentence = f"{table_title}: {entity}"
            if pairs:
                sentence += " — " + ", ".join(pairs)
            sentence += "."
            sentences.append(sentence)
            
    else:
        # Original logic: One sentence per row
        def is_serial_or_date(s: str) -> bool:
            sc = s.strip()
            if not sc: return True
            if re.match(r'^[\d\.,]+$', sc): return True
            if re.match(r'^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}$', sc): return True
            if re.match(r'^\d{4}[-/]\d{1,2}[-/]\d{1,2}$', sc): return True
            if re.match(r'^\d{4}-\d{2}$', sc): return True
            return False
            
        for row in rows:
            padded = (list(row) + [''] * num_cols)[:num_cols]
            padded = [str(c or '').strip().replace('\n', ' ') for c in padded]
            
            subject = next((c for c in padded if c and not is_serial_or_date(c)), 'Entry')
            
            pairs = []
            for h, v in zip(headers[1:], padded[1:]):
                h_str = str(h).strip()
                v_str = v.strip()
                if not h_str or not v_str:
                    continue
                pairs.append(f"{h_str}: {v_str}")
                
            sentence = f"{table_title}: {subject}"
            if pairs:
                sentence += " — " + ", ".join(pairs)
            sentence += "."
            sentences.append(sentence)
            
    return sentences


def table_to_row_chunks(
    table: List[List[Any]],
    page_num: int,
    filename: str,
    section: str,
    table_bbox: List[float],
    table_idx: int,
    max_chars: int = 1200,
    overlap_chars: int = 200,
    preceding_context: str = ""
) -> List[Dict[str, Any]]:
    """
    Converts a detected table into:
    1. Individual NL-serialized row chunks  (source_type='table_row')  — one per data row.
       These embed with high semantic quality for entity/clause-specific queries.
    2. One full markdown summary chunk      (source_type='table_markdown') — for broad queries.

    preceding_context: The prose sentence(s) immediately before this table on the page.
    Prepended to embed_text so the embedding captures the table's meaning/topic,
    not just its raw cell values (critical for low-vocabulary tables like lists of company names).

    REPLACES: split_markdown_table approach which produced low-quality embeddings.
    Metadata fields source_type and table_title are preserved for traceability.
    """
    if not table or not table[0]:
        return []

    result = []
    headers = [str(cell or '').strip().replace('\n', ' ') for cell in table[0]]
    table_title = (
        section
        if section and section not in ('Introduction/Header', 'Document Body')
        else 'Table'
    )

    table_group_id = str(uuid.uuid4())
    
    # --- Full markdown chunk (broad / summary queries) ---
    current_table_rows = [table[0]]
    md_chunks = []
    
    for row in table[1:]:
        test_table = current_table_rows + [row]
        test_md = table_to_markdown(test_table)
        if len(test_md) > max_chars and len(current_table_rows) > 1:
            md_chunks.append(table_to_markdown(current_table_rows))
            current_table_rows = [table[0], row]
        else:
            current_table_rows.append(row)
            
    if len(current_table_rows) > 1:
        md_chunks.append(table_to_markdown(current_table_rows))
        
    # Build context prefix — trim to ~300 chars to avoid swamping the table content
    context_prefix = ""
    if preceding_context and preceding_context.strip():
        ctx = preceding_context.strip()[:300]
        context_prefix = f"{ctx}\n\n"

    for i, md_full in enumerate(md_chunks):
        if not md_full: continue
        part_label = f" (Part {i+1})" if len(md_chunks) > 1 else " (full)"
        result.append({
            'chunk_id': str(uuid.uuid4()),
            'group_id': table_group_id,
            'text': f"[Document: {filename} | Section: {section} | Page: {page_num} | Table {table_idx+1}{part_label}]\n\n{md_full}",
            'embed_text': f"{context_prefix}{table_title}\n\n{md_full}",
            'source_file': filename,
            'section': section,
            'page': page_num,
            'bbox': table_bbox,
            'source_type': 'table_markdown',
            'table_title': table_title,
            'extraction_method': 'native',
            'ocr_confidence': None,
            'ocr_number_risk': False,
            'ocr_corrections': 0,
            'has_columns': False,
            'unreadable_text': '',
            'unreadable_bboxes': [],
            'ocr_unreadable_ratio': 0.0,
            'ocr_identifier_risk': False,
        })

    # --- One NL sentence per data row/column (entity/clause-specific queries) ---
    nl_sentences = serialize_table_rows(headers, table[1:], table_title)
    
    for idx, nl in enumerate(nl_sentences):
        if not nl:
            continue
            
        # If the serialized string exceeds max_chars, split it safely
        nl_parts = split_text_recursively(nl, max_chars, overlap_chars)
        
        for part_idx, part_text in enumerate(nl_parts):
            part_label = f" Part {part_idx+1}" if len(nl_parts) > 1 else ""
            result.append({
                'chunk_id': str(uuid.uuid4()),
                'group_id': table_group_id,
                'text': f"[Document: {filename} | Section: {section} | Page: {page_num} | Table {table_idx+1} Item {idx+1}{part_label}]\n\n{part_text}",
                'embed_text': f"{context_prefix}{part_text}",
                'source_file': filename,
                'section': section,
                'page': page_num,
                'bbox': table_bbox,
                'source_type': 'table_row',
                'table_title': table_title,
                'extraction_method': 'native',
                'ocr_confidence': None,
                'ocr_number_risk': False,
                'ocr_corrections': 0,
                'has_columns': False,
                'unreadable_text': '',
                'unreadable_bboxes': [],
                'ocr_unreadable_ratio': 0.0,
                'ocr_identifier_risk': False,
            })
            
    return result


def merge_bboxes(bboxes: List[Any]) -> List[float]:
    """
    Merges a list of line bboxes [x0, top, x1, bottom] into a single bounding box [min_x0, min_top, max_x1, max_bottom].
    """
    valid_bboxes = [b for b in bboxes if b and isinstance(b, (list, tuple)) and len(b) == 4]
    if not valid_bboxes:
        return []
    min_x0 = min(b[0] for b in valid_bboxes)
    min_top = min(b[1] for b in valid_bboxes)
    max_x1 = max(b[2] for b in valid_bboxes)
    max_bottom = max(b[3] for b in valid_bboxes)
    return [round(float(min_x0), 2), round(float(min_top), 2), round(float(max_x1), 2), round(float(max_bottom), 2)]

def _group_chars_into_lines_single(chars: List[Dict[str, Any]], tolerance: float = 3.0, column: str = "") -> List[Dict[str, Any]]:
    if not chars:
        return []
        
    # Sort characters vertically
    chars_sorted = sorted(chars, key=lambda c: c['top'])
    lines = []
    current_line = []
    current_top = None
    
    for c in chars_sorted:
        if current_top is None:
            current_top = c['top']
            current_line.append(c)
        elif abs(c['top'] - current_top) <= tolerance:
            current_line.append(c)
        else:
            lines.append(current_line)
            current_line = [c]
            current_top = c['top']
            
    if current_line:
        lines.append(current_line)
        
    line_data = []
    for line in lines:
        # Sort characters horizontally
        line.sort(key=lambda c: c['x0'])
        
        line_text = ""
        last_x1 = None
        for c in line:
            # Reconstruct spaces based on x-coordinate gaps
            if last_x1 is not None and (c['x0'] - last_x1) > 3.0:
                line_text += " "
            line_text += c['text']
            last_x1 = c['x1']
            
        sizes = [c['size'] for c in line if 'size' in c]
        avg_size = sum(sizes) / len(sizes) if sizes else 10.0
        
        is_bold = False
        for c in line:
            font_name = str(c.get('fontname', '')).lower()
            if any(k in font_name for k in ['bold', 'heavy', 'black']):
                is_bold = True
                break
                
        line_dict = {
            'text': line_text.strip(),
            'size': avg_size,
            'is_bold': is_bold,
            'top': line[0]['top'],
            'bbox': [min(c['x0'] for c in line), min(c['top'] for c in line), max(c['x1'] for c in line), max(c['bottom'] for c in line)]
        }
        if column:
            line_dict['column'] = column
        line_data.append(line_dict)
        
    return line_data

def group_chars_into_lines(chars: List[Dict[str, Any]], tolerance: float = 3.0, page_num: int = None) -> List[Dict[str, Any]]:
    """
    Groups characters sharing roughly the same vertical 'top' coordinate into lines.
    Reconstructs text with spacing and determines average font size and boldness.
    Detects borderless 2-column layouts via central vertical gutters to prevent text splicing.
    """
    if not chars:
        return []
        
    # Attempt to detect a central vertical gutter for 2-column borderless layouts
    min_x = min(c['x0'] for c in chars)
    max_x = max(c['x1'] for c in chars)
    content_width = max_x - min_x
    
    # Look for a gutter in the middle 40% of the page content
    center_min = min_x + (content_width * 0.3)
    center_max = min_x + (content_width * 0.7)
    
    # 1. First, group characters into rough physical lines
    chars_sorted = sorted(chars, key=lambda c: c['top'])
    temp_lines = []
    current_line = []
    current_top = None
    for c in chars_sorted:
        if current_top is None:
            current_top = c['top']
            current_line.append(c)
        elif abs(c['top'] - current_top) <= 3.0:
            current_line.append(c)
        else:
            temp_lines.append(current_line)
            current_line = [c]
            current_top = c['top']
    if current_line: temp_lines.append(current_line)

    # 2. Find the largest gap in the center region for each line
    valid_gaps = []
    for line in temp_lines:
        line.sort(key=lambda c: c['x0'])
        intervals = []
        for c in line:
            if not intervals:
                intervals.append([c['x0'], c['x1']])
            else:
                if c['x0'] <= intervals[-1][1] + 5.0: # 5pt space tolerance
                    intervals[-1][1] = max(intervals[-1][1], c['x1'])
                else:
                    intervals.append([c['x0'], c['x1']])
        
        largest_line_gap = 0
        l_gap_start, l_gap_end = 0, 0
        for i in range(len(intervals) - 1):
            gap_start = intervals[i][1]
            gap_end = intervals[i+1][0]
            gap_size = gap_end - gap_start
            if gap_start >= center_min and gap_end <= center_max:
                if gap_size > largest_line_gap and gap_size >= 15.0:
                    largest_line_gap = gap_size
                    l_gap_start = gap_start
                    l_gap_end = gap_end
        if largest_line_gap > 0:
            valid_gaps.append((l_gap_start, l_gap_end))

    # 3. Take the median of the gaps to get the consistent column block boundary
    gutter_start = 0
    gutter_end = 0
    largest_gap = 0
    if valid_gaps:
        valid_gaps.sort(key=lambda x: x[0])
        gutter_start = valid_gaps[len(valid_gaps) // 2][0]
        valid_gaps.sort(key=lambda x: x[1])
        gutter_end = valid_gaps[len(valid_gaps) // 2][1]
        largest_gap = gutter_end - gutter_start
                
    if largest_gap >= 15.0:
        if page_num is not None:
            logger.debug(f"[Gutter Fallback] Page {page_num}: Detected borderless 2-column layout. Gutter at x=[{gutter_start:.1f}, {gutter_end:.1f}]")
            
        gutter_mid = (gutter_start + gutter_end) / 2
        
        # Build left_chars using word-snapping to find left column Y-gaps safely
        left_chars = []
        for line in temp_lines:
            line.sort(key=lambda c: c['x0'])
            words = []
            current_word = []
            for c in line:
                if not current_word:
                    current_word.append(c)
                elif c['x0'] - current_word[-1]['x1'] < 5.0:
                    current_word.append(c)
                else:
                    words.append(current_word)
                    current_word = [c]
            if current_word: words.append(current_word)
            for word in words:
                word_mid = (word[0]['x0'] + word[-1]['x1']) / 2
                if word_mid < gutter_mid:
                    left_chars.extend(word)
                    
        left_lines = _group_chars_into_lines_single(left_chars, tolerance)
        
        y_gaps = []
        max_bottom = left_lines[0]['bbox'][3] if left_lines else 0
        for i in range(1, len(left_lines)):
            curr_top = left_lines[i]['bbox'][1]
            y_gaps.append(curr_top - max_bottom)
            max_bottom = max(max_bottom, left_lines[i]['bbox'][3])
            
        y_gaps.sort()
        median_y_gap = y_gaps[len(y_gaps)//2] if y_gaps else 3.5
        
        row_boundaries_y = []
        max_bottom = left_lines[0]['bbox'][3] if left_lines else 0
        for i in range(1, len(left_lines)):
            curr_top = left_lines[i]['bbox'][1]
            y_gap = curr_top - max_bottom
            # A new row starts if gap > 1.5*median_y_gap AND the text is bold
            if y_gap > 1.5 * median_y_gap and left_lines[i].get('is_bold'):
                row_boundaries_y.append(curr_top - 1.0) # Split slightly above the new row
            max_bottom = max(max_bottom, left_lines[i]['bbox'][3])
            
        # Assign ALL original chars to rows based on these boundaries
        rows_chars = [ [] for _ in range(len(row_boundaries_y) + 1) ]
        for c in chars:
            char_mid_y = (c['top'] + c['bottom']) / 2
            placed = False
            for i, boundary_y in enumerate(row_boundaries_y):
                if char_mid_y < boundary_y:
                    rows_chars[i].append(c)
                    placed = True
                    break
            if not placed:
                rows_chars[-1].append(c)
                
        # Process each row independently, keeping left/right paired per row
        final_lines = []
        for row_idx, r_chars in enumerate(rows_chars):
            if not r_chars: continue
            
            # Re-group this row's chars into temp lines to build words properly
            r_chars.sort(key=lambda c: c['top'])
            r_temp = []
            curr_r_line = []
            curr_r_top = None
            for c in r_chars:
                if curr_r_top is None:
                    curr_r_top = c['top']
                    curr_r_line.append(c)
                elif abs(c['top'] - curr_r_top) <= 3.0:
                    curr_r_line.append(c)
                else:
                    r_temp.append(curr_r_line)
                    curr_r_line = [c]
                    curr_r_top = c['top']
            if curr_r_line: r_temp.append(curr_r_line)
            
            r_left_chars = []
            r_right_chars = []
            
            for line in r_temp:
                line.sort(key=lambda c: c['x0'])
                words = []
                curr_word = []
                for c in line:
                    if not curr_word:
                        curr_word.append(c)
                    elif c['x0'] - curr_word[-1]['x1'] < 5.0:
                        curr_word.append(c)
                    else:
                        words.append(curr_word)
                        curr_word = [c]
                if curr_word: words.append(curr_word)
                for word in words:
                    word_mid = (word[0]['x0'] + word[-1]['x1']) / 2
                    if word_mid < gutter_mid:
                        r_left_chars.extend(word)
                    else:
                        r_right_chars.extend(word)
            
            left_lines = _group_chars_into_lines_single(r_left_chars, tolerance, column=f"Row {row_idx+1} - Left")
            right_lines = _group_chars_into_lines_single(r_right_chars, tolerance, column=f"Row {row_idx+1} - Right")
            
            final_lines.extend(left_lines)
            final_lines.extend(right_lines)
            
        return final_lines
    else:
        return _group_chars_into_lines_single(chars, tolerance)

def split_text_recursively(text: str, max_chars: int, overlap_chars: int) -> List[str]:
    """
    Splits long section texts recursively at sentence, newline, or word boundaries if they exceed max_chars.
    """
    if len(text) <= max_chars:
        return [text]
        
    # Split by sentence endings first
    sentences = re.split(r'(?<=[.!?])\s+', text)
    
    # Fallback to newline splitting if text lacks sentence punctuation
    if len(sentences) <= 1:
        sentences = [line.strip() for line in text.split('\n') if line.strip()]
        
    # Fallback to word splitting if still a single block
    if len(sentences) <= 1:
        words = text.split(' ')
        chunks = []
        current = ""
        for word in words:
            if not current:
                current = word
            elif len(current) + len(word) + 1 <= max_chars:
                current += " " + word
            else:
                chunks.append(current)
                current = current[-overlap_chars:] + " " + word if len(current) > overlap_chars else word
        if current:
            chunks.append(current)
        return chunks
        
    chunks = []
    current = ""
    
    for sent in sentences:
        if not current:
            current = sent
        elif len(current) + len(sent) + 1 <= max_chars:
            current = current + " " + sent
        else:
            chunks.append(current)
            # Carry forward overlap
            current = current[-overlap_chars:] + " " + sent if len(current) > overlap_chars else sent
            
    if current:
        chunks.append(current)
        
    return chunks

import difflib

def _is_numeric_cell(cell: Any) -> bool:
    text = str(cell or "").strip()
    if not text:
        return False
    cleaned = re.sub(r'^[^\d\(]+', '', text)
    cleaned = re.sub(r'[^\d\)]+$', '', cleaned)
    cleaned = cleaned.replace(',', '').strip('()')
    if not cleaned:
        return False
    try:
        float(cleaned)
        return True
    except ValueError:
        return False

def _extract_headers(cells: List[List[Any]]) -> List[List[Any]]:
    if not cells:
        return []
    headers = []
    for row in cells:
        has_numeric = any(_is_numeric_cell(c) for c in row)
        if has_numeric and len(headers) > 0:
            break
        headers.append(row)
        if has_numeric:
            break
    if len(headers) == len(cells):
        return [cells[0]]
    return headers

def _is_empty_col(cells: List[List[Any]], col_idx: int) -> bool:
    for row in cells:
        if col_idx < len(row) and str(row[col_idx] or "").strip():
            return False
    return True

def _get_empty_cols(cells: List[List[Any]]) -> set:
    if not cells:
        return set()
    num_cols = max(len(row) for row in cells)
    empty = set()
    for i in range(num_cols):
        if _is_empty_col(cells, i):
            empty.add(i)
    return empty

def _columns_compatible(col_count1: int, empty_cols1: set, col_count2: int, empty_cols2: set) -> bool:
    if col_count1 == col_count2:
        return True
    if col_count1 == col_count2 + 1 and empty_cols1:
        return True
    if col_count2 == col_count1 + 1 and empty_cols2:
        return True
    return False

def _fuzzy_match_rows(row1: List[Any], row2: List[Any]) -> bool:
    s1 = " | ".join(str(c or "").strip().lower() for c in row1)
    s2 = " | ".join(str(c or "").strip().lower() for c in row2)
    if not s1 or not s2:
        return False
    return difflib.SequenceMatcher(None, s1, s2).ratio() > 0.85

def _get_repeating_headers_footers(pdf: "fitz.Document", margin_top: float = 0.20, margin_bottom: float = 0.80, threshold_pct: float = 0.40) -> set:
    total_pages = len(pdf)
    if total_pages == 0:
        return set()
        
    occurrence_threshold = max(2, int(total_pages * threshold_pct))
    from collections import defaultdict
    margin_text_pages = defaultdict(set)
    
    for page_idx in range(total_pages):
        page = pdf[page_idx]
        height = page.rect.height
        if height == 0: continue
        
        blocks = page.get_text("blocks")
        for b in blocks:
            if b[6] != 0: continue
            text = b[4].strip()
            if not text or len(text) < 3: continue
            
            y0, y1 = b[1], b[3]
            in_margin = (y1 < height * margin_top) or (y0 > height * margin_bottom)
            if in_margin:
                margin_text_pages[text].add(page_idx)
                
    repeating = set()
    for text, pages in margin_text_pages.items():
        if len(pages) >= occurrence_threshold:
            repeating.add(text)
    return repeating

def detect_and_mark_boilerplate(ocr_results: Dict[int, Any], doc) -> int:
    """
    Section 4: Strip repeated headers and footers on OCR pages.
    A line is boilerplate if a fuzzy match (difflib ratio 0.8 or higher after removing
    digits and punctuation) appears on at least 50% of OCR pages (minimum 3 pages)
    inside the top 15% or bottom 12% of the page height.
    Marks matching lines with line["is_boilerplate"] = True.
    Returns total count of boilerplate lines marked.
    """
    n_ocr_pages = len(ocr_results)
    if n_ocr_pages < 3:
        return 0

    threshold_pages = max(3, math.ceil(0.50 * n_ocr_pages))

    candidates = []
    for p_num, p_res in ocr_results.items():
        if doc and p_num - 1 < len(doc):
            h = doc[p_num - 1].rect.height
        else:
            h = 842.0

        top_limit = 0.15 * h
        bottom_limit = 0.88 * h

        for l_idx, line in enumerate(p_res):
            bbox = line.get("bbox", [0, 0, 0, 0])
            is_top = (bbox[1] <= top_limit or bbox[3] <= top_limit)
            is_bottom = (bbox[1] >= bottom_limit or bbox[3] >= bottom_limit)
            if is_top or is_bottom:
                cleaned = re.sub(r'[\d\W_]+', '', line.get("text", "")).lower()
                if len(cleaned) >= 4:
                    candidates.append((p_num, l_idx, cleaned, line))

    groups = []
    for p_num, l_idx, cleaned, line in candidates:
        matched_group = None
        for g in groups:
            if difflib.SequenceMatcher(None, g["rep_clean"], cleaned).ratio() >= 0.80:
                matched_group = g
                break
        if matched_group:
            matched_group["pages"].add(p_num)
            matched_group["items"].append(line)
        else:
            groups.append({
                "rep_clean": cleaned,
                "pages": {p_num},
                "items": [line]
            })

    total_marked = 0
    for g in groups:
        if len(g["pages"]) >= threshold_pages:
            for line in g["items"]:
                line["is_boilerplate"] = True
                total_marked += 1

    # Explicit watermark check (e.g. "Scanned by CamScanner")
    for p_num, p_res in ocr_results.items():
        for line in p_res:
            txt_lower = line.get("text", "").lower()
            if "camscanner" in txt_lower or "scanned by camscanner" in txt_lower:
                if not line.get("is_boilerplate"):
                    line["is_boilerplate"] = True
                    total_marked += 1

    logger.info("Boilerplate stripping: detected %d repeating header/footer lines across %d pages", total_marked, n_ocr_pages)
    return total_marked


def chunk_pdf(
    file_path: str,
    max_chars: int = 1200,
    overlap_chars: int = 200,
    force_ocr: bool = False,
    psm: Optional[int] = None,
    apply_preprocessing: bool = True,
    apply_rerecog: bool = True,
    ocr_progress_callback: Optional[Any] = None
) -> List[Dict[str, Any]]:
    """
    Parses a PDF using PyMuPDF (fitz) text block extraction.
    Replaces the legacy pdfplumber layout engine with robust, C++ based parsing.
    """
    filename = os.path.basename(file_path)
    chunks = []
    
    if not fitz:
        logger.warning(f"PyMuPDF (fitz) is not available. Cannot parse PDF {filename}.")
        return []

    pdf = None
    plumber_pdf = None
    try:
        file_bytes = None
        try:
            with open(file_path, "rb") as f:
                file_bytes = f.read()
        except Exception:
            pass

        pdf = fitz.open(file_path)
        plumber_pdf = None

        repeating_margin_blocks = _get_repeating_headers_footers(pdf)
        
        # Step A: Pre-classify all pages using classify_page (pure, deterministic)
        page_decisions = {}
        pages_to_ocr = []
        effective_dpis = {}
        for page_idx in range(len(pdf)):
            p = pdf[page_idx]
            if force_ocr:
                cov, eff_dpi = get_page_image_stats(p)
                dec = {
                    "method": "ocr",
                    "reason": "force_ocr=True requested",
                    "chars": len(p.get_text().strip()),
                    "image_coverage": cov,
                    "effective_dpi": eff_dpi
                }
            else:
                dec = classify_page(p)
            page_decisions[page_idx] = dec
            if dec["method"] == "ocr":
                pages_to_ocr.append(page_idx)
                effective_dpis[page_idx] = dec.get("effective_dpi")
        p = None

        total_pages = len(pdf)

        # Step B: Reject documents needing > OCR_MAX_PAGES (default 60)
        if len(pages_to_ocr) > OCR_MAX_PAGES:
            msg = (
                f"Document requires {len(pages_to_ocr)} OCR pages, exceeding the maximum limit of {OCR_MAX_PAGES} pages "
                f"(0 of {total_pages} pages processed). Please split the file into smaller sections."
            )
            raise IncompleteExtractionError(
                msg,
                reason=msg,
                pages_processed=0,
                pages_total=total_pages,
                failed_pages=[],
            )

        # Step C: Dispatch parallel OCR via ThreadPoolExecutor
        ocr_results = {}
        if pages_to_ocr:
            try:
                ocr_results = ocr_document(
                    doc=pdf,
                    pages_to_ocr=pages_to_ocr,
                    file_bytes=file_bytes,
                    effective_dpis=effective_dpis,
                    psm=psm,
                    apply_preprocessing=apply_preprocessing,
                    apply_rerecog=apply_rerecog,
                    progress_callback=ocr_progress_callback
                )
            except Exception as e:
                logger.warning("Parallel ocr_document failed: %s", e)
                msg = f"OCR extraction failed (0 of {total_pages} pages processed): {e}"
                raise IncompleteExtractionError(
                    msg,
                    reason=msg,
                    pages_processed=0,
                    pages_total=total_pages,
                    failed_pages=[idx + 1 for idx in pages_to_ocr],
                ) from e

        if pdfplumber and any(dec.get("method") == "native" for dec in page_decisions.values()):
            plumber_pdf = pdfplumber.open(file_path)

        # Step D: Detect and mark boilerplate headers/footers across OCR pages (Section 4)
        detect_and_mark_boilerplate(ocr_results, pdf)

        # Update per-page quality metrics excluding boilerplate lines
        for p_num, p_res in ocr_results.items():
            non_b_lines = [l for l in p_res if not l.get("is_boilerplate")]
            all_w = [w for l in non_b_lines for w in l.get("words", [])]
            num_w = [w for w in all_w if re.search(r'\d', w.get("text", ""))]
            m_conf = round(sum(w["conf"] for w in all_w) / len(all_w), 2) if all_w else 0.0
            low_num = sum(1 for w in num_w if w.get("conf", 100.0) < 80.0)
            num_ratio = round(low_num / len(num_w), 4) if num_w else 0.0
            b_count = sum(1 for l in p_res if l.get("is_boilerplate"))

            p_res.quality["mean_confidence"] = m_conf
            p_res.quality["numeric_low_confidence_ratio"] = num_ratio
            p_res.quality["boilerplate_lines_removed"] = b_count

        def _emit_ocr_chunks(lines, p_num, cur_section, max_c, ov_c):
            emitted = []
            curr_lines = []
            curr_chars = 0

            def _build_chunk(line_list):
                readable_lines = [x for x in line_list if not x.get("is_unreadable")]
                unreadable_lines = [x for x in line_list if x.get("is_unreadable")]
                embed_lines = [x for x in readable_lines if not x.get("is_boilerplate")]

                c_display_text = "\n".join(x["text"] for x in readable_lines)
                c_embed_text = "\n".join(x["text"] for x in embed_lines)

                if readable_lines:
                    c_bbox = merge_bboxes([x["bbox"] for x in readable_lines])
                    c_conf = round(sum(x["confidence"] for x in readable_lines) / len(readable_lines), 2)
                else:
                    c_bbox = merge_bboxes([x["bbox"] for x in line_list])
                    c_conf = 0.0

                c_corr = sum(x.get("corrections", 0) for x in line_list)
                c_cols = any(x.get("has_columns", False) for x in readable_lines)
                c_row_verified = any(x.get("ocr_row_verified", False) for x in readable_lines)
                c_num_risk = any(
                    x.get("ocr_number_risk", False) or any(
                        w.get("conf", 100.0) < 80.0
                        for w in x.get("words", [])
                        if re.search(r'\d', w.get("text", ""))
                    )
                    for x in readable_lines
                )
                c_id_risk = any(x.get("identifier_risk", False) for x in line_list)
                c_unreadable_ratio = round(len(unreadable_lines) / max(1, len(line_list)), 4)
                c_unreadable_text = "\n".join(x.get("text", "") for x in unreadable_lines)
                c_unreadable_bboxes = [x.get("bbox", []) for x in unreadable_lines]

                gid = str(uuid.uuid4())
                return {
                    'chunk_id': str(uuid.uuid4()),
                    'group_id': gid,
                    'text': f"[Document: {filename} | Section: {cur_section} | Page: {p_num}]\n\n{c_display_text}",
                    'embed_text': c_embed_text,
                    'source_file': filename,
                    'section': cur_section,
                    'page': p_num,
                    'bbox': c_bbox,
                    'extraction_method': 'ocr',
                    'ocr_confidence': c_conf,
                    'ocr_number_risk': c_num_risk,
                    'ocr_corrections': c_corr,
                    'ocr_row_verified': c_row_verified,
                    'has_columns': c_cols,
                    'unreadable_text': c_unreadable_text,
                    'unreadable_bboxes': c_unreadable_bboxes,
                    'ocr_unreadable_ratio': c_unreadable_ratio,
                    'ocr_identifier_risk': c_id_risk,
                }

            for l in lines:
                ltxt = l.get("text", "").strip()
                if not ltxt:
                    continue
                llen = len(ltxt) + 1
                if curr_lines and (curr_chars + llen > max_c):
                    built = _build_chunk(curr_lines)
                    if (built["embed_text"] or "").strip() or (built["text"] or "").split("]\n\n", 1)[-1].strip():
                        emitted.append(built)
                    ov_lines = []
                    ov_len = 0
                    for prev in reversed(curr_lines):
                        plen = len(prev.get("text", "")) + 1
                        if ov_len + plen <= ov_c:
                            ov_lines.insert(0, prev)
                            ov_len += plen
                        else:
                            break
                    curr_lines = ov_lines + [l]
                    curr_chars = sum(len(x.get("text", "")) + 1 for x in curr_lines)
                else:
                    curr_lines.append(l)
                    curr_chars += llen

            if curr_lines:
                built = _build_chunk(curr_lines)
                if (built["embed_text"] or "").strip() or (built["text"] or "").split("]\n\n", 1)[-1].strip():
                    emitted.append(built)
            return emitted

        def _has_unreadable_page_content(pg, unreadable_lines_list: List[Dict[str, Any]]) -> bool:
            """Distinguish a blank/signature-only scan from a truly unreadable page with visual content."""
            if len(unreadable_lines_list) >= 3 or sum(len(l.get("words", [])) for l in unreadable_lines_list) >= 6:
                return True
            try:
                import numpy as np
                pix = pg.get_pixmap(dpi=100, colorspace=fitz.csGRAY, alpha=False)
                if pix.width <= 0 or pix.height <= 0:
                    return False
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape((pix.height, pix.width))
                bg = float(np.percentile(arr, 90))
                thresh = max(120.0, min(225.0, bg - 25.0))
                mask = arr < thresh
                ink_pct = float(mask.mean()) * 100.0
                active_rows = np.where(mask.mean(axis=1) > 0.004)[0]
                row_count = int(len(active_rows))
                span_pct = float((active_rows[-1] - active_rows[0]) / max(1, pix.height)) * 100.0 if row_count > 1 else 0.0
                bands = 0
                if row_count > 0:
                    bands = 1
                    for r_idx in range(1, row_count):
                        if active_rows[r_idx] - active_rows[r_idx - 1] > 5:
                            bands += 1
                if ink_pct >= 2.5:
                    return True
                if bands >= 3 and span_pct >= 12.0 and ink_pct >= 0.8:
                    return True
                return False
            except Exception:
                return bool(unreadable_lines_list)

        scanned_pages_count = 0
        failed_ocr_pages_count = 0
        failed_ocr_pages: List[int] = []
        all_ocr_confs = []
        doc_warnings = []
        
        try:
            current_section = "Document Body"
            table_idx = 0
            
            # --- Added state tracking for multi-page tables ---
            last_table_headers = None
            last_table_bottom_y = None
            last_table_page_num = None
            last_table_col_count = None
            last_table_empty_cols = set()
            last_page_text_below_table = False
            
            for page_idx in range(len(pdf)):
                page = pdf[page_idx]
                page_num = page_idx + 1
                plumber_page = plumber_pdf.pages[page_idx] if plumber_pdf and page_idx < len(plumber_pdf.pages) else None
                dec = page_decisions[page_idx]
                method = dec["method"]

                # Blank page check (Section A)
                if method == "blank":
                    logger.info("Page %d is blank (chars=%d, coverage=%.3f). Skipping.", page_num, dec["chars"], dec["image_coverage"])
                    continue

                # OCR page handling (Section A & C)
                if method == "ocr":
                    scanned_pages_count += 1
                    logger.info("Page %d is an OCR page (%s). Skipping table extraction and using line-level OCR chunking.", page_num, dec["reason"])
                    had_ocr_cache_entry = page_num in ocr_results
                    page_res = ocr_results.get(page_num)
                    if not had_ocr_cache_entry or page_res is None:
                        try:
                            page_res = ocr_page(page, file_bytes=file_bytes, effective_dpi=dec.get("effective_dpi"))
                        except Exception as e:
                            logger.warning("OCR failed on page %d: %s", page_num, e)
                            page_res = None

                    if page_res is None or "error" in (getattr(page_res, "quality", None) or {}):
                        failed_ocr_pages_count += 1
                        failed_ocr_pages.append(page_num)
                        continue

                    readable_lines = [l for l in page_res if not l.get("is_unreadable") and (l.get("text") or "").strip()]
                    unreadable_lines = [l for l in page_res if l.get("is_unreadable") and (l.get("text") or "").strip()]
                    unreadable_share = (len(unreadable_lines) / len(page_res)) if len(page_res) > 0 else 0.0

                    if len(page_res) >= 5 and unreadable_share >= 0.80:
                        logger.warning(
                            "Page %d is overwhelmingly unreadable (%d/%d lines unreadable, %.0f%%); marking page failed.",
                            page_num, len(unreadable_lines), len(page_res), unreadable_share * 100.0,
                        )
                        failed_ocr_pages_count += 1
                        failed_ocr_pages.append(page_num)
                        continue

                    if not readable_lines:
                        if _has_unreadable_page_content(page, unreadable_lines):
                            logger.warning(
                                "Page %d contains unreadable visual content (0 readable lines, unreadable_lines=%d); marking page failed.",
                                page_num, len(unreadable_lines),
                            )
                            failed_ocr_pages_count += 1
                            failed_ocr_pages.append(page_num)
                        else:
                            logger.info("Page %d yielded no readable text (blank or signature-only scan); skipping cleanly.", page_num)
                        continue

                    q = getattr(page_res, "quality", {})
                    if q:
                        page_conf = q.get("mean_confidence", 0.0)
                        num_low_ratio = q.get("numeric_low_confidence_ratio", 0.0)
                        all_ocr_confs.append(page_conf)
                        if num_low_ratio > 0.10 or page_conf < 70.0:
                            doc_warnings.append(
                                f"Page {page_num}: low OCR quality (mean confidence: {page_conf:.1f}%, "
                                f"numeric low-confidence ratio: {num_low_ratio*100.0:.1f}%). Numbers should be manually verified."
                            )

                    ocr_chunks = _emit_ocr_chunks(page_res, page_num, current_section, max_chars, overlap_chars)
                    chunks.extend(ocr_chunks)
                    continue

                # Native page handling
                page_start_chunk_count = len(chunks)

                # 1. Classify Page Layout
                profile = classify_page_layout(page, plumber_page, page_num)
                
                # Route chunk parameters based on profile
                page_max_chars = max_chars
                page_overlap_chars = overlap_chars
                if profile.column_count == 2:
                    page_max_chars = min(max_chars, 800)
                    page_overlap_chars = min(overlap_chars, 100)
                if profile.avg_font_size > 14.0:
                    page_max_chars = min(page_max_chars, 600)
                    
                # Extract blocks before tables so we can use them for continuation detection
                # Filter out dynamic repeating headers/footers here to protect continuation checks and body text
                raw_blocks = page.get_text("blocks")
                blocks = []
                page_height = page.rect.height
                for b in raw_blocks:
                    if b[6] != 0: continue
                    text = b[4].strip()
                    if not text: continue
                    
                    bbox = [b[0], b[1], b[2], b[3]]
                    in_margin = (bbox[3] < page_height * 0.20) or (bbox[1] > page_height * 0.80)
                    if in_margin and text in repeating_margin_blocks:
                        continue
                    blocks.append(b)
                    
                blocks.sort(key=lambda b: (b[1], b[0]))
                
                # 2. Extract Tables
                extracted_tables = []
                if profile.table_density > 0.1 or profile.has_table_candidate:
                    extracted_tables = extract_tables(page, plumber_page, page_num, profile.has_table_candidate)
                    for i, ext_table in enumerate(extracted_tables):
                        curr_col_count = ext_table.col_count
                        curr_empty_cols = _get_empty_cols(ext_table.cells)
                        
                        is_continuation = False
                        
                        if i == 0 and last_table_headers is not None:
                            cond1 = (page_num == last_table_page_num + 1)
                            cond2 = _columns_compatible(last_table_col_count, last_table_empty_cols, curr_col_count, curr_empty_cols)
                            cond3 = not last_page_text_below_table
                            
                            header_margin_y = page.rect.height * 0.08
                            cond4 = True
                            for b in blocks:
                                bbox = [b[0], b[1], b[2], b[3]]
                                if bbox[3] < ext_table.bbox[1] and bbox[1] > header_margin_y:
                                    cond4 = False
                                    break
                                    
                            if cond1 and cond2 and cond3 and cond4:
                                is_continuation = True

                        # Collect the prose text block immediately preceding this table
                        # (within 80pt above) to use as embedding context for the table.
                        table_preceding_context = ""
                        table_top_y = ext_table.bbox[1]
                        for b in blocks:
                            b_bottom = b[3]
                            if b_bottom <= table_top_y and b_bottom >= table_top_y - 80:
                                candidate = b[4].strip()
                                if len(candidate) > 20:  # skip tiny labels
                                    table_preceding_context = candidate
                                
                        if is_continuation:
                            if len(ext_table.cells) > 0 and _fuzzy_match_rows(ext_table.cells[0], last_table_headers[0]):
                                strip_count = min(len(last_table_headers), len(ext_table.cells))
                                ext_table.cells = ext_table.cells[strip_count:]
                                
                            ext_table.cells = last_table_headers + ext_table.cells
                            table_chunks = table_to_row_chunks(
                                table=ext_table.cells,
                                page_num=page_num,
                                filename=filename,
                                section=current_section,
                                table_bbox=ext_table.bbox,
                                table_idx=table_idx - 1,
                                max_chars=page_max_chars,
                                overlap_chars=page_overlap_chars,
                                preceding_context=table_preceding_context
                            )
                            chunks.extend(table_chunks)
                            last_table_bottom_y = ext_table.bbox[3]
                            last_table_page_num = page_num
                        else:
                            table_chunks = table_to_row_chunks(
                                table=ext_table.cells,
                                page_num=page_num,
                                filename=filename,
                                section=current_section,
                                table_bbox=ext_table.bbox,
                                table_idx=table_idx,
                                max_chars=page_max_chars,
                                overlap_chars=page_overlap_chars,
                                preceding_context=table_preceding_context
                            )
                            chunks.extend(table_chunks)
                            table_idx += 1
                            
                            last_table_headers = _extract_headers(ext_table.cells)
                            last_table_bottom_y = ext_table.bbox[3]
                            last_table_page_num = page_num
                            last_table_col_count = curr_col_count
                            last_table_empty_cols = curr_empty_cols
                            
                # 2.5 End of page gap check for next page continuation
                footer_margin_y = page.rect.height * 0.92
                last_page_text_below_table = False
                if last_table_page_num == page_num:
                    for b in blocks:
                        bbox = [b[0], b[1], b[2], b[3]]
                        if bbox[1] > last_table_bottom_y and bbox[3] < footer_margin_y:
                            last_page_text_below_table = True
                            break
                
                section_accumulator = []
                section_bboxes = []
                
                for b in blocks:
                    bbox = [b[0], b[1], b[2], b[3]]
                    
                    # Prevent double-chunking of tables
                    is_table_content = False
                    for ext_table in extracted_tables:
                        if _bboxes_overlap(bbox, ext_table.bbox, threshold=0.5):
                            is_table_content = True
                            break
                    if is_table_content:
                        continue
                        
                    text = b[4].strip()
                    if not text:
                        continue
                        
                    lines = text.split('\n')
                    is_header = False
                    
                    if len(lines) == 1 and len(text) < 80:
                        if re.match(r'^(Section\s+\d+|[0-9]+(\.[0-9]+)*\s+[A-Za-z]|Clause\s+\d+|Note\s+\d+)', text, re.IGNORECASE):
                            is_header = True
                            
                    if is_header:
                        if section_accumulator:
                            section_text = "\n\n".join(section_accumulator)
                            merged_bbox = merge_bboxes(section_bboxes) if section_bboxes else []
                            
                            if detect_enumerated_block(section_text):
                                sub_chunks = split_labeled_propositions(
                                    section_text, current_section, page_max_chars, page_overlap_chars
                                )
                            else:
                                section_text = reconstruct_signature_block(section_text)
                                sub_chunks = split_text_recursively(section_text, page_max_chars, page_overlap_chars)
                                
                            group_id = str(uuid.uuid4())
                            for chunk in sub_chunks:
                                chunks.append({
                                    'chunk_id': str(uuid.uuid4()),
                                    'group_id': group_id,
                                    'text': f"[Document: {filename} | Section: {current_section} | Page: {page_num}]\n\n{chunk}",
                                    'embed_text': chunk,
                                    'source_file': filename,
                                    'section': current_section,
                                    'page': page_num,
                                    'bbox': merged_bbox,
                                    'extraction_method': 'native',
                                    'ocr_confidence': None,
                                    'ocr_number_risk': False,
                                    'ocr_corrections': 0,
                                    'has_columns': False,
                                    'unreadable_text': '',
                                    'unreadable_bboxes': [],
                                    'ocr_unreadable_ratio': 0.0,
                                    'ocr_identifier_risk': False,
                                })
                            section_accumulator = []
                            section_bboxes = []
                            
                        current_section = text
                        
                    else:
                        section_accumulator.append(text)
                        section_bboxes.append(bbox)
                        
                if section_accumulator:
                    section_text = "\n\n".join(section_accumulator)
                    merged_bbox = merge_bboxes(section_bboxes) if section_bboxes else []
                    
                    if detect_enumerated_block(section_text):
                        sub_chunks = split_labeled_propositions(
                            section_text, current_section, page_max_chars, page_overlap_chars
                        )
                    else:
                        section_text = reconstruct_signature_block(section_text)
                        sub_chunks = split_text_recursively(section_text, page_max_chars, page_overlap_chars)
                        
                    group_id = str(uuid.uuid4())
                    for chunk in sub_chunks:
                        chunks.append({
                            'chunk_id': str(uuid.uuid4()),
                            'group_id': group_id,
                            'text': f"[Document: {filename} | Section: {current_section} | Page: {page_num}]\n\n{chunk}",
                            'embed_text': chunk,
                            'source_file': filename,
                            'section': current_section,
                            'page': page_num,
                            'bbox': merged_bbox,
                            'extraction_method': 'native',
                            'ocr_confidence': None,
                            'ocr_number_risk': False,
                            'ocr_corrections': 0,
                            'has_columns': False,
                            'unreadable_text': '',
                            'unreadable_bboxes': [],
                            'ocr_unreadable_ratio': 0.0,
                            'ocr_identifier_risk': False,
                        })

                # Fallback check (Section A):
                # If a native page yields zero chunks and has images, OCR it once.
                if len(chunks) == page_start_chunk_count and dec.get("image_coverage", 0.0) > 0.01:
                    logger.info("Page %d yielded zero native chunks and has images. Executing one-way fallback OCR.", page_num)
                    try:
                        fb_res = ocr_page(page, file_bytes=file_bytes, effective_dpi=dec.get("effective_dpi"))
                        fb_chars = sum(len(l.get("text", "")) for l in fb_res)
                        if fb_chars < 20:
                            logger.info("Page %d fallback OCR yielded %d chars (< 20). Marked empty.", page_num, fb_chars)
                        else:
                            fb_chunks = _emit_ocr_chunks(fb_res, page_num, current_section, max_chars, overlap_chars)
                            chunks.extend(fb_chunks)
                    except Exception as fb_err:
                        logger.warning("Page %d fallback OCR failed: %s", page_num, fb_err)
                        failed_ocr_pages_count += 1
                        failed_ocr_pages.append(page_num)

            # Fail cleanly on any incomplete OCR extraction rather than returning partial chunks
            if failed_ocr_pages:
                pages_processed = max(0, total_pages - len(failed_ocr_pages))
                shown = ", ".join(str(p) for p in failed_ocr_pages[:10])
                if len(failed_ocr_pages) > 10:
                    shown += f", ... (+{len(failed_ocr_pages) - 10} more)"
                page_word = "page" if len(failed_ocr_pages) == 1 else "pages"
                msg = (
                    f"Incomplete extraction: OCR failed on {page_word} {shown} "
                    f"({pages_processed} of {total_pages} pages processed)."
                )
                raise IncompleteExtractionError(
                    msg,
                    reason=msg,
                    pages_processed=pages_processed,
                    pages_total=total_pages,
                    failed_pages=failed_ocr_pages,
                )

            if not chunks:
                msg = f"Incomplete extraction: no readable text extracted (0 of {total_pages} pages processed)."
                raise IncompleteExtractionError(
                    msg,
                    reason=msg,
                    pages_processed=0,
                    pages_total=total_pages,
                    failed_pages=[],
                )

            # Document-level OCR warnings (Task 5 / Section F)
            if scanned_pages_count > 0:
                fail_pct = (failed_ocr_pages_count / scanned_pages_count) * 100.0
                if fail_pct > 60.0:
                    doc_warnings.append(
                        f"More than 60% of scanned pages ({failed_ocr_pages_count}/{scanned_pages_count}, {fail_pct:.1f}%) failed OCR extraction."
                    )
                mean_doc_conf = (sum(all_ocr_confs) / len(all_ocr_confs)) if all_ocr_confs else 0.0
                if all_ocr_confs and mean_doc_conf < 50.0:
                    doc_warnings.append(
                        f"Document mean OCR confidence is low ({mean_doc_conf:.1f}% < 50%). Extracted text may contain recognition errors."
                    )
            if doc_warnings:
                for c in chunks:
                    c['doc_warnings'] = doc_warnings
        finally:
            page = None
            plumber_page = None
    except IncompleteExtractionError:
        raise
    except Exception as e:
        logger.warning(f"PDF parsing failed on {filename}: {e}")
        raise IncompleteExtractionError(
            f"PDF parsing failed (0 pages processed): {e}",
            reason=f"PDF parsing failed: {e}",
            pages_processed=0,
            pages_total=0,
        ) from e
    finally:
        if plumber_pdf is not None:
            try:
                plumber_pdf.close()
            except Exception:
                pass
            plumber_pdf = None
        if pdf is not None:
            try:
                pdf.close()
            except Exception:
                pass
            pdf = None
        
    return chunks

def chunk_plaintext(file_path: str, max_chars: int = 1200, overlap_chars: int = 150) -> List[Dict[str, Any]]:
    """
    Alternative chunker for plain text files (.txt). Detects section headers using regex patterns.
    """
    filename = os.path.basename(file_path)
    chunks = []

    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
    except FileNotFoundError:
        logger.warning(f"chunk_plaintext: file not found — {file_path}")
        return []
    except Exception as e:
        logger.warning(f"chunk_plaintext: failed to open {file_path}: {e}")
        return []
        
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', content) if p.strip()]
    
    current_section = "Header"
    section_start_block = 1
    section_accumulator = []
    
    for idx, para in enumerate(paragraphs):
        lines = para.split('\n')
        is_header = False
        if len(lines) == 1 and len(para) < 100:
            if re.match(r'^(Section\s+\d+|[0-9]+(\.[0-9]+)*\s+[A-Za-z]|Clause\s+\d+|Note\s+\d+)', para, re.IGNORECASE):
                is_header = True
                
        if is_header:
            if section_accumulator:
                section_text = "\n\n".join(section_accumulator)
                sub_chunks = split_text_recursively(section_text, max_chars, overlap_chars)
                group_id = str(uuid.uuid4())
                for chunk in sub_chunks:
                    chunks.append({
                        'chunk_id': str(uuid.uuid4()),
                        'group_id': group_id,
                        'text': f"[Document: {filename} | Section: {current_section} | Block: {section_start_block}]\n\n{chunk}",
                        'embed_text': chunk,
                        'source_file': filename,
                        'section': current_section,
                        'page': section_start_block,
                        'bbox': [],
                        'extraction_method': 'native',
                        'ocr_confidence': None,
                        'ocr_number_risk': False,
                        'ocr_corrections': 0,
                        'has_columns': False,
                        'unreadable_text': '',
                        'unreadable_bboxes': [],
                        'ocr_unreadable_ratio': 0.0,
                        'ocr_identifier_risk': False,
                    })
                section_accumulator = []
            current_section = para
            section_start_block = idx + 1
        else:
            section_accumulator.append(para)
            
    if section_accumulator:
        section_text = "\n\n".join(section_accumulator)
        sub_chunks = split_text_recursively(section_text, max_chars, overlap_chars)
        group_id = str(uuid.uuid4())
        for chunk in sub_chunks:
            chunks.append({
                'chunk_id': str(uuid.uuid4()),
                'group_id': group_id,
                'text': f"[Document: {filename} | Section: {current_section} | Block: {section_start_block}]\n\n{chunk}",
                'embed_text': chunk,
                'source_file': filename,
                'section': current_section,
                'page': section_start_block,
                'bbox': [],
                'extraction_method': 'native',
                'ocr_confidence': None,
                'ocr_number_risk': False,
                'ocr_corrections': 0,
                'has_columns': False,
                'unreadable_text': '',
                'unreadable_bboxes': [],
                'ocr_unreadable_ratio': 0.0,
                'ocr_identifier_risk': False,
            })
            
    return chunks

def chunk_document(file_path: str, max_chars: int = 1200, overlap_chars: int = 200, force_ocr: bool = False, ocr_progress_callback: Optional[Any] = None) -> List[Dict[str, Any]]:
    """
    Routing chunker that automatically picks PDF layout chunking or plaintext chunking based on extension.
    Attaches document-level metadata (doc_id, doc_name, entity_name, fiscal_year, report_type, page_count, upload_timestamp)
    to every chunk dictionary.
    """
    meta = extract_document_metadata(file_path)
    
    if file_path.lower().endswith('.pdf'):
        raw_chunks = chunk_pdf(file_path, max_chars, overlap_chars, force_ocr=force_ocr, ocr_progress_callback=ocr_progress_callback)
    else:
        raw_chunks = chunk_plaintext(file_path, max_chars, overlap_chars)

    if not raw_chunks:
        total_p = meta.get("page_count", 0) or 0
        msg = f"Incomplete extraction: no readable text extracted from '{meta.get('doc_name', os.path.basename(file_path))}' (0 of {total_p} pages processed)."
        raise IncompleteExtractionError(
            msg,
            reason=msg,
            pages_processed=0,
            pages_total=total_p,
            failed_pages=[],
        )
        
    for chunk in raw_chunks:
        chunk['doc_id'] = meta['doc_id']
        chunk['doc_name'] = meta['doc_name']
        chunk['entity_name'] = meta['entity_name']
        chunk['fiscal_year'] = meta['fiscal_year']
        chunk['report_type'] = meta['report_type']
        chunk['page_count'] = meta['page_count']
        chunk['upload_timestamp'] = meta['upload_timestamp']
        
    # --- Generate Document Card ---
    # --- Generate Document Card ---
    # Combine first 2 and last 4 pages to extract metadata using real page numbers
    all_pages = sorted(list(set(c.get('page', 1) for c in raw_chunks)))
    if len(all_pages) > 6:
        selected_pages = all_pages[:2] + all_pages[-4:]
    else:
        selected_pages = all_pages
        
    page_texts = {}
    for c in raw_chunks:
        p = c.get('page', 1)
        if p in selected_pages:
            page_texts[p] = page_texts.get(p, "") + c['text'] + "\n"
            
    first_pages_text = ""
    chars_per_page = {}
    for p in sorted(selected_pages):
        text_for_page = page_texts[p]
        chars_per_page[p] = len(text_for_page)
        first_pages_text += text_for_page
    
    import hashlib
    import json
    import time
    
    # Cache the card per document hash and page selection to skip Gemini on re-ingestion
    cache_key_string = first_pages_text + "_page_selection_first2_last4_v2"
    text_hash = hashlib.sha256(cache_key_string.encode('utf-8')).hexdigest()
    cache_dir = os.path.join(os.path.dirname(__file__), "..", ".cache")
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, "doc_cards.json")
    
    cache_data = {}
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r") as f:
                cache_data = json.load(f)
        except Exception:
            pass

    if text_hash in cache_data:
        doc_card_text = cache_data[text_hash]
    else:
        # Request firm-to-partner mapping in JSON with specific field instructions
        prompt_text = first_pages_text # Removed length cap completely
        
        print(f"Sending {len(prompt_text)} characters to Gemini for document card generation.")
        prompt = f"""Extract the following details from this audit report and return ONLY a valid JSON object.
Do not wrap in markdown blocks, just raw JSON.
Include: company_name, report_date, place, and a list "auditors" where each object has: firm, city, signing_partner, firm_registration_number.
report_date is the date the auditors signed the report (not the financial year end). place is the city where it was signed. Fill signing_partner and firm_registration_number for each firm from the signature block.
Text: {prompt_text}"""
        
        client = None
        try:
            from google import genai
            client = genai.Client()
        except Exception as e:
            print(f"Gemini client initialization failed: {e}")
        
        doc_card_text = "{}"
        if client:
            # Wrap API calls in try/except with retries and backoff for free-tier rate limits
            for attempt in range(5):
                try:
                    response = client.models.generate_content(
                        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                        contents=prompt,
                        config=genai.types.GenerateContentConfig(temperature=0.0)
                    )
                    doc_card_text = response.text.strip()
                    # Remove markdown formatting if the model still includes it
                    if doc_card_text.startswith("```json"):
                        doc_card_text = doc_card_text[7:-3].strip()
                    break
                except Exception as e:
                    if attempt < 4:
                        time.sleep(2 ** attempt)
                    else:
                        print(f"Document card generation failed: {e}")
        
        # Save to cache
        cache_data[text_hash] = doc_card_text
        with open(cache_file, "w") as f:
            json.dump(cache_data, f)
            
    # Print the final card JSON once during ingestion for review
    print(f"--- Document Card JSON (Pre-Fallback) ---\n{doc_card_text}\n--------------------------")
    
    # 4. Regex Fallback
    try:
        data = json.loads(doc_card_text)
        
        import re
        import fitz
        full_text = "\n".join([c['text'] for c in sorted(raw_chunks, key=lambda x: x.get('page', 1))])
        
        try:
            with fitz.open(file_path) as doc:
                raw_text = "\n".join([page.get_text() for page in doc])
        except Exception:
            raw_text = ""
        
        date_matches = re.findall(r'Date\s*:\s*([A-Za-z0-9\s,-]{8,20})', full_text)
        place_matches = re.findall(r'Place\s*:\s*([A-Za-z\s]+)', full_text, re.IGNORECASE)

        if not data.get("report_date") and date_matches:
            data["report_date"] = date_matches[0].strip()
        if not data.get("place") and place_matches:
            data["place"] = place_matches[0].strip()
            
        # Split text into signature blocks for each firm
        blocks = re.split(r'\bFor\s+', full_text) + re.split(r'\bFor\s+', raw_text)
        
        for auditor in data.get("auditors", []):
            firm_name = auditor.get("firm", "")
            if not firm_name: continue
            
            frn_match = None
            udin_match = None
            mno_match = None
            partner_match = None

            for block in blocks:
                norm_firm = re.sub(r'\W+', '', firm_name).lower()
                norm_block = re.sub(r'\W+', '', block[:200]).lower()
                if norm_firm and norm_firm in norm_block:
                    frns = re.findall(r'(?<!\d)(\d{6}[A-Z](?:/[A-Z]?\d+)?)(?!\w)', block)
                    udins = re.findall(r'(25\d{6,}[A-Z0-9]+)', block)
                    mnos = re.findall(r'(?:M\.?\s*No\.?|Membership No\.?)\s*[:\-]?\s*(\d{5,6})', block, re.IGNORECASE)
                    
                    if len(frns) > 1 or len(udins) > 1 or len(mnos) > 1:
                        continue # Skip mangled blocks that combined multiple firms
                        
                    if not frn_match and frns:
                        frn_match = frns[0]
                    if not udin_match and udins:
                        udin_match = udins[0]
                    if not mno_match and mnos:
                        mno_match = mnos[0]
                    if not partner_match:
                        m = re.search(r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\s*(?:\||\n|,)?\s*(?:Partner|M\.?\s*No)', block)
                        if m: partner_match = m.group(1).replace('\n', ' ').strip()
                        
            if frn_match:
                auditor["firm_registration_number"] = frn_match
            if partner_match:
                auditor["signing_partner"] = partner_match
            if udin_match:
                auditor["udin"] = udin_match
            if mno_match:
                auditor["membership_number"] = mno_match
                
        doc_card_text = json.dumps(data, indent=2)
        print(f"--- Document Card JSON (Post-Fallback) ---\n{doc_card_text}\n--------------------------")
        
        # Print warnings for any null fields
        for key, val in data.items():
            if val is None and key != "auditors":
                print(f"WARNING: Field '{key}' is null in document card.")
        for i, auditor in enumerate(data.get("auditors", [])):
            for key, val in auditor.items():
                if val is None:
                    print(f"WARNING: Field 'auditors[{i}].{key}' is null in document card.")
    except Exception as e:
        print(f"Failed to parse document card JSON for null check & fallback: {e}")

    card_chunk = {
        'text': f"--- DOCUMENT CARD ---\n{doc_card_text}",
        'embed_text': f"Document Card for {meta['entity_name']}:\n{doc_card_text}",
        'source_file': file_path,
        'doc_id': meta['doc_id'],
        'doc_name': meta['doc_name'],
        'entity_name': meta['entity_name'],
        'fiscal_year': meta['fiscal_year'],
        'report_type': meta['report_type'],
        'page_count': meta['page_count'],
        'upload_timestamp': meta['upload_timestamp'],
        'page': 1,
        'source_type': 'document_card',
        'chunk_id': 'doc-card-' + meta['doc_id'],
        'extraction_method': 'native',
        'ocr_confidence': None,
        'ocr_number_risk': False,
        'ocr_corrections': 0,
        'has_columns': False,
        'unreadable_text': '',
        'unreadable_bboxes': [],
        'ocr_unreadable_ratio': 0.0,
        'ocr_identifier_risk': False,
    }
    if raw_chunks and 'doc_warnings' in raw_chunks[0]:
        card_chunk['doc_warnings'] = raw_chunks[0]['doc_warnings']
    raw_chunks.insert(0, card_chunk)
    # ------------------------------

    # --- Vision Fallback Hook ---
    try:
        from core.vision_fallback import process_vision_fallback_for_document
        raw_chunks = process_vision_fallback_for_document(file_path, raw_chunks, meta)
    except Exception as e:
        logger.warning(f"Vision fallback hook failed during ingestion: {e}")
    # ----------------------------

    return raw_chunks



# =============================================================================
# STRATEGY 3 — POST-INGESTION CHUNK QUALITY VALIDATION
# Call validate_chunk_quality(chunks) after chunk_document() to verify that:
#   (a) table_row chunks exist with entity/clause content (CARO table check)
#   (b) enumerated prose chunks carry their paragraph labels (Para 2 vs Para 3 check)
# Run standalone: python -m core.chunker <path_to_pdf>
# =============================================================================

def validate_chunk_quality(chunks: List[Dict[str, Any]]) -> None:
    """
    Post-ingestion diagnostic. Keyword-matches chunks against two known failure
    queries and prints top-5 results per query with source_type, page, and text preview.
    """
    test_queries = [
        {
            'name': 'CARO 2020 Table Coverage',
            'keywords': ['caro', 'clause', 'qualification', 'adverse', 'joint venture', 'subsidiary'],
            'want_type': 'table_row',
        },
        {
            'name': 'Para 2 vs Para 3 Label Distinction',
            'keywords': ['para 2', 'para 3', 'other statutory auditors', 'unaudited',
                         'management certified', 'not audited'],
            'want_type': None,
        },
    ]

    sep = '=' * 70
    print(f'\n{sep}')
    print('CHUNK QUALITY VALIDATION REPORT')
    print(sep)

    by_type: Dict[str, int] = {}
    for c in chunks:
        t = c.get('source_type', 'prose')
        by_type[t] = by_type.get(t, 0) + 1

    print(f'\nTotal chunks: {len(chunks)}')
    for t, count in sorted(by_type.items()):
        print(f'  {t:20s}: {count}')

    for q in test_queries:
        print(f"\n--- Query: '{q['name']}' ---")
        kws = [k.lower() for k in q['keywords']]

        scored = []
        for chunk in chunks:
            text = (chunk.get('embed_text') or chunk.get('text') or '').lower()
            score = sum(1 for kw in kws if kw in text)
            if score > 0:
                scored.append((chunk, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        top5 = scored[:5]

        if not top5:
            print('  FAIL — No matching chunks found.')
            continue

        want = q.get('want_type')
        has_target = any(c.get('source_type') == want for c, _ in top5) if want else True
        status = 'PASS' if has_target else 'WARN — target source_type not in top 5'
        print(f'  {status} | {len(scored)} total matches | top 5:')
        for rank, (chunk, score) in enumerate(top5, 1):
            src = chunk.get('source_type', 'prose')
            page = chunk.get('page', '?')
            section = (chunk.get('section') or '')[:55]
            preview = (chunk.get('embed_text') or '')[:160].replace('\n', ' ')
            print(f'  [{rank}] kw={score} | type={src} | page={page}')
            print(f'       section : {section}')
            print(f'       preview : {preview}...')
    print(f'\n{sep}\n')


if __name__ == '__main__':
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else 'sample_docs/test.pdf'
    print(f'Chunking: {path}')
    result = chunk_document(path)
    print(f'Generated {len(result)} chunks.')
    validate_chunk_quality(result)
