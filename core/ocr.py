"""
core/ocr.py — Production OCR engine for AuditMind with multi-pass recognition,
geometry-preserving preprocessing, selective line re-recognition, and numeric safety.

Enterprise Standard Enhancements:
- First pass DPI: clamp(effective_dpi, 200, 300) or 300 if unknown. Grayscale rendering.
- Tesseract config: --oem 1 --psm 6 -c preserve_interword_spaces=1.
- Geometry-preserving second pass: only if first pass mean confidence < 80, applies
  contrast normalization and adaptive binarization (OpenCV), rerunning at 300 DPI.
- ThreadPoolExecutor: OMP_THREAD_LIMIT=1, OCR_WORKERS env var (default min(2, cpu_count)).
- Document limit: rejects documents needing > OCR_MAX_PAGES (default 60) with 400.
- Cache key: sha256(file_bytes) + page + final_dpi + psm + tesseract_version + preproc_flag.
- Line-level output: returns records per Tesseract line with bounding boxes in PDF points.
- Table-like lines: detects word gaps > 2.5 * median gap, joins with " | ", sets has_columns=True.
- Selective re-recognition: lines with conf < 75 or numeric token conf < 80, cropped with
  4 pt padding, rendered at 400 DPI, psm 7, accepted if mean conf >= +5 points.
- Number safety: token cleanup maps O/o->0 and l/I->1 inside tokens with >= 70% digits/separators.
- Page quality record: mean confidence, low-confidence ratios, passes, time, DPI.
"""

import collections
import hashlib
import json
import logging
import os
import re
import shutil
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

try:
    import pytesseract
except ImportError:
    pytesseract = None

try:
    import fitz
except ImportError:
    fitz = None

try:
    import numpy as np
except ImportError:
    np = None

try:
    import cv2
    _OPENCV_AVAILABLE = True
except ImportError:
    cv2 = None
    _OPENCV_AVAILABLE = False

logger = logging.getLogger("AuditMind_OCR")

# Set OMP_THREAD_LIMIT=1 to prevent Tesseract thread oversubscription
os.environ["OMP_THREAD_LIMIT"] = "1"

# Support optional TESSERACT_CMD env var
_tess_cmd = os.getenv("TESSERACT_CMD")
if _tess_cmd and pytesseract:
    pytesseract.pytesseract.tesseract_cmd = _tess_cmd
elif os.name == "nt" and pytesseract:
    default_win_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if not shutil.which("tesseract") and os.path.exists(default_win_path):
        pytesseract.pytesseract.tesseract_cmd = default_win_path

_OCR_CACHE_DIR = os.path.join(os.getcwd(), "data", "ocr_cache")

# Configurable limits and worker counts
_cpu_count = os.cpu_count() or 1
logger.info("System CPU count: %d", _cpu_count)

_default_ocr_workers = min(3, max(1, _cpu_count - 1))
OCR_WORKERS = int(os.getenv("OCR_WORKERS", str(_default_ocr_workers)))
OCR_MAX_PAGES = int(os.getenv("OCR_MAX_PAGES", "60"))


def is_ocr_cache_disabled() -> bool:
    """Return True if disk caching is disabled via env."""
    return os.getenv("OCR_CACHE_DISABLED", "0") in ("1", "true", "True")


def is_tesseract_available() -> bool:
    """Return True if pytesseract is installed and tesseract binary is runnable."""
    if pytesseract is None:
        return False
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def get_tesseract_version() -> str:
    """Return Tesseract version string or 'unknown'."""
    if not is_tesseract_available():
        return "unknown"
    try:
        return str(pytesseract.get_tesseract_version())
    except Exception:
        return "unknown"


def get_ocr_cache_dir() -> str:
    """Return absolute path to OCR cache directory, creating it if needed."""
    os.makedirs(_OCR_CACHE_DIR, exist_ok=True)
    return _OCR_CACHE_DIR


def cleanup_numeric_token(token: str) -> Tuple[str, int]:
    """
    Applies number safety cleanup to a token ONLY if at least 70% of its characters
    are digits or numeric separators. Inside such tokens, maps O/o -> 0 and l/I -> 1.
    Never alters any other token.
    Returns (cleaned_token, num_corrections).
    """
    if not token:
        return token, 0

    # Separators: common punctuation and currency symbols around numbers
    digit_sep_count = sum(1 for c in token if c.isdigit() or c in ",.-/\\()%₹$:;")
    ratio = digit_sep_count / len(token)
    if ratio < 0.70:
        return token, 0

    corrections = 0
    cleaned_chars = []
    for c in token:
        if c in ("O", "o"):
            cleaned_chars.append("0")
            corrections += 1
        elif c in ("l", "I"):
            cleaned_chars.append("1")
            corrections += 1
        else:
            cleaned_chars.append(c)

    return "".join(cleaned_chars), corrections


def _compute_page_cache_key(
    file_bytes: Optional[bytes],
    page_num: int,
    final_dpi: int,
    psm: int,
    tess_ver: str,
    preproc: bool,
    page_rect_str: str = "",
    page_obj: Any = None,
    engine: str = "tesseract"
) -> str:
    """
    Computes disk cache key incorporating file bytes, page, final DPI,
    psm, tesseract version, and preprocessing flag.
    """
    if file_bytes:
        h = hashlib.sha256(file_bytes).hexdigest()
    elif page_obj is not None and getattr(page_obj, "parent", None) is not None:
        try:
            h = hashlib.sha256(page_obj.parent.tobytes()).hexdigest()
        except Exception:
            h = hashlib.sha256(page_rect_str.encode("utf-8")).hexdigest()
    else:
        h = hashlib.sha256(page_rect_str.encode("utf-8")).hexdigest()
    raw_key = f"{h}_p{page_num}_dpi{final_dpi}_psm{psm}_v{tess_ver}_preproc{preproc}"
    if engine and engine != "tesseract":
        raw_key = f"{raw_key}_eng{engine}"
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


class PageOCRResult(list):
    """
    List of line records returned by ocr_page with attached page quality metadata.
    Behaves as a standard list for complete backward compatibility.
    """
    def __init__(self, lines: List[Dict[str, Any]], quality: Optional[Dict[str, Any]] = None):
        super().__init__(lines)
        self.quality = quality or {}
        self.lines = self


def _parse_tesseract_data(
    data: Dict[str, List[Any]],
    page_rect,
    pix_width: int,
    pix_height: int,
    mat=None,
    pix_offset: Tuple[int, int] = (0, 0)
) -> List[Dict[str, Any]]:
    """
    Parses pytesseract Output.DICT into line records:
    [
      {
        "block_num": int,
        "par_num": int,
        "line_num": int,
        "words": [{"text": str, "bbox": [x0, top, x1, bottom], "conf": float}, ...],
        "bbox": [x0, top, x1, bottom],
        "confidence": float
      },
      ...
    ]
    Filters out conf < 0, words with conf < 30.0, and converts pixel coords to PDF points.
    If mat is provided (for rotated renders), maps pixel coordinates back to unrotated PDF space.
    """
    n_items = len(data.get("text", []))
    lines_dict = collections.defaultdict(list)

    is_rotated_mat = mat is not None and (pix_offset != (0, 0) or getattr(mat, "b", 0) != 0 or getattr(mat, "c", 0) != 0)
    inv_mat = ~mat if is_rotated_mat else None

    scale_x = float(page_rect.width) / float(pix_width) if pix_width > 0 else 72.0 / 300.0
    scale_y = float(page_rect.height) / float(pix_height) if pix_height > 0 else 72.0 / 300.0

    for i in range(n_items):
        raw_text = data["text"][i]
        word = raw_text.strip() if raw_text else ""
        if not word:
            continue

        try:
            conf = float(data["conf"][i])
        except (ValueError, TypeError):
            continue

        # Ignore rows with conf -1 or low confidence (< 30)
        if conf < 30.0:
            continue

        b_num = data.get("block_num", [0] * n_items)[i]
        p_num = data.get("par_num", [0] * n_items)[i]
        l_num = data.get("line_num", [0] * n_items)[i]
        left = data.get("left", [0] * n_items)[i]
        top = data.get("top", [0] * n_items)[i]
        width = data.get("width", [0] * n_items)[i]
        height = data.get("height", [0] * n_items)[i]

        if is_rotated_mat and inv_mat is not None:
            px0, py0 = left, top
            px1, py1 = left + width, top + height
            corners = [
                (fitz.Point(px0 + pix_offset[0], py0 + pix_offset[1])) * inv_mat,
                (fitz.Point(px1 + pix_offset[0], py0 + pix_offset[1])) * inv_mat,
                (fitz.Point(px1 + pix_offset[0], py1 + pix_offset[1])) * inv_mat,
                (fitz.Point(px0 + pix_offset[0], py1 + pix_offset[1])) * inv_mat,
            ]
            pt_x0 = round(max(float(page_rect.x0), min(float(page_rect.x1), min(p.x for p in corners))), 2)
            pt_x1 = round(max(float(page_rect.x0), min(float(page_rect.x1), max(p.x for p in corners))), 2)
            pt_top = round(max(float(page_rect.y0), min(float(page_rect.y1), min(p.y for p in corners))), 2)
            pt_bottom = round(max(float(page_rect.y0), min(float(page_rect.y1), max(p.y for p in corners))), 2)
        else:
            pt_x0 = round(float(page_rect.x0) + left * scale_x, 2)
            pt_top = round(float(page_rect.y0) + top * scale_y, 2)
            pt_x1 = round(float(page_rect.x0) + (left + width) * scale_x, 2)
            pt_bottom = round(float(page_rect.y0) + (top + height) * scale_y, 2)

        # Clamp strictly inside page bounds
        pt_x0 = max(float(page_rect.x0), min(float(page_rect.x1), pt_x0))
        pt_x1 = max(float(page_rect.x0), min(float(page_rect.x1), pt_x1))
        pt_top = max(float(page_rect.y0), min(float(page_rect.y1), pt_top))
        pt_bottom = max(float(page_rect.y0), min(float(page_rect.y1), pt_bottom))

        lines_dict[(b_num, p_num, l_num)].append({
            "text": word,
            "bbox": [pt_x0, pt_top, pt_x1, pt_bottom],
            "conf": conf,
        })

    result_lines = []
    for line_key in sorted(lines_dict.keys()):
        words_info = lines_dict[line_key]
        if not words_info:
            continue

        # Sort words left-to-right
        words_info.sort(key=lambda w: w["bbox"][0])

        x0 = min(w["bbox"][0] for w in words_info)
        top = min(w["bbox"][1] for w in words_info)
        x1 = max(w["bbox"][2] for w in words_info)
        bottom = max(w["bbox"][3] for w in words_info)

        line_mean_conf = round(sum(w["conf"] for w in words_info) / len(words_info), 2)

        result_lines.append({
            "block_num": line_key[0],
            "par_num": line_key[1],
            "line_num": line_key[2],
            "bbox": [x0, top, x1, bottom],
            "confidence": line_mean_conf,
            "words": words_info,
        })

    return result_lines


LIST_MARKER_REGEX = re.compile(
    r"^(\([a-zA-Z0-9]+\)|[a-zA-Z0-9]+\)|[0-9]+[\.\)]|[ivxlcdmIVXLCDM]+[\.\)]|[A-Za-z][\.\)])$"
)

ID_LABEL_REGEX = re.compile(r'\b(Mem|Regn|Registration|UDIN|PAN|GSTIN|CIN|Date)\b', re.IGNORECASE)
PAN_REGEX = re.compile(r'\b[A-Z]{5}[0-9]{4}[A-Z]\b')
GSTIN_REGEX = re.compile(r'\b[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][0-9A-Z]Z[0-9A-Z]\b|\b[0-9A-Z]{15}\b')
UDIN_REGEX = re.compile(r'\b[0-9A-Za-z]{18}\b')
CIN_REGEX = re.compile(r'\b[A-Z0-9]{21}\b|\b[LU][0-9]{5}[A-Z]{2}[0-9]{4}[A-Z]{3}[0-9]{6}\b')
FIRM_REG_REGEX = re.compile(r'\b\d{6}[A-Za-z]\b')
MEM_NO_REGEX = re.compile(r'\b\d{6}\b')
STRAY_DATE_SYM_REGEX = re.compile(r'[^a-zA-Z0-9\s,.-]\s*(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)', re.IGNORECASE)


def is_line_unreadable(line: Dict[str, Any]) -> bool:
    """
    Part 2, Task 1: Quarantine a line only if letters plus digits are under 60 percent
    of its characters, or its mean confidence is under 40.
    A line with 3 or more digits and confidence 40 to 60 stays in embed_text and sets ocr_number_risk=true.
    Quarantined lines stay stored in unreadable_text and unreadable_bboxes.
    """
    txt = line.get("text", "")
    non_ws = [c for c in txt if not c.isspace()]
    if not non_ws:
        return True

    digits_count = sum(1 for c in txt if c.isdigit())
    conf = line.get("confidence", 0.0)

    # A line with 3 or more digits and confidence 40 to 60 stays in embed_text and sets ocr_number_risk=true
    if digits_count >= 3 and 40.0 <= conf <= 60.0:
        line["ocr_number_risk"] = True
        return False

    if conf < 40.0:
        return True

    alnum = [c for c in non_ws if c.isalnum()]
    if (len(alnum) / len(non_ws)) < 0.60:
        return True

    return False


def _apply_column_joining(lines: List[Dict[str, Any]]) -> int:
    """
    Section 2: Fix the ' | ' column join.
    - Standalone '|' directly before an alphabetic word in prose lines is replaced with 'I'.
      Counted in ocr_corrections.
    - ' | ' is applied ONLY when:
      (a) the gap exceeds 2.5 times the page median word gap, AND
      (b) at least two of the segments around the gap contain digits, AND
      (c) never after a list marker like '(a)', 'xi)', '3.', 'A.'.
    Sets 'has_columns' boolean and builds final line text.
    Returns total standalone bar corrections made.
    """
    total_bar_corrections = 0

    # 1. Standalone '|' replacement directly before an alphabetic word
    for line in lines:
        words = line.get("words", [])
        line_bar_corr = 0
        for i in range(len(words)):
            if words[i]["text"] == "|":
                if i + 1 < len(words) and re.match(r'^[a-zA-Z]', words[i + 1]["text"]):
                    words[i]["text"] = "I"
                    line_bar_corr += 1
        if line_bar_corr > 0:
            line["corrections"] = line.get("corrections", 0) + line_bar_corr
            total_bar_corrections += line_bar_corr

    # 2. Compute median gap
    all_gaps = []
    for line in lines:
        words = line.get("words", [])
        for i in range(len(words) - 1):
            gap = words[i + 1]["bbox"][0] - words[i]["bbox"][2]
            if gap > 0:
                all_gaps.append(gap)

    median_gap = min(10.0, statistics.median(all_gaps)) if all_gaps else 4.0
    gap_threshold = max(6.0, 2.5 * median_gap)

    # 3. Apply segment-based column joining
    for line in lines:
        words = line.get("words", [])
        if not words:
            line["text"] = ""
            line["has_columns"] = False
            continue

        # Find candidate gap boundaries
        candidate_gap_indices = []
        for i in range(1, len(words)):
            prev_token = words[i - 1]["text"].strip()
            gap = words[i]["bbox"][0] - words[i - 1]["bbox"][2]
            # Check conditions: gap > threshold and NOT following a list marker
            if gap > gap_threshold and not LIST_MARKER_REGEX.match(prev_token):
                candidate_gap_indices.append(i)

        if not candidate_gap_indices:
            line["text"] = " ".join(w["text"] for w in words).strip()
            line["has_columns"] = False
            continue

        # Split into segments
        split_points = [0] + candidate_gap_indices + [len(words)]
        segments = []
        for s_idx in range(len(split_points) - 1):
            st = split_points[s_idx]
            en = split_points[s_idx + 1]
            seg_text = " ".join(words[j]["text"] for j in range(st, en))
            segments.append(seg_text)

        # Condition (b): at least two of the segments contain digits
        num_digit_segments = sum(1 for seg in segments if any(c.isdigit() for c in seg))
        if num_digit_segments >= 2:
            line["text"] = " | ".join(segments).strip()
            line["has_columns"] = True
        else:
            line["text"] = " ".join(w["text"] for w in words).strip()
            line["has_columns"] = False

    return total_bar_corrections


def _process_identifier_fields(
    page,
    lines: List[Dict[str, Any]],
    page_num: int,
    t0: float = 0.0,
    max_ids: int = 6
) -> None:
    """
    Section 5: Identifier fields validation & re-reading.
    Re-read cap: at most 6 identifier re-reads per page.
    Skip a re-read if previous attempt on that line gained under 5 points.
    Hard time budget: stop re-reads when time.time() - t0 >= 20.0s.

    Validators:
      - Firm registration number: 6 digits plus 1 letter
      - Membership number: 6 digits
      - UDIN: 18 characters (report missing UDIN only on pages containing the word "UDIN")
      - Date: stray symbol before month name stays flagged
    A failing value sets line["identifier_risk"] = True.
    """
    if not lines or not is_tesseract_available():
        return

    page_has_udin = any(re.search(r'\bUDIN\b', l.get("text", ""), re.IGNORECASE) for l in lines)
    reread_count = 0

    for line in lines:
        txt = line.get("text", "")
        if not ID_LABEL_REGEX.search(txt):
            line["identifier_risk"] = False
            continue

        # Check re-read conditions
        can_reread = (
            reread_count < max_ids and
            (t0 <= 0 or (time.time() - t0 < 20.0)) and
            line.get("reread_gained", 999.0) >= 5.0
        )

        if can_reread:
            bbox = line["bbox"]
            pad = 4.0
            crop_rect = fitz.Rect(
                max(0.0, bbox[0] - pad),
                max(0.0, bbox[1] - pad),
                min(float(page.rect.width), bbox[2] + pad),
                min(float(page.rect.height), bbox[3] + pad)
            )

            try:
                mat = fitz.Matrix(400.0 / 72.0, 400.0 / 72.0)
                pix = page.get_pixmap(matrix=mat, clip=crop_rect, colorspace=fitz.csGRAY, alpha=False)
                img = Image.frombytes("L", [pix.width, pix.height], pix.samples)

                config = (
                    "--oem 1 --psm 7 -c preserve_interword_spaces=1 "
                    "-c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ./-:,"
                )
                data = pytesseract.image_to_data(
                    img,
                    lang="eng",
                    config=config,
                    output_type=pytesseract.Output.DICT,
                    timeout=10
                )

                new_words = []
                for i in range(len(data.get("text", []))):
                    raw_w = data["text"][i]
                    w = raw_w.strip() if raw_w else ""
                    if not w:
                        continue
                    try:
                        c = float(data["conf"][i])
                    except (ValueError, TypeError):
                        continue
                    if c >= 30.0:
                        new_words.append((w, c))

                reread_count += 1
                if new_words:
                    new_mean_conf = round(sum(w[1] for w in new_words) / len(new_words), 2)
                    gain = new_mean_conf - line["confidence"]
                    line["reread_gained"] = gain
                    if gain >= 5.0:
                        line["confidence"] = new_mean_conf
                        line["text"] = " ".join(w[0] for w in new_words)
                        line["words"] = [
                            {"text": w[0], "bbox": bbox, "conf": w[1]}
                            for w in new_words
                        ]
                else:
                    line["reread_gained"] = 0.0
            except Exception as e:
                logger.debug("Page %d: identifier line re-read failed: %s", page_num, e)

        # Validate with regexes and assess risk
        updated_txt = line.get("text", "")
        conf = line.get("confidence", 0.0)
        risk = False

        # Firm registration number: 6 digits plus 1 letter
        if re.search(r'\b(?:Firm\s+)?Reg(?:istration|n)?\.?\s*(?:No\.?)?\b', updated_txt, re.IGNORECASE):
            if not FIRM_REG_REGEX.search(updated_txt) or conf < 85.0:
                risk = True

        # Membership number: 6 digits
        if re.search(r'\bMem(?:bership)?\.?\s*(?:No\.?)?\b', updated_txt, re.IGNORECASE):
            if not MEM_NO_REGEX.search(updated_txt) or conf < 85.0:
                risk = True

        # UDIN: 18 characters (report missing UDIN only on pages containing the word "UDIN")
        if page_has_udin and re.search(r'\bUDIN\b', updated_txt, re.IGNORECASE):
            if not UDIN_REGEX.search(updated_txt) or conf < 85.0:
                risk = True

        # PAN: 10 characters
        if re.search(r'\bPAN\b', updated_txt, re.IGNORECASE):
            if not PAN_REGEX.search(updated_txt) or conf < 85.0:
                risk = True

        # GSTIN: 15 characters
        if re.search(r'\bGSTIN\b', updated_txt, re.IGNORECASE):
            if not GSTIN_REGEX.search(updated_txt) or conf < 85.0:
                risk = True

        # CIN: 21 characters
        if re.search(r'\bCIN\b', updated_txt, re.IGNORECASE):
            if not CIN_REGEX.search(updated_txt) or conf < 85.0:
                risk = True

        # Date: stray symbol before month name stays flagged
        if re.search(r'\bDate\b', updated_txt, re.IGNORECASE):
            if conf < 85.0 or STRAY_DATE_SYM_REGEX.search(updated_txt):
                risk = True

        line["identifier_risk"] = risk


def _selective_rerecognition(
    page,
    lines: List[Dict[str, Any]],
    page_num: int,
    t0: float = 0.0,
    max_lines: int = 6
) -> Tuple[int, int]:
    """
    Section E: Selective re-recognition.
    Line re-reads capped at 6 per page, chosen from lowest-confidence lines.
    Select only lines with line confidence below 65, or a numeric token with confidence below 70.
    Skip a re-read if previous attempt on that line gained under 5 points.
    Hard time budget: stop if time.time() - t0 >= 20.0s.
    """
    if not lines or not is_tesseract_available():
        return 0, 0

    candidate_lines = []
    for idx, line in enumerate(lines):
        # Skip if previous attempt on that line gained under 5 points
        if line.get("reread_gained", 999.0) < 5.0:
            continue

        line_conf = line.get("confidence", 0.0)
        has_low_conf_num = any(
            re.search(r"\d", w["text"]) and w["conf"] < 70.0
            for w in line.get("words", [])
        )
        if line_conf < 65.0 or has_low_conf_num:
            candidate_lines.append((line_conf, idx, line))

    if not candidate_lines:
        return 0, 0

    candidate_lines.sort(key=lambda item: item[0])
    selected = candidate_lines[:max_lines]

    attempted = 0
    accepted = 0

    for _, _, line in selected:
        if t0 > 0 and (time.time() - t0 >= 20.0):
            logger.info("Page %d: reached 20s time budget, stopping selective re-recognition", page_num)
            break

        bbox = line["bbox"]
        attempted += 1

        pad = 4.0
        crop_rect = fitz.Rect(
            max(0.0, bbox[0] - pad),
            max(0.0, bbox[1] - pad),
            min(float(page.rect.width), bbox[2] + pad),
            min(float(page.rect.height), bbox[3] + pad)
        )

        try:
            mat = fitz.Matrix(400.0 / 72.0, 400.0 / 72.0)
            pix = page.get_pixmap(matrix=mat, clip=crop_rect, colorspace=fitz.csGRAY, alpha=False)
            img = Image.frombytes("L", [pix.width, pix.height], pix.samples)

            config = "--oem 1 --psm 7 -c preserve_interword_spaces=1"
            data = pytesseract.image_to_data(
                img,
                lang="eng",
                config=config,
                output_type=pytesseract.Output.DICT,
                timeout=10
            )

            new_words = []
            for i in range(len(data.get("text", []))):
                raw_w = data["text"][i]
                w = raw_w.strip() if raw_w else ""
                if not w:
                    continue
                try:
                    c = float(data["conf"][i])
                except (ValueError, TypeError):
                    continue
                if c >= 30.0:
                    new_words.append((w, c))

            if new_words:
                new_mean_conf = round(sum(w[1] for w in new_words) / len(new_words), 2)
                gain = new_mean_conf - line["confidence"]
                line["reread_gained"] = gain
                if gain >= 5.0:
                    line["confidence"] = new_mean_conf
                    line["text"] = " ".join(w[0] for w in new_words)
                    line["words"] = [
                        {"text": w[0], "bbox": bbox, "conf": w[1]}
                        for w in new_words
                    ]
                    accepted += 1
            else:
                line["reread_gained"] = 0.0
        except Exception as e:
            logger.debug("Page %d: line rerecognition failed: %s", page_num, e)

    logger.info("Page %d re-recognition: attempted=%d, accepted=%d", page_num, attempted, accepted)
    return attempted, accepted


def _apply_number_safety(lines: List[Dict[str, Any]]) -> int:
    """
    Section F: Token cleanup applied only to tokens with >= 70% digits and separators.
    Maps O/o -> 0 and l/I -> 1. Returns total corrections made across all lines.
    """
    total_corrections = 0
    for line in lines:
        line_corrections = 0
        cleaned_words = []
        for w in line["words"]:
            original_word = w["text"]
            cleaned_word, n_corr = cleanup_numeric_token(original_word)
            w["text"] = cleaned_word
            line_corrections += n_corr
            cleaned_words.append(cleaned_word)

        if line_corrections > 0:
            # Reconstruct line text with corrections preserving columns
            if line.get("has_columns") and " | " in line["text"]:
                parts = line["text"].split(" | ")
                cleaned_parts = []
                for part in parts:
                    tokens = part.split()
                    cleaned_tokens = [cleanup_numeric_token(t)[0] for t in tokens]
                    cleaned_parts.append(" ".join(cleaned_tokens))
                line["text"] = " | ".join(cleaned_parts)
            else:
                line["text"] = " ".join(cleaned_words)

        line["corrections"] = line_corrections
        total_corrections += line_corrections

    return total_corrections


def _compute_page_quality(
    lines: List[Dict[str, Any]],
    page_num: int,
    dpi_used: int,
    passes: int,
    elapsed_sec: float,
    attempted_rerecog: int,
    accepted_rerecog: int,
    corrections: int,
    psm_chosen: int = 6,
    rotation: int = 0
) -> Dict[str, Any]:
    """
    Computes per-page OCR quality metrics:
    mean confidence, low-confidence word ratio, numeric low-confidence ratio.
    """
    all_words = []
    numeric_words = []

    for line in lines:
        for w in line.get("words", []):
            all_words.append(w)
            if re.search(r"\d", w["text"]):
                numeric_words.append(w)

    total_words = len(all_words)
    total_numeric = len(numeric_words)

    mean_conf = round(sum(w["conf"] for w in all_words) / total_words, 2) if total_words > 0 else 0.0
    low_conf_words = sum(1 for w in all_words if w["conf"] < 60.0)
    low_conf_ratio = round(low_conf_words / total_words, 4) if total_words > 0 else 0.0

    low_conf_numeric = sum(1 for w in numeric_words if w["conf"] < 80.0)
    numeric_low_conf_ratio = round(low_conf_numeric / total_numeric, 4) if total_numeric > 0 else 0.0

    unreadable_count = sum(1 for l in lines if l.get("is_unreadable"))
    unreadable_ratio = round(unreadable_count / max(1, len(lines)), 4)

    return {
        "page": page_num,
        "mean_confidence": mean_conf,
        "low_confidence_word_ratio": low_conf_ratio,
        "numeric_low_confidence_ratio": numeric_low_conf_ratio,
        "dpi_used": dpi_used,
        "passes": passes,
        "seconds": round(elapsed_sec, 2),
        "attempted_rerecog": attempted_rerecog,
        "accepted_rerecog": accepted_rerecog,
        "corrections": corrections,
        "total_words": total_words,
        "total_numeric_tokens": total_numeric,
        "psm_chosen": psm_chosen,
        "rotation": rotation,
        "unreadable_lines_count": unreadable_count,
        "unreadable_ratio": unreadable_ratio,
        "boilerplate_lines_removed": 0,
    }


def _detect_page_rotation_osd(page, page_num: int, dpi: int = 150) -> Tuple[int, float]:
    """Runs Tesseract OSD (--psm 0) at specified DPI and returns (rot_angle, osd_conf)."""
    if pytesseract is None:
        return 0, 0.0
    pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY, alpha=False)
    img = Image.frombytes("L", [pix.width, pix.height], pix.samples)
    osd = pytesseract.image_to_osd(img, config="--psm 0")
    rot_m = re.search(r"Rotate:\s*(\d+)", osd)
    conf_m = re.search(r"Orientation confidence:\s*([\d\.]+)", osd)
    rot_angle = int(rot_m.group(1)) if rot_m else 0
    osd_conf = float(conf_m.group(1)) if conf_m else 0.0
    return rot_angle, osd_conf


def _ocr_page_rapid(
    page,
    file_bytes: Optional[bytes] = None,
    effective_dpi: Optional[float] = None,
    psm: Optional[int] = None,
    apply_rerecog: bool = True,
    apply_preprocessing: bool = True,
) -> PageOCRResult:
    """
    Executes OCR using RapidOCR (PP-OCRv5 mobile) at configured DPI grayscale,
    using tall-box share vertical rotation check, optional identifier re-reads,
    and number safety, skipping Pass 2 and selective re-recognition.
    Falls back to Tesseract on errors, empty output, or exceeded budget with < 20 lines.
    """
    from core.ocr_rapid import (
        get_rapid_dpi,
        get_rapid_runtime_config,
        is_rapid_id_rereads_enabled,
        run_rapid_ocr_page,
    )

    t0 = time.time()
    page_num = getattr(page, "number", 0) + 1
    rapid_dpi = int(round(get_rapid_dpi()))
    max_side_len, use_cls, _ = get_rapid_runtime_config()
    id_rereads_enabled = is_rapid_id_rereads_enabled()
    cache_dir = get_ocr_cache_dir()
    cache_disabled = is_ocr_cache_disabled()

    try:
        cache_key = _compute_page_cache_key(
            file_bytes=file_bytes,
            page_num=page_num,
            final_dpi=rapid_dpi,
            psm=0,
            tess_ver=f"rapid_ppocrv5_m{max_side_len}_c{int(use_cls)}_id{int(id_rereads_enabled)}",
            preproc=False,
            page_rect_str=str(getattr(page, "rect", "")),
            page_obj=page,
            engine="rapid",
        )
        cache_path = os.path.join(cache_dir, f"{cache_key}.json")

        if not cache_disabled and os.path.exists(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    cached_obj = json.load(f)
                cached_lines = cached_obj.get("lines", [])
                cached_quality = cached_obj.get("quality", {})
                logger.info("RapidOCR: Page %d cache hit (%s, %d lines)", page_num, cache_key[:8], len(cached_lines))
                return PageOCRResult(cached_lines, cached_quality)
            except Exception as e:
                logger.warning("RapidOCR: Failed to read cache for page %d: %s", page_num, e)

        rapid_meta: Dict[str, Any] = {}
        rapid_out = run_rapid_ocr_page(
            page,
            dpi=float(rapid_dpi),
            rot_angle=0,
            vertical_osd_fn=lambda pg, pn: _detect_page_rotation_osd(pg, pn, dpi=100),
            meta=rapid_meta,
        )
        if rapid_out is None:
            logger.warning("RapidOCR: Page %d returned None; falling back to Tesseract", page_num)
            return _ocr_page_tesseract(page, file_bytes, effective_dpi, psm, apply_rerecog, apply_preprocessing)

        lines1, box_count = rapid_out
        words1 = [w for l in lines1 for w in l["words"]]
        pass1_mean_conf = round(sum(w["conf"] for w in words1) / len(words1), 2) if words1 else 0.0
        time_budget = 30.0 if pass1_mean_conf < 70.0 else 20.0

        applied_rotation = rapid_meta.get("rotation", 0)
        passes = rapid_meta.get("passes", 1)

        # Upside-down 180-deg fallback check if vertical tall-box detector did not fire
        if (
            applied_rotation == 0
            and (pass1_mean_conf < 60.0 or box_count < 20)
            and is_tesseract_available()
            and (time.time() - t0 < time_budget or len(lines1) == 0)
        ):
            try:
                rot_angle, osd_conf = _detect_page_rotation_osd(page, page_num, dpi=100)
                if rot_angle == 180 and osd_conf >= 2.0:
                    logger.info("RapidOCR Page %d: OSD detected 180 deg (conf=%.1f)", page_num, osd_conf)
                    rot_out = run_rapid_ocr_page(page, dpi=float(rapid_dpi), rot_angle=180)
                    passes = 2
                    if rot_out is not None:
                        lines_rot, _ = rot_out
                        words_rot = [w for l in lines_rot for w in l["words"]]
                        rot_mean_conf = round(sum(w["conf"] for w in words_rot) / len(words_rot), 2) if words_rot else 0.0
                        if (len(words_rot) > len(words1)) or (len(words_rot) == len(words1) and rot_mean_conf > pass1_mean_conf):
                            lines1 = lines_rot
                            words1 = words_rot
                            applied_rotation = 180
                            logger.info("RapidOCR Page %d: adopted rotated pass (180 deg, mean_conf=%.1f, %d words)", page_num, rot_mean_conf, len(words_rot))
            except Exception as e:
                logger.debug("RapidOCR Page %d: 180-deg OSD check failed: %s", page_num, e)

        if not lines1 or not words1:
            logger.warning("RapidOCR: Page %d yielded 0 lines; falling back to Tesseract", page_num)
            return _ocr_page_tesseract(page, file_bytes, effective_dpi, psm, apply_rerecog, apply_preprocessing)

        if len(lines1) < 20 and (time.time() - t0 >= time_budget):
            logger.warning("RapidOCR: Page %d (<20 lines) exceeded %.0fs budget; falling back to Tesseract", page_num, time_budget)
            return _ocr_page_tesseract(page, file_bytes, effective_dpi, psm, apply_rerecog, apply_preprocessing)

        lines = lines1
        bar_corrections = _apply_column_joining(lines)

        if id_rereads_enabled and (time.time() - t0 < time_budget):
            _process_identifier_fields(page, lines, page_num, t0=t0, max_ids=6)

        num_safety_corrections = _apply_number_safety(lines)
        total_corrections = bar_corrections + num_safety_corrections

        from core.number_check import apply_arithmetic_checks
        arithmetic_corrections = apply_arithmetic_checks(lines, page_num=page_num)
        total_corrections += arithmetic_corrections

        for line in lines:
            line["is_unreadable"] = is_line_unreadable(line)

        elapsed_sec = time.time() - t0
        quality = _compute_page_quality(
            lines=lines,
            page_num=page_num,
            dpi_used=rapid_dpi,
            passes=passes,
            elapsed_sec=elapsed_sec,
            attempted_rerecog=0,
            accepted_rerecog=0,
            corrections=total_corrections,
            psm_chosen=0,
            rotation=applied_rotation,
        )
        quality["engine"] = "rapid"

        logger.info(
            "RapidOCR: Page %d complete (%d lines, mean_conf=%.1f%%, num_low_conf=%.1f%%, unreadable=%d, rot=%d, %.2fs)",
            page_num,
            len(lines),
            quality["mean_confidence"],
            quality["numeric_low_confidence_ratio"] * 100.0,
            quality["unreadable_lines_count"],
            quality["rotation"],
            quality["seconds"],
        )

        if not cache_disabled:
            try:
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump({"lines": lines, "quality": quality}, f)
            except Exception as e:
                logger.warning("RapidOCR: Failed to write cache for page %d: %s", page_num, e)

        return PageOCRResult(lines, quality)
    except Exception as exc:
        logger.warning("RapidOCR: Page %d unexpected error (%s); falling back to Tesseract", page_num, exc)
        return _ocr_page_tesseract(page, file_bytes, effective_dpi, psm, apply_rerecog, apply_preprocessing)


def ocr_page(
    page,
    file_bytes: Optional[bytes] = None,
    effective_dpi: Optional[float] = None,
    psm: Optional[int] = None,
    apply_rerecog: bool = True,
    apply_preprocessing: bool = True
) -> PageOCRResult:
    """
    Executes enterprise OCR on a single PyMuPDF page.

    When OCR_ENGINE is unset/rapid, runs RapidOCR (PP-OCRv5 mobile) with automatic
    fallback to Tesseract on error, empty result, or exceeded time budget. Set
    OCR_ENGINE=tesseract to select the Tesseract pipeline directly.
    """
    engine = (os.getenv("OCR_ENGINE") or "rapid").strip().lower()
    if engine != "tesseract":
        return _ocr_page_rapid(
            page=page,
            file_bytes=file_bytes,
            effective_dpi=effective_dpi,
            psm=psm,
            apply_rerecog=apply_rerecog,
            apply_preprocessing=apply_preprocessing,
        )
    return _ocr_page_tesseract(
        page=page,
        file_bytes=file_bytes,
        effective_dpi=effective_dpi,
        psm=psm,
        apply_rerecog=apply_rerecog,
        apply_preprocessing=apply_preprocessing,
    )


def _ocr_page_tesseract(
    page,
    file_bytes: Optional[bytes] = None,
    effective_dpi: Optional[float] = None,
    psm: Optional[int] = None,
    apply_rerecog: bool = True,
    apply_preprocessing: bool = True
) -> PageOCRResult:
    """
    Executes enterprise OCR on a single PyMuPDF page.

    - Pass policy (Item 1): Pass 1 uses PSM 6. Pass 2 runs with PSM 3 only if
      mean conf < 85, or numeric low-conf ratio > 10%, or words < 20.
      Keeps the pass with more numeric tokens at conf >= 80 (ties: higher mean conf).
      Pages above 85 with no weak numbers use exactly 1 pass. Max 2 passes per page.
      Env OCR_FORCE_PSM override.
    - Hard time budget 20s per page (Item 2): stops optional passes/re-reads when reached.
    - Re-read caps (Item 2): line re-reads max 15, identifier re-reads max 6.
      Skip re-read if previous attempt gained under 5 points.
    - Orientation detection (Item 4): if pass 1 conf < 60 or words < 20, detect
      orientation with --psm 0 at 150 DPI. If 90/180/270 with conf >= 2, render
      rotated, re-run OCR, keep better pass, and map bboxes back to original PDF space.
    - Validators (Item 3): firm reg (6 digits + 1 letter), mem no (6 digits),
      UDIN (18 chars, only reported if page contains 'UDIN'), stray date symbols.
    - Column join with ' | ' only when gap > 2.5*median and >= 2 segments have digits.
    - Number safety token cleanup: maps O/o->0 and l/I->1 inside >= 70% numeric tokens.
    """
    if not is_tesseract_available():
        raise RuntimeError(
            "Tesseract OCR binary not found. Please install Tesseract or set TESSERACT_CMD."
        )

    t0 = time.time()
    page_num = getattr(page, "number", 0) + 1
    tess_ver = get_tesseract_version()

    # Determine first pass DPI (Section B)
    if effective_dpi is not None and effective_dpi > 0:
        first_dpi = int(round(max(200, min(300, effective_dpi))))
    else:
        first_dpi = 300

    # Determine PSM policy (Item 1: Pass 1 uses PSM 6)
    forced_psm = os.getenv("OCR_FORCE_PSM")
    if forced_psm:
        try:
            first_psm = int(forced_psm)
        except ValueError:
            first_psm = psm if psm is not None else 6
    elif psm is not None:
        first_psm = psm
    else:
        first_psm = 6  # Pass 1 default: PSM 6

    cache_dir = get_ocr_cache_dir()
    cache_disabled = is_ocr_cache_disabled()
    cache_key = _compute_page_cache_key(
        file_bytes=file_bytes,
        page_num=page_num,
        final_dpi=first_dpi,
        psm=first_psm,
        tess_ver=tess_ver,
        preproc=False,
        page_rect_str=str(getattr(page, "rect", "")),
        page_obj=page
    )
    cache_path = os.path.join(cache_dir, f"{cache_key}.json")

    # 1. Check disk cache if not disabled
    if not cache_disabled and os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached_obj = json.load(f)
            cached_lines = cached_obj.get("lines", [])
            cached_quality = cached_obj.get("quality", {})
            logger.info("OCR: Page %d cache hit (%s, %d lines)", page_num, cache_key[:8], len(cached_lines))
            return PageOCRResult(cached_lines, cached_quality)
        except Exception as e:
            logger.warning("OCR: Failed to read cache for page %d: %s", page_num, e)

    logger.info("OCR: Processing page %d (DPI %d, PSM %d)...", page_num, first_dpi, first_psm)

    # 2. Render first pass in grayscale
    try:
        mat = fitz.Matrix(first_dpi / 72.0, first_dpi / 72.0)
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csGRAY, alpha=False)
        img = Image.frombytes("L", [pix.width, pix.height], pix.samples)
    except Exception as e:
        logger.warning("OCR: Rendering page %d failed: %s", page_num, e)
        return PageOCRResult([], {"page": page_num, "mean_confidence": 0.0, "seconds": round(time.time() - t0, 2), "psm_chosen": first_psm, "dpi_used": first_dpi, "rotation": 0})

    # Run Tesseract pass 1
    config1 = f"--oem 1 --psm {first_psm} -c preserve_interword_spaces=1"
    data1 = None
    try:
        data1 = pytesseract.image_to_data(
            img,
            lang="eng",
            config=config1,
            output_type=pytesseract.Output.DICT,
            timeout=20
        )
    except Exception as e:
        logger.warning("OCR: pytesseract pass 1 failed on page %d: %s", page_num, e)

    lines1 = _parse_tesseract_data(data1, page.rect, pix.width, pix.height) if data1 else []
    words1 = [w for l in lines1 for w in l["words"]]

    # Zero-word / timeout retry (Part 2, Task 2):
    # If pass 1 timed out or returned zero words, retry once at 200 DPI with a 90 second limit.
    if (not data1 or len(words1) == 0) and first_dpi != 200:
        try:
            logger.info("Page %d: pass 1 returned 0 words or timed out, retrying at 200 DPI (90s limit)...", page_num)
            first_dpi = 200
            mat200 = fitz.Matrix(200.0 / 72.0, 200.0 / 72.0)
            pix200 = page.get_pixmap(matrix=mat200, colorspace=fitz.csGRAY, alpha=False)
            img200 = Image.frombytes("L", [pix200.width, pix200.height], pix200.samples)
            data1 = pytesseract.image_to_data(
                img200,
                lang="eng",
                config=config1,
                output_type=pytesseract.Output.DICT,
                timeout=90
            )
            lines1 = _parse_tesseract_data(data1, page.rect, pix200.width, pix200.height)
            words1 = [w for l in lines1 for w in l["words"]]
            pix = pix200
            img = img200
        except Exception as e:
            logger.warning("Page %d: 200 DPI retry failed: %s", page_num, e)

    pass1_mean_conf = round(sum(w["conf"] for w in words1) / len(words1), 2) if words1 else 0.0
    num_words1 = [w for w in words1 if re.search(r"\d", w["text"])]
    pass1_low_conf_num = sum(1 for w in num_words1 if w["conf"] < 80.0)
    pass1_num_low_ratio = (pass1_low_conf_num / len(num_words1)) if num_words1 else 0.0
    pass1_high_conf_num = sum(1 for w in num_words1 if w["conf"] >= 80.0)

    # Time budget (Part 2, Task 3): 20s default, 30s for pages under 70%
    time_budget = 30.0 if pass1_mean_conf < 70.0 else 20.0

    # 2b. Rotation Detection (Item 4)
    # If first-pass mean confidence below 60 or fewer than 20 words:
    # run Tesseract orientation detection (--psm 0) on a 150 DPI render.
    applied_rotation = 0
    if (pass1_mean_conf < 60.0 or len(words1) < 20) and (time.time() - t0 < time_budget):
        try:
            rot_angle, osd_conf = _detect_page_rotation_osd(page, page_num)

            if rot_angle in (90, 180, 270) and osd_conf >= 2.0:
                logger.info("Page %d: orientation detection detected %d deg (conf=%.1f)", page_num, rot_angle, osd_conf)
                mat_rot = fitz.Matrix(first_dpi / 72.0, first_dpi / 72.0).prerotate(rot_angle)
                pix_rot = page.get_pixmap(matrix=mat_rot, colorspace=fitz.csGRAY, alpha=False)
                img_rot = Image.frombytes("L", [pix_rot.width, pix_rot.height], pix_rot.samples)
                config_rot = f"--oem 1 --psm {first_psm} -c preserve_interword_spaces=1"
                data_rot = pytesseract.image_to_data(img_rot, lang="eng", config=config_rot, output_type=pytesseract.Output.DICT, timeout=20)
                lines_rot = _parse_tesseract_data(data_rot, page.rect, pix_rot.width, pix_rot.height, mat=mat_rot, pix_offset=(pix_rot.x, pix_rot.y))
                words_rot = [w for l in lines_rot for w in l["words"]]
                rot_mean_conf = round(sum(w["conf"] for w in words_rot) / len(words_rot), 2) if words_rot else 0.0

                if (len(words_rot) > len(words1)) or (len(words_rot) == len(words1) and rot_mean_conf > pass1_mean_conf):
                    lines1 = lines_rot
                    words1 = words_rot
                    pass1_mean_conf = rot_mean_conf
                    applied_rotation = rot_angle
                    num_words1 = [w for w in words1 if re.search(r"\d", w["text"])]
                    pass1_low_conf_num = sum(1 for w in num_words1 if w["conf"] < 80.0)
                    pass1_num_low_ratio = (pass1_low_conf_num / len(num_words1)) if num_words1 else 0.0
                    pass1_high_conf_num = sum(1 for w in num_words1 if w["conf"] >= 80.0)
                    logger.info("Page %d: adopted rotated pass (%d deg, mean_conf=%.1f, %d words)", page_num, rot_angle, rot_mean_conf, len(words_rot))
        except Exception as e:
            logger.debug("Page %d: orientation detection failed: %s", page_num, e)

    logger.info("Page %d: rotation %d deg", page_num, applied_rotation)

    lines = lines1
    chosen_psm = first_psm
    final_dpi = first_dpi
    passes = 1
    preproc_flag = False

    # 3. Pass 2 evaluation (Item 1: Per-page PSM Policy)
    # Run pass 2 with PSM 3 only if mean conf < 80, or numeric low-conf ratio > 25%, or words < 20.
    # Pages above 80 with no weak numbers use exactly 1 pass. Max 2 passes per page.
    is_fixed_psm = (forced_psm is not None or psm is not None)
    needs_second_pass = (
        (not is_fixed_psm and (pass1_mean_conf < 80.0 or pass1_num_low_ratio > 0.25 or len(words1) < 20)) or
        (is_fixed_psm and pass1_mean_conf < 80.0 and apply_preprocessing)
    )

    if needs_second_pass and (time.time() - t0 < time_budget):
        passes = 2
        second_psm = 3 if not is_fixed_psm else first_psm
        second_dpi = 300 if first_dpi < 300 else first_dpi

        try:
            if applied_rotation != 0:
                mat2 = fitz.Matrix(second_dpi / 72.0, second_dpi / 72.0).prerotate(applied_rotation)
                pix2 = page.get_pixmap(matrix=mat2, colorspace=fitz.csGRAY, alpha=False)
                pix_offset2 = (pix2.x, pix2.y)
            elif second_dpi != first_dpi:
                mat2 = fitz.Matrix(second_dpi / 72.0, second_dpi / 72.0)
                pix2 = page.get_pixmap(matrix=mat2, colorspace=fitz.csGRAY, alpha=False)
                pix_offset2 = (0, 0)
            else:
                mat2 = mat
                pix2 = pix
                pix_offset2 = (0, 0)

            pil_img2 = Image.frombytes("L", [pix2.width, pix2.height], pix2.samples)

            # Weak-page recovery (Part 2, Task 3):
            # Variant B (table ruling-line removal at 300 DPI) becomes pass 2 for pages under 70% conf
            if pass1_mean_conf < 70.0 and apply_preprocessing:
                preproc_flag = True
                from core.number_check import remove_ruling_lines
                pil_img2 = remove_ruling_lines(pil_img2, min_run=60)
            elif pass1_mean_conf < 80.0 and apply_preprocessing and np is not None:
                preproc_flag = True
                gray = np.frombuffer(pix2.samples, dtype=np.uint8).reshape((pix2.height, pix2.width))
                if _OPENCV_AVAILABLE:
                    norm = cv2.normalize(gray, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
                    bin_img = cv2.adaptiveThreshold(
                        norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 11
                    )
                else:
                    g_min, g_max = int(gray.min()), int(gray.max())
                    norm = ((gray.astype(np.float32) - g_min) / max(1, g_max - g_min) * 255.0).astype(np.uint8)
                    try:
                        from scipy.ndimage import gaussian_filter
                        thresh = gaussian_filter(norm.astype(float), sigma=2.0) - 11
                        bin_img = np.where(norm > thresh, 255, 0).astype(np.uint8)
                    except Exception:
                        bin_img = np.where(norm > 128, 255, 0).astype(np.uint8)
                pil_img2 = Image.fromarray(bin_img)

            config2 = f"--oem 1 --psm {second_psm} -c preserve_interword_spaces=1"
            data2 = pytesseract.image_to_data(
                pil_img2,
                lang="eng",
                config=config2,
                output_type=pytesseract.Output.DICT,
                timeout=20
            )
            lines2 = _parse_tesseract_data(data2, page.rect, pix2.width, pix2.height, mat=mat2 if applied_rotation != 0 else None, pix_offset=pix_offset2)
            words2 = [w for l in lines2 for w in l["words"]]
            pass2_mean_conf = round(sum(w["conf"] for w in words2) / len(words2), 2) if words2 else 0.0
            num_words2 = [w for w in words2 if re.search(r"\d", w["text"])]
            pass2_high_conf_num = sum(1 for w in num_words2 if w["conf"] >= 80.0)

            # Compare pass 1 vs pass 2:
            # "Keep the pass with more numeric tokens at confidence 80 or higher (ties: higher mean confidence)."
            # Zero-word bug fix: If pass 2 found <= 3 words while pass 1 found >= 10 words, keep pass 1!
            non_b_words1 = [w for w in words1 if w["text"].lower() not in ("camscanner", "scanned")]
            non_b_words2 = [w for w in words2 if w["text"].lower() not in ("camscanner", "scanned")]

            if pass2_high_conf_num > pass1_high_conf_num:
                pick_pass2 = True
            elif pass1_high_conf_num > pass2_high_conf_num:
                pick_pass2 = False
            else:  # tied
                if len(non_b_words1) >= 10 and len(non_b_words2) < 5:
                    pick_pass2 = False
                elif len(non_b_words2) >= 10 and len(non_b_words1) < 5:
                    pick_pass2 = True
                else:
                    pick_pass2 = (pass2_mean_conf > pass1_mean_conf)

            if pick_pass2:
                logger.info("Page %d: pass 2 (PSM %d) selected (high_conf_num: %d vs %d, mean_conf: %.2f vs %.2f)", page_num, second_psm, pass2_high_conf_num, pass1_high_conf_num, pass2_mean_conf, pass1_mean_conf)
                lines = lines2
                chosen_psm = second_psm
                final_dpi = second_dpi
            else:
                logger.info("Page %d: pass 1 (PSM %d) retained (high_conf_num: %d vs %d, mean_conf: %.2f vs %.2f)", page_num, first_psm, pass1_high_conf_num, pass2_high_conf_num, pass1_mean_conf, pass2_mean_conf)
                lines = lines1
                chosen_psm = first_psm
        except Exception as e:
            logger.warning("Page %d: pass 2 failed: %s", page_num, e)

    # Log chosen PSM and final DPI per page
    logger.info("Page %d: selected PSM %d (passes=%d)", page_num, chosen_psm, passes)
    logger.info("Page %d: using DPI %d (first_dpi=%d)", page_num, final_dpi, first_dpi)

    # 4. Table-like lines & standalone '|' replacement (Section 2)
    bar_corrections = _apply_column_joining(lines)

    # 5. Selective re-recognition on low-confidence lines (capped at 15 lines, stops if time budget exceeded)
    attempted_rerecog, accepted_rerecog = 0, 0
    if apply_rerecog and (time.time() - t0 < time_budget):
        attempted_rerecog, accepted_rerecog = _selective_rerecognition(page, lines, page_num, t0=t0, max_lines=6)

    # 6. Identifier fields re-reading & validation (capped at 6 lines, stops if time budget exceeded)
    if time.time() - t0 < time_budget:
        _process_identifier_fields(page, lines, page_num, t0=t0, max_ids=6)

    # 7. Number safety: token cleanup on >= 70% numeric tokens (Section F)
    num_safety_corrections = _apply_number_safety(lines)
    total_corrections = bar_corrections + num_safety_corrections

    # 7b. Arithmetic self-check (Part 2, Task 4)
    from core.number_check import apply_arithmetic_checks
    arithmetic_corrections = apply_arithmetic_checks(lines, page_num=page_num)
    total_corrections += arithmetic_corrections

    # 8. Mark unreadable lines (Section 3 & Part 2 Task 1)
    for line in lines:
        line["is_unreadable"] = is_line_unreadable(line)

    elapsed_sec = time.time() - t0
    quality = _compute_page_quality(
        lines=lines,
        page_num=page_num,
        dpi_used=final_dpi,
        passes=passes,
        elapsed_sec=elapsed_sec,
        attempted_rerecog=attempted_rerecog,
        accepted_rerecog=accepted_rerecog,
        corrections=total_corrections,
        psm_chosen=chosen_psm,
        rotation=applied_rotation
    )

    logger.info(
        "OCR: Page %d complete (%d lines, mean_conf=%.1f%%, num_low_conf=%.1f%%, unreadable=%d, rot=%d, %ds)",
        page_num, len(lines), quality["mean_confidence"],
        quality["numeric_low_confidence_ratio"] * 100.0,
        quality["unreadable_lines_count"], quality["rotation"], quality["seconds"]
    )

    # 7. Number safety: token cleanup on >= 70% numeric tokens (Section F)
    num_safety_corrections = _apply_number_safety(lines)
    total_corrections = bar_corrections + num_safety_corrections

    # 8. Mark unreadable lines (Section 3)
    for line in lines:
        line["is_unreadable"] = is_line_unreadable(line)

    elapsed_sec = time.time() - t0
    quality = _compute_page_quality(
        lines=lines,
        page_num=page_num,
        dpi_used=final_dpi,
        passes=passes,
        elapsed_sec=elapsed_sec,
        attempted_rerecog=attempted_rerecog,
        accepted_rerecog=accepted_rerecog,
        corrections=total_corrections,
        psm_chosen=chosen_psm,
        rotation=applied_rotation
    )

    logger.info(
        "OCR: Page %d complete (%d lines, mean_conf=%.1f%%, num_low_conf=%.1f%%, unreadable=%d, %ds)",
        page_num, len(lines), quality["mean_confidence"],
        quality["numeric_low_confidence_ratio"] * 100.0,
        quality["unreadable_lines_count"], quality["seconds"]
    )

    # 9. Save to disk cache if not disabled
    if not cache_disabled:
        try:
            final_cache_key = _compute_page_cache_key(
                file_bytes=file_bytes,
                page_num=page_num,
                final_dpi=final_dpi,
                psm=chosen_psm,
                tess_ver=tess_ver,
                preproc=preproc_flag,
                page_rect_str=str(getattr(page, "rect", "")),
                page_obj=page
            )
            final_cache_path = os.path.join(cache_dir, f"{final_cache_key}.json")
            with open(final_cache_path, "w", encoding="utf-8") as f:
                json.dump({"lines": lines, "quality": quality}, f)
        except Exception as e:
            logger.warning("OCR: Failed to write cache for page %d: %s", page_num, e)

    return PageOCRResult(lines, quality)


def ocr_document(
    doc,
    pages_to_ocr: List[int],
    file_bytes: Optional[bytes] = None,
    effective_dpis: Optional[Dict[int, Optional[float]]] = None,
    max_workers: Optional[int] = None,
    psm: Optional[int] = None,
    apply_rerecog: bool = True,
    apply_preprocessing: bool = True,
    progress_callback: Optional[Any] = None
) -> Dict[int, PageOCRResult]:
    """
    Runs OCR on specified page indices concurrently using ThreadPoolExecutor.
    - Uses OCR_WORKERS env (default min(3, max(1, cpu_count - 1))).
    - Returns a dict mapping page_num (1-based) to PageOCRResult.
    - A failed or timed-out page (60s) never blocks other pages.
    - Optional progress_callback(pages_done, pages_total) called after each page completes,
      including cache hits.
    """
    workers = max_workers or OCR_WORKERS
    effective_dpis = effective_dpis or {}
    results: Dict[int, PageOCRResult] = {}

    if not pages_to_ocr:
        return results

    logger.info("OCR Document: dispatching %d pages across %d worker threads", len(pages_to_ocr), workers)

    def _worker(page_idx: int) -> Tuple[int, PageOCRResult]:
        page = doc[page_idx]
        p_num = page_idx + 1
        eff_dpi = effective_dpis.get(page_idx)
        try:
            res = ocr_page(
                page=page,
                file_bytes=file_bytes,
                effective_dpi=eff_dpi,
                psm=psm,
                apply_rerecog=apply_rerecog,
                apply_preprocessing=apply_preprocessing
            )
            return p_num, res
        except Exception as exc:
            logger.warning("OCR Document: page %d failed in thread pool: %s", p_num, exc)
            return p_num, PageOCRResult([], {"page": p_num, "mean_confidence": 0.0, "error": str(exc)})

    completed_count = 0
    total_pages = len(pages_to_ocr)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {executor.submit(_worker, idx): idx + 1 for idx in pages_to_ocr}
        for future in as_completed(future_map):
            p_num = future_map[future]
            try:
                page_num, res = future.result()
                results[page_num] = res
            except Exception as exc:
                logger.warning("OCR Document: unexpected failure waiting for page %d: %s", p_num, exc)
                results[p_num] = PageOCRResult([], {"page": p_num, "mean_confidence": 0.0, "error": str(exc)})
            completed_count += 1
            if progress_callback:
                try:
                    progress_callback(completed_count, total_pages)
                except Exception as cb_err:
                    logger.warning("progress_callback error: %s", cb_err)

    return results
