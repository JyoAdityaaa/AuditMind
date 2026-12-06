"""
core/number_check.py — Arithmetic self-consistency and table ruling-line removal.

Enterprise standard enhancements:
- Table ruling-line removal using numpy and scipy only: whitens long dark horizontal
  and vertical runs (>= 60 pixels) without cropping, rotation, or shifting.
- Arithmetic self-check: for OCR lines with >= 3 numeric tokens, if the last number
  differs from the sum of the others by <= 2% (but not exactly), tries single-digit fixes.
  Accepts candidate if it balances exactly (within 0.01) and is uniquely resolved.
  Sets ocr_row_verified=True on balancing rows.
  Sets ocr_number_risk=True on ambiguous fixes.
"""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

try:
    import numpy as np
    from scipy import ndimage
    _SCIPY_AVAILABLE = True
except ImportError:
    np = None
    ndimage = None
    _SCIPY_AVAILABLE = False

logger = logging.getLogger("AuditMind_NumberCheck")

# Visual confusion pairs common in OCR / Tesseract
CONFUSION_PAIRS = {
    ('6', '8'), ('8', '6'), ('3', '8'), ('8', '3'),
    ('0', '8'), ('8', '0'), ('1', '7'), ('7', '1'),
    ('5', '6'), ('6', '5'), ('3', '5'), ('5', '3'),
    ('0', '6'), ('6', '0'), ('0', '9'), ('9', '0'),
    ('1', '4'), ('4', '1'), ('0', '4'), ('4', '0'),
    ('2', '7'), ('7', '2')
}


def remove_ruling_lines(pil_img: Image.Image, min_run: int = 60, threshold: int = 140) -> Image.Image:
    """
    Whitens long dark horizontal and vertical runs of at least min_run pixels
    using numpy and scipy only. Returns an image of identical size.
    """
    if not _SCIPY_AVAILABLE or np is None or ndimage is None:
        return pil_img

    orig_mode = pil_img.mode
    gray_img = pil_img.convert("L")
    arr = np.array(gray_img)

    dark = (arr < threshold)

    h_struct = np.ones((1, min_run), dtype=bool)
    v_struct = np.ones((min_run, 1), dtype=bool)

    h_lines = ndimage.binary_opening(dark, structure=h_struct)
    v_lines = ndimage.binary_opening(dark, structure=v_struct)

    ruling_mask = h_lines | v_lines

    cleaned = arr.copy()
    cleaned[ruling_mask] = 255

    res = Image.fromarray(cleaned)
    if orig_mode != "L":
        res = res.convert(orig_mode)
    return res


def check_and_fix_line_text(text: str) -> Tuple[str, bool, bool, int]:
    """
    Analyzes numeric tokens in line text.
    If >= 3 numeric tokens and last number differs from sum of others by <= 2%:
    Tries single-digit fixes.
    Returns: (new_text, was_changed, number_risk, corrections_count)
    """
    tokens = []
    for m in re.finditer(r'[^\s|]+', text):
        raw = m.group(0)
        clean = raw.strip(',;:()[]_')
        # Handle commas inside numbers (e.g., 3,777,500.00 -> 3777500.00)
        num_clean = clean.replace(',', '')
        if re.match(r'^\d+(?:\.\d+)?$', num_clean):
            tokens.append({
                'raw': raw,
                'clean': clean,
                'num_clean': num_clean,
                'val': float(num_clean),
                'start': m.start(),
                'end': m.end()
            })

    if len(tokens) < 3:
        return text, False, False, 0

    last_tok = tokens[-1]
    last_val = last_tok['val']
    others = [t['val'] for t in tokens[:-1]]
    sum_others = sum(others)

    # Check if already balanced
    if abs(last_val - sum_others) <= 0.01:
        return text, False, False, 0

    diff = last_val - sum_others
    if last_val == 0 or (abs(diff) / abs(last_val)) > 0.02:
        # Never act on lines far from balanced (> 2%)
        return text, False, False, 0

    candidates = []
    # Try changing one digit of one token
    for i, tok in enumerate(tokens):
        s = tok['num_clean']
        val = tok['val']
        is_last = (i == len(tokens) - 1)

        for k, ch in enumerate(s):
            if not ch.isdigit():
                continue
            for r in '0123456789':
                if r == ch:
                    continue
                s_new = s[:k] + r + s[k + 1:]
                try:
                    v_new = float(s_new)
                except ValueError:
                    continue

                if not is_last:
                    new_sum = sum_others - val + v_new
                    if abs(last_val - new_sum) <= 0.01:
                        candidates.append({
                            'idx': i,
                            'old_str': s,
                            'new_str': s_new,
                            'old_d': ch,
                            'new_d': r,
                            'is_summand': True,
                            'token': tok
                        })
                else:
                    if abs(v_new - sum_others) <= 0.01:
                        candidates.append({
                            'idx': i,
                            'old_str': s,
                            'new_str': s_new,
                            'old_d': ch,
                            'new_d': r,
                            'is_summand': False,
                            'token': tok
                        })

    if not candidates:
        return text, False, True, 0

    if len(candidates) == 1:
        chosen = candidates[0]
    else:
        # Multiple candidates: check OCR visual confusions
        conf_cands = [c for c in candidates if (c['old_d'], c['new_d']) in CONFUSION_PAIRS]
        if len(conf_cands) == 1:
            chosen = conf_cands[0]
        elif len(conf_cands) > 1:
            # If multiple visual confusions, prefer summand over total if unique
            summands = [c for c in conf_cands if c['is_summand']]
            if len(summands) == 1:
                chosen = summands[0]
            else:
                return text, False, True, 0
        else:
            return text, False, True, 0

    # Apply chosen candidate to text
    t = chosen['token']
    # If the original raw token contained commas, format replacement or replace digits directly
    if ',' in t['raw']:
        # Map replacement digit directly in raw token
        raw_digits_indices = [idx for idx, c in enumerate(t['raw']) if c.isdigit()]
        target_digit_k = [k for k, c in enumerate(chosen['old_str']) if c.isdigit()][0] if len(chosen['old_str']) == 1 else None
        # Replace the clean substring
        new_raw = t['raw'].replace(chosen['old_str'], chosen['new_str'], 1)
    else:
        new_raw = t['raw'].replace(chosen['old_str'], chosen['new_str'], 1)

    new_text = text[:t['start']] + new_raw + text[t['end']:]
    return new_text, True, False, 1


def check_and_fix_arithmetic_line(line: Dict[str, Any], page_num: int = 0) -> bool:
    """
    Applies arithmetic self-check to a line record dictionary.
    Updates line['text'] and line['words'] if a unique fix balances the row.
    Sets line['ocr_row_verified'] = True if row balances.
    Sets line['ocr_number_risk'] = True if several candidates balance or fix fails.
    """
    text = line.get("text", "")
    new_text, was_changed, number_risk, corrections = check_and_fix_line_text(text)

    # Check if line was already balanced or became balanced
    tokens = []
    for m in re.finditer(r'[^\s|]+', new_text):
        raw = m.group(0)
        clean = raw.strip(',;:()[]_').replace(',', '')
        if re.match(r'^\d+(?:\.\d+)?$', clean):
            tokens.append(float(clean))

    if len(tokens) >= 3 and abs(tokens[-1] - sum(tokens[:-1])) <= 0.01:
        line["ocr_row_verified"] = True
    else:
        line.setdefault("ocr_row_verified", False)

    if number_risk:
        line["ocr_number_risk"] = True

    if was_changed:
        before = text
        line["text"] = new_text
        line["corrections"] = line.get("corrections", 0) + corrections
        line["ocr_row_verified"] = True
        logger.info("Page %d: arithmetic correction: before='%s' after='%s'", page_num, before, new_text)

        # Update words list if present
        words = line.get("words", [])
        if words:
            # Re-sync word texts if tokens changed
            new_tokens = new_text.split()
            if len(new_tokens) == len(words):
                for w, tok in zip(words, new_tokens):
                    w["text"] = tok

        return True

    return False


def apply_arithmetic_checks(lines: List[Dict[str, Any]], page_num: int = 0) -> int:
    """
    Applies arithmetic checks to all lines on a page.
    Returns total arithmetic corrections made.
    """
    total_corrections = 0
    for line in lines:
        if check_and_fix_arithmetic_line(line, page_num=page_num):
            total_corrections += 1
    return total_corrections
