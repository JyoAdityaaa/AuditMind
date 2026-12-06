#!/usr/bin/env python3
"""
eval_snapshot/generate_savani_report.py

Generates complete verification sheet for data/Savani Financial  Documents.pdf
covering:
1. Per-page table: PSM chosen, passes, elapsed seconds, mean confidence,
   boilerplate lines removed, unreadable ratio, numeric low-confidence ratio.
2. Verification items: dates, person/firm names, registration/membership numbers,
   UDINs, amounts found (with page, confidence, identifier_risk flag).
3. Unreadable regions (page, bbox, text preview).
4. 5 sample chunks with bboxes and sentence formatting.
"""

import os
import sys
import re
import json
import fitz

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
# Allow cache for faster re-runs during report generation
# (earlier run already verified OCR logic)

from core.ocr import ocr_document, PageOCRResult, is_line_unreadable
from core.chunker import chunk_pdf, detect_and_mark_boilerplate


def analyze_savani():
    pdf_path = "data/Savani Financial  Documents.pdf"
    doc = fitz.open(pdf_path)
    total_pages = len(doc)

    print(f"Loaded {pdf_path}: {total_pages} pages")

    # 1. Run OCR document
    ocr_results = ocr_document(
        doc=doc,
        pages_to_ocr=list(range(total_pages)),
        max_workers=2,
        psm=None, # Per-page auto policy
        apply_preprocessing=True,
        apply_rerecog=True
    )

    # 2. Boilerplate detection
    boilerplate_removed = detect_and_mark_boilerplate(ocr_results, doc)
    print(f"Total boilerplate lines detected: {boilerplate_removed}")

    # 3. Compile per-page table metrics
    per_page_stats = []
    all_dates = []
    all_names = []
    all_regs = []
    all_udins = []
    all_amounts = []
    unreadable_regions = []

    # Known name patterns in Savani report
    name_patterns = [
        re.compile(r"\b(Nilesh\s+T\.?\s+Lakhani)\b", re.IGNORECASE),
        re.compile(r"\b(Naesh\s+T\.?\s+Lakhani)\b", re.IGNORECASE),
        re.compile(r"\b(Nilesh\s+Lakhani\s+&\s+Associates)\b", re.IGNORECASE),
        re.compile(r"\b(Nibsh\s+Lbhani\s+&\s+Associates)\b", re.IGNORECASE),
        re.compile(r"\b(Savani\s+Financials?\s+Limited)\b", re.IGNORECASE),
    ]

    date_patterns = [
        re.compile(r"\b\d{1,2}(?:st|nd|rd|th|%)?\s+(?:January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[,\s]+\d{4}\b", re.IGNORECASE),
        re.compile(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2},?\s+\d{4}\b", re.IGNORECASE),
        re.compile(r"\b(?:Date\s*:\s*)([^\n]+)\b", re.IGNORECASE),
        re.compile(r"\b\d{2}[/\-\.]\d{2}[/\-\.]\d{4}\b")
    ]

    reg_patterns = [
        re.compile(r"\b(?:Firm\s+(?:Regn?|Registration)\.?\s*(?:No\.?)?\s*[:\-]?\s*[^,\n\)]+)", re.IGNORECASE),
        re.compile(r"\b(?:Mem(?:bership)?\.?\s*(?:No\.?)?\s*[:\-]?\s*[^,\n\)]+)", re.IGNORECASE),
        re.compile(r"\b(?:CIN\s*[:\-]?\s*[A-Z\d]+)\b", re.IGNORECASE),
        re.compile(r"\b(?:PAN\s*[:\-]?\s*[A-Z\d]+)\b", re.IGNORECASE)
    ]

    udin_pattern = re.compile(r"\bUDIN\s*[:\-]?\s*([0-9A-Za-z]+)?", re.IGNORECASE)

    amount_pattern = re.compile(
        r"(?:(?:Rs\.?|INR|₹)\s*[\d,]+(?:\.\d+)?|\b[\d,]+\.\d{2}\b|\b[\d,]+\s*(?:Lacs?|Crores?|Lakhs?)\b)",
        re.IGNORECASE
    )

    for p_idx in range(total_pages):
        page_num = p_idx + 1
        r = ocr_results.get(page_num)
        if not r:
            continue
        q = r.quality
        lines = r.lines if hasattr(r, "lines") else list(r)

        # Calculate metrics after boilerplate
        non_bp_lines = [l for l in lines if not l.get("is_boilerplate", False)]
        bp_lines = [l for l in lines if l.get("is_boilerplate", False)]
        non_bp_words = [w for l in non_bp_lines for w in l.get("words", [])]
        mean_conf = round(sum(w["conf"] for w in non_bp_words) / len(non_bp_words), 2) if non_bp_words else 0.0

        num_words = [w for w in non_bp_words if re.search(r"\d", w.get("text", ""))]
        low_num = sum(1 for w in num_words if w.get("conf", 100.0) < 80.0)
        num_low_ratio = round(low_num / len(num_words), 4) if num_words else 0.0

        unreadable_lines = [l for l in lines if l.get("is_unreadable", False)]
        unreadable_ratio = round(len(unreadable_lines) / max(len(lines), 1), 4)

        per_page_stats.append({
            "page": page_num,
            "psm_chosen": q.get("psm_chosen", 3),
            "passes": q.get("passes", 1),
            "seconds": q.get("seconds", 0.0),
            "mean_conf": mean_conf,
            "bp_removed": len(bp_lines),
            "unreadable_ratio": unreadable_ratio,
            "numeric_low_ratio": num_low_ratio
        })

        # Find unreadable regions
        for l in unreadable_lines:
            unreadable_regions.append({
                "page": page_num,
                "bbox": [round(c, 2) for c in l.get("bbox", [0, 0, 0, 0])],
                "conf": round(l.get("confidence", 0.0), 1),
                "text": l.get("text", "")
            })

        # Scan lines for verification items
        for l in lines:
            line_text = l.get("text", "")
            line_conf = round(l.get("confidence", 0.0), 1)
            line_risk = l.get("identifier_risk", False)

            # Dates
            for dp in date_patterns:
                for d in dp.findall(line_text):
                    clean_d = d.strip()
                    if clean_d and clean_d not in [":", ""]:
                        all_dates.append({
                            "page": page_num,
                            "date": clean_d,
                            "confidence": line_conf,
                            "risk": line_risk or (line_conf < 85.0) or ("%" in clean_d)
                        })

            # Names
            for np in name_patterns:
                for nm in np.findall(line_text):
                    all_names.append({
                        "page": page_num,
                        "name": nm.strip(),
                        "confidence": line_conf,
                        "risk": line_risk or (line_conf < 85.0)
                    })

            # Reg / Membership
            for rp in reg_patterns:
                for reg in rp.findall(line_text):
                    clean_reg = reg.strip().rstrip("),")
                    all_regs.append({
                        "page": page_num,
                        "identifier": clean_reg,
                        "confidence": line_conf,
                        "risk": line_risk or (line_conf < 85.0) or ("&" in clean_reg)
                    })

            # UDIN
            if "udin" in line_text.lower():
                m = udin_pattern.search(line_text)
                val = m.group(1).strip() if (m and m.group(1)) else ""
                all_udins.append({
                    "page": page_num,
                    "udin": f"UDIN: {val}" if val else "UDIN: [Blank/Obscured by seal]",
                    "confidence": line_conf,
                    "risk": True if (len(val) != 18 or line_conf < 85.0) else False
                })

            # Amounts
            for amt in amount_pattern.findall(line_text):
                clean_amt = amt.strip()
                if clean_amt not in ["0.00", "0", "00"]:
                    all_amounts.append({
                        "page": page_num,
                        "amount": clean_amt,
                        "confidence": line_conf,
                        "risk": line_risk or (line_conf < 80.0)
                    })

    # 4. Generate chunks via chunk_pdf for chunk review
    chunks = chunk_pdf(pdf_path, force_ocr=True)

    doc.close()

    # Deduplicate extracted entities per page
    def dedup(items, key_field):
        seen = set()
        res = []
        for it in items:
            k = (it["page"], it[key_field])
            if k not in seen:
                seen.add(k)
                res.append(it)
        return res

    return {
        "per_page_stats": per_page_stats,
        "dates": dedup(all_dates, "date"),
        "names": dedup(all_names, "name"),
        "regs": dedup(all_regs, "identifier"),
        "udins": all_udins,
        "amounts": dedup(all_amounts, "amount"),
        "unreadable_regions": unreadable_regions,
        "chunks": chunks
    }


if __name__ == "__main__":
    report = analyze_savani()
    with open("eval_snapshot/savani_analysis.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    print("Savani analysis complete. Saved to eval_snapshot/savani_analysis.json")
