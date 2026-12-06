"""
Offline Scorer & Report Generator for AuditMind Golden Question Set.
Makes zero network or model calls.
"""
import sys
import os
import json
import re
import argparse
from typing import Dict, Any, List, Optional, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SNAP_DIR     = os.path.join(ROOT, "eval_snapshot")
GOLDEN_SET   = os.path.join(SNAP_DIR, "golden_set.json")
RESULTS_FILE = os.path.join(SNAP_DIR, "golden_results.jsonl")
REPORT_FILE  = os.path.join(SNAP_DIR, "golden_report.md")


# ── normalizers & matchers ──────────────────────────────────────────────────

MONTH_MAP = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}


def parse_date_obj(s: str) -> Optional[Tuple[int, int, int]]:
    """Parse date string into (year, month, day). Supports dd.mm.yyyy, dd/mm/yyyy, '2 August 2017'."""
    if not s:
        return None
    t = s.lower().strip()

    # 1. dd.mm.yyyy or dd/mm/yyyy or dd-mm-yyyy
    m = re.search(r'\b(0?[1-9]|[12]\d|3[01])[./\-](0?[1-9]|1[0-2])[./\-]((?:19|20)\d{2})\b', t)
    if m:
        return (int(m.group(3)), int(m.group(2)), int(m.group(1)))

    # 2. dd Month YYYY (e.g. 2 August 2017, 2nd August 2017)
    m = re.search(r'\b(0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\s+([a-z]+)\s+((?:19|20)\d{2})\b', t)
    if m:
        mon = MONTH_MAP.get(m.group(2))
        if mon:
            return (int(m.group(3)), mon, int(m.group(1)))

    # 3. Month dd, YYYY (e.g. August 2, 2017)
    m = re.search(r'\b([a-z]+)\s+(0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?,?\s+((?:19|20)\d{2})\b', t)
    if m:
        mon = MONTH_MAP.get(m.group(1))
        if mon:
            return (int(m.group(3)), mon, int(m.group(2)))

    return None


def extract_all_dates(text: str) -> List[Tuple[int, int, int]]:
    """Extract all dates from a text string into list of (year, month, day)."""
    dates = []
    if not text:
        return dates
    t = text.lower()

    # dd.mm.yyyy or dd/mm/yyyy
    for m in re.finditer(r'\b(0?[1-9]|[12]\d|3[01])[./\-](0?[1-9]|1[0-2])[./\-]((?:19|20)\d{2})\b', t):
        dates.append((int(m.group(3)), int(m.group(2)), int(m.group(1))))

    # dd Month YYYY
    for m in re.finditer(r'\b(0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\s+([a-z]+)\s+((?:19|20)\d{2})\b', t):
        mon = MONTH_MAP.get(m.group(2))
        if mon:
            dates.append((int(m.group(3)), mon, int(m.group(1))))

    # Month dd, YYYY
    for m in re.finditer(r'\b([a-z]+)\s+(0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?,?\s+((?:19|20)\d{2})\b', t):
        mon = MONTH_MAP.get(m.group(1))
        if mon:
            dates.append((int(m.group(3)), mon, int(m.group(2))))

    return dates


def parse_gold_lakh_crore(gold_str: str) -> Optional[float]:
    """
    If gold answer is written in lakh or crore, returns its numeric value in absolute units.
    E.g. '37.77 lakh' -> 3777000.0, '64.66 crore' -> 646600000.0.
    Returns None if gold is NOT written in lakh or crore.
    """
    if not gold_str:
        return None
    t = gold_str.lower().strip()
    m_lakh = re.search(r'(\d+(?:\.\d+)?)\s*(?:lakhs?|lacs?|lac)\b', t)
    if m_lakh:
        return float(m_lakh.group(1)) * 100000.0
    m_cr = re.search(r'(\d+(?:\.\d+)?)\s*(?:crores?|cr)\b', t)
    if m_cr:
        return float(m_cr.group(1)) * 10000000.0
    return None


def match_item(gold: str, cand_text: str) -> bool:
    """
    Match a single gold string against a candidate text (system answer or context).
    1. Date matching: parse dd.mm.yyyy, dd/mm/yyyy, '2 August 2017'
    2. Lakh/Crore numeric matching: if gold is written in lakh or crore, match within 1%.
    3. Number matching: strip commas and spaces, so '7,11,605', '711,605', '711605' are equal.
    4. General string normalization fallback.
    """
    if not gold or not cand_text:
        return False

    # 1. Date matching
    g_date = parse_date_obj(gold)
    if g_date:
        c_date = parse_date_obj(cand_text)
        if c_date and c_date == g_date:
            return True
        if g_date in extract_all_dates(cand_text):
            return True

    # 2. Lakh / Crore matching (within 1% only when gold is written in lakh or crore)
    gold_val = parse_gold_lakh_crore(gold)
    if gold_val is not None and gold_val > 0:
        # Check candidate lakh/crore expressions
        for m in re.finditer(r'(\d+(?:\.\d+)?)\s*(lakhs?|lacs?|lac|crores?|cr)\b', cand_text, re.I):
            unit = m.group(2).lower()
            multiplier = 10000000.0 if ('cr' in unit or 'crore' in unit) else 100000.0
            c_val = float(m.group(1)) * multiplier
            if abs(c_val - gold_val) / gold_val <= 0.01:
                return True

        # Check plain numbers in candidate after stripping commas
        cleaned = re.sub(r'【.*?】', '', cand_text)
        cleaned = re.sub(r'\[.*?\]', '', cleaned)
        cleaned = re.sub(r'\*Generated at:.*?\*', '', cleaned)
        cleaned_no_commas = cleaned.replace(',', '')
        for num_str in re.findall(r'\b\d+(?:\.\d+)?\b', cleaned_no_commas):
            try:
                c_val = float(num_str)
                if abs(c_val - gold_val) / gold_val <= 0.01:
                    return True
            except ValueError:
                pass

    # 3. Strip commas and spaces for exact number / text matching
    norm_gold = normalize(gold)
    norm_cand = normalize(cand_text)
    if norm_gold and norm_gold in norm_cand:
        return True

    # Also check pure stripped (commas, spaces, and punctuation removed)
    def clean_strip(s: str) -> str:
        s = s.lower().replace(',', '')
        s = re.sub(r'[\s\-—–]+', '', s)
        return s

    str_g = clean_strip(gold)
    str_c = clean_strip(cand_text)
    if str_g and str_g in str_c:
        return True

    return False


def normalize(text: Optional[str]) -> str:
    """
    Normalize gold and answer identically:
    - lowercase
    - treat lakh, lakhs, lac, lacs as the same ('lakh')
    - treat crore and crores as the same ('crore')
    - remove "rs.", currency symbols
    - remove trailing ".00", but keep decimal points
    - remove commas, hyphens, and whitespace
    """
    if not text:
        return ""
    s = text.lower()
    # Treat lakh variants identically
    s = re.sub(r'\b(lakhs|lacs|lac)\b', 'lakh', s)
    # Treat crore variants identically
    s = re.sub(r'\bcrores\b', 'crore', s)
    # Remove currency words/symbols
    s = re.sub(r'\brs\.?\s*', '', s)
    s = re.sub(r'[₹$€£]', '', s)
    # Remove trailing .00
    s = re.sub(r'\.00(?!\d)', '', s)
    # Remove commas
    s = s.replace(',', '')
    # Remove punctuation except decimal points (keep dot if between digits or adjacent to digits)
    s = re.sub(r'\.(?!\d)', '', s)
    s = re.sub(r'(?<!\d)\.', '', s)
    # Remove hyphens/dashes
    s = re.sub(r'[\-—–]', '', s)
    # Remove spaces
    s = re.sub(r'\s+', '', s)
    return s


REFUSAL_PHRASES = [
    "insufficient", "not available", "not found", "cannot answer",
    "no information", "not mentioned", "not provided", "unable to find",
    "not in the document", "i don't know", "i do not know",
    "not stated", "not specified", "no data", "context does not",
    "only answers questions about the uploaded", "don't have relevant information",
    "does not contain", "cannot be determined", "no relevant information",
]


def check_unanswerable(answer: str) -> bool:
    """An unanswerable question is correct only if the answer refuses and contains no invented number."""
    if not answer:
        return False
    ans_lower = answer.lower()
    if not any(p in ans_lower for p in REFUSAL_PHRASES):
        return False

    # Strip citations like 【...】 or [...] and timestamps
    cleaned = re.sub(r'【.*?】', '', answer)
    cleaned = re.sub(r'\[.*?\]', '', cleaned)
    cleaned = re.sub(r'\*Generated at:.*?\*', '', cleaned)
    # Check for invented numbers
    nums = re.findall(r'\b\d+(?:\.\d+)?\b', cleaned)
    return len(nums) == 0


def check_answer_correct(qid: str, gold_answers: List[Any], answer: str, answerable: bool = True) -> bool:
    """
    Check if system answer matches gold.
    - If unanswerable: refusal + no invented number.
    - If answerable:
      - S10 or any gold alternatives: either matches.
      - General list: all required gold items must appear in the answer.
    """
    if not answerable:
        return check_unanswerable(answer)

    if not answer:
        return False

    # S10: alternatives ('37.77 lakh' or '3777500')
    if qid == "S10" or (isinstance(gold_answers, list) and len(gold_answers) == 2 and qid == "S10"):
        return any(match_item(str(g), answer) for g in gold_answers)

    # General matching: support nested alternative lists, otherwise all items required
    for g in gold_answers:
        if isinstance(g, (list, tuple)):
            if not any(match_item(str(alt), answer) for alt in g):
                return False
        else:
            if not match_item(str(g), answer):
                return False

    return True


def find_ocr_line_for_gold(gold_answers: List[str], gold_page: Optional[int], context_text: Optional[str]) -> str:
    """Find the OCR line from the gold page if it is quoted in context/cache."""
    if not gold_page or not gold_answers:
        return "N/A"

    # 1. Search in provided context if available
    if context_text:
        for line in context_text.splitlines():
            line_str = line.strip()
            if not line_str:
                continue
            if any(match_item(str(g), line_str) for g in gold_answers):
                return line_str[:120]

    # 2. Check OCR cache directory
    ocr_dir = os.path.join(ROOT, "data", "ocr_cache")
    if os.path.isdir(ocr_dir):
        try:
            for fname in os.listdir(ocr_dir):
                if fname.endswith(".json") and f"_p{gold_page}_" in fname:
                    fpath = os.path.join(ocr_dir, fname)
                    with open(fpath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    text = data.get("text", "")
                    for line in text.splitlines():
                        line_str = line.strip()
                        if not line_str:
                            continue
                        if any(match_item(str(g), line_str) for g in gold_answers):
                            return line_str[:120]
        except Exception:
            pass

    return "Not quoted"


def determine_cause(retrieval_hit: Any, answerable: bool, correct: bool) -> str:
    if correct:
        return "N/A (Correct)"
    if not answerable:
        return "Answer did not refuse or contained invented numbers"
    if retrieval_hit is False:
        return "Retrieval miss: gold value not in saved context"
    return "Synthesis error: gold passage retrieved but model omitted or miscalculated answer"


def _is_retrieval_hit_success(rh: Any) -> bool:
    """Return True if retrieval_hit is True or a full fractional hit like '3/3'."""
    if rh is True:
        return True
    if isinstance(rh, str) and "/" in rh:
        try:
            num, den = rh.split("/")
            return int(num) == int(den) and int(den) > 0
        except Exception:
            return False
    return False


def score_results(
    results_path: str = RESULTS_FILE,
    golden_set_path: str = GOLDEN_SET,
    report_path: str = REPORT_FILE,
    doc_name: str = "Publicdisclosure_24082018040049PM.pdf",
) -> Dict[str, Any]:
    """
    Score ok rows and produce markdown report and per-question table.
    When rows have retrieval_only=True, scores retrieval_hit and pages_hit and
    skips answer correctness.
    """
    # Load gold questions
    with open(golden_set_path, "r", encoding="utf-8") as f:
        gold_questions = {q["id"]: q for q in json.load(f)}

    # Read results file (only ok rows)
    ok_rows = []
    if os.path.exists(results_path):
        with open(results_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue

                status = row.get("status")
                if not status:
                    # Legacy check
                    if not row.get("error") and not str(row.get("answer", "")).startswith("ERROR:"):
                        ans_cleaned = re.sub(r'\*Generated at:.*?\*', '', str(row.get("answer", ""))).strip()
                        if ans_cleaned or row.get("retrieval_only"):
                            status = "ok"
                            row["status"] = "ok"
                if status == "ok":
                    ok_rows.append(row)

    # Deduplicate ok rows by ID, keeping the latest row if re-run
    deduped_rows = {}
    for r in ok_rows:
        deduped_rows[r["id"]] = r
    ok_rows = list(deduped_rows.values())

    scored_items = []
    for row in ok_rows:
        qid = row["id"]
        g_item = gold_questions.get(qid, {})
        gold_answers = g_item.get("gold_answers", row.get("gold_answers", []))
        gold_page = g_item.get("gold_page", row.get("gold_page"))
        answerable = g_item.get("answerable", row.get("answerable", True))
        q_type = g_item.get("type", row.get("type", "unknown"))
        is_ret_only = bool(row.get("retrieval_only"))

        ans = row.get("answer", "")
        correct = None if is_ret_only else check_answer_correct(qid, gold_answers, ans, answerable)

        # Content-based retrieval hit check (gold value found in saved context text)
        pages_hit = row.get("pages_hit", [])
        if not answerable or gold_page is None:
            page_hit: Any = "n/a"
        else:
            page_hit = gold_page in pages_hit

        context_text = row.get("context") or row.get("retrieved_context") or ""
        ret_hit = None
        if not answerable:
            ret_hit = "n/a"
        elif not context_text:
            ret_hit = "n/a (old row)"
        else:
            if q_type == "list":
                found = sum(
                    1 for g in gold_answers
                    if (any(match_item(str(alt), context_text) for alt in g) if isinstance(g, (list, tuple))
                        else match_item(str(g), context_text))
                )
                tot = len(gold_answers)
                ret_hit = f"{found}/{tot}"
            elif qid == "S10":
                ret_hit = any(match_item(str(g), context_text) for g in gold_answers)
            else:
                ret_hit = all(
                    (any(match_item(str(alt), context_text) for alt in g) if isinstance(g, (list, tuple))
                     else match_item(str(g), context_text))
                    for g in gold_answers
                ) if gold_answers else False

        conf_level = row.get("conf_level", "unscored")
        if is_ret_only:
            if not answerable:
                cause = "N/A (Unanswerable)"
            elif not _is_retrieval_hit_success(ret_hit):
                cause = "Retrieval miss: gold value not in saved context"
            else:
                cause = "N/A (Retrieval only)"
        else:
            cause = determine_cause(ret_hit, answerable, bool(correct))
        ocr_quote = find_ocr_line_for_gold(gold_answers, gold_page, row.get("context"))

        scored_items.append({
            "id": qid,
            "type": q_type,
            "answerable": answerable,
            "question": g_item.get("question", row.get("question", "")),
            "answer": ans,
            "gold_answers": gold_answers,
            "gold_page": gold_page,
            "pages_hit": pages_hit,
            "page_hit": page_hit,
            "correct": correct,
            "retrieval_only": is_ret_only,
            "retrieval_hit": ret_hit,
            "conf_level": conf_level,
            "conf_score": row.get("conf_score"),
            "ocr_quote": ocr_quote,
            "cause": cause,
            "elapsed_s": row.get("elapsed_s", 0.0),
        })

    all_ret_only = bool(scored_items) and all(it["retrieval_only"] for it in scored_items)

    # Aggregations by type
    type_stats: Dict[str, Dict[str, Any]] = {}
    for item in scored_items:
        t = item["type"]
        if t not in type_stats:
            type_stats[t] = {
                "total": 0, "ans_total": 0, "correct": 0,
                "ret_hits": 0, "ret_eligible": 0,
                "page_hits": 0, "page_eligible": 0,
            }
        type_stats[t]["total"] += 1
        if item["correct"] is not None:
            type_stats[t]["ans_total"] += 1
            if item["correct"] is True:
                type_stats[t]["correct"] += 1
        rh = item["retrieval_hit"]
        if rh not in (None, "n/a", "n/a (old row)"):
            type_stats[t]["ret_eligible"] += 1
            if _is_retrieval_hit_success(rh):
                type_stats[t]["ret_hits"] += 1
        ph = item["page_hit"]
        if ph not in (None, "n/a"):
            type_stats[t]["page_eligible"] += 1
            if ph is True:
                type_stats[t]["page_hits"] += 1

    # Aggregations by confidence
    conf_stats: Dict[str, Dict[str, int]] = {}
    for item in scored_items:
        if item["correct"] is None:
            continue
        cl = item["conf_level"] or "unscored"
        if cl not in conf_stats:
            conf_stats[cl] = {"total": 0, "correct": 0}
        conf_stats[cl]["total"] += 1
        if item["correct"] is True:
            conf_stats[cl]["correct"] += 1

    # Wrong answers marked High confidence
    wrong_high = [it for it in scored_items if it["correct"] is False and str(it["conf_level"]).lower() == "high"]

    # Failures list (only from scored items, never missing questions)
    if all_ret_only:
        failures = [
            it for it in scored_items
            if it["retrieval_hit"] not in (None, "n/a", "n/a (old row)") and not _is_retrieval_hit_success(it["retrieval_hit"])
        ]
    else:
        failures = [
            it for it in scored_items
            if (it["correct"] is False) or (it["correct"] is None and it["retrieval_hit"] not in (None, "n/a", "n/a (old row)") and not _is_retrieval_hit_success(it["retrieval_hit"]))
        ]

    # Check for lite set or subset
    lite_ids = []
    lite_path = os.path.join(SNAP_DIR, "golden_lite_ids.json")
    if os.path.exists(lite_path):
        try:
            with open(lite_path, "r", encoding="utf-8") as f:
                lite_ids = json.load(f)
        except Exception:
            pass

    scored_ids = {it["id"] for it in scored_items}
    is_lite = bool(lite_ids and len(scored_items) == len(lite_ids) and scored_ids == set(lite_ids))

    if is_lite:
        subset_summary = f"{len(scored_items)} of {len(gold_questions)} questions scored (lite set)"
    elif len(scored_items) < len(gold_questions):
        subset_summary = f"{len(scored_items)} of {len(gold_questions)} questions scored (subset)"
    else:
        subset_summary = f"{len(scored_items)} of {len(gold_questions)} questions scored"

    if all_ret_only:
        subset_summary += " [retrieval-only]"

    print(f"\n{subset_summary}\n")

    # Compute totals
    total_all = len(scored_items)
    ans_total_all = sum(1 for it in scored_items if it["correct"] is not None)
    correct_all: Optional[int] = None if ans_total_all == 0 else sum(1 for it in scored_items if it["correct"] is True)
    ret_elig_items = [it for it in scored_items if it["retrieval_hit"] not in (None, "n/a", "n/a (old row)")]
    ret_hits_all = sum(1 for it in ret_elig_items if _is_retrieval_hit_success(it["retrieval_hit"]))
    ret_elig_all = len(ret_elig_items)
    page_elig_items = [it for it in scored_items if it["page_hit"] not in (None, "n/a")]
    page_hits_all = sum(1 for it in page_elig_items if it["page_hit"] is True)
    page_elig_all = len(page_elig_items)
    avg_elapsed_s = round(sum(float(it.get("elapsed_s") or 0.0) for it in scored_items) / total_all, 2) if total_all > 0 else 0.0

    tot_acc: Optional[float] = None if ans_total_all == 0 else (correct_all / ans_total_all * 100)
    tot_r_rate = (ret_hits_all / ret_elig_all * 100) if ret_elig_all > 0 else 0.0
    tot_p_rate = (page_hits_all / page_elig_all * 100) if page_elig_all > 0 else 0.0

    # Write golden_report.md
    report_lines = [
        f"# AuditMind Golden Evaluation Report",
        f"**Document**: `{doc_name}`",
        f"**Evaluated OK Questions**: {subset_summary}",
        "",
    ]
    if all_ret_only:
        report_lines.extend([
            "## 1. Retrieval & Page Hit Rate per Question Type (Retrieval-Only)",
            "",
            "| Type | Total | Pages Hit | Retrieval Hit Rate |",
            "| :--- | :---: | :---: | :---: |",
        ])
        for t, s in sorted(type_stats.items()):
            p_rate = (s["page_hits"] / s["page_eligible"] * 100) if s["page_eligible"] > 0 else 100.0
            r_rate = (s["ret_hits"] / s["ret_eligible"] * 100) if s["ret_eligible"] > 0 else 100.0
            p_str = f"{p_rate:.1f}% ({s['page_hits']}/{s['page_eligible']})" if s["page_eligible"] > 0 else "n/a"
            r_str = f"{r_rate:.1f}% ({s['ret_hits']}/{s['ret_eligible']})" if s["ret_eligible"] > 0 else "n/a"
            report_lines.append(f"| {t} | {s['total']} | {p_str} | {r_str} |")
        report_lines.append(
            f"| **TOTAL** | **{total_all}** | **{tot_p_rate:.1f}% ({page_hits_all}/{page_elig_all})** | **{tot_r_rate:.1f}% ({ret_hits_all}/{ret_elig_all})** |"
        )
        report_lines.append("")
    else:
        report_lines.extend([
            "## 1. Accuracy & Retrieval Hit Rate per Question Type",
            "",
            "| Type | Total | Correct | Accuracy | Retrieval Hit Rate |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for t, s in sorted(type_stats.items()):
            acc_str = f"{(s['correct'] / s['ans_total'] * 100):.1f}%" if s["ans_total"] > 0 else "n/a"
            corr_str = str(s["correct"]) if s["ans_total"] > 0 else "n/a"
            r_rate = (s["ret_hits"] / s["ret_eligible"] * 100) if s["ret_eligible"] > 0 else 100.0
            report_lines.append(f"| {t} | {s['total']} | {corr_str} | {acc_str} | {r_rate:.1f}% ({s['ret_hits']}/{s['ret_eligible']}) |")
        report_lines.append(
            f"| **TOTAL** | **{total_all}** | **{correct_all}** | **{tot_acc:.1f}%** | **{tot_r_rate:.1f}% ({ret_hits_all}/{ret_elig_all})** |"
        )
        report_lines.append("")

    report_lines.extend([
        "## 2. Confidence Level vs Correctness",
        "",
    ])
    if all_ret_only:
        report_lines.append("Skipped in retrieval-only mode (answer synthesis not run).")
        report_lines.append("")
    else:
        report_lines.extend([
            "| Confidence Level | Total | Correct | Accuracy |",
            "| :--- | :---: | :---: | :---: |",
        ])
        for cl, cs in sorted(conf_stats.items()):
            c_acc = (cs["correct"] / cs["total"] * 100) if cs["total"] > 0 else 0.0
            report_lines.append(f"| {cl} | {cs['total']} | {cs['correct']} | {c_acc:.1f}% |")
        report_lines.append("")

    report_lines.extend([
        "## 3. High Confidence Failures (Silent Hallucinations / Errors)",
        "",
    ])
    if all_ret_only:
        report_lines.append("Skipped in retrieval-only mode.")
    elif wrong_high:
        for wh in wrong_high:
            report_lines.append(f"- **{wh['id']}**: {wh['question']}")
            report_lines.append(f"  - Gold: `{wh['gold_answers']}`")
            report_lines.append(f"  - System: `{wh['answer'][:150]}`")
    else:
        report_lines.append("None. (0 wrong answers were marked High confidence)")
    report_lines.append("")

    report_lines.extend([
        "## 4. Failed Questions Details",
        "",
        "| ID | Type | Gold Answer | Conf | Retrieval Hit | One-Line Cause | OCR Line from Gold Page |",
        "| :--- | :--- | :--- | :---: | :---: | :--- | :--- |",
    ])
    for f_item in failures:
        g_ans_str = ", ".join(f_item["gold_answers"]) if f_item["gold_answers"] else "(unanswerable)"
        if f_item["retrieval_hit"] is True:
            ret_str = "Yes"
        elif f_item["retrieval_hit"] is False:
            ret_str = "No"
        else:
            ret_str = str(f_item["retrieval_hit"])
        ocr_disp = f_item["ocr_quote"].replace("|", "\\|")
        report_lines.append(f"| {f_item['id']} | {f_item['type']} | {g_ans_str} | {f_item['conf_level']} | {ret_str} | {f_item['cause']} | {ocr_disp} |")
    report_lines.append("")

    report_dir = os.path.dirname(os.path.abspath(report_path))
    if report_dir:
        os.makedirs(report_dir, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")
    print(f"Report written to {report_path}\n")

    # Print context check for every failed row: whether gold value was found in saved context (yes, no, or n/a)
    if failures:
        print("\nFailed questions context check:")
        for f_item in failures:
            qid = f_item["id"]
            rh = f_item["retrieval_hit"]
            if not f_item.get("answerable", True) or f_item.get("gold_page") is None or rh == "n/a (old row)":
                ctx_check = "n/a"
            elif _is_retrieval_hit_success(rh):
                ctx_check = "yes"
            elif rh is False or (isinstance(rh, str) and "/" in rh and int(rh.split("/")[0]) == 0):
                ctx_check = "no"
            else:
                ctx_check = "no" if rh is False else ("yes" if rh else "n/a")
            print(f"  {qid:3s}: gold value found in saved context: {ctx_check}")

    # Print Per-Question Table
    if all_ret_only:
        print("=" * 95)
        print(f"{'ID':4s} | {'Type':12s} | {'GoldPg':6s} | {'PageHit':7s} | {'RetHit':8s} | {'Time':6s} | {'Pages Hit':30s}")
        print("-" * 95)
        for it in scored_items:
            gp_sym = str(it["gold_page"]) if it["gold_page"] is not None else "n/a"
            ph_sym = "YES" if it["page_hit"] is True else ("NO" if it["page_hit"] is False else str(it["page_hit"]))
            rh_sym = "YES" if it["retrieval_hit"] is True else ("NO" if it["retrieval_hit"] is False else str(it["retrieval_hit"]))
            pages_disp = str(it["pages_hit"])[:30]
            print(f"{it['id']:4s} | {it['type']:12s} | {gp_sym:6s} | {ph_sym:7s} | {rh_sym:8s} | {it['elapsed_s']:5.1f}s | {pages_disp:30s}")
        print("=" * 95)
        print(f"Totals: PageHit={page_hits_all}/{page_elig_all} ({tot_p_rate:.1f}%), RetHit={ret_hits_all}/{ret_elig_all} ({tot_r_rate:.1f}%), Avg={avg_elapsed_s:.2f}s/q")
    else:
        print("=" * 115)
        print(f"{'ID':4s} | {'Type':12s} | {'Correct':7s} | {'Conf':10s} | {'RetHit':12s} | {'Time':6s} | {'Gold Answer':25s} | {'System Answer (trunc)':30s}")
        print("-" * 115)
        for it in scored_items:
            c_sym = "N/A" if it["correct"] is None else ("YES" if it["correct"] else "NO")
            if it["retrieval_hit"] is True:
                rh_sym = "YES"
            elif it["retrieval_hit"] is False:
                rh_sym = "NO"
            else:
                rh_sym = str(it["retrieval_hit"])
            g_disp = (", ".join(it["gold_answers"]) if it["gold_answers"] else "(refuse)")[:25]
            clean_ans = re.sub(r'[\r\n]+', ' ', it["answer"]).strip()
            a_disp = clean_ans[:30]
            print(f"{it['id']:4s} | {it['type']:12s} | {c_sym:7s} | {it['conf_level']:10s} | {rh_sym:12s} | {it['elapsed_s']:5.1f}s | {g_disp:25s} | {a_disp:30s}")
        print("=" * 115)

    return {
        "total_scored": total_all,
        "correct": correct_all,
        "accuracy": tot_acc,
        "retrieval_only": all_ret_only,
        "retrieval_hits": ret_hits_all,
        "retrieval_eligible": ret_elig_all,
        "retrieval_hit_rate": tot_r_rate,
        "page_hits": page_hits_all,
        "page_eligible": page_elig_all,
        "page_hit_rate": tot_p_rate,
        "avg_elapsed_s": avg_elapsed_s,
        "failures_count": len(failures),
        "wrong_high_count": len(wrong_high),
    }


def main():
    parser = argparse.ArgumentParser(description="AuditMind Golden Evaluation Offline Scorer")
    parser.add_argument("--results", type=str, default=RESULTS_FILE, help="Path to results JSONL file (default: eval_snapshot/golden_results.jsonl)")
    parser.add_argument("--report", type=str, default=REPORT_FILE, help="Path to output markdown report (default: eval_snapshot/golden_report.md)")
    args = parser.parse_args()
    score_results(results_path=args.results, report_path=args.report)


if __name__ == "__main__":
    main()
