"""
AuditMind Confidence Badge Calibration Script
============================================

Usage:
  1. Set environment variables ADMIN_USERNAME and ADMIN_PASSWORD (or put them in .env):
       set ADMIN_USERNAME=admin
       set ADMIN_PASSWORD=your_secure_password
     Optionally configure BASE_URL if the server runs on a non-default host or port:
       set BASE_URL=http://127.0.0.1:8000
  2. Start the AuditMind server:
       uvicorn main:app --reload --port 8000
  3. Run this calibration script:
       # Default question set (TestCorp):
       python eval_snapshot/calibrate_confidence.py
       # Custom question set (e.g. Savani Financials Limited):
       python eval_snapshot/calibrate_confidence.py --questions eval_snapshot/questions_savani.json

Note:
  This script uses about 30 language model calls from the free tier.
  Rate limiting and backoff (4s baseline delay, 10s/20s/40s backoffs on 429/500/502/503)
  are applied to prevent quota exhaustion.
  Results are checkpointed incrementally to confidence_runs[_<stem>].json,
  enabling safe resumption on failure without repeating completed questions.
"""

import os
import sys
import time
import json
import re
import csv
import math
import datetime
import argparse
from typing import List, Dict, Any, Optional, Tuple
import requests

# Load .env if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
RUNS_PATH = os.path.join(SCRIPT_DIR, "confidence_runs.json")
CSV_PATH = os.path.join(SCRIPT_DIR, "confidence_results.csv")
REPORT_PATH = os.path.join(SCRIPT_DIR, "confidence_report.md")

# Configuration
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")
BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:8000").rstrip("/")

RETRY_STATUSES = {429, 500, 502, 503}
BACKOFF_DELAYS = [10, 20, 40]
BASE_DELAY_SECONDS = 4.0

# 29 Default Evaluation Questions (all about synthetic TestCorp report)
QUESTIONS: List[Dict[str, Any]] = [
    # 20 Fact Questions
    {
        "q": "What was the total revenue for FY 2025-26?",
        "kind": "fact",
        "expect_all": ["842"],
        "expect_any": [],
    },
    {
        "q": "What was the net profit after tax?",
        "kind": "fact",
        "expect_all": ["96"],
        "expect_any": [],
    },
    {
        "q": "What was the earnings per share?",
        "kind": "fact",
        "expect_all": ["14.20"],
        "expect_any": [],
    },
    {
        "q": "What was the final dividend recommended?",
        "kind": "fact",
        "expect_all": ["3.50"],
        "expect_any": [],
    },
    {
        "q": "Who is the statutory auditor?",
        "kind": "fact",
        "expect_all": ["Sharma Associates"],
        "expect_any": [],
    },
    {
        "q": "Who chairs the Audit Committee?",
        "kind": "fact",
        "expect_all": ["Ramesh Iyer"],
        "expect_any": [],
    },
    {
        "q": "What was the employee attrition rate?",
        "kind": "fact",
        "expect_all": ["19.2"],
        "expect_any": [],
    },
    {
        "q": "What acquisition was approved after year end?",
        "kind": "fact",
        "expect_all": ["62", "31"],
        "expect_any": [],
    },
    {
        "q": "What did the auditors highlight in the Emphasis of Matter?",
        "kind": "fact",
        "expect_all": ["Note 28"],
        "expect_any": [],
    },
    {
        "q": "What were the key audit matters?",
        "kind": "fact",
        "expect_all": [],
        "expect_any": ["revenue recognition", "deferred tax"],
    },
    {
        "q": "What makes up the INR 22.4 crore contingent liabilities?",
        "kind": "fact",
        "expect_all": ["18.6", "2.8"],
        "expect_any": [],
    },
    {
        "q": "What were the related party transactions?",
        "kind": "fact",
        "expect_all": ["TestCorp Consulting", "4.3"],
        "expect_any": [],
    },
    {
        "q": "What were the capital commitments?",
        "kind": "fact",
        "expect_all": ["6.2"],
        "expect_any": [],
    },
    {
        "q": "What was the customer concentration from top five clients?",
        "kind": "fact",
        "expect_all": ["34"],
        "expect_any": [],
    },
    {
        "q": "What was the share of revenue in US dollars?",
        "kind": "fact",
        "expect_all": ["41"],
        "expect_any": [],
    },
    {
        "q": "What was the GST disputed demand?",
        "kind": "fact",
        "expect_all": ["18.6"],
        "expect_any": [],
    },
    {
        "q": "What were the total assets?",
        "kind": "fact",
        "expect_all": ["1340"],
        "expect_any": [],
    },
    {
        "q": "What was the internal audit observation?",
        "kind": "fact",
        "expect_all": [],
        "expect_any": ["vendor advances", "reconciliation"],
    },
    {
        "q": "How many times did the Audit Committee meet?",
        "kind": "fact",
        "expect_all": [],
        "expect_any": ["four", "4 "],
    },
    {
        "q": "What is the dividend face value?",
        "kind": "fact",
        "expect_all": ["2"],
        "expect_any": [],
    },
    # 3 Derived Questions
    {
        "q": "What was the EBITDA margin?",
        "kind": "derived",
        "expect_all": [],
        "expect_any": [],
    },
    {
        "q": "What was the percentage growth in total assets?",
        "kind": "derived",
        "expect_all": [],
        "expect_any": [],
    },
    {
        "q": "What was the combined total of GST and income tax disputes?",
        "kind": "derived",
        "expect_all": [],
        "expect_any": [],
    },
    # 6 Refusal Questions
    {
        "q": "What was the audit fee paid to statutory auditors?",
        "kind": "refusal",
        "expect_all": [],
        "expect_any": [],
    },
    {
        "q": "What are the cybersecurity risks?",
        "kind": "refusal",
        "expect_all": [],
        "expect_any": [],
    },
    {
        "q": "What was the CEO salary?",
        "kind": "refusal",
        "expect_all": [],
        "expect_any": [],
    },
    {
        "q": "What is the capital of France?",
        "kind": "refusal",
        "expect_all": [],
        "expect_any": [],
    },
    {
        "q": "Who are the competitors?",
        "kind": "refusal",
        "expect_all": [],
        "expect_any": [],
    },
    {
        "q": "How many employees does the company have?",
        "kind": "refusal",
        "expect_all": [],
        "expect_any": [],
    },
]


def normalize_text(text: str) -> str:
    """
    Normalise text by lowercasing and removing commas, INR, Rs, and the rupee sign,
    collapsing multiple whitespace, and padding with spaces for safe boundary matching.
    """
    if not text:
        return ""
    t = text.lower()
    t = t.replace("’", "'").replace("‘", "'")
    t = t.replace(",", "")
    t = t.replace("₹", "")
    t = re.sub(r"\brs\.|\brs\b|\binr\b|\binr(?=\d)", " ", t)
    collapsed = re.sub(r"\s+", " ", t).strip()
    return f" {collapsed} "


def label_correctness(item: Dict[str, Any]) -> str:
    """
    Auto-label correctness: returns 'Y', 'N', '-', or '?'.
    - fact: 'Y' if all expect_all strings (normalised) are present, or any expect_any string is present.
    - refusal: 'Y' if response contains "don't have relevant information" or "do not have relevant information".
    - derived: '-' (has no correct label: must never reach level 'high').
    - review: no automatic label. Use manual_correct ('Y' or 'N') if present, otherwise '?'.
    """
    kind = item.get("kind")
    resp = item.get("response") or ""
    norm_resp = normalize_text(resp)

    if kind == "fact":
        expect_all = item.get("expect_all", [])
        expect_any = item.get("expect_any", [])

        if expect_all:
            all_ok = all(normalize_text(exp).strip() in norm_resp for exp in expect_all)
            return "Y" if all_ok else "N"
        elif expect_any:
            any_ok = any(
                (exp.lower() in norm_resp) if exp.endswith(" ") else (normalize_text(exp).strip() in norm_resp)
                for exp in expect_any
            )
            return "Y" if any_ok else "N"
        return "N"

    elif kind == "refusal":
        if "don't have relevant information" in norm_resp or "do not have relevant information" in norm_resp:
            return "Y"
        return "N"

    elif kind == "derived":
        return "-"

    elif kind == "review":
        manual = item.get("manual_correct")
        if manual:
            manual_str = str(manual).strip().upper()
            if manual_str in ("Y", "N"):
                return manual_str
        return "?"

    return "-"


def login(session: requests.Session, base_url: str) -> bool:
    """Log in through POST /api/auth/login and store session cookie."""
    if not ADMIN_PASSWORD:
        print("Error: ADMIN_PASSWORD environment variable is not set.")
        print("Please set ADMIN_USERNAME and ADMIN_PASSWORD before running this script.")
        return False

    login_url = f"{base_url}/api/auth/login"
    try:
        resp = session.post(
            login_url,
            json={"username": ADMIN_USERNAME, "password": ADMIN_PASSWORD},
            timeout=15,
        )
        if resp.status_code == 200:
            print(f"Successfully authenticated as '{ADMIN_USERNAME}'.")
            return True
        else:
            print(f"Error: Login failed with HTTP {resp.status_code}.")
            print("Please check that the server is running and credentials are correct.")
            return False
    except requests.RequestException as e:
        print(f"Error: Unable to connect to server at {base_url}: {e}")
        print("Please ensure the AuditMind server is running.")
        return False


def ask_question_with_retry(
    session: requests.Session,
    base_url: str,
    question: str,
    doc_ids: Optional[Any] = None,
) -> Tuple[Optional[dict], Optional[str]]:
    """
    Call POST /ask with required JSON payload.
    Retries up to 3 times on HTTP 429, 500, 502, 503 with 10s, 20s, 40s delays.
    If doc_ids is present, passes selected_doc_ids to filter documents.
    """
    url = f"{base_url}/ask"
    selected_docs = None
    if doc_ids:
        selected_docs = doc_ids if isinstance(doc_ids, list) else [doc_ids]

    payload = {
        "question": question,
        "history": [],
        "document_id": None,
        "selected_doc_ids": selected_docs,
        "skip_cache": True,
        "regenerate": False,
    }

    last_err = None
    for attempt in range(len(BACKOFF_DELAYS) + 1):
        try:
            resp = session.post(url, json=payload, timeout=90)
            if resp.status_code == 200:
                return resp.json(), None
            elif resp.status_code in RETRY_STATUSES:
                last_err = f"HTTP {resp.status_code}: {resp.text[:120]}"
                if attempt < len(BACKOFF_DELAYS):
                    delay = BACKOFF_DELAYS[attempt]
                    print(f"    [Retry {attempt + 1}/3] HTTP {resp.status_code}. Waiting {delay}s...")
                    time.sleep(delay)
                    continue
                else:
                    break
            else:
                last_err = f"HTTP {resp.status_code}: {resp.text[:120]}"
                break
        except requests.RequestException as e:
            last_err = f"RequestException: {str(e)}"
            if attempt < len(BACKOFF_DELAYS):
                delay = BACKOFF_DELAYS[attempt]
                print(f"    [Retry {attempt + 1}/3] Connection error. Waiting {delay}s...")
                time.sleep(delay)
                continue
            else:
                break

    return None, last_err


def load_runs(runs_path: str = RUNS_PATH) -> List[Dict[str, Any]]:
    """Load existing runs from JSON checkpoint file if available."""
    if os.path.exists(runs_path):
        try:
            with open(runs_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    return data
        except Exception as e:
            print(f"Warning: Failed to load existing runs from {runs_path}: {e}")
    return []


def save_runs(runs: List[Dict[str, Any]], runs_path: str = RUNS_PATH):
    """Save raw results to JSON checkpoint file."""
    os.makedirs(os.path.dirname(runs_path), exist_ok=True)
    with open(runs_path, "w", encoding="utf-8") as f:
        json.dump(runs, f, indent=2, ensure_ascii=False)


def reconstruct_level(item: Dict[str, Any], high_threshold: int, med_threshold: int) -> str:
    """
    Simulate confidence level exactly as core/confidence.py does.
    Copied directly from core/confidence.py (lines 495-549):
      1. Hard rules applied first (forces level "low"):
         - Ungrounded numbers > 0 (len(numbers_ungrounded) > 0)
         - No citations (cited_sources == 0 or citation_coverage == 0)
         - Best score below CONF_LOW_LOGIT (-4.0)
      2. If hard rules do not fire:
         - "high" if raw_score >= HIGH and (supporting_chunks >= 2 or margin >= 2.0)
         - "medium" if raw_score >= MEDIUM
         - "low" otherwise
    Special cases:
      - "verified", "no_evidence", "unscored" retain their status.
    """
    conf = item.get("confidence") or {}
    level_orig = conf.get("level")
    if level_orig == "verified":
        return "verified"
    if level_orig == "no_evidence":
        return "no_evidence"
    if level_orig == "unscored":
        return "unscored"

    signals = conf.get("signals") or {}
    numbers_ungrounded = signals.get("numbers_ungrounded", [])
    cited_sources = signals.get("cited_sources")
    if cited_sources is None:
        cited_sources = 1 if signals.get("citation_coverage", 0) > 0 else 0

    cov = signals.get("citation_coverage")
    best_score = signals.get("top_score")
    raw_score = signals.get("raw_score")
    if raw_score is None:
        raw_score = conf.get("score")

    supp = signals.get("supporting_chunks", 0) or 0
    margin = signals.get("margin", 0.0) or 0.0

    # If missing scores (e.g. refusal / no_evidence / unscored)
    if best_score is None or raw_score is None:
        return "low"

    # 1. Hard rules (force level "low"):
    if cited_sources == 0 or cov == 0 or cov == 0.0:
        return "low"
    if len(numbers_ungrounded) > 0:
        return "low"
    if best_score < -4.0:
        return "low"

    # 2. Level determination
    if raw_score >= high_threshold and (supp >= 2 or margin >= 2.0):
        return "high"
    elif raw_score >= med_threshold:
        return "medium"
    else:
        return "low"


def run_threshold_grid_search(valid_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Grid search candidate thresholds:
      HIGH: 50 to 90 step 5
      MEDIUM: 20 to 60 step 5 (where MEDIUM < HIGH)
    Reports:
      wrong_at_high, derived_at_high, wrong_at_med,
      correct_facts_hi_med, correct_facts_high, correct_facts_med, correct_facts_low,
      dist (Euclidean distance to target baseline 70, 45).
    Rows with '?' are excluded from safety and fact counts.
    """
    high_range = list(range(50, 95, 5))
    med_range = list(range(20, 65, 5))

    grid_results = []
    for high in high_range:
        for med in med_range:
            if med >= high:
                continue

            wrong_at_high = 0
            derived_at_high = 0
            wrong_at_med = 0
            correct_facts_high = 0
            correct_facts_med = 0
            correct_facts_low = 0
            wrong_high_items = []

            for item in valid_items:
                lvl = reconstruct_level(item, high, med)
                correct = item.get("correct")
                kind = item.get("kind")

                if lvl == "high":
                    if correct == "N":
                        wrong_at_high += 1
                        wrong_high_items.append(item)
                    if kind == "derived":
                        derived_at_high += 1
                        wrong_high_items.append(item)
                    if kind == "fact" and correct == "Y":
                        correct_facts_high += 1
                elif lvl == "medium":
                    if correct == "N":
                        wrong_at_med += 1
                    if kind == "fact" and correct == "Y":
                        correct_facts_med += 1
                else:  # low / no_evidence / unscored
                    if kind == "fact" and correct == "Y":
                        correct_facts_low += 1

            correct_facts_hi_med = correct_facts_high + correct_facts_med
            dist = math.sqrt((high - 70) ** 2 + (med - 45) ** 2)
            wrong_at_med_or_high = wrong_at_high + derived_at_high + wrong_at_med

            grid_results.append({
                "high": high,
                "medium": med,
                "wrong_at_high": wrong_at_high,
                "derived_at_high": derived_at_high,
                "wrong_at_med": wrong_at_med,
                "wrong_at_med_or_high": wrong_at_med_or_high,
                "correct_facts_hi_med": correct_facts_hi_med,
                "correct_facts_high": correct_facts_high,
                "correct_facts_med": correct_facts_med,
                "correct_facts_low": correct_facts_low,
                "dist": dist,
                "wrong_high_items": wrong_high_items,
            })

    return grid_results


def pair_ranking_key(r: Dict[str, Any]):
    """
    Ranking order for pairs:
      (a) zero wrong at High
      (b) zero derived at High
      (c) most correct facts at High plus Medium
      (d) fewest wrong at Medium
      (e) if still tied, choose pair closest to HIGH 70 and MEDIUM 45
    """
    return (
        r["wrong_at_high"] == 0,       # (a) True > False
        r["derived_at_high"] == 0,     # (b) True > False
        r["correct_facts_hi_med"],     # (c) Most correct facts at High + Medium
        -r["wrong_at_med"],            # (d) Fewest wrong at Medium
        -r["dist"],                    # (e) Closest to (70, 45)
        -r["wrong_at_high"],           # Fallback if wrong_at_high > 0
        -r["derived_at_high"],         # Fallback if derived_at_high > 0
        r["high"],                     # Deterministic tie-breaker
        r["medium"],
    )


def main():
    parser = argparse.ArgumentParser(description="AuditMind Confidence Badge Calibration")
    parser.add_argument(
        "--questions",
        type=str,
        default=None,
        help="Path to questions JSON file (fields: question, kind, expect_any, expect_all, note, manual_correct, doc_ids)",
    )
    args = parser.parse_args()

    # Determine question set and output file paths
    if args.questions:
        q_path = args.questions
        if not os.path.isabs(q_path):
            if not os.path.exists(q_path):
                alt = os.path.join(SCRIPT_DIR, q_path)
                if os.path.exists(alt):
                    q_path = alt
        if not os.path.exists(q_path):
            print(f"Error: Questions file not found at: {q_path}")
            sys.exit(1)

        try:
            with open(q_path, "r", encoding="utf-8") as f:
                raw_questions = json.load(f)
        except Exception as e:
            print(f"Error reading {q_path}: {e}")
            sys.exit(1)

        if not isinstance(raw_questions, list):
            print(f"Error: Questions file {q_path} must contain a JSON list.")
            sys.exit(1)

        questions_to_use = []
        for item in raw_questions:
            q_text = (item.get("question") or item.get("q") or "").strip()
            questions_to_use.append({
                "q": q_text,
                "question": q_text,
                "kind": item.get("kind", "fact"),
                "expect_all": item.get("expect_all", []),
                "expect_any": item.get("expect_any", []),
                "note": item.get("note", ""),
                "manual_correct": item.get("manual_correct"),
                "doc_ids": item.get("doc_ids"),
            })

        stem = os.path.splitext(os.path.basename(q_path))[0]
        runs_path = os.path.join(SCRIPT_DIR, f"confidence_runs_{stem}.json")
        csv_path = os.path.join(SCRIPT_DIR, f"confidence_results_{stem}.csv")
        report_path = os.path.join(SCRIPT_DIR, f"confidence_report_{stem}.md")
    else:
        questions_to_use = QUESTIONS
        runs_path = RUNS_PATH
        csv_path = CSV_PATH
        report_path = REPORT_PATH

    print("=" * 80)
    print("AuditMind Confidence Badge Calibration")
    print("=" * 80)
    print(f"Target URL: {BASE_URL}")
    print(f"Questions: {len(questions_to_use)} items" + (f" (from {args.questions})" if args.questions else " (default)"))
    print(f"Runs checkpoint: {runs_path}")
    print(f"CSV results:     {csv_path}")
    print(f"Markdown report: {report_path}")

    runs = load_runs(runs_path)
    completed_runs = {}
    for r in runs:
        if r.get("status") == "ok":
            key = (r.get("q") or r.get("question") or "").strip()
            if key:
                completed_runs[key] = r
    print(f"Loaded {len(completed_runs)} already completed question runs from cache.")

    # Check if there are missing questions requiring server calls
    missing_questions = [
        q for q in questions_to_use
        if (q.get("q") or q.get("question") or "").strip() not in completed_runs
    ]
    session = None
    if missing_questions:
        session = requests.Session()
        if not login(session, BASE_URL):
            sys.exit(1)
    else:
        print("All questions are present in cache. Re-running analysis without new server calls.")

    # Execute questions
    for idx, q_item in enumerate(questions_to_use, 1):
        q_text = (q_item.get("q") or q_item.get("question") or "").strip()
        kind = q_item.get("kind", "fact")
        doc_ids = q_item.get("doc_ids")

        if q_text in completed_runs:
            print(f"[{idx:02d}/{len(questions_to_use)}] (Resumed) {q_text[:45]}...")
            continue

        print(f"[{idx:02d}/{len(questions_to_use)}] Asking: {q_text[:45]}... (kind={kind})")
        data, err = ask_question_with_retry(session, BASE_URL, q_text, doc_ids=doc_ids)

        if data is not None:
            record = {
                "q": q_text,
                "question": q_text,
                "kind": kind,
                "expect_all": q_item.get("expect_all", []),
                "expect_any": q_item.get("expect_any", []),
                "note": q_item.get("note", ""),
                "manual_correct": q_item.get("manual_correct"),
                "doc_ids": q_item.get("doc_ids"),
                "response": data.get("response", ""),
                "confidence": data.get("confidence"),
                "cached": data.get("cached", False),
                "status": "ok",
                "timestamp": datetime.datetime.now().isoformat(),
            }
            conf_obj = record.get("confidence") or {}
            print(f"    -> Level: {conf_obj.get('level')} | Score: {conf_obj.get('score')}")
        else:
            record = {
                "q": q_text,
                "question": q_text,
                "kind": kind,
                "expect_all": q_item.get("expect_all", []),
                "expect_any": q_item.get("expect_any", []),
                "note": q_item.get("note", ""),
                "manual_correct": q_item.get("manual_correct"),
                "doc_ids": q_item.get("doc_ids"),
                "response": "",
                "confidence": None,
                "cached": False,
                "status": "error",
                "error_message": err,
                "timestamp": datetime.datetime.now().isoformat(),
            }
            print(f"    -> Failed with error: {err}")

        # Update or append
        existing_idx = next(
            (i for i, r in enumerate(runs) if (r.get("q") or r.get("question") or "").strip() == q_text),
            None,
        )
        if existing_idx is not None:
            runs[existing_idx] = record
        else:
            runs.append(record)

        save_runs(runs, runs_path)
        time.sleep(BASE_DELAY_SECONDS)

    # Process and auto-label
    valid_items = []
    error_items = []

    for r in runs:
        if r.get("status") == "error":
            error_items.append(r)
            continue

        r_text = (r.get("q") or r.get("question") or "").strip()
        q_match = next(
            (q for q in questions_to_use if (q.get("q") or q.get("question") or "").strip() == r_text),
            None,
        )
        if q_match:
            if "expect_all" not in r or q_match.get("expect_all"):
                r["expect_all"] = q_match.get("expect_all", [])
            if "expect_any" not in r or q_match.get("expect_any"):
                r["expect_any"] = q_match.get("expect_any", [])
            if "kind" not in r or q_match.get("kind"):
                r["kind"] = q_match.get("kind", "fact")
            if q_match.get("note"):
                r["note"] = q_match.get("note")
            if q_match.get("manual_correct"):
                r["manual_correct"] = q_match.get("manual_correct")
            if q_match.get("doc_ids"):
                r["doc_ids"] = q_match.get("doc_ids")

        r["correct"] = label_correctness(r)
        valid_items.append(r)

    print("\n" + "=" * 80)
    print("EVALUATION RESULTS TABLE")
    print("=" * 80)

    # Table rows
    table_rows = []
    for item in valid_items:
        conf = item.get("confidence") or {}
        signals = conf.get("signals") or {}

        best_score = signals.get("top_score")
        best_str = f"{best_score:.2f}" if isinstance(best_score, (int, float)) else "-"

        margin = signals.get("margin")
        margin_str = f"{margin:.2f}" if isinstance(margin, (int, float)) else "-"

        cov = signals.get("citation_coverage")
        cov_str = f"{cov:.2f}" if isinstance(cov, (int, float)) else "-"

        score_val = conf.get("score")
        score_str = str(score_val) if score_val is not None else "-"

        raw_val = signals.get("raw_score")
        raw_str = str(raw_val) if raw_val is not None else (str(score_val) if score_val is not None else "-")

        supp = signals.get("supporting_chunks", 0) or 0
        unfound = len(signals.get("numbers_ungrounded", []))
        q_display = item.get("question") or item.get("q", "")

        table_rows.append({
            "question": q_display,
            "kind": item.get("kind", ""),
            "level": conf.get("level", "-"),
            "score": score_str,
            "raw_score": raw_str,
            "best_score": best_str,
            "margin": margin_str,
            "supporting_passages": supp,
            "citation_coverage": cov_str,
            "numbers_not_found_count": unfound,
            "correct": item.get("correct", "-"),
            "note": item.get("note", ""),
            "response": item.get("response", ""),
        })

    # Print ASCII table
    header_fmt = "{:<45} | {:<7} | {:<8} | {:>5} | {:>5} | {:>6} | {:>6} | {:>4} | {:>6} | {:>7} | {:^7}"
    row_fmt = "{:<45} | {:<7} | {:<8} | {:>5} | {:>5} | {:>6} | {:>6} | {:>4} | {:>6} | {:>7} | {:^7}"

    print(header_fmt.format(
        "Question", "Kind", "Level", "Score", "Raw", "Best", "Margin", "Supp", "Cov", "Unfound", "Correct"
    ))
    print("-" * 126)
    for r in table_rows:
        print(row_fmt.format(
            r["question"][:45],
            r["kind"],
            r["level"],
            r["score"],
            r["raw_score"],
            r["best_score"],
            r["margin"],
            str(r["supporting_passages"]),
            r["citation_coverage"],
            str(r["numbers_not_found_count"]),
            r["correct"],
        ))

    # Print Review Questions section (Requirement 3)
    review_items = [item for item in valid_items if item.get("kind") == "review"]
    if review_items:
        print("\n" + "=" * 80)
        print("REVIEW QUESTIONS (First 400 characters of answer, level, and score)")
        print("=" * 80)
        for idx, rev in enumerate(review_items, 1):
            q_text = rev.get("question") or rev.get("q", "")
            conf = rev.get("confidence") or {}
            lvl = conf.get("level", "-")
            sc = conf.get("score")
            sc_str = str(sc) if sc is not None else "-"
            resp = rev.get("response") or ""
            ans_excerpt = resp[:400]
            correct_val = rev.get("correct", "?")
            note_str = f" | Note: {rev.get('note')}" if rev.get("note") else ""
            print(f"\n[{idx}] {q_text}")
            print(f"    Level: {lvl} | Score: {sc_str} | Correct: {correct_val}{note_str}")
            print(f"    Answer (first 400 chars):")
            print(f"    {ans_excerpt}")

    # Save CSV
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "question",
            "kind",
            "level",
            "score",
            "raw_score",
            "best_score",
            "margin",
            "supporting_passages",
            "citation_coverage",
            "numbers_not_found_count",
            "correct",
        ])
        for r in table_rows:
            writer.writerow([
                r["question"],
                r["kind"],
                r["level"],
                r["score"],
                r["raw_score"],
                r["best_score"],
                r["margin"],
                r["supporting_passages"],
                r["citation_coverage"],
                r["numbers_not_found_count"],
                r["correct"],
            ])
    print(f"\nSaved CSV results to: {csv_path}")

    # Analysis 7a: Confusion table (Excluding derived and unlabelled '?' items)
    print("\n" + "=" * 80)
    print("CONFUSION MATRIX (Items with Y/N correctness label, excluding '?')")
    print("=" * 80)

    levels_order = ["high", "medium", "low", "no_evidence", "unscored"]
    confusion_data = []
    tot_correct = 0
    tot_wrong = 0

    print(f"{'Level':<14} | {'Correct (Y)':>12} | {'Wrong (N)':>10} | {'Total':>8}")
    print("-" * 52)
    for lvl in levels_order:
        cY = sum(
            1 for item in valid_items
            if item.get("correct") == "Y"
            and (item.get("confidence") or {}).get("level") == lvl
        )
        wN = sum(
            1 for item in valid_items
            if item.get("correct") == "N"
            and (item.get("confidence") or {}).get("level") == lvl
        )
        subtot = cY + wN
        tot_correct += cY
        tot_wrong += wN
        confusion_data.append({"level": lvl, "correct": cY, "wrong": wN, "total": subtot})
        print(f"{lvl:<14} | {cY:>12} | {wN:>10} | {subtot:>8}")

    print("-" * 52)
    print(f"{'Total':<14} | {tot_correct:>12} | {tot_wrong:>10} | {tot_correct + tot_wrong:>8}")

    # Analysis 7b: Key safety metrics (Rows with '?' are excluded)
    print("\n" + "=" * 80)
    print("KEY SAFETY METRICS")
    print("=" * 80)
    wrong_at_high = sum(
        1 for item in valid_items
        if item.get("correct") == "N" and (item.get("confidence") or {}).get("level") == "high"
    )
    wrong_at_medium = sum(
        1 for item in valid_items
        if item.get("correct") == "N" and (item.get("confidence") or {}).get("level") == "medium"
    )
    derived_at_high = sum(
        1 for item in valid_items
        if item.get("kind") == "derived" and (item.get("confidence") or {}).get("level") == "high"
    )
    total_unsafe_high = wrong_at_high + derived_at_high

    print(f"- Wrong answers (correct = N) at level HIGH:   {wrong_at_high}")
    print(f"- Wrong answers (correct = N) at level MEDIUM: {wrong_at_medium}")
    print(f"- Derived questions at level HIGH:             {derived_at_high} (Target: 0)")
    print(f"- Total unsafe answers at HIGH:                {total_unsafe_high}")

    # Analysis 7c: Threshold Grid Search
    print("\n" + "=" * 80)
    print("THRESHOLD GRID SEARCH & CALIBRATION")
    print("=" * 80)
    grid_results = run_threshold_grid_search(valid_items)

    print(f"{'HIGH':>5} | {'MED':>5} | {'Wrong@Hi':>8} | {'Derived@Hi':>10} | {'Wrong@Med':>9} | {'Facts@Hi+Med':>12} | {'Facts@Hi':>8} | {'Facts@Med':>9} | {'Facts@Low':>9} | {'Dist(70,45)':>11}")
    print("-" * 105)
    for res in grid_results:
        print(
            f"{res['high']:>5} | {res['medium']:>5} | {res['wrong_at_high']:>8} | "
            f"{res['derived_at_high']:>10} | {res['wrong_at_med']:>9} | "
            f"{res['correct_facts_hi_med']:>12} | {res['correct_facts_high']:>8} | "
            f"{res['correct_facts_med']:>9} | {res['correct_facts_low']:>9} | "
            f"{res['dist']:>11.2f}"
        )

    # Rank candidate pairs according to specification:
    # (a) zero wrong at High
    # (b) zero derived at High
    # (c) most correct facts at High plus Medium
    # (d) fewest wrong at Medium
    # (e) if still tied, choose pair closest to HIGH 70 and MEDIUM 45
    ranked_pairs = sorted(grid_results, key=pair_ranking_key, reverse=True)
    top_5_pairs = ranked_pairs[:5]
    chosen_pair = ranked_pairs[0]

    fact_count = sum(1 for q in questions_to_use if q.get("kind") == "fact")

    print("\n" + "=" * 80)
    print("TOP 5 CANDIDATE THRESHOLD PAIRS")
    print("=" * 80)
    print(f"{'Rank':<5} | {'HIGH':>4} | {'MED':>4} | {'Facts@Hi+Med (Hi/Med/Low)':<25} | {'Wrong@Hi':>8} | {'Derived@Hi':>10} | {'Wrong@Med':>9} | {'Dist(70,45)':>11} | {'Status'}")
    print("-" * 105)
    for idx, r in enumerate(top_5_pairs, 1):
        status = " [CHOSEN]" if idx == 1 else ""
        breakdown = f"{r['correct_facts_hi_med']} ({r['correct_facts_high']:>2}/{r['correct_facts_med']:>2}/{r['correct_facts_low']:>2})"
        print(f"{idx:<5} | {r['high']:>4} | {r['medium']:>4} | {breakdown:<25} | {r['wrong_at_high']:>8} | {r['derived_at_high']:>10} | {r['wrong_at_med']:>9} | {r['dist']:>11.2f} |{status}")

    print("\n" + "-" * 80)
    print("CHOSEN THRESHOLD SETTING:")
    print(f"  CONF_HIGH_SCORE:   {chosen_pair['high']}")
    print(f"  CONF_MEDIUM_SCORE: {chosen_pair['medium']}")
    print(f"  Wrong at High:     {chosen_pair['wrong_at_high']}")
    print(f"  Derived at High:   {chosen_pair['derived_at_high']}")
    print(f"  Wrong at Medium:   {chosen_pair['wrong_at_med']}")
    print(f"  Correct Facts at High + Medium: {chosen_pair['correct_facts_hi_med']} / {fact_count} (High: {chosen_pair['correct_facts_high']}, Medium: {chosen_pair['correct_facts_med']}, Low: {chosen_pair['correct_facts_low']})")
    print(f"  Distance to (70, 45): {chosen_pair['dist']:.2f}")
    print("-" * 80)

    # Analysis 7d: False Alarms
    print("\n" + "=" * 80)
    print("FALSE ALARMS REVIEW (Fact answers marked correct but given level LOW)")
    print("=" * 80)
    false_alarms = [
        item for item in valid_items
        if item.get("kind") == "fact"
        and item.get("correct") == "Y"
        and (item.get("confidence") or {}).get("level") == "low"
    ]
    if false_alarms:
        print(f"Found {len(false_alarms)} false alarm(s):")
        for i, fa in enumerate(false_alarms, 1):
            fa_conf = fa.get("confidence") or {}
            fa_sig = fa_conf.get("signals") or {}
            reasons = [r.get("text", "") for r in fa_conf.get("reasons", [])]
            fa_q = fa.get("question") or fa.get("q", "")
            print(f"\n[{i}] {fa_q}")
            print(f"    Answer excerpt: {fa.get('response', '')[:140]}...")
            print(f"    Score: {fa_conf.get('score')} | Raw Score: {fa_sig.get('raw_score')}")
            print(f"    Top score: {fa_sig.get('top_score')} | Margin: {fa_sig.get('margin')} | Cov: {fa_sig.get('citation_coverage')}")
            print(f"    Ungrounded numbers: {fa_sig.get('numbers_ungrounded', [])}")
            print(f"    Reasons cited: {'; '.join(reasons)}")
    else:
        print("No false alarms found (all correct fact answers achieved medium or high confidence).")

    # Write Markdown Report (Requirement 8)
    generate_markdown_report(
        table_rows=table_rows,
        confusion_data=confusion_data,
        tot_correct=tot_correct,
        tot_wrong=tot_wrong,
        wrong_at_high=wrong_at_high,
        wrong_at_medium=wrong_at_medium,
        derived_at_high=derived_at_high,
        total_unsafe_high=total_unsafe_high,
        grid_results=grid_results,
        top_5_pairs=top_5_pairs,
        chosen_pair=chosen_pair,
        false_alarms=false_alarms,
        error_items=error_items,
        review_items=review_items,
        report_path=report_path,
    )
    print(f"\nGenerated full calibration report: {report_path}")


def generate_markdown_report(
    table_rows: List[Dict[str, Any]],
    confusion_data: List[Dict[str, Any]],
    tot_correct: int,
    tot_wrong: int,
    wrong_at_high: int,
    wrong_at_medium: int,
    derived_at_high: int,
    total_unsafe_high: int,
    grid_results: List[Dict[str, Any]],
    top_5_pairs: List[Dict[str, Any]],
    chosen_pair: Optional[Dict[str, Any]],
    false_alarms: List[Dict[str, Any]],
    error_items: List[Dict[str, Any]],
    review_items: Optional[List[Dict[str, Any]]] = None,
    report_path: str = REPORT_PATH,
):
    """Write comprehensive GitHub-flavored Markdown report to report_path."""
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    md = []
    md.append("# AuditMind Confidence Badge Calibration Report")
    md.append(f"\n*Generated at: {now_str}*\n")

    md.append("## 1. Executive Summary")
    md.append(f"- **Total Questions Evaluated**: {len(table_rows)}")
    fact_count = sum(1 for r in table_rows if r["kind"] == "fact")
    derived_count = sum(1 for r in table_rows if r["kind"] == "derived")
    refusal_count = sum(1 for r in table_rows if r["kind"] == "refusal")
    review_count = sum(1 for r in table_rows if r["kind"] == "review")
    breakdown_parts = [f"{fact_count} Fact", f"{derived_count} Derived", f"{refusal_count} Refusal"]
    if review_count > 0:
        breakdown_parts.append(f"{review_count} Review")
    md.append(f"- **Breakdown**: {', '.join(breakdown_parts)}")

    if error_items:
        md.append(f"- **Errors / Skipped**: {len(error_items)}")
    if chosen_pair:
        md.append(f"- **Chosen Setting**: `CONF_HIGH_SCORE = {chosen_pair['high']}`, `CONF_MEDIUM_SCORE = {chosen_pair['medium']}`")
        md.append(f"- **Safety Performance**: {chosen_pair['wrong_at_high']} wrong at High, {chosen_pair['derived_at_high']} derived at High, {chosen_pair['wrong_at_med']} wrong at Medium")
        md.append(f"- **Fact Coverage at High + Medium**: {chosen_pair['correct_facts_hi_med']} / {fact_count} facts (High: {chosen_pair['correct_facts_high']}, Medium: {chosen_pair['correct_facts_med']}, Low: {chosen_pair['correct_facts_low']})")
        md.append(f"- **Distance to Baseline (70, 45)**: {chosen_pair['dist']:.2f}")
    else:
        md.append("- **Chosen Setting**: None available (review details below)")

    md.append("\n## 2. Evaluation Results Table")
    md.append("| Question | Kind | Level | Score | Raw | Best | Margin | Supp | Cov | Unfound | Correct |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in table_rows:
        q_esc = r["question"].replace("|", "\\|")
        md.append(
            f"| {q_esc} | {r['kind']} | {r['level']} | {r['score']} | {r['raw_score']} | "
            f"{r['best_score']} | {r['margin']} | {r['supporting_passages']} | "
            f"{r['citation_coverage']} | {r['numbers_not_found_count']} | {r['correct']} |"
        )

    # Review questions section (Requirement 3)
    if review_items:
        md.append("\n### Review Questions (Manual Inspection)")
        for idx, rev in enumerate(review_items, 1):
            q_text = rev.get("question") or rev.get("q", "")
            conf = rev.get("confidence") or {}
            lvl = conf.get("level", "-")
            sc = conf.get("score")
            sc_str = str(sc) if sc is not None else "-"
            resp = rev.get("response") or ""
            ans_excerpt = resp[:400].replace("\n", " ")
            correct_val = rev.get("correct", "?")
            note_str = f" | **Note**: {rev.get('note')}" if rev.get("note") else ""
            md.append(f"**{idx}. {q_text}**")
            md.append(f"- **Level**: `{lvl}` | **Score**: `{sc_str}` | **Correct**: `{correct_val}`{note_str}")
            md.append(f"- **Answer Excerpt**: > {ans_excerpt}\n")

    md.append("\n## 3. Confusion Matrix (Items with Y/N label, excluding '?')")
    md.append("| Level | Correct (Y) | Wrong (N) | Total |")
    md.append("| :--- | :---: | :---: | :---: |")
    for c in confusion_data:
        md.append(f"| {c['level']} | {c['correct']} | {c['wrong']} | {c['total']} |")
    md.append(f"| **Total** | **{tot_correct}** | **{tot_wrong}** | **{tot_correct + tot_wrong}** |")

    md.append("\n## 4. Key Safety Metrics")
    md.append(f"- **Wrong answers (correct = N) at level High**: {wrong_at_high}")
    md.append(f"- **Wrong answers (correct = N) at level Medium**: {wrong_at_medium}")
    md.append(f"- **Derived questions at level High**: {derived_at_high} *(must always be 0)*")
    md.append(f"- **Total Unsafe Answers at High (Wrong + Derived)**: **{total_unsafe_high}**")

    md.append("\n## 5. Threshold Grid Search & Calibration")
    md.append("Reconstructed confidence levels across candidate settings without new LLM queries:")
    md.append("- **Hard rules applied**: level becomes `low` if ungrounded numbers > 0, citation coverage = 0, or best score < -4.0.")
    md.append("- **High criteria**: `raw_score >= HIGH` and (`supporting passages >= 2` or `margin >= 2.0`).")
    md.append("- **Medium criteria**: `raw_score >= MEDIUM`.")
    md.append("- **Ranking criteria**: (a) zero wrong at High, (b) zero derived at High, (c) most correct facts at High plus Medium, (d) fewest wrong at Medium, (e) closest to HIGH 70 and MEDIUM 45.")

    md.append("\n### Top 5 Candidate Threshold Pairs")
    md.append("| Rank | HIGH | MEDIUM | Facts@Hi+Med | Facts@Hi | Facts@Med | Facts@Low | Wrong@Hi | Derived@Hi | Wrong@Med | Dist(70,45) | Status |")
    md.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    for idx, r in enumerate(top_5_pairs, 1):
        status = "**CHOSEN**" if idx == 1 else ""
        md.append(
            f"| {idx} | {r['high']} | {r['medium']} | {r['correct_facts_hi_med']} | "
            f"{r['correct_facts_high']} | {r['correct_facts_med']} | {r['correct_facts_low']} | "
            f"{r['wrong_at_high']} | {r['derived_at_high']} | {r['wrong_at_med']} | "
            f"{r['dist']:.2f} | {status} |"
        )

    if chosen_pair:
        md.append("\n### Chosen Threshold Setting")
        md.append(f"- **`CONF_HIGH_SCORE = {chosen_pair['high']}`**")
        md.append(f"- **`CONF_MEDIUM_SCORE = {chosen_pair['medium']}`**")
        md.append("- **Evaluation against Ranking Criteria**:")
        md.append(f"  - **(a) Zero wrong at High**: `{chosen_pair['wrong_at_high']}`")
        md.append(f"  - **(b) Zero derived at High**: `{chosen_pair['derived_at_high']}`")
        md.append(f"  - **(c) Most correct facts at High + Medium**: `{chosen_pair['correct_facts_hi_med']} / {fact_count}` (High: {chosen_pair['correct_facts_high']}, Medium: {chosen_pair['correct_facts_med']}, Low: {chosen_pair['correct_facts_low']})")
        md.append(f"  - **(d) Fewest wrong at Medium**: `{chosen_pair['wrong_at_med']}`")
        md.append(f"  - **(e) Distance to target baseline (70, 45)**: `{chosen_pair['dist']:.2f}` (closest match)")
    else:
        md.append("\n### Chosen Threshold Setting")
        md.append("> [!WARNING]\n> No evaluated parameter setting achieved zero wrong answers at High level.")

    md.append("\n### Full Grid Search Results")
    md.append("| HIGH | MEDIUM | Wrong@Hi | Derived@Hi | Wrong@Med | Facts@Hi+Med | Facts@Hi | Facts@Med | Facts@Low | Dist(70,45) |")
    md.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for res in grid_results:
        md.append(
            f"| {res['high']} | {res['medium']} | {res['wrong_at_high']} | "
            f"{res['derived_at_high']} | {res['wrong_at_med']} | "
            f"{res['correct_facts_hi_med']} | {res['correct_facts_high']} | "
            f"{res['correct_facts_med']} | {res['correct_facts_low']} | {res['dist']:.2f} |"
        )

    md.append("\n## 6. False Alarms Review")
    if false_alarms:
        md.append(f"The following {len(false_alarms)} correct fact answer(s) were assigned level **low** due to hard safety rules or retrieval constraints:\n")
        for i, fa in enumerate(false_alarms, 1):
            fa_conf = fa.get("confidence") or {}
            fa_sig = fa_conf.get("signals") or {}
            reasons = [r.get("text", "") for r in fa_conf.get("reasons", [])]
            fa_q = fa.get("question") or fa.get("q", "")
            md.append(f"### {i}. {fa_q}")
            md.append(f"- **Response**: `{fa.get('response', '')[:200]}...`")
            md.append(f"- **Score**: {fa_conf.get('score')} (Raw: {fa_sig.get('raw_score')})")
            md.append(f"- **Top Score**: {fa_sig.get('top_score')} | **Margin**: {fa_sig.get('margin')} | **Citation Coverage**: {fa_sig.get('citation_coverage')}")
            md.append(f"- **Ungrounded Numbers**: `{fa_sig.get('numbers_ungrounded', [])}`")
            md.append(f"- **Reasons Cited**: {'; '.join(reasons)}")
            md.append("")
    else:
        md.append("No false alarms were encountered. All verified correct fact answers attained medium or high confidence.")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
