import os
import sys
import re
import json
import fitz

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUESTIONS_FILE = os.path.join(BASE_DIR, "eval_snapshot", "snapshot_questions.json")
DATA_DIR = os.path.join(BASE_DIR, "data")

QUESTION_TERMS = {
    1: ["Indian Oil Corporation", "Independent Auditors", "Holding Company"],
    2: ["UDIN", "Naveen Jain", "Khandelwal Jain", "25511596BMIVZO8707"],
    3: ["K G SOMANI", "006591N", "Firm Regn"],
    4: ["Amber Jaiswal", "550715", "K G SOMANI", "M. No."],
    5: ["30th April 2025", "Independent Auditors", "Date:"],
    6: ["Partner", "M. No.", "statutory auditors", "UDIN"],
    7: ["CARO", "Order", "Clause", "joint venture"],
    8: ["joint", "Firm Regn", "Partner", "Chartered Accountants"],
    9: ["internal financial controls", "operating effectively", "In our opinion", "Annexure"],
    10: ["Related Party", "18.11", "disclosures"],
    11: ["KOMANDOOR", "Firm Regn", "001420S"],
    12: ["M K P S", "Narendra Khandal", "Partner"],
    13: ["CIN", "CARO", "Associate", "Joint Venture"]
}

def get_matching_pdf(doc_id: str) -> str:
    """Finds matching PDF in data/ by doc_id and filename."""
    if not doc_id:
        return None
    direct = os.path.join(DATA_DIR, f"{doc_id}.pdf")
    if os.path.exists(direct):
        return direct
    for f in os.listdir(DATA_DIR):
        if f.lower().endswith(".pdf") and (doc_id.lower() in f.lower() or os.path.splitext(f)[0].lower() == doc_id.lower()):
            return os.path.join(DATA_DIR, f)
    return None

def extract_snippet(text: str, match_start: int, match_end: int) -> str:
    """Extracts a 100-character snippet around the match."""
    # Center the match roughly within 100 chars
    match_len = match_end - match_start
    lead = max(0, (100 - match_len) // 2)
    start = max(0, match_start - lead)
    end = min(len(text), start + 100)
    if end - start < 100 and start > 0:
        start = max(0, end - 100)
    snippet = text[start:end].replace("\n", " ").replace("\r", " ").strip()
    return snippet[:100]

def main():
    if not os.path.exists(QUESTIONS_FILE):
        print(f"Error: {QUESTIONS_FILE} not found.")
        return

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
        questions = json.load(f)

    summary_rows = []

    for q in questions:
        qid = q["id"]
        q_text = q["question"][:80]
        expected_page = q.get("expected_page")
        doc_id = q.get("document_id")

        if not doc_id:
            continue

        pdf_path = get_matching_pdf(doc_id)
        if not pdf_path or not os.path.exists(pdf_path):
            print(f"\n================================================================================")
            print(f"ID: {qid}")
            print(f"Question: {q_text}")
            print(f"Current Expected Page: {expected_page}")
            print(f"ERROR: PDF for document_id '{doc_id}' could not be found in data/")
            summary_rows.append((qid, expected_page, [], "CHECK (FILE NOT FOUND)"))
            continue

        doc = fitz.open(pdf_path)
        terms = QUESTION_TERMS.get(qid, [])
        page_term_counts = {p: 0 for p in range(1, len(doc) + 1)}

        term_rows = []

        for term in terms:
            pages_with_counts = []
            first_snippet = None
            first_page = None

            for pno in range(len(doc)):
                page_text = doc[pno].get_text()
                matches = list(re.finditer(re.escape(term), page_text, re.IGNORECASE))
                if matches:
                    page_num = pno + 1
                    pages_with_counts.append((page_num, len(matches)))
                    page_term_counts[page_num] += 1
                    if first_snippet is None:
                        first_page = page_num
                        first_snippet = extract_snippet(page_text, matches[0].start(), matches[0].end())

            if pages_with_counts:
                pages_str = ", ".join(f"p.{p} ({c})" for p, c in pages_with_counts)
                snippet_display = f"[p.{first_page}] \"{first_snippet}\""
            else:
                pages_str = "None"
                snippet_display = "None"

            term_rows.append((term, pages_str, snippet_display))

        # Determine suggested pages
        max_matches = max(page_term_counts.values()) if page_term_counts else 0
        suggested = [p for p, count in page_term_counts.items() if count == max_matches and count > 0]
        
        flag = ""
        if expected_page is not None and expected_page not in suggested:
            flag = "CHECK"

        summary_rows.append((qid, expected_page, suggested, flag))

        # Print Question Block
        print(f"\n================================================================================")
        print(f"ID: {qid}")
        print(f"Question: {q_text}")
        print(f"Current Expected Page: {expected_page}")
        print(f"Document: {os.path.basename(pdf_path)}")
        print(f"--------------------------------------------------------------------------------")
        print(f"{'Term':<30} {'Pages (count)':<24} {'First Match Snippet'}")
        print(f"--------------------------------------------------------------------------------")
        for term, pages_str, snippet_display in term_rows:
            # Wrap nicely if pages_str is long
            print(f"{term:<30} {pages_str:<24} {snippet_display}")

    # Print Summary Table
    print(f"\n================================================================================")
    print(f"SUMMARY TABLE")
    print(f"================================================================================")
    print(f"{'ID':<6} {'Current Expected Page':<25} {'Suggested Pages':<25} {'Flag'}")
    print(f"--------------------------------------------------------------------------------")
    for qid, exp_p, sugg, flag in summary_rows:
        sugg_str = str(sugg) if sugg else "None"
        exp_str = str(exp_p) if exp_p is not None else "None"
        print(f"{qid:<6} {exp_str:<25} {sugg_str:<25} {flag}")
    print(f"================================================================================\n")

if __name__ == "__main__":
    main()

