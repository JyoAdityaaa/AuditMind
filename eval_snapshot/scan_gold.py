"""
eval_snapshot/scan_gold.py — Scan Qdrant points for the test document for specific gold values.
"""
import os
import re
import sys
from dotenv import load_dotenv
from qdrant_client import QdrantClient

load_dotenv()

def normalize_text(text: str) -> str:
    t = text.replace(",", "").replace(" ", "").replace("\u00a0", "")
    t = re.sub(r'rs\.?', '', t, flags=re.I)
    t = t.replace("₹", "")
    return t.lower()

def main():
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    if not qdrant_url or not qdrant_api_key:
        print("ERROR: QDRANT_URL or QDRANT_API_KEY not set.")
        sys.exit(1)

    qc = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
    col_name = "audit_documents"

    # Scroll all points
    all_points = []
    offset = None
    while True:
        records, next_offset = qc.scroll(
            collection_name=col_name,
            limit=250,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        all_points.extend(records)
        if next_offset is None or not records:
            break
        offset = next_offset

    target_doc = os.getenv("GOLDEN_DOC", "Publicdisclosure_24082018040049PM")
    target_clean = os.path.splitext(target_doc)[0]

    doc_points = []
    for r in all_points:
        p = getattr(r, "payload", {}) or {}
        sf = p.get("source_file") or p.get("doc_name") or p.get("doc_id") or ""
        if target_clean.lower() in sf.lower():
            doc_points.append(r)

    print(f"Total points in collection: {len(all_points)} | For document '{target_clean}': {len(doc_points)}")

    # Targets to search
    targets = [
        ("T3", "16241800", ["16241800"]),
        ("T4", "5400900", ["5400900"]),
        ("T5-1", "1639106", ["1639106"]),
        ("T5-2", "1495047", ["1495047"]),
        ("T5-3", "3134153", ["3134153"]),
        ("M3", "3193 (31.93 lac)", ["3193", "31.93"]),
        ("L3", "Fund Code", ["fundcode", "fund code"]),
    ]

    found_summary = {}

    for label, desc, patterns in targets:
        matches = []
        for r in doc_points:
            p = getattr(r, "payload", {}) or {}
            raw_text = p.get("text", "")
            norm = normalize_text(raw_text)
            page = p.get("page", "unknown")
            cid = p.get("chunk_id") or getattr(r, "id", "unknown")

            for pat in patterns:
                pat_clean = normalize_text(pat)
                if pat_clean in norm or pat.lower() in raw_text.lower():
                    matches.append((page, cid))
                    break

        if matches:
            pages = sorted(list(set(m[0] for m in matches)))
            cids = [m[1] for m in matches]
            print(f"Target {label} ({desc}): found YES | page(s): {pages} | chunk_id(s): {cids}")
            found_summary[desc] = True
        else:
            print(f"Target {label} ({desc}): found NO | page: None | chunk_id: None")
            found_summary[desc] = False

    absent = [desc for desc, f in found_summary.items() if not f]
    print(f"\nSummary absent: {absent}")

if __name__ == "__main__":
    main()
