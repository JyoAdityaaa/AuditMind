import os
import sys
import re
import json
from dotenv import load_dotenv

load_dotenv()

try:
    from core.search import client, collection_name
except Exception:
    from qdrant_client import QdrantClient
    client = QdrantClient(url=os.getenv("QDRANT_URL"), api_key=os.getenv("QDRANT_API_KEY"))
    collection_name = "audit_documents"


def scroll_all_chunks(client, collection_name: str):
    """Scroll through all points in Qdrant collection."""
    all_points = []
    offset = None
    while True:
        points, next_offset = client.scroll(
            collection_name=collection_name,
            limit=250,
            with_payload=True,
            with_vectors=False,
            offset=offset,
        )
        all_points.extend(points)
        if next_offset is None:
            break
        offset = next_offset
    return all_points


def main():
    # 1. Load target values from golden_set.json
    targets = ["16241800", "5400900"]
    t5_values = []
    golden_path = os.path.join("eval_snapshot", "golden_set.json")
    if os.path.exists(golden_path):
        with open(golden_path, "r", encoding="utf-8") as f:
            golden_data = json.load(f)
            for item in golden_data:
                if item.get("id") == "T5":
                    t5_values = item.get("gold_answers", [])
                    break

    # Maintain ordered list of unique target values
    all_targets = []
    for val in targets + t5_values:
        if val not in all_targets:
            all_targets.append(val)

    # 2. Scroll all chunks from Qdrant
    points = scroll_all_chunks(client, collection_name)
    total_chunks = len(points)

    # 3. Compute distinct document IDs
    doc_ids = set()
    for pt in points:
        payload = pt.payload or {}
        doc_id = payload.get("doc_id") or payload.get("source_file") or payload.get("doc_name")
        if doc_id:
            doc_ids.add(doc_id)

    print(f"Total chunk count: {total_chunks}")
    print(f"Distinct document IDs count: {len(doc_ids)} ({list(doc_ids)})")

    # 4. Search for targets (ignoring spaces and commas)
    for target in all_targets:
        clean_target = re.sub(r"[\s,]", "", str(target))
        matches = []
        for pt in points:
            payload = pt.payload or {}
            full_text = f"{payload.get('text', '')} {payload.get('embed_text', '')}"
            clean_text = re.sub(r"[\s,]", "", full_text)
            if clean_target in clean_text:
                page = payload.get("page")
                chunk_id = payload.get("chunk_id") or str(pt.id)
                matches.append((page, chunk_id))

        # Deduplicate matches
        unique_matches = []
        seen = set()
        for p, cid in matches:
            if (p, cid) not in seen:
                seen.add((p, cid))
                unique_matches.append((p, cid))

        if unique_matches:
            formatted = ", ".join([f"Page {p} (Chunk ID: {cid})" for p, cid in unique_matches])
            print(f"Target '{target}': {formatted}")
        else:
            print(f"Target '{target}': NOT FOUND")


if __name__ == "__main__":
    main()
