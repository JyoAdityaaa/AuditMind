"""
scripts/debug_qdrant_400.py — Debug Qdrant 400 UnexpectedResponse on Question T3.
"""
import os
import sys
import json
import logging
from dotenv import load_dotenv

load_dotenv()

from qdrant_client.http.exceptions import UnexpectedResponse
from core.search import (
    client,
    collection_name,
    get_embedding_model,
    build_qdrant_filter,
    vector_search,
    hybrid_search,
    BGE_PREFIX,
    _qdrant_call,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("debug_qdrant_400")


def get_t3_query() -> str:
    golden_path = os.path.join("eval_snapshot", "golden_set.json")
    if os.path.exists(golden_path):
        with open(golden_path, "r", encoding="utf-8") as f:
            golden_data = json.load(f)
            for item in golden_data:
                if item.get("id") == "T3":
                    return item.get("question", "")
    return "What is the total Old Age Pension withdrawn from bank?"


def inspect_collection_vectors():
    try:
        col_info = client.get_collection(collection_name=collection_name)
        vec_cfg = col_info.config.params.vectors
        if isinstance(vec_cfg, dict):
            return list(vec_cfg.keys())
        return ["<unnamed/default>"]
    except Exception as e:
        return f"<unable to fetch vectors: {e}>"


def debug_query_call():
    query = get_t3_query()
    print(f"=== Debugging Query for Question T3 ===")
    print(f"Query text: '{query}'")

    vector_names = inspect_collection_vectors()
    search_filter = build_qdrant_filter(None)

    # 1. Test raw client.query_points call matching core/search.py
    print("\n--- Executing exact client.query_points call from core/search.py ---")
    try:
        query_vector = get_embedding_model().embed_query(BGE_PREFIX + query)
        results = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=search_filter,
            limit=5,
        )
        print(f"client.query_points succeeded! Returned {len(results.points)} points.")
    except UnexpectedResponse as e:
        print(f"[UnexpectedResponse Caught in client.query_points]")
        print(f"Status Code: {e.status_code}")
        print(f"Response Content: {e.content}")
        print(f"Filter used: {search_filter}")
        print(f"Vector names used: {vector_names}")
    except Exception as e:
        cause = getattr(e, "__cause__", None) or e
        if hasattr(cause, "status_code") and hasattr(cause, "content"):
            print(f"[UnexpectedResponse (wrapped) in client.query_points]")
            print(f"Status Code: {cause.status_code}")
            print(f"Response Content: {cause.content}")
        else:
            print(f"General exception in client.query_points ({type(e).__name__}): {e}")
        print(f"Filter used: {search_filter}")
        print(f"Vector names used: {vector_names}")

    # 2. Test full hybrid_search pipeline call
    print("\n--- Executing pipeline hybrid_search call ---")
    try:
        hyb_results = hybrid_search(query, limit=5)
        print(f"hybrid_search succeeded! Returned {len(hyb_results)} fused results.")
    except UnexpectedResponse as e:
        print(f"[UnexpectedResponse Caught in hybrid_search]")
        print(f"Status Code: {e.status_code}")
        print(f"Response Content: {e.content}")
        print(f"Filter used: {search_filter}")
        print(f"Vector names used: {vector_names}")
    except Exception as e:
        cause = getattr(e, "__cause__", None) or e
        if hasattr(cause, "status_code") and hasattr(cause, "content"):
            print(f"[UnexpectedResponse (wrapped) in hybrid_search]")
            print(f"Status Code: {cause.status_code}")
            print(f"Response Content: {cause.content}")
        else:
            print(f"General exception in hybrid_search ({type(e).__name__}): {e}")
        print(f"Filter used: {search_filter}")
        print(f"Vector names used: {vector_names}")


def compare_chunk_payloads():
    print("\n=== Comparing 'vision-' Chunks vs Older Chunks (client.scroll) ===")
    vision_chunks = []
    older_chunks = []

    offset = None
    try:
        while len(vision_chunks) < 2 or len(older_chunks) < 2:
            records, next_offset = client.scroll(
                collection_name=collection_name,
                limit=100,
                with_payload=True,
                with_vectors=False,
                offset=offset,
            )
            for pt in records:
                payload = pt.payload or {}
                chunk_id = str(payload.get("chunk_id", ""))
                ext_method = str(payload.get("extraction_method", ""))
                src_type = str(payload.get("source_type", ""))

                is_vision = chunk_id.startswith("vision-") or "vision" in ext_method or "vision" in src_type
                if is_vision and len(vision_chunks) < 2:
                    vision_chunks.append(pt)
                elif not is_vision and len(older_chunks) < 2:
                    older_chunks.append(pt)

            if next_offset is None:
                break
            offset = next_offset

    except Exception as e:
        print(f"Failed to scroll chunks from Qdrant: {e}")
        return

    def print_chunk_details(label: str, point):
        if not point:
            print(f"\n[{label}] None found in collection.")
            return
        payload = point.payload or {}
        print(f"\n[{label}] Point ID: {point.id}")
        for key in sorted(payload.keys()):
            val = payload[key]
            val_type = type(val).__name__
            val_str = repr(val)
            if len(val_str) > 70:
                val_str = val_str[:67] + "..."
            print(f"  - {key:<20} | Type: {val_type:<10} | Value: {val_str}")

    print_chunk_details("Vision Chunk #1", vision_chunks[0] if vision_chunks else None)
    print_chunk_details("Older Chunk #1", older_chunks[0] if older_chunks else None)

    if len(vision_chunks) > 1:
        print_chunk_details("Vision Chunk #2", vision_chunks[1])
    if len(older_chunks) > 1:
        print_chunk_details("Older Chunk #2", older_chunks[1])


def main():
    debug_query_call()
    compare_chunk_payloads()


if __name__ == "__main__":
    main()
