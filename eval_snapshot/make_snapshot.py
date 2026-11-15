import os
import sys
import json
import logging
from typing import Dict, Any, List

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from dotenv import load_dotenv
load_dotenv()

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("AuditMind").setLevel(logging.INFO)

# Import retrieval callables
import core.search as search_mod
import core.agent_graph as agent_graph
from core.agent_graph import fetch_subtask_candidates, get_retrieval_limits

# Define aliases as requested
_get_retrieval_limits = get_retrieval_limits
get_document_catalog = getattr(agent_graph, "get_document_catalog", getattr(agent_graph, "fetch_workspace_catalog", None))

def ensure_vector_store():
    """
    Ensures vector store is ready for evaluation.
    If remote Qdrant is connected and holds 'audit_documents', uses it.
    Otherwise (e.g. offline sandbox or remote reset), seamlessly loads the
    local pre-embedded evaluation chunks into an in-memory Qdrant client.
    """
    from qdrant_client import QdrantClient
    from qdrant_client.http import models

    remote_ok = False
    try:
        qdrant_url = os.getenv("QDRANT_URL")
        qdrant_api_key = os.getenv("QDRANT_API_KEY")
        if qdrant_url and qdrant_api_key:
            qc = QdrantClient(url=qdrant_url, api_key=qdrant_api_key, timeout=3.0)
            existing = [c.name for c in qc.get_collections().collections]
            if "audit_documents" in existing and qc.count("audit_documents").count > 0:
                remote_ok = True
                print("Connected to remote Qdrant collection 'audit_documents'.")
    except Exception:
        remote_ok = False

    if not remote_ok:
        print("Using local evaluation vector store (in-memory)...")
        cache_file = os.path.join(BASE_DIR, "temp", "eval_embedded_chunks.pkl")
        if not os.path.exists(cache_file):
            # Fallback if eval_embedded_chunks isn't built yet
            cache_file = os.path.join(BASE_DIR, "temp", "test_embedded_chunks.pkl")

        if not os.path.exists(cache_file):
            raise FileNotFoundError(f"Evaluation chunks cache not found at {cache_file}.")

        import pickle
        with open(cache_file, "rb") as f:
            chunks, vecs = pickle.load(f)

        local_client = QdrantClient(":memory:")
        local_client.create_collection(
            collection_name="audit_documents",
            vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE)
        )

        points = []
        for i, c in enumerate(chunks):
            doc_id = c.get("doc_id")
            if not doc_id:
                doc_id = "RagTest-Independent-Auditors-Report1" if "RagTest" in c["source_file"] else "Financial-Statements-2016-17"
            
            p = models.PointStruct(
                id=i,
                vector=vecs[i],
                payload={
                    "text": c["text"],
                    "embed_text": c["embed_text"],
                    "source_file": c["source_file"],
                    "doc_id": doc_id,
                    "doc_name": c.get("doc_name", os.path.basename(c["source_file"])),
                    "entity_name": c.get("entity_name", "Indian Oil Corporation Limited" if "RagTest" in c["source_file"] else "Bandhan Bank"),
                    "fiscal_year": c.get("fiscal_year", "2024-25"),
                    "report_type": c.get("report_type", "Auditor's Report"),
                    "page_count": c.get("page_count", 10),
                    "chunk_index": i,
                    "section": c.get("section", ""),
                    "page": c.get("page", 1),
                    "chunk_id": c.get("chunk_id", str(i)),
                    "bbox": c.get("bbox", []),
                    "source_type": c.get("source_type", "prose"),
                    "table_title": c.get("table_title", ""),
                    "group_id": c.get("group_id", "")
                }
            )
            points.append(p)

        local_client.upsert("audit_documents", points)
        search_mod.client = local_client
        print(f"Loaded {len(points)} evaluation chunks into in-memory Qdrant store.")

def run_retrieval_for_question(q_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Executes the exact single sub-task retrieval pipeline used by the RAG agent.
    """
    q_text = q_data["question"]
    doc_id = q_data.get("document_id")
    target_docs = [doc_id] if doc_id else []

    task = {
        "task_id": 1,
        "target_doc_ids": target_docs,
        "sub_query": q_text
    }

    res = fetch_subtask_candidates(task, q_text)
    all_items = res.get("reranked_top", [])

    reranked_direct = [
        item for item in all_items 
        if (item[1] if isinstance(item, (list, tuple)) else 1.0) > 0.0
    ]
    reranked_siblings = [
        item for item in all_items 
        if (item[1] if isinstance(item, (list, tuple)) else 1.0) <= 0.0
    ]

    reranked = reranked_direct
    remaining_slots = 40 - len(reranked)
    if remaining_slots > 0:
        reranked.extend(reranked_siblings[:remaining_slots])

    ordered_chunks = []
    for item in reranked:
        point = item[0] if isinstance(item, (list, tuple)) else item
        score = item[1] if isinstance(item, (list, tuple)) else 1.0
        payload = getattr(point, "payload", {})
        
        chunk_id = payload.get("chunk_id") or str(getattr(point, "id", ""))
        page = payload.get("page", 1)
        
        ordered_chunks.append({
            "chunk_id": chunk_id,
            "page": page,
            "score": round(float(score), 4)
        })

    return ordered_chunks

def make_snapshot():
    ensure_vector_store()

    questions_path = os.path.join(os.path.dirname(__file__), "snapshot_questions.json")
    with open(questions_path, "r", encoding="utf-8") as f:
        questions = json.load(f)

    baseline = {}
    print(f"\nCreating baseline retrieval snapshot for {len(questions)} questions...")
    print("-" * 80)

    for q in questions:
        q_id = str(q["id"])
        print(f"[{q_id:2s}/15] [{q['type']:32s}] {q['question'][:55]}...")
        chunks = run_retrieval_for_question(q)
        
        top_page = chunks[0]["page"] if chunks else None
        top_score = chunks[0]["score"] if chunks else None
        print(f"       -> Retrieved {len(chunks)} chunks | Top Page: {top_page} | Top Score: {top_score}")

        baseline[q_id] = {
            "id": q["id"],
            "question": q["question"],
            "type": q["type"],
            "document_id": q.get("document_id"),
            "expected_page": q.get("expected_page"),
            "retrieved_chunks": chunks
        }

    out_path = os.path.join(os.path.dirname(__file__), "baseline.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(baseline, f, indent=2)

    print("-" * 80)
    print(f"Baseline retrieval snapshot saved to: {out_path}\n")

if __name__ == "__main__":
    make_snapshot()

