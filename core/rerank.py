import os
from dotenv import load_dotenv
from sentence_transformers import CrossEncoder
from qdrant_client import QdrantClient
# We import our hybrid search from our search.py script to get search candidates
from core.search import hybrid_search

# 1. Load environment variables
load_dotenv()

print("Loading local reranker model (BAAI/bge-reranker-base)...")
# This loads the cross-encoder reranker model. 
# It runs on CPU and compares queries and documents directly.
reranker = CrossEncoder(
    "BAAI/bge-reranker-base", 
    device="cpu"
)

def rerank_candidates(query, candidates, top_n=2):
    """
    Takes a query and a list of Qdrant point objects,
    pairs them, scores them with the Cross-Encoder, and returns the sorted top_n.
    """
    if not candidates:
        return []

    # 1. Prepare input pairs for the cross-encoder: [ [query, doc1], [query, doc2], ... ]
    pairs = []
    for point, _ in candidates:
        chunk_text = point.payload["text"]
        pairs.append([query, chunk_text])
    
    # 2. Predict relevance scores (higher means more relevant)
    print(f"Reranking {len(candidates)} candidates...")
    scores = reranker.predict(pairs)
    
    # 3. Combine point with its new cross-encoder score
    reranked_results = []
    for idx, score in enumerate(scores):
        point_obj = candidates[idx][0]
        # Convert float32 score to regular python float for printing
        reranked_results.append((point_obj, float(score)))
        
    # 4. Sort by the reranker score in descending order
    reranked_results.sort(key=lambda x: x[1], reverse=True)
    
    return reranked_results[:top_n]

if __name__ == "__main__":
    test_query = "What is the penalty risk under Section 194C?"
    print(f"\nQuery: '{test_query}'\n")
    
    # Get top 15 candidate points using hybrid search
    print("Fetching candidates from Hybrid Search...")
    candidates = hybrid_search(test_query, limit=15)
    
    print("\n--- CANDIDATES BEFORE RERANKING ---")
    for idx, (hit, score) in enumerate(candidates):
        print(f"Rank {idx+1} (RRF Score: {score:.5f}): {hit.payload['text'][:140]}...")
        
    # Run the reranker
    print("\n--- RUNNING CROSS-ENCODER RERANKER ---")
    top_results = rerank_candidates(test_query, candidates, top_n=2)
    
    print("\n--- FINAL RESULTS AFTER RERANKING ---")
    for idx, (hit, score) in enumerate(top_results):
        # bge-reranker-base scores are raw logits, but higher values always indicate stronger relevance
        print(f"Rank {idx+1} (Reranker Score: {score:.4f}): {hit.payload['text'][:160]}...")
