import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http import models
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Load environment and initialize clients
load_dotenv()
qdrant_url = os.getenv("QDRANT_URL")
qdrant_api_key = os.getenv("QDRANT_API_KEY")
collection_name = "audit_documents"

client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)

print("Loading local embedding model...")
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

# Remove ACTIVE_DOCUMENT global state entirely

# 2. Vector Search (Semantic)
def vector_search(query, limit=3, document_filter: str = None):
    # Embed the text query into 384 numbers
    # BAAI/bge-small-en-v1.5 requires this exact instruction prefix for retrieval tasks
    bge_prefix = "Represent this sentence for searching relevant passages: "
    query_vector = embeddings.embed_query(bge_prefix + query)
    
    search_filter = None
    if document_filter:
        search_filter = models.Filter(
            must=[models.FieldCondition(key="source_file", match=models.MatchValue(value=document_filter))]
        )
        
    # Search the collection using the vector via query_points
    results = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        query_filter=search_filter,
        limit=limit
    )
    return results.points

# Helper to clean natural language queries for keyword scroll matching
def clean_query_for_keyword(query):
    # Standard English stopwords and question words
    stopwords = {"who", "are", "the", "of", "what", "is", "did", "how", "does", "by", "for", "in", "to", "a", "an", "and", "or", "on", "as", "with", "about", "at", "from"}
    words = []
    for w in query.split():
        clean_w = "".join(c for c in w if c.isalnum()).lower()
        if clean_w and clean_w not in stopwords:
            words.append(clean_w)
    return words  # Return list so callers can build OR/AND logic themselves

# 3. Keyword Search (with vector-only fallback on AND miss)
#
# Vulnerability B fix: Qdrant MatchText uses AND logic — if any single keyword
# is absent from a chunk the entire chunk is excluded. For multi-word queries
# against varied documents this causes the keyword leg to silently return zero
# results, removing its contribution from RRF entirely.
#
# Strategy: Try the full AND search first. If it returns zero results, fall back
# to vector-only by returning an empty list — the caller (hybrid_search) will
# still have the vector results to rank from, rather than a broken empty set.
def keyword_search(query, limit=3, document_filter: str = None):
    import re
    keyword_tokens = clean_query_for_keyword(query)
    if not keyword_tokens:
        return []

    should_conditions = []
    for token in keyword_tokens:
        should_conditions.append(
            models.FieldCondition(key="text", match=models.MatchText(text=token))
        )

    must_conditions = []
    if document_filter:
        must_conditions.append(
            models.FieldCondition(key="source_file", match=models.MatchValue(value=document_filter))
        )

    results, _ = client.scroll(
        collection_name=collection_name,
        scroll_filter=models.Filter(should=should_conditions, must=must_conditions),
        limit=200,
        with_payload=True,
        with_vectors=False
    )
    
    if not results:
        return []
        
    # In-memory keyword scoring (Term Frequency)
    scored_points = []
    for point in results:
        text_lower = point.payload.get("text", "").lower()
        score = 0
        for token in keyword_tokens:
            score += len(re.findall(rf"\b{re.escape(token)}\b", text_lower))
        if score > 0:
            scored_points.append((score, point))
            
    scored_points.sort(key=lambda x: x[0], reverse=True)
    return [p for score, p in scored_points[:limit]]

# 4. Hybrid Search (Vector + Keyword merged via RRF)
def hybrid_search(query, limit=3, k=60, document_filter: str = None):
    # Get top candidates from both search strategies
    vec_results = vector_search(query, limit=limit * 2, document_filter=document_filter)
    key_results = keyword_search(query, limit=limit * 2, document_filter=document_filter)
    
    # Determine RRF weights dynamically
    w_vec = 1.0
    w_key = 1.0
    
    words = query.split()
    is_short = len(words) < 8
    
    has_capitalized = False
    for i, w in enumerate(words):
        clean_w = "".join(c for c in w if c.isalnum())
        if clean_w and clean_w[0].isupper():
            # If it's not the first word, or matches known entity keywords
            if i > 0 or clean_w in ["TestCorp", "Sharma", "Auditor", "Auditors", "GST", "EBITDA", "Hyderabad"]:
                has_capitalized = True
                break
                
    if is_short or has_capitalized:
        w_key = 3.0
        
    rrf_scores = {}
    doc_map = {} # To keep track of the actual point objects
    
    # Process vector ranks
    for rank, point in enumerate(vec_results):
        point_id = point.id
        doc_map[point_id] = point
        rrf_scores[point_id] = rrf_scores.get(point_id, 0.0) + (w_vec / (rank + 1 + k))
        
    # Process keyword ranks
    for rank, point in enumerate(key_results):
        point_id = point.id
        doc_map[point_id] = point
        rrf_scores[point_id] = rrf_scores.get(point_id, 0.0) + (w_key / (rank + 1 + k))
        
    # Sort points by their calculated RRF score in descending order
    sorted_ids = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)
    
    # Return the top 'limit' points with deduplication
    #
    # Vulnerability A fix: the original check used an exact string comparison
    # which missed near-duplicates that differ only in line endings (\r\n vs \n)
    # or leading/trailing whitespace — a common artefact of PDF extraction on
    # Windows. Two such near-identical chunks could occupy both top reranked
    # slots, crowding out distinct sections of the document.
    #
    # Fix: normalise text before comparison — strip, collapse all internal
    # whitespace runs to a single space, and unify line endings.
    def _normalise(t: str) -> str:
        import re
        # Unify Windows (\r\n) and classic Mac (\r) line endings to Unix (\n)
        t = t.replace("\r\n", "\n").replace("\r", "\n")
        # Collapse every run of whitespace (spaces, tabs, newlines) to a single space
        t = re.sub(r"\s+", " ", t)
        return t.strip()

    hybrid_results = []
    seen_normalised = set()
    for point_id, score in sorted_ids:
        point_obj = doc_map[point_id]
        raw_text = point_obj.payload.get("text", "")
        normalised = _normalise(raw_text)

        if normalised not in seen_normalised:
            seen_normalised.add(normalised)
            hybrid_results.append((point_obj, score))
            if len(hybrid_results) >= limit:
                break

    return hybrid_results

# 5. Test execution
if __name__ == "__main__":
    test_query = "Section 194C"
    print(f"\nSearching for: '{test_query}'\n")
    
    # Test Vector Search
    print("--- 1. VECTOR SEARCH RESULTS ---")
    vec_res = vector_search(test_query, limit=2)
    for idx, hit in enumerate(vec_res):
        print(f"Rank {idx+1} (Score: {hit.score:.4f}): {hit.payload['text'][:150]}...")
        
    # Test Keyword Search
    print("\n--- 2. KEYWORD SEARCH RESULTS ---")
    key_res = keyword_search(test_query, limit=2)
    for idx, hit in enumerate(key_res):
        print(f"Rank {idx+1}: {hit.payload['text'][:150]}...")
        
    # Test Hybrid Search
    print("\n--- 3. HYBRID SEARCH RESULTS (RRF) ---")
    hyb_res = hybrid_search(test_query, limit=2)
    for idx, (hit, rrf_score) in enumerate(hyb_res):
        print(f"Rank {idx+1} (RRF Score: {rrf_score:.5f}): {hit.payload['text'][:150]}...")
