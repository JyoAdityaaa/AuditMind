import os
import re
import uuid
import time as _time
import logging
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http import models

logger = logging.getLogger("AuditMind")
load_dotenv()
qdrant_url = os.getenv("QDRANT_URL")
qdrant_api_key = os.getenv("QDRANT_API_KEY")
CACHE_COLLECTION = os.getenv("QDRANT_CACHE_COLLECTION", "search_cache")
cache_collection_name = CACHE_COLLECTION

client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)

# Re-use the same retry wrapper as search.py
def _qdrant_call(fn, *args, max_retries: int = 3, base_delay: float = 1.0, **kwargs):
    """
    Execute a Qdrant network call with exponential-backoff retry on transient
    DNS / connection errors (Errno 11001, 11002, getaddrinfo failed, etc.).
    Non-transient errors are raised immediately.
    """
    _TRANSIENT = (
        "getaddrinfo", "connection error", "connecterror", "connection reset",
        "connection aborted", "forcibly closed", "broken pipe",
        "responsehandlingexception", "socket", "10053", "10054", "10060",
        "11001", "11002", "errno", "timeout", "timed out",
        "remoteprotocolerror", "remotepathreset",
    )
    last_exc = None
    for attempt in range(max_retries + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            is_transient = any(tok in str(exc).lower() for tok in _TRANSIENT)
            if is_transient and attempt < max_retries:
                wait = base_delay * (2 ** attempt)
                logger.warning(
                    f"[Cache/Qdrant] Transient error (attempt {attempt + 1}/{max_retries}): "
                    f"{exc}. Retrying in {wait:.1f}s..."
                )
                _time.sleep(wait)
                last_exc = exc
            else:
                raise
    raise last_exc

BGE_PREFIX = "Represent this sentence for searching relevant passages: "

def ensure_cache_payload_indexes(target_client=None, target_collection: str = None):
    """Ensure the document_filter keyword payload index exists on the semantic cache collection."""
    qc = target_client if target_client is not None else client
    col = target_collection or cache_collection_name
    if not qc:
        return
    try:
        col_info = qc.get_collection(col)
        existing_schemas = getattr(col_info, "payload_schema", {}) or {}
        if "document_filter" not in existing_schemas:
            qc.create_payload_index(
                collection_name=col,
                field_name="document_filter",
                field_schema="keyword"
            )
    except Exception as e:
        logger.debug(f"Cache payload index creation skipped or failed: {e}")


def init_cache_collection():
    """
    Initializes the cache collection in Qdrant with vector size 384 and document_filter keyword index.
    """
    collections = client.get_collections()
    existing_names = [col.name for col in collections.collections]
    
    if cache_collection_name not in existing_names:
        logger.info(f"Initializing semantic cache collection '{cache_collection_name}'...")
        client.create_collection(
            collection_name=cache_collection_name,
            vectors_config=models.VectorParams(
                size=384,
                distance=models.Distance.COSINE
            )
        )
        logger.info("Semantic cache collection initialized.")

    ensure_cache_payload_indexes(client, cache_collection_name)
    logger.info(f"Semantic cache collection '{cache_collection_name}' is ready.")

def check_cache(embeddings, query_text, threshold=0.92, document_filter: str = None):
    """
    Checks if a semantically similar question exists in the cache.
    Returns (cached_response, score) if found, otherwise returns (None, 0.0).
    """
    query_vector = embeddings.embed_query(BGE_PREFIX + query_text)
    
    search_filter = None
    if document_filter:
        search_filter = models.Filter(
            must=[models.FieldCondition(key="document_filter", match=models.MatchValue(value=document_filter))]
        )
    
    try:
        results = _qdrant_call(
            client.query_points,
            collection_name=cache_collection_name,
            query=query_vector,
            query_filter=search_filter,
            limit=1
        ).points

        if results:
            top_match = results[0]
            if top_match.score >= threshold:
                print(f"[CACHE HIT] Found semantically matching query in cache (Score: {top_match.score:.4f})")
                return top_match.payload.get("response"), top_match.score
    except Exception as e:
        print(f"[CACHE ERROR] check_cache failed: {e}")

    return None, 0.0

def save_to_cache(embeddings, query_text, response_text, document_filter: str = None, top_score: float = None):
    """
    Saves a query-response pair to the semantic cache collection with Confidence Guardrails.
    """
    if not response_text or not response_text.strip():
        print("[CACHE SKIP] Empty response text, skipping cache save.")
        return
        
    # Guardrail 1: Do not cache generic fallback or error responses
    fallback_phrases = [
        "cannot find",
        "no relevant source",
        "i cannot find the answer",
        "no answer could be generated",
        "an error occurred"
    ]
    resp_lower = response_text.lower()
    if any(phrase in resp_lower for phrase in fallback_phrases):
        print(f"[CACHE SKIP] Response contains fallback/error phrase, skipping cache save.")
        return
        
    # Guardrail 2: Low reranker score check
    if top_score is not None and top_score < -4.0:
        print(f"[CACHE SKIP] Top retrieval score ({top_score}) below confidence threshold, skipping cache save.")
        return

    # Guardrail 3: Dynamic Fallback Ratio Check for Markdown Tables
    # Extract any user-specified fallback string from quotes in query
    quoted_phrases = re.findall(r'["\']([^"\']{3,50})["\']', query_text)
    user_fallbacks = [p.lower() for p in quoted_phrases if any(w in p.lower() for w in ["not found", "n/a", "not available", "none", "no"])]
    user_fallbacks.extend(["not found in the document", "not found", "n/a", "not available"])

    table_lines = [line for line in response_text.splitlines() if line.strip().startswith("|") and "|---" not in line and "| :-" not in line]
    if len(table_lines) > 2:
        total_cells = 0
        fallback_cells = 0
        for line in table_lines[1:]:  # Skip table header
            cells = [c.strip() for c in line.split("|")[1:-1]]
            for cell in cells:
                if not cell:
                    continue
                total_cells += 1
                cell_lower = cell.lower()
                if any(fb in cell_lower for fb in user_fallbacks):
                    fallback_cells += 1
        
        if total_cells > 0:
            ratio = fallback_cells / total_cells
            if ratio > 0.35:
                print(f"[CACHE SKIP] High fallback cell ratio ({ratio:.1%} > 35%) in table response, skipping cache save.")
                return

    query_vector = embeddings.embed_query(BGE_PREFIX + query_text)
    point_id = str(uuid.uuid4())
    
    try:
        client.upsert(
            collection_name=cache_collection_name,
            points=[
                models.PointStruct(
                    id=point_id,
                    vector=query_vector,
                    payload={
                        "query": query_text,
                        "response": response_text,
                        "document_filter": document_filter
                    }
                )
            ]
        )
        safe_q = query_text[:50].replace('\n', ' ').encode('ascii', 'ignore').decode('ascii')
        print(f"[CACHE WRITE] Saved response for query: '{safe_q}...' to cache.")
    except Exception as e:
        print(f"[CACHE ERROR] save_to_cache failed: {e}")

def delete_cache_entry(embeddings, query_text, document_filter: str = None):
    """
    Finds and deletes semantically matching query entries from the cache (for user regenerate requests).
    """
    query_vector = embeddings.embed_query(BGE_PREFIX + query_text)
    
    search_filter = None
    if document_filter:
        search_filter = models.Filter(
            must=[models.FieldCondition(key="document_filter", match=models.MatchValue(value=document_filter))]
        )
        
    try:
        results = client.query_points(
            collection_name=cache_collection_name,
            query=query_vector,
            query_filter=search_filter,
            limit=5
        ).points
        
        point_ids = [p.id for p in results if p.score >= 0.85]
        if point_ids:
            client.delete(
                collection_name=cache_collection_name,
                points_selector=models.PointIdsList(points=point_ids)
            )
            print(f"[CACHE] Erased {len(point_ids)} stale cache entries for query: '{query_text}'")
    except Exception as e:
        print(f"[CACHE ERROR] Failed to delete cache entry: {e}")

def clear_cache(document_filter: str = None):
    """
    Clears cached entries. If document_filter is provided, only clears cache for that document.
    """
    if document_filter:
        try:
            client.delete(
                collection_name=cache_collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="document_filter",
                                match=models.MatchValue(value=document_filter)
                            )
                        ]
                    )
                )
            )
            print(f"[CACHE] Cleared cache entries for document: {document_filter}")
        except Exception as e:
            print(f"[CACHE ERROR] Failed to clear cache for {document_filter}: {e}")
    else:
        try:
            client.delete_collection(collection_name=cache_collection_name)
            init_cache_collection()
            print("[CACHE] Cleared entire cache collection.")
        except Exception as e:
            print(f"[CACHE ERROR] Failed to clear entire cache: {e}")
