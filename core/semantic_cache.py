import os
import uuid
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http import models

# 1. Load environment variables
load_dotenv()
qdrant_url = os.getenv("QDRANT_URL")
qdrant_api_key = os.getenv("QDRANT_API_KEY")
cache_collection_name = "search_cache"

# Initialize Qdrant Client
client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)

def init_cache_collection():
    """
    Initializes the cache collection in Qdrant with vector size 384.
    """
    collections = client.get_collections()
    existing_names = [col.name for col in collections.collections]
    
    if cache_collection_name not in existing_names:
        print(f"Initializing semantic cache collection '{cache_collection_name}'...")
        client.create_collection(
            collection_name=cache_collection_name,
            vectors_config=models.VectorParams(
                size=384,
                distance=models.Distance.COSINE
            )
        )
        print("Semantic cache collection initialized.")
    else:
        print(f"Semantic cache collection '{cache_collection_name}' is ready.")

def check_cache(embeddings, query_text, threshold=0.95, document_filter: str = None):
    """
    Checks if a semantically similar question exists in the cache.
    Returns (cached_response, score) if found, otherwise returns (None, 0.0).
    """
    # Embed the incoming query text using the same model
    query_vector = embeddings.embed_query(query_text)
    
    search_filter = None
    if document_filter:
        search_filter = models.Filter(
            must=[models.FieldCondition(key="document_filter", match=models.MatchValue(value=document_filter))]
        )
    
    # Search the cache collection
    results = client.query_points(
        collection_name=cache_collection_name,
        query=query_vector,
        query_filter=search_filter,
        limit=1
    ).points
    
    if results:
        top_match = results[0]
        print(f"[CACHE DEBUG] Top match score: {top_match.score:.4f} for query '{top_match.payload['query']}'")
        # Check if the match is close enough based on the threshold
        if top_match.score >= threshold:
            print(f"[CACHE HIT] Found semantically matching query in cache (Score: {top_match.score:.4f})")
            return top_match.payload["response"], top_match.score
            
    return None, 0.0

def save_to_cache(embeddings, query_text, response_text, document_filter: str = None):
    """
    Saves a query-response pair to the semantic cache collection.
    """
    query_vector = embeddings.embed_query(query_text)
    
    point_id = str(uuid.uuid4())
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
    print(f"[CACHE WRITE] Saved response for query: '{query_text}' to cache.")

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
            # Delete all by recreating collection
            client.delete_collection(collection_name=cache_collection_name)
            init_cache_collection()
            print("[CACHE] Cleared entire cache collection.")
        except Exception as e:
            print(f"[CACHE ERROR] Failed to clear entire cache: {e}")

# Self-testing the cache layer locally
if __name__ == "__main__":
    from langchain_huggingface import HuggingFaceEmbeddings
    
    # Initialize the collection
    init_cache_collection()
    
    print("Loading embedding model...")
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    # Define sample query & response
    sample_query = "What is the withholding tax rate for contractor payments?"
    sample_response = "The TDS rate for contractor payments under Section 194C is 2%."
    
    # 1. Test: Write to cache
    save_to_cache(embeddings, sample_query, sample_response)
    
    # 2. Test: Direct Cache Hit
    print("\n--- Testing Exact Match Check ---")
    hit = check_cache(embeddings, sample_query)
    print("Result:", hit)
    
    # 3. Test: Semantic Match Check (different words, same meaning)
    semantic_query = "TDS rates applied for subcontractors"
    print(f"\n--- Testing Semantic Match Check for query: '{semantic_query}' ---")
    # We use a slightly lower threshold of 0.85 to show semantic lookup
    hit_semantic = check_cache(embeddings, semantic_query, threshold=0.85)
    print("Result:", hit_semantic)
