import os
import time
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http import models

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from core.search import get_embedding_model

def run_reindex():
    load_dotenv()
    
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    collection_name = "audit_documents"
    
    if not qdrant_url or not qdrant_api_key:
        print("Error: QDRANT_URL or QDRANT_API_KEY missing in .env")
        return
        
    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
    
    # 1. Confirm collection exists and vector dimension
    try:
        col_info = client.get_collection(collection_name)
        dim = col_info.config.params.vectors.size
        print(f"Connected to Qdrant collection '{collection_name}'. Vector dimension: {dim}.")
        if dim != 384:
            print(f"Warning: Expected dimension 384, found {dim}.")
    except Exception as e:
        print(f"Failed to access collection '{collection_name}': {e}")
        return

    # 2. Fetch all points
    print("Fetching all points from Qdrant... this may take a moment.")
    points_to_reindex = []
    
    # Using scroll API to fetch all points
    next_page_offset = None
    total_fetched = 0
    
    while True:
        records, next_page_offset = client.scroll(
            collection_name=collection_name,
            limit=500,
            with_payload=True,
            with_vectors=False,
            offset=next_page_offset
        )
        
        for r in records:
            points_to_reindex.append({
                "id": r.id,
                "payload": r.payload
            })
            
        total_fetched += len(records)
        print(f"Fetched {total_fetched} chunks...")
        
        if next_page_offset is None:
            break
            
    print(f"Finished fetching {len(points_to_reindex)} total chunks.")
    if len(points_to_reindex) == 0:
        print("No documents found to re-index. Exiting.")
        return
        
    # 3. Re-embed and upsert in batches
    print("Initializing embedding model...")
    embeddings = get_embedding_model()
    
    batch_size = 64
    success_count = 0
    fail_count = 0
    
    print("Starting re-embedding and upsert process...")
    t_start = time.time()
    
    for i in range(0, len(points_to_reindex), batch_size):
        batch = points_to_reindex[i:i+batch_size]
        
        # Note: older indexed chunks might not have 'embed_text' stored in payload
        # since it was just added to main.py. We fallback to 'text' if missing.
        texts_to_embed = [p["payload"].get("embed_text", p["payload"].get("text", "")) for p in batch]
        
        try:
            # Correctly use embed_documents to avoid query instruction prefix
            vectors = embeddings.embed_documents(texts_to_embed)
            
            new_points = []
            for j, p in enumerate(batch):
                new_points.append(
                    models.PointStruct(
                        id=p["id"],
                        vector=vectors[j],
                        payload=p["payload"]
                    )
                )
                
            client.upsert(
                collection_name=collection_name,
                points=new_points
            )
            success_count += len(batch)
            print(f"  Upserted batch {i//batch_size + 1} ({success_count}/{len(points_to_reindex)} chunks processed)...")
            
        except Exception as e:
            print(f"  Error processing batch {i//batch_size + 1}: {e}")
            fail_count += len(batch)
            
    t_total = time.time() - t_start
    print("\n=== Re-indexing Complete ===")
    print(f"Total time: {t_total:.1f} seconds")
    print(f"Successfully re-embedded & upserted: {success_count} chunks")
    print(f"Failed chunks: {fail_count}")

if __name__ == "__main__":
    run_reindex()
