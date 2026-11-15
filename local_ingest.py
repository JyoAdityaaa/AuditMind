import os
import uuid
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http import models

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.chunker import chunk_document
from core.search import get_embedding_model

def run_local_ingest():
    load_dotenv()
    filename = "RagTest-Independent-Auditors-Report1.pdf"
    file_path = os.path.join("data", filename)
    
    print("Chunking document...")
    chunks = chunk_document(file_path, max_chars=1200, overlap_chars=200)
    print(f"Generated {len(chunks)} chunks.")
    
    print("Embedding chunks...")
    embeddings = get_embedding_model()
    texts_to_embed = [c['embed_text'] for c in chunks]
    vectors = embeddings.embed_documents(texts_to_embed)
    
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    collection_name = "audit_documents"
    
    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
    
    doc_id = chunks[0].get('doc_id')
    
    print("Deleting old chunks...")
    client.delete(
        collection_name=collection_name,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                should=[
                    models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
                ]
            )
        )
    )
    
    points = []
    for index, chunk_dict in enumerate(chunks):
        point = models.PointStruct(
            id=str(uuid.uuid4()),
            vector=vectors[index],
            payload={
                "text": chunk_dict['text'],
                "embed_text": chunk_dict['embed_text'],
                "source_file": chunk_dict['source_file'],
                "doc_id": chunk_dict.get('doc_id', doc_id),
                "doc_name": chunk_dict.get('doc_name', filename),
                "entity_name": chunk_dict.get('entity_name', 'Unknown Entity'),
                "fiscal_year": chunk_dict.get('fiscal_year', 'N/A'),
                "report_type": chunk_dict.get('report_type', "Auditor's Report"),
                "page_count": chunk_dict.get('page_count', 1),
                "upload_timestamp": chunk_dict.get('upload_timestamp', ''),
                "chunk_index": index,
                "section": chunk_dict.get('section', ''),
                "page": chunk_dict.get('page', 1),
                "chunk_id": chunk_dict.get('chunk_id', ''),
                "bbox": chunk_dict.get('bbox', []),
                "source_type": chunk_dict.get('source_type', 'prose'),
                "table_title": chunk_dict.get('table_title', ''),
                "group_id": chunk_dict.get('group_id', ''),
            }
        )
        points.append(point)
        
    print("Upserting new chunks in batches...")
    batch_size = 50
    for i in range(0, len(points), batch_size):
        batch = points[i:i+batch_size]
        for attempt in range(3):
            try:
                client.upsert(
                    collection_name=collection_name,
                    points=batch
                )
                print(f"Upserted batch {i//batch_size + 1}")
                break
            except Exception as e:
                print(f"Batch {i//batch_size + 1} failed: {e}")
                import time
                time.sleep(2)
    print("Done!")

if __name__ == "__main__":
    run_local_ingest()
