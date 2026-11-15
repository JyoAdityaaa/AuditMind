import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http import models

load_dotenv()
qdrant_url = os.getenv("QDRANT_URL")
qdrant_api_key = os.getenv("QDRANT_API_KEY")
client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)

res, _ = client.scroll(
    collection_name="audit_documents",
    scroll_filter=models.Filter(
        must=[models.FieldCondition(key="source_type", match=models.MatchValue(value="document_card"))]
    ),
    limit=1,
    with_payload=True,
    with_vectors=False
)
if res:
    print("Found document card!")
    print(res[0].payload.get('text'))
else:
    print("Document card not found.")
