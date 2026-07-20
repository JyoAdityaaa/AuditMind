import os
import uuid
import logging
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http import models
from langchain_huggingface import HuggingFaceEmbeddings

# Import our semantic cache functions
from core.semantic_cache import check_cache, save_to_cache, init_cache_collection, clear_cache
# Import our agent graph app
from core.agent_graph import app as agent_app
# Import our layout-aware document chunker
from core.chunker import chunk_document

# 1. Load environment and configure logging
#
# load_dotenv() reads from a local .env file when running locally.
# On production platforms (Render, AWS, Heroku, Railway, etc.) environment
# variables are injected directly into the process environment BEFORE the app
# starts, so load_dotenv() is effectively a no-op there — the os.getenv() calls
# below will still resolve correctly from the host-injected environment.
load_dotenv()

# --- Startup guard: fail fast with a clear message if required secrets are absent ---
_REQUIRED_ENV_VARS = {
    "GEMINI_API_KEY": "Google Gemini API key (get one at https://aistudio.google.com/)",
    "QDRANT_URL":     "Qdrant Cloud cluster URL (e.g. https://xyz.qdrant.io)",
    "QDRANT_API_KEY": "Qdrant Cloud API key",
}
_missing = [f"  {var}  — {desc}" for var, desc in _REQUIRED_ENV_VARS.items() if not os.getenv(var)]
if _missing:
    raise EnvironmentError(
        "\n\n[AuditMind] STARTUP FAILED — Missing required environment variables:\n"
        + "\n".join(_missing)
        + "\n\nFor local development: copy .env.example → .env and fill in the values."
        + "\nFor production: set these variables in your platform's environment settings.\n"
    )

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler("logs/auditmind.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("AuditMind_API")

logger.info("Initializing search cache collection (if not exists)...")
init_cache_collection()

logger.info("Loading local embedding model for cache and ingestion...")
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

# 2. FastAPI Application Setup
app = FastAPI(
    title="AuditMind RAG Agent API",
    description="Backend API supporting conversational auditing and live tax query searches.",
    version="1.0.0"
)

# Mount static directory and documents directory
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/documents", StaticFiles(directory="data"), name="documents")

@app.get("/")
async def root():
    return FileResponse("static/index.html")

@app.get("/upload")
async def serve_upload():
    return FileResponse("static/upload.html")

@app.get("/app")
async def serve_app():
    return FileResponse("static/app.html")

# Configure CORS so your frontend (inspired by Claude) can connect from localhost
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Local memory to track chat history metadata for the left sidebar
chat_history_store: List[Dict[str, Any]] = []

class QueryRequest(BaseModel):
    question: str
    history: List[Dict[str, Any]] = []
    document_id: Optional[str] = None
    skip_cache: bool = False

class QueryResponse(BaseModel):
    response: str
    cached: bool
    logs: List[str]
    citations_map: Dict[str, Any] = {}

class ClearCacheRequest(BaseModel):
    document_id: Optional[str] = None

@app.post("/clear-cache")
def api_clear_cache(payload: ClearCacheRequest):
    try:
        clear_cache(document_filter=payload.document_id)
        return {"status": "success", "message": f"Cache cleared for document_id: {payload.document_id}" if payload.document_id else "Entire cache cleared."}
    except Exception as e:
        logger.error(f"Failed to clear cache: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ask", response_model=QueryResponse)
def ask_question(payload: QueryRequest):
    """
    Main chat endpoint. Checks semantic cache first, then triggers the LangGraph agent pipeline.
    """
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
        
    logger.info(f"API Received Query: '{question}'")
    
    # 1. Check semantic cache
    if not payload.skip_cache:
        try:
            cached_response, score = check_cache(embeddings, question, threshold=0.90, document_filter=payload.document_id)
            if cached_response:
                logger.info(f"Cache HIT for query: '{question}' (similarity: {score:.4f})")
                
                # Store in local history for sidebar tracking
                chat_history_store.append({
                    "id": str(uuid.uuid4()),
                    "question": question,
                    "response": cached_response,
                    "cached": True
                })
                
                return QueryResponse(
                    response=cached_response,
                    cached=True,
                    logs=[f"System: Answer retrieved directly from semantic cache (similarity: {score:.4f})."]
                )
        except Exception as e:
            logger.warning(f"Failed to check cache: {str(e)}")
    else:
        logger.info("Cache lookup skipped due to skip_cache=True")

    # 2. Cache Miss - Execute LangGraph Graph
    logger.info("Cache Miss. Running Multi-Agent Pipeline...")
    try:
        state = agent_app.invoke({"question": question, "chat_history": payload.history, "logs": [], "document_id": payload.document_id})
        response_text = state.get("response", "No answer could be generated.")
        logs = state.get("logs", [])
        
        # 3. Process Citations
        retrieved_chunks = state.get("retrieved_chunks", [])
        
        # Build a fast lookup dictionary for chunk_id -> chunk data
        chunk_lookup = {}
        for chunk in retrieved_chunks:
            if isinstance(chunk, tuple) and len(chunk) > 0:
                point = chunk[0]
                if hasattr(point, "payload"):
                    cid = point.payload.get("chunk_id")
                    if cid:
                        chunk_lookup[cid] = point.payload
                        
        import re
        citations_map = {}
        citation_counter = 1
        
        def replace_citation(match):
            nonlocal citation_counter
            cid = match.group(1)
            
            # If the LLM hallucinated a chunk ID, just remove the tag
            if cid not in chunk_lookup:
                return ""
                
            # Check if this chunk_id was already mapped to a number in this response
            existing_num = None
            for num_str, data in citations_map.items():
                if data.get("chunk_id") == cid:
                    existing_num = num_str
                    break
                    
            if existing_num:
                return f"[{existing_num}]"
                
            # Assign new number
            num = str(citation_counter)
            citations_map[num] = {
                "chunk_id": cid,
                "source_file": chunk_lookup[cid].get("source_file"),
                "page": chunk_lookup[cid].get("page"),
                "text": chunk_lookup[cid].get("text"),
                "bbox": chunk_lookup[cid].get("bbox", [])
            }
            citation_counter += 1
            return f"[{num}]"
            
        # Find all [uuid-1234] style tags in the response and replace them
        formatted_response = re.sub(r'\[([a-f0-9\-]{36})\]', replace_citation, response_text)
        
        # Save to semantic cache
        try:
            save_to_cache(embeddings, question, formatted_response, document_filter=payload.document_id)
        except Exception as e:
            logger.warning(f"Failed to save to cache: {str(e)}")
            
        # Store in local history
        chat_history_store.append({
            "id": str(uuid.uuid4()),
            "question": question,
            "response": formatted_response,
            "cached": False,
            "citations_map": citations_map
        })
        
        return QueryResponse(
            response=formatted_response,
            cached=False,
            logs=logs,
            citations_map=citations_map
        )
    except Exception as e:
        logger.error(f"Error executing agent pipeline: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while generating the response: {str(e)}"
        )

@app.post("/query")
def query_endpoint(payload: QueryRequest):
    """
    Evaluation query endpoint. Runs the RAG agent pipeline and returns both
    the generated answer and the list of retrieved text contexts.
    """
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
        
    logger.info(f"API Evaluation Query: '{question}'")
    
    # Run agent pipeline (cache intentionally bypassed for evaluation queries)
    try:
        state = agent_app.invoke({"question": question, "chat_history": payload.history, "logs": [], "document_id": payload.document_id})
        response_text = state.get("response", "No answer could be generated.")
        
        # Save to semantic cache
        try:
            save_to_cache(embeddings, question, response_text, document_filter=payload.document_id)
        except Exception as e:
            logger.warning(f"Failed to save to cache in evaluation query: {str(e)}")
            
        # Extract context texts from retrieved chunks
        retrieved_chunks = state.get("retrieved_chunks", [])
        contexts = []
        for chunk in retrieved_chunks:
            # retrieved_chunks is a list of (point_obj, score) tuples
            if isinstance(chunk, tuple) and len(chunk) > 0:
                point = chunk[0]
                if hasattr(point, "payload") and "text" in point.payload:
                    contexts.append(point.payload["text"])
            elif hasattr(chunk, "payload") and "text" in chunk.payload:
                contexts.append(chunk.payload["text"])
                
        return {"answer": response_text, "contexts": contexts}
        
    except Exception as e:
        logger.error(f"Error executing agent pipeline in evaluation query: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred during evaluation query: {str(e)}"
        )

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Accepts PDF or Text file uploads, chunks the text layout-awarely, encodes, and uploads points to Qdrant.
    """
    filename = file.filename
    content_type = file.content_type
    logger.info(f"Uploading file: {filename} ({content_type})")
    
    # Create a temp directory inside the workspace to store the file temporarily for layout-aware chunking
    temp_dir = os.path.join(os.getcwd(), "temp")
    os.makedirs(temp_dir, exist_ok=True)
    temp_file_path = os.path.join(temp_dir, filename)
    
    try:
        # Read file bytes and check size
        file_bytes = await file.read()
        if len(file_bytes) > 50 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="File exceeds 50MB limit.")
            
        with open(temp_file_path, "wb") as f:
            f.write(file_bytes)
            
        # 1. Chunk document using layout-aware chunker
        chunks = chunk_document(temp_file_path, max_chars=1200, overlap_chars=150)
        if not chunks:
            raise HTTPException(status_code=400, detail="Uploaded file is empty or could not be parsed.")
            
        logger.info(f"Layout-aware chunked '{filename}' into {len(chunks)} fragments.")
        
        # 2. Create point payloads and upload to Qdrant
        qdrant_url = os.getenv("QDRANT_URL")
        qdrant_api_key = os.getenv("QDRANT_API_KEY")
        collection_name = "audit_documents"
        
        qdrant_client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        
        points = []
        
        # Delete existing chunks for this filename to prevent duplicates on re-upload
        try:
            qdrant_client.delete(
                collection_name=collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="source_file",
                                match=models.MatchValue(value=filename)
                            )
                        ]
                    )
                )
            )
            logger.info(f"Cleaned up any existing chunks for '{filename}' in Qdrant.")
            # Also auto-invalidate the semantic cache for this document on re-upload
            clear_cache(document_filter=filename)
        except Exception as e:
            logger.info(f"No existing chunks to clean up for '{filename}' (or collection missing).")
            
        for index, chunk_dict in enumerate(chunks):
            vector = embeddings.embed_query(chunk_dict['embed_text'])
            point = models.PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "text": chunk_dict['text'],
                    "source_file": chunk_dict['source_file'],
                    "chunk_index": index,
                    "section": chunk_dict.get('section', ''),
                    "page": chunk_dict.get('page', 1),
                    "chunk_id": chunk_dict.get('chunk_id', ''),
                    "bbox": chunk_dict.get('bbox', [])
                }
            )
            points.append(point)
            
        # Ensure collection exists (auto-create if deleted)
        existing = [c.name for c in qdrant_client.get_collections().collections]
        if collection_name not in existing:
            qdrant_client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE)
            )
            qdrant_client.create_payload_index(
                collection_name=collection_name,
                field_name="text",
                field_schema=models.TextIndexParams(
                    type="text",
                    tokenizer=models.TokenizerType.WORD,
                    lowercase=True,
                    min_token_len=2,
                    max_token_len=20
                )
            )
            qdrant_client.create_payload_index(
                collection_name=collection_name,
                field_name="source_file",
                field_schema="keyword"
            )
            logger.info(f"Auto-created collection '{collection_name}'.")

        qdrant_client.upsert(
            collection_name=collection_name,
            points=points
        )

        logger.info(f"Successfully uploaded {len(points)} chunks for '{filename}'.")
        return {
            "status": "success",
            "document_id": filename,
            "filename": filename,
            "chunks_count": len(chunks),
            "detail": f"Successfully ingested {filename}."
        }
    except Exception as e:
        logger.error(f"Ingestion error for {filename}: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to ingest document: {str(e)}"
        )
    finally:
        # Clean up temporary file
        if os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except Exception:
                pass

@app.delete("/documents")
async def clear_documents():
    """
    Clears ALL documents from the Qdrant vector store and resets the semantic cache.
    Call this before uploading a new document to avoid stale results from old files.
    """
    logger.info("Clearing all documents from Qdrant and resetting semantic cache...")
    
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    qdrant_client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
    
    cleared = []
    
    for col_name in ["audit_documents", "search_cache"]:
        try:
            existing = [c.name for c in qdrant_client.get_collections().collections]
            if col_name in existing:
                qdrant_client.delete_collection(collection_name=col_name)
                logger.info(f"Deleted collection '{col_name}'.")
            
            # Recreate the collection
            qdrant_client.create_collection(
                collection_name=col_name,
                vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE)
            )
            
            # Recreate text index for audit_documents
            if col_name == "audit_documents":
                qdrant_client.create_payload_index(
                    collection_name=col_name,
                    field_name="text",
                    field_schema=models.TextIndexParams(
                        type="text",
                        tokenizer=models.TokenizerType.WORD,
                        lowercase=True,
                        min_token_len=2,
                        max_token_len=20
                    )
                )
                qdrant_client.create_payload_index(
                    collection_name=col_name,
                    field_name="source_file",
                    field_schema="keyword"
                )
            
            cleared.append(col_name)
            logger.info(f"Recreated collection '{col_name}'.")
        except Exception as e:
            logger.error(f"Error clearing collection '{col_name}': {str(e)}")
            raise HTTPException(status_code=500, detail=f"Failed to clear {col_name}: {str(e)}")
    
    # Also clear in-memory chat history
    chat_history_store.clear()
    
    return {"status": "success", "detail": f"Cleared collections: {', '.join(cleared)}. Ready for fresh upload."}

@app.get("/history")
async def get_history():
    """
    Returns the session history metadata (questions and IDs) for left-sidebar display.
    """
    # Exclude full response payloads to keep the sidebar load lightweight
    sidebar_items = [
        {"id": item["id"], "question": item["question"]} for item in chat_history_store
    ]
    return sidebar_items

if __name__ == "__main__":
    import uvicorn
    # Start the dev server locally on port 8000
    uvicorn.run(app, host="127.0.0.1", port=8000)
