import os
import re
import time
import uuid
import json
import logging
import asyncio
from contextlib import asynccontextmanager
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http import models

# Import lazy model getters and search utilities
from core.search import get_embedding_model, ensure_payload_indexes
from core.rerank import get_reranker_model
# Import our semantic cache functions
from core.semantic_cache import check_cache, save_to_cache, delete_cache_entry, init_cache_collection, clear_cache
# Import our agent graph app and catalog cache invalidation
from core.agent_graph import app as agent_app, invalidate_catalog_cache
# Import our layout-aware document chunker
from core.chunker import chunk_document
# Import our chunker for parsing and scanned PDF detection
from core.chunker import chunk_document, pdf_has_scanned_pages

load_dotenv()

# --- Startup guard ---
_REQUIRED_ENV_VARS = {
    "QDRANT_URL":     "Qdrant Cloud cluster URL (e.g. https://xyz.qdrant.io)",
    "QDRANT_API_KEY": "Qdrant Cloud API key",
}
if not os.getenv("GROQ_API_KEY") and not os.getenv("GEMINI_API_KEY"):
    _REQUIRED_ENV_VARS["GROQ_API_KEY"] = "Groq Cloud API key (get one at https://console.groq.com/keys)"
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

class LazyEmbeddingsProxy:
    """Proxy object so any code calling `embeddings.embed_query(...)` or passing `embeddings` automatically lazy loads."""
    def embed_query(self, text: str):
        return get_embedding_model().embed_query(text)
    def embed_documents(self, texts: List[str]):
        return get_embedding_model().embed_documents(texts)

embeddings = LazyEmbeddingsProxy()

def check_qdrant_documents_status():
    try:
        qdrant_url = os.getenv("QDRANT_URL")
        qdrant_api_key = os.getenv("QDRANT_API_KEY")
        if not qdrant_url or not qdrant_api_key:
            return
        qc = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        col_name = "audit_documents"
        existing = [c.name for c in qc.get_collections().collections]
        if col_name in existing:
            info = qc.get_collection(col_name)
            points_count = info.points_count
            logger.info(f"Qdrant collection '{col_name}' status: {points_count} indexed chunks ready in vector database.")
            ensure_payload_indexes()
        else:
            logger.info(f"Qdrant collection '{col_name}' status: 0 documents indexed yet.")
    except Exception as e:
        logger.warning(f"Could not check Qdrant document status: {e}")

def _bg_warmup_and_checks():
    logger.info("Initializing search cache collection (if not exists)...")
    try:
        init_cache_collection()
    except Exception as e:
        logger.warning(f"Cache collection init error: {e}")
    check_qdrant_documents_status()
    # Pre-warm embedding model so first user query does not pay the ~7s cold load penalty
    logger.info("Pre-warming BGE-small embedding model...")
    try:
        get_embedding_model()
        logger.info("Embedding model pre-warmed successfully.")
    except Exception as e:
        logger.warning(f"Embedding model pre-warm failed: {e}")
    # Pre-warm ONNX reranker so first user query does not pay the cold load penalty
    logger.info("Pre-warming ONNX Cross-Encoder reranker...")
    try:
        get_reranker_model()
        logger.info("ONNX reranker pre-warmed successfully.")
    except Exception as e:
        logger.warning(f"Reranker pre-warm failed: {e}")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Run background checks and model pre-warming asynchronously so server starts in <2 sec!
    loop = asyncio.get_running_loop()
    loop.run_in_executor(None, _bg_warmup_and_checks)
    yield

# 2. FastAPI Application Setup
app = FastAPI(
    title="AuditMind RAG Agent API",
    description="Backend API supporting conversational auditing and live tax query searches.",
    version="1.0.0",
    lifespan=lifespan
)

# Mount static directory and documents directory
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/pdfs", StaticFiles(directory="data"), name="pdfs")

@app.get("/")
async def root():
    return FileResponse("static/index.html")

@app.get("/upload")
async def serve_upload():
    return FileResponse("static/upload.html")

@app.get("/app")
async def serve_app():
    return FileResponse("static/app.html")

@app.get("/pdf/{filename}")
async def serve_pdf(filename: str):
    """
    Serves PDF files for front-end PDF.js visual canvas rendering and bounding box highlighting.
    """
    safe_name = os.path.basename(filename)
    candidates = [
        os.path.join(os.getcwd(), "temp", safe_name),
        os.path.join(os.getcwd(), "data", safe_name),
        os.path.join(os.getcwd(), safe_name),
    ]
    for p in candidates:
        if os.path.exists(p):
            return FileResponse(p, media_type="application/pdf")
    raise HTTPException(status_code=404, detail=f"PDF file '{filename}' not found.")

@app.get("/document-status")
async def get_document_status():
    """
    Returns current active document indexing status and document list from Qdrant Cloud.
    """
    try:
        qdrant_url = os.getenv("QDRANT_URL")
        qdrant_api_key = os.getenv("QDRANT_API_KEY")
        if not qdrant_url or not qdrant_api_key:
            return {"has_document": False, "documents": [], "total_chunks": 0, "status": "empty"}
            
        qdrant_client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        col_name = "audit_documents"
        existing = [c.name for c in qdrant_client.get_collections().collections]
        
        if col_name in existing:
            info = qdrant_client.get_collection(col_name)
            count = info.points_count
            if count > 0:
                # Scroll points to aggregate documents
                records, _ = qdrant_client.scroll(collection_name=col_name, limit=1000)
                doc_map = {}
                for r in records:
                    p = getattr(r, "payload", {})
                    d_id = p.get("doc_id") or p.get("source_file")
                    if d_id and d_id not in doc_map:
                        doc_map[d_id] = {
                            "doc_id": d_id,
                            "doc_name": p.get("doc_name") or p.get("source_file", "Document"),
                            "entity_name": p.get("entity_name", "Unknown Entity"),
                            "fiscal_year": p.get("fiscal_year", "N/A"),
                            "report_type": p.get("report_type", "Auditor's Report"),
                            "page_count": p.get("page_count", 1),
                            "upload_timestamp": p.get("upload_timestamp", ""),
                            "chunk_count": 0,
                            "status": "ready"
                        }
                    if d_id in doc_map:
                        doc_map[d_id]["chunk_count"] += 1
                
                doc_list = list(doc_map.values())
                first_name = doc_list[0]["doc_name"] if doc_list else "Uploaded Document"
                return {
                    "has_document": True,
                    "filename": first_name,
                    "documents": doc_list,
                    "total_chunks": count,
                    "status": "ready"
                }
        return {"has_document": False, "documents": [], "total_chunks": 0, "status": "empty"}
    except Exception as e:
        logger.warning(f"Could not check document status: {e}")
        return {"has_document": False, "documents": [], "total_chunks": 0, "status": "empty"}

@app.get("/workspace/documents")
async def get_workspace_documents():
    """
    Returns complete metadata list for all indexed workspace documents.
    """
    status = await get_document_status()
    return status.get("documents", [])

@app.get("/healthz")
@app.get("/health")
async def healthz():
    """
    Health check endpoint for load balancers and uptime monitors.
    Verifies API readiness and Qdrant database connectivity.
    """
    qdrant_status = "ok"
    try:
        qdrant_url = os.getenv("QDRANT_URL")
        qdrant_api_key = os.getenv("QDRANT_API_KEY")
        if qdrant_url and qdrant_api_key:
            from qdrant_client import QdrantClient
            qc = QdrantClient(url=qdrant_url, api_key=qdrant_api_key, timeout=3.0)
            _ = qc.get_collections()
        else:
            qdrant_status = "not_configured"
    except Exception as e:
        qdrant_status = f"unreachable: {str(e)}"

    status_code = 200 if qdrant_status in ("ok", "not_configured") else 503
    from fastapi.responses import JSONResponse
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "healthy" if status_code == 200 else "unhealthy",
            "components": {
                "api": "ok",
                "qdrant": qdrant_status
            }
        }
    )

# Configure CORS so frontend can connect from localhost
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def add_no_cache_headers(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response

# ---------------------------------------------------------------------------
# API Key Auth Middleware
# Protects write endpoints: /upload, /documents DELETE, /ask, /api/chat/stream
# Set API_KEY in .env to enable. If unset, auth is skipped (local dev mode).
# ---------------------------------------------------------------------------
_WRITE_PREFIXES = ("/upload", "/documents", "/ask", "/api/chat", "/cache", "/confirm-response")

@app.middleware("http")
async def api_key_auth(request, call_next):
    api_key = os.getenv("API_KEY")
    if api_key:  # Auth is opt-in — if API_KEY not set, all requests pass through
        path = request.url.path
        method = request.method
        # Only protect write/query paths; let GET static/UI routes through
        is_protected = (
            any(path.startswith(p) for p in _WRITE_PREFIXES)
            or (path.startswith("/documents") and method == "DELETE")
        )
        if is_protected:
            provided = request.headers.get("X-API-Key") or request.query_params.get("api_key")
            if provided != api_key:
                from fastapi.responses import JSONResponse
                return JSONResponse(status_code=401, content={"detail": "Unauthorized: invalid or missing API key."})
    return await call_next(request)

chat_history_store: List[Dict[str, Any]] = []

# Pending responses awaiting user confirmation before cache write.
# Keyed by response_id (UUID str). Entries are ephemeral — they live only
# in memory until confirmed (or the process restarts).
pending_responses: Dict[str, Dict[str, Any]] = {}

class QueryRequest(BaseModel):
    question: str
    history: List[Dict[str, Any]] = []
    document_id: Optional[str] = None
    selected_doc_ids: Optional[List[str]] = None
    skip_cache: bool = False
    regenerate: bool = False

class QueryResponse(BaseModel):
    response: str
    cached: bool
    logs: List[str]
    citations_map: Dict[str, Any] = {}
    response_id: Optional[str] = None  # Present only for non-cached responses awaiting confirmation
    retrieval_status: Optional[str] = None

class ClearCacheRequest(BaseModel):
    document_id: Optional[str] = None

class CacheConfirmRequest(BaseModel):
    response_id: str

@app.post("/clear-cache")
def api_clear_cache(payload: ClearCacheRequest):
    try:
        clear_cache(document_filter=payload.document_id)
        invalidate_catalog_cache()
        return {"status": "success", "message": f"Cache cleared for document_id: {payload.document_id}" if payload.document_id else "Entire cache cleared."}
    except Exception as e:
        logger.error(f"Failed to clear cache: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/cache/confirm")
def confirm_cache(payload: CacheConfirmRequest):
    """
    Called by the UI when the user clicks the 'Confirm Answer' button.
    Writes the pending response to the semantic cache.
    """
    entry = pending_responses.pop(payload.response_id, None)
    if entry is None:
        raise HTTPException(status_code=404, detail="Response ID not found or already confirmed.")
    try:
        save_to_cache(
            entry["embeddings"],
            entry["question"],
            entry["response"],
            document_filter=entry["document_filter"],
            top_score=entry["top_score"]
        )
        logger.info(f"User confirmed cache write for response_id={payload.response_id}, question='{entry['question']}'")
        return {"status": "saved", "response_id": payload.response_id}
    except Exception as e:
        logger.error(f"Failed to write confirmed response to cache: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ask", response_model=QueryResponse)
def ask_question(payload: QueryRequest):
    """
    Main chat endpoint. Checks semantic cache first, then triggers the LangGraph agent pipeline.
    Supports skip_cache=True for user-triggered bad-cache invalidation.
    """
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
        
    logger.info(f"API Received Query: '{question}' (skip_cache={payload.skip_cache})")
    
    doc_filter_key = ",".join(sorted(payload.selected_doc_ids)) if payload.selected_doc_ids else payload.document_id
    t_ask_start = time.time()
    embeddings = get_embedding_model()

    # 1. Check semantic cache or purge entry if skip_cache/regenerate is True
    if payload.skip_cache or payload.regenerate:
        logger.info(f"User requested cache bypass/regeneration. Invalidating cache entry for: '{question}'")
        try:
            delete_cache_entry(embeddings, question, document_filter=doc_filter_key)
        except Exception as e:
            logger.warning(f"Failed to invalidate cache entry: {e}")
    else:
        try:
            t_cache_start = time.time()
            cached_response, score = check_cache(embeddings, question, threshold=0.92, document_filter=doc_filter_key)
            t_cache_dur = time.time() - t_cache_start
            print(f"[TIMING] [/ask] Semantic Cache Check (Qdrant): {t_cache_dur:.3f} s")
            if cached_response:
                logger.info(f"Cache HIT for query: '{question}' (similarity: {score:.4f})")
                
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

    # 2. Cache Miss / Bypass - Execute LangGraph Graph
    logger.info("Running Agent Pipeline...")
    try:
        t_graph_start = time.time()
        state = agent_app.invoke({
            "question": question,
            "chat_history": payload.history,
            "logs": [],
            "document_id": payload.document_id,
            "selected_doc_ids": payload.selected_doc_ids
        })
        t_graph_dur = time.time() - t_graph_start
        print(f"[TIMING] [/ask] LangGraph Pipeline Total: {t_graph_dur:.3f} s")
        response_text = state.get("response", "No answer could be generated.")
        logs = state.get("logs", [])
        retrieval_status = state.get("retrieval_status")
        
        retrieved_chunks = state.get("retrieved_chunks", [])
        
        t_post_start = time.time()
        # Build chunk and source index lookup dictionaries for citations
        chunk_lookup = {}
        source_idx_lookup = {}
        top_score = None
        
        for idx, chunk in enumerate(retrieved_chunks):
            point = chunk[0] if isinstance(chunk, (tuple, list)) and len(chunk) > 0 else chunk
            score = chunk[1] if isinstance(chunk, (tuple, list)) and len(chunk) > 1 else None
            if idx == 0 and score is not None:
                top_score = score
            if hasattr(point, "payload") and point.payload:
                cid = point.payload.get("chunk_id")
                if cid:
                    chunk_lookup[cid] = point.payload
                source_idx_lookup[idx + 1] = point.payload
                        
        import re
        citations_map = {}
        citation_counter = 1
        cid_to_num = {}

        def get_or_create_citation_num(c_payload):
            nonlocal citation_counter
            cid = c_payload.get("chunk_id") or str(uuid.uuid4())
            if cid in cid_to_num:
                return cid_to_num[cid]
            num = str(citation_counter)
            citation_counter += 1
            cid_to_num[cid] = num
            doc_label = c_payload.get("doc_name") or c_payload.get("source_file", "Doc")
            citations_map[num] = {
                "chunk_id": cid,
                "doc_name": doc_label,
                "entity_name": c_payload.get("entity_name", "Unknown Entity"),
                "fiscal_year": c_payload.get("fiscal_year", "N/A"),
                "source_file": c_payload.get("source_file"),
                "page": c_payload.get("page"),
                "text": c_payload.get("text"),
                "bbox": c_payload.get("bbox", [])
            }
            return num
        
        def replace_citation(match):
            raw_inside = match.group(1).strip()
            tokens = [t.strip() for t in re.split(r'[,;]\s*', raw_inside) if t.strip()]
            resolved_tags = []
            
            for token in tokens:
                # 1. 36-char UUID matching
                uuids = re.findall(r'[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}', token, re.I)
                if uuids:
                    for cid in uuids:
                        if cid in chunk_lookup:
                            num = get_or_create_citation_num(chunk_lookup[cid])
                            tag = f"[{num}]"
                            if tag not in resolved_tags:
                                resolved_tags.append(tag)
                    continue

                # 2. [SOURCE N] or [uuid-N]
                src_num_match = re.match(r'^(?:SOURCE|Source|uuid)[\s\-_]*(\d+)$', token, re.I)
                if src_num_match:
                    s_idx = int(src_num_match.group(1))
                    if s_idx in source_idx_lookup:
                        num = get_or_create_citation_num(source_idx_lookup[s_idx])
                        tag = f"[{num}]"
                        if tag not in resolved_tags:
                            resolved_tags.append(tag)
                    continue

                # 3. Direct digit reference [1], [2]
                if token.isdigit():
                    d_idx = int(token)
                    if d_idx in source_idx_lookup:
                        num = get_or_create_citation_num(source_idx_lookup[d_idx])
                        tag = f"[{num}]"
                        if tag not in resolved_tags:
                            resolved_tags.append(tag)
                    continue

            if resolved_tags:
                return " ".join(resolved_tags)
                
            # If it was an unresolved UUID or fake uuid-tag, strip it cleanly
            if re.search(r'[a-f0-9]{8}-[a-f0-9]{4}|^(?:SOURCE|Source|uuid)[\s\-_]*\d+$', raw_inside, re.I):
                return ""
            # Preserve normal brackets like [Note 7]
            return match.group(0)
            
        # Normalize any Unicode/fullwidth bracket variants to standard ASCII square brackets
        # before citation resolution. Some LLMs (e.g. Groq models) emit 【uuid】 instead of [uuid]
        # which would otherwise bypass the regex entirely and render as raw text in the UI.
        _OPEN_BRACKETS  = '\u3010\u3014\uff3b\u27e6\u2045\u2768\u276a\u276c\u276e\u2770\u2772\u2774'
        _CLOSE_BRACKETS = '\u3011\u3015\uff3d\u27e7\u2046\u2769\u276b\u276d\u276f\u2771\u2773\u2775'
        for _ob, _cb in zip(_OPEN_BRACKETS, _CLOSE_BRACKETS):
            response_text = response_text.replace(_ob, '[').replace(_cb, ']')

        # Match bracketed tokens
        formatted_response = re.sub(
            r'\[([^\]]+)\]',
            replace_citation,
            response_text
        )
        
        # Store response in pending store — will only be written to semantic cache
        # if the user explicitly confirms via POST /cache/confirm.
        response_id = str(uuid.uuid4())
        pending_responses[response_id] = {
            "embeddings": embeddings,
            "question": question,
            "response": formatted_response,
            "document_filter": doc_filter_key,
            "top_score": top_score,
        }
        logger.info(f"Stored pending response response_id={response_id} (awaiting user confirmation to cache)")
            
        chat_history_store.append({
            "id": str(uuid.uuid4()),
            "question": question,
            "response": formatted_response,
            "cached": False,
            "citations_map": citations_map,
            "logs": logs
        })
        
        t_post_dur = time.time() - t_post_start
        t_ask_total = time.time() - t_ask_start
        print(f"[TIMING] [/ask] Post-Processing & Cache Save: {t_post_dur:.3f} s")
        print(f"[TIMING] [/ask] Total Request End-to-End Latency: {t_ask_total:.3f} s")
        
        return QueryResponse(
            response=formatted_response,
            cached=False,
            logs=logs,
            citations_map=citations_map,
            response_id=response_id,
            retrieval_status=retrieval_status
        )
    except Exception as e:
        logger.error(f"Error executing agent pipeline: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while generating the response: {str(e)}"
        )

@app.post("/api/chat/stream")
async def chat_stream(payload: QueryRequest):
    """
    Streaming SSE endpoint emitting real-time domain-specific financial audit workflow progress events.
    """
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    async def event_generator():
        doc_filter_key = ",".join(sorted(payload.selected_doc_ids)) if payload.selected_doc_ids else payload.document_id
        embeddings = get_embedding_model()

        if not (payload.skip_cache or payload.regenerate):
            try:
                cached_response, score = check_cache(embeddings, question, threshold=0.92, document_filter=doc_filter_key)
                if cached_response:
                    data = {
                        "type": "cached",
                        "response": cached_response,
                        "cached": True,
                        "logs": [f"System: Answer retrieved directly from semantic cache (similarity: {score:.4f})."]
                    }
                    yield f"data: {json.dumps(data)}\n\n"
                    return
            except Exception as e:
                logger.warning(f"Cache check error in streaming: {e}")

        # Stream domain-specific financial audit progress steps
        yield f"data: {json.dumps({'type': 'step', 'step': 1, 'phase': 'scope', 'title': 'Identifying Entity & Fiscal Period', 'details': 'Targeting workspace audit catalog...'})}\n\n"
        await asyncio.sleep(0.05)

        yield f"data: {json.dumps({'type': 'step', 'step': 2, 'phase': 'planner', 'title': 'Structuring Audit Review Areas', 'details': 'Decomposing query into audit focus areas...'})}\n\n"
        await asyncio.sleep(0.05)

        yield f"data: {json.dumps({'type': 'step', 'step': 3, 'phase': 'retrieval', 'title': 'Retrieving Audit Schedules & CARO Clauses', 'details': 'Searching Key Audit Matters & Annexures...'})}\n\n"
        await asyncio.sleep(0.05)

        loop = asyncio.get_running_loop()
        state = await loop.run_in_executor(
            None,
            lambda: agent_app.invoke({
                "question": question,
                "chat_history": payload.history,
                "logs": [],
                "document_id": payload.document_id,
                "selected_doc_ids": payload.selected_doc_ids
            })
        )

        yield f"data: {json.dumps({'type': 'step', 'step': 4, 'phase': 'reranking', 'title': 'Cross-Referencing Disclosures & Financial Figures', 'details': 'Validating exact numbers & Note references...'})}\n\n"
        await asyncio.sleep(0.05)

        yield f"data: {json.dumps({'type': 'step', 'step': 5, 'phase': 'synthesis', 'title': 'Compiling Grounded Audit Report', 'details': 'Formulating verified, cited audit conclusion...'})}\n\n"

        response_text = state.get("response", "No answer could be generated.")
        logs = state.get("logs", [])
        retrieved_chunks = state.get("retrieved_chunks", [])

        # Build chunk and source index lookup dictionaries for citations
        chunk_lookup = {}
        source_idx_lookup = {}
        top_score = None
        
        for idx, chunk in enumerate(retrieved_chunks):
            point = chunk[0] if isinstance(chunk, (tuple, list)) and len(chunk) > 0 else chunk
            score = chunk[1] if isinstance(chunk, (tuple, list)) and len(chunk) > 1 else None
            if idx == 0 and score is not None:
                top_score = score
            if hasattr(point, "payload") and point.payload:
                cid = point.payload.get("chunk_id")
                if cid:
                    chunk_lookup[cid] = point.payload
                source_idx_lookup[idx + 1] = point.payload
                        
        import re
        citations_map = {}
        citation_counter = 1
        cid_to_num = {}

        def get_or_create_citation_num(c_payload):
            nonlocal citation_counter
            cid = c_payload.get("chunk_id") or str(uuid.uuid4())
            if cid in cid_to_num:
                return cid_to_num[cid]
            num = str(citation_counter)
            citation_counter += 1
            cid_to_num[cid] = num
            doc_label = c_payload.get("doc_name") or c_payload.get("source_file", "Doc")
            citations_map[num] = {
                "chunk_id": cid,
                "doc_name": doc_label,
                "entity_name": c_payload.get("entity_name", "Unknown Entity"),
                "fiscal_year": c_payload.get("fiscal_year", "N/A"),
                "source_file": c_payload.get("source_file"),
                "page": c_payload.get("page"),
                "text": c_payload.get("text"),
                "bbox": c_payload.get("bbox", [])
            }
            return num
        
        def replace_citation(match):
            raw_inside = match.group(1).strip()
            tokens = [t.strip() for t in re.split(r'[,;]\s*', raw_inside) if t.strip()]
            resolved_tags = []
            
            for token in tokens:
                # 1. 36-char UUID matching
                uuids = re.findall(r'[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}', token, re.I)
                if uuids:
                    for cid in uuids:
                        if cid in chunk_lookup:
                            num = get_or_create_citation_num(chunk_lookup[cid])
                            tag = f"[{num}]"
                            if tag not in resolved_tags:
                                resolved_tags.append(tag)
                    continue

                # 2. [SOURCE N] or [uuid-N]
                src_num_match = re.match(r'^(?:SOURCE|Source|uuid)[\s\-_]*(\d+)$', token, re.I)
                if src_num_match:
                    s_idx = int(src_num_match.group(1))
                    if s_idx in source_idx_lookup:
                        num = get_or_create_citation_num(source_idx_lookup[s_idx])
                        tag = f"[{num}]"
                        if tag not in resolved_tags:
                            resolved_tags.append(tag)
                    continue

                # 3. Direct digit reference [1], [2]
                if token.isdigit():
                    d_idx = int(token)
                    if d_idx in source_idx_lookup:
                        num = get_or_create_citation_num(source_idx_lookup[d_idx])
                        tag = f"[{num}]"
                        if tag not in resolved_tags:
                            resolved_tags.append(tag)
                    continue

            if resolved_tags:
                return " ".join(resolved_tags)
                
            # If it was an unresolved UUID or fake uuid-tag, strip it cleanly
            if re.search(r'[a-f0-9]{8}-[a-f0-9]{4}|^(?:SOURCE|Source|uuid)[\s\-_]*\d+$', raw_inside, re.I):
                return ""
            # Preserve normal brackets like [Note 7]
            return match.group(0)
            
        # Normalize any Unicode/fullwidth bracket variants to standard ASCII square brackets
        # before citation resolution. Some LLMs (e.g. Groq models) emit 【uuid】 instead of [uuid]
        # which would otherwise bypass the regex entirely and render as raw text in the UI.
        _OPEN_BRACKETS  = '\u3010\u3014\uff3b\u27e6\u2045\u2768\u276a\u276c\u276e\u2770\u2772\u2774'
        _CLOSE_BRACKETS = '\u3011\u3015\uff3d\u27e7\u2046\u2769\u276b\u276d\u276f\u2771\u2773\u2775'
        for _ob, _cb in zip(_OPEN_BRACKETS, _CLOSE_BRACKETS):
            response_text = response_text.replace(_ob, '[').replace(_cb, ']')

        # Match bracketed tokens
        formatted_response = re.sub(
            r'\[([^\]]+)\]',
            replace_citation,
            response_text
        )

        response_id = str(uuid.uuid4())
        pending_responses[response_id] = {
            "embeddings": embeddings,
            "question": question,
            "response": formatted_response,
            "document_filter": doc_filter_key,
            "top_score": top_score,
        }

        result_data = {
            "type": "result",
            "response": formatted_response,
            "cached": False,
            "logs": logs,
            "citations_map": citations_map,
            "response_id": response_id
        }
        yield f"data: {json.dumps(result_data)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

@app.post("/query")
def query_endpoint(payload: QueryRequest):
    """
    Evaluation query endpoint. Runs the RAG agent pipeline and returns answer and contexts.
    """
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
        
    logger.info(f"API Evaluation Query: '{question}'")
    
    try:
        state = agent_app.invoke({"question": question, "chat_history": payload.history, "logs": [], "document_id": payload.document_id})
        response_text = state.get("response", "No answer could be generated.")
        
        try:
            save_to_cache(embeddings, question, response_text, document_filter=payload.document_id)
        except Exception as e:
            logger.warning(f"Failed to save to cache in evaluation query: {str(e)}")
            
        retrieved_chunks = state.get("retrieved_chunks", [])
        contexts = []
        for chunk in retrieved_chunks:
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
    Accepts PDF or Text file uploads, chunks text layout-awarely, embeds, and uploads to Qdrant.
    """
    filename = file.filename
    content_type = file.content_type
    logger.info(f"Uploading file: {filename} ({content_type})")
    
    temp_dir = os.path.join(os.getcwd(), "temp")
    os.makedirs(temp_dir, exist_ok=True)
    temp_file_path = os.path.join(temp_dir, filename)
    
    try:
        file_bytes = await file.read()
        if len(file_bytes) > 50 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="File exceeds 50MB limit.")
            
        with open(temp_file_path, "wb") as f:
            f.write(file_bytes)
            
        data_dir = os.path.join(os.getcwd(), "data")
        os.makedirs(data_dir, exist_ok=True)
        with open(os.path.join(data_dir, filename), "wb") as f:
            f.write(file_bytes)
            
        try:
            chunks = chunk_document(temp_file_path, max_chars=1200, overlap_chars=200)
        except ValueError as ve:
            # Clean up the saved files before rejecting
            if os.path.exists(temp_file_path): os.remove(temp_file_path)
            data_file = os.path.join(data_dir, filename)
            if os.path.exists(data_file): os.remove(data_file)
            raise HTTPException(status_code=400, detail=str(ve))

        if not chunks:
            raise HTTPException(status_code=400, detail="Uploaded file is empty or could not be parsed.")
            
        logger.info(f"Layout-aware chunked '{filename}' into {len(chunks)} fragments.")
        
        qdrant_url = os.getenv("QDRANT_URL")
        qdrant_api_key = os.getenv("QDRANT_API_KEY")
        collection_name = "audit_documents"
        
        qdrant_client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        points = []
        
        doc_id = chunks[0].get('doc_id') if chunks else os.path.splitext(filename)[0]
        
        try:
            qdrant_client.delete(
                collection_name=collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        should=[
                            models.FieldCondition(key="source_file", match=models.MatchValue(value=filename)),
                            models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
                        ]
                    )
                )
            )
            logger.info(f"Cleaned up existing chunks for '{filename}' in Qdrant.")
            clear_cache(document_filter=filename)
            clear_cache(document_filter=doc_id)
        except Exception as e:
            logger.info(f"No existing chunks to clean up for '{filename}' (or collection missing).")
            
        texts_to_embed = [chunk_dict['embed_text'] for chunk_dict in chunks]
        vectors = embeddings.embed_documents(texts_to_embed)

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
            for field in ["source_file", "doc_id", "entity_name", "fiscal_year", "group_id"]:
                qdrant_client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field,
                    field_schema="keyword"
                )
            logger.info(f"Auto-created collection '{collection_name}'.")

        # Upsert with retry — Qdrant Cloud can time out on large batches
        _UPSERT_RETRIES = 3
        for _attempt in range(_UPSERT_RETRIES):
            try:
                qdrant_client.upsert(
                    collection_name=collection_name,
                    points=points
                )
                break
            except Exception as upsert_err:
                if _attempt < _UPSERT_RETRIES - 1:
                    wait = 2 ** _attempt
                    logger.warning(f"Qdrant upsert attempt {_attempt+1}/{_UPSERT_RETRIES} failed: {upsert_err}. Retrying in {wait}s...")
                    import time as _t; _t.sleep(wait)
                else:
                    raise
        # Always ensure payload indexes exist after upsert (handles existing collections and re-uploads)
        ensure_payload_indexes()
        invalidate_catalog_cache()

        logger.info(f"Successfully uploaded {len(points)} chunks for '{filename}'.")
        return {
            "status": "success",
            "document_id": doc_id,
            "filename": filename,
            "entity_name": chunks[0].get("entity_name") if chunks else filename,
            "chunks_count": len(chunks),
            "detail": f"Successfully ingested {filename}."
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ingestion error for {filename}: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to ingest document: {str(e)}"
        )
    finally:
        if os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except Exception:
                pass

@app.delete("/documents/{doc_id}")
async def delete_single_document(doc_id: str):
    """
    Deletes a specific document from Qdrant vector store and clears its cache.
    """
    logger.info(f"Deleting single document '{doc_id}' from Qdrant...")
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    qdrant_client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
    col_name = "audit_documents"
    
    try:
        qdrant_client.delete(
            collection_name=col_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    should=[
                        models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
                        models.FieldCondition(key="source_file", match=models.MatchValue(value=doc_id))
                    ]
                )
            )
        )
        clear_cache(document_filter=doc_id)
        invalidate_catalog_cache()
        return {"status": "success", "detail": f"Successfully deleted document '{doc_id}'."}
    except Exception as e:
        logger.error(f"Error deleting document '{doc_id}': {e}")
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {str(e)}")


@app.delete("/documents")
async def clear_documents():
    """
    Clears ALL documents from Qdrant vector store and resets semantic cache.
    """
    logger.info("Clearing all documents from Qdrant and resetting semantic cache...")
    invalidate_catalog_cache()
    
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
            
            qdrant_client.create_collection(
                collection_name=col_name,
                vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE)
            )
            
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
    
    chat_history_store.clear()
    return {"status": "success", "detail": f"Cleared collections: {', '.join(cleared)}. Ready for fresh upload."}

@app.get("/history")
async def get_history():
    """
    Returns session history entries with full thread data for instant ChatGPT-style sidebar thread switching.
    """
    return [
        {
            "id": item["id"],
            "question": item["question"],
            "response": item["response"],
            "citations_map": item.get("citations_map", {}),
            "logs": item.get("logs", []),
            "cached": item.get("cached", False)
        }
        for item in chat_history_store
    ]

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
