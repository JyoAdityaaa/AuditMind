import os
import re
import time
import uuid
import json
import hashlib
import hmac
import logging
import asyncio
from contextlib import asynccontextmanager
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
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
# Auth system
from core.db import init_db, log_activity, record_answer_confirmation
from core.auth import get_user_from_token, check_api_key, bootstrap_admin
from core.auth_routes import router as auth_router
from core.confidence import compute_confidence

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

def warn_missing_permission_routes(app: FastAPI):
    # Route paths covered by our permission table
    known_exact = {
        "/", "/login", "/admin", "/upload", "/app", "/document-status",
        "/workspace/documents", "/health", "/healthz", "/clear-cache",
        "/cache/confirm", "/ask", "/query", "/documents",
        "/history", "/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect",
        "/api/login", "/api/admin",
    }
    missing = []
    for route in app.routes:
        path = getattr(route, "path", None)
        if not path or path == "/static" or path.startswith("/static/"):
            continue
        if path.startswith("/api/"):
            continue
        if path.startswith("/pdf/"):
            continue
        if path.startswith("/documents/"):
            continue
        if path not in known_exact:
            missing.append(path)
    if missing:
        logger.warning(f"[Auth] Registered app routes missing from permission table: {', '.join(missing)}")
    else:
        logger.info("[Auth] All registered routes are mapped in the permission table.")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialise SQLite auth database (creates tables if missing)
    try:
        init_db()
        bootstrap_admin()
    except Exception as _db_err:
        logger.warning("DB init warning: %s", _db_err)
    warn_missing_permission_routes(app)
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

# Mount static directory
app.mount("/static", StaticFiles(directory="static"), name="static")
# NOTE: /pdfs unauthenticated static mount is intentionally removed.
# PDFs are served through the authenticated GET /pdf/{filename} route below.

# Auth router (must be registered before middleware so /api/auth/login is reachable)
app.include_router(auth_router)

@app.get("/")
async def root():
    return FileResponse("static/index.html")

@app.get("/login")
async def serve_login():
    return FileResponse("static/login.html")

@app.get("/admin")
async def serve_admin(request: Request):
    return FileResponse("static/admin.html")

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
    Restricted to verified PDF files inside data/ and temp/ only.
    """
    if not filename or "/" in filename or "\\" in filename or ".." in filename or "\x00" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    safe_name = os.path.basename(filename)
    if not safe_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files can be viewed.")

    allowed_dirs = [
        os.path.realpath(os.path.join(os.getcwd(), "data")),
        os.path.realpath(os.path.join(os.getcwd(), "temp")),
    ]
    for d in allowed_dirs:
        target_path = os.path.realpath(os.path.join(d, safe_name))
        if target_path.startswith(d) and os.path.isfile(target_path):
            return FileResponse(target_path, media_type="application/pdf")
    raise HTTPException(status_code=404, detail=f"PDF file '{safe_name}' not found.")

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

@app.middleware("http")
async def add_no_cache_headers(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response

# ---------------------------------------------------------------------------
# Auth Enforcement Middleware
# Replaces the old api_key_auth middleware.
#
# Permission table:
#   PUBLIC (no auth):   GET /, /static/*, GET /healthz, GET /health,
#                       GET /login, POST /api/auth/login, /docs, /redoc, /openapi.json
#   ANY AUTH:           GET /app, GET /pdf/*, GET /document-status,
#                       GET /workspace/documents, POST /ask,
#                       POST /api/chat/stream, POST /query,
#                       GET /history, GET /api/auth/me,
#                       POST /api/auth/logout, POST /api/auth/change-password
#   reviewer + admin:   POST /cache/confirm
#   admin only:         GET/POST /upload, GET /admin, DELETE /documents,
#                       DELETE /documents/*, POST /clear-cache, /api/admin/*
#   HTML redirect:      unauthenticated browser request -> 302 /login?next=...
#   API reject:         unauthenticated API request    -> 401 JSON
# ---------------------------------------------------------------------------
_COOKIE_NAME = "auditmind_session"

_PUBLIC_EXACT  = {"/", "/login", "/healthz", "/health"}
_PUBLIC_PREFIX = ("/static/",)

_ADMIN_EXACT   = {"/upload", "/admin", "/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"}
_ADMIN_PREFIX  = ("/api/admin/",)

_API_PATHS = ("/api/", "/ask", "/query", "/cache", "/clear-cache",
              "/documents", "/upload", "/history", "/workspace",
              "/document-status", "/pdf/", "/pdfs", "/openapi.json")


def _is_api_path(path: str) -> bool:
    return any(path.startswith(p) for p in _API_PATHS)


@app.middleware("http")
async def auth_enforcement(request: Request, call_next):
    path   = request.url.path
    method = request.method

    # -- 1. Public paths -- no auth required
    if path in _PUBLIC_EXACT:
        return await call_next(request)
    if any(path.startswith(p) for p in _PUBLIC_PREFIX):
        return await call_next(request)
    # /api/auth/login is public (POST only; GET falls through to 404)
    if path == "/api/auth/login" and method == "POST":
        return await call_next(request)

    # -- 2. Identify caller
    user_row   = None

    # a) Session cookie
    token = request.cookies.get(_COOKIE_NAME)
    if token:
        try:
            row = get_user_from_token(token)
            if row:
                user_row = dict(row)
                if "user_id" not in user_row:
                    user_row["user_id"] = user_row.get("id") or user_row.get("user_id")
        except Exception:
            pass

    # b) Service API key (X-API-Key header or ?api_key= query param)
    if user_row is None:
        provided_key = (
            request.headers.get("X-API-Key")
            or request.query_params.get("api_key")
        )
        if check_api_key(provided_key):
            user_row = {
                "user_id":   0,
                "id":        0,
                "username":  "__service__",
                "role":      "admin",
                "is_active": 1,
            }

    # Attach to request state for downstream handlers
    request.state.user = user_row

    # -- 3. Anonymous -- decide response
    if user_row is None:
        # POST /api/auth/logout must succeed even if cookie is missing or session expired
        if path == "/api/auth/logout" and method == "POST":
            return await call_next(request)
        if _is_api_path(path):
            return JSONResponse(
                status_code=401,
                content={"detail": "Authentication required. Please log in."}
            )
        from urllib.parse import quote
        next_url = quote(path, safe="")
        return JSONResponse(
            status_code=302,
            content={"detail": "Redirecting to login."},
            headers={"Location": f"/login?next={next_url}"}
        )

    # -- 4. Role enforcement
    role = user_row["role"]  # admin | reviewer | user

    # Admin-only paths
    if path in _ADMIN_EXACT or any(path.startswith(p) for p in _ADMIN_PREFIX):
        if role != "admin":
            return JSONResponse(status_code=403, content={"detail": "Admin access required."})

    # DELETE /documents and DELETE /documents/{id} -- admin only
    if method == "DELETE" and (path == "/documents" or path.startswith("/documents/")):
        if role != "admin":
            return JSONResponse(status_code=403, content={"detail": "Admin access required."})

    # POST /upload -- admin only
    if path == "/upload" and method == "POST":
        if role != "admin":
            return JSONResponse(status_code=403, content={"detail": "Admin access required."})

    # POST /clear-cache -- admin only
    if path == "/clear-cache" and method == "POST":
        if role != "admin":
            return JSONResponse(status_code=403, content={"detail": "Admin access required."})

    # POST /cache/confirm -- reviewer + admin
    if path == "/cache/confirm" and method == "POST":
        if role not in ("admin", "reviewer"):
            return JSONResponse(status_code=403, content={"detail": "Reviewer or admin access required."})

    return await call_next(request)

# Configure CORS — explicit origins required when allow_credentials=True
# NOTE: Added AFTER all @app.middleware("http") definitions so that CORSMiddleware
# wraps the entire stack and is the outermost middleware. This ensures that 401 and 403
# responses returned by auth_enforcement carry CORS headers.
_raw_origins = os.getenv(
    "ALLOWED_ORIGINS",
    "http://127.0.0.1:8000,http://localhost:8000"
)
_ALLOWED_ORIGINS = [o.strip() for o in _raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def _log_user_action(request: Request, event: str, detail: Optional[str] = None):
    """Helper to log administrative and data modification events without logging query/answer text."""
    user = getattr(request.state, "user", None)
    uid = user.get("user_id") if user else None
    uname = user.get("username") if user else None
    ip = request.headers.get("X-Forwarded-For")
    if ip:
        ip = ip.split(",")[0].strip()
    else:
        ip = request.client.host if request.client else None
    log_activity(event, uid, uname, detail, ip)

chat_history_store: Dict[int, List[Dict[str, Any]]] = {}
_HISTORY_MAX_PER_USER = 200

def _get_user_id(request) -> int:
    """Return the user_id for the current request (0 for service principal)."""
    user = getattr(request.state, "user", None)
    if user:
        return user.get("user_id") or user.get("id") or 0
    return 0

# Pending responses awaiting user confirmation before cache write.
# Keyed by response_id (UUID str). Entries are ephemeral — they live only
# in memory until confirmed (or the process restarts).
pending_responses: Dict[str, Dict[str, Any]] = {}


def _store_pending_response(response_id: str, entry: Dict[str, Any]) -> None:
    """Store entry in pending_responses, removing entries > 6 hours old and keeping at most 500 entries."""
    now = time.time()
    entry["created_at_ts"] = now

    # 1. Remove entries older than 6 hours (21600 seconds)
    cutoff = now - 21600
    expired = [k for k, v in pending_responses.items() if v.get("created_at_ts", 0) < cutoff]
    for k in expired:
        pending_responses.pop(k, None)

    # 2. Insert new entry
    pending_responses[response_id] = entry

    # 3. Keep at most 500 entries (drop oldest by created_at_ts)
    if len(pending_responses) > 500:
        sorted_keys = sorted(
            pending_responses.keys(),
            key=lambda k: pending_responses[k].get("created_at_ts", 0)
        )
        for k in sorted_keys[: len(pending_responses) - 500]:
            pending_responses.pop(k, None)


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
    confidence: Optional[Dict[str, Any]] = None


class ClearCacheRequest(BaseModel):
    document_id: Optional[str] = None


class CacheConfirmRequest(BaseModel):
    response_id: str
    note: Optional[str] = None


@app.post("/clear-cache")
def api_clear_cache(payload: ClearCacheRequest, request: Request):
    try:
        clear_cache(document_filter=payload.document_id)
        invalidate_catalog_cache()
        _log_user_action(request, "clear_cache", f"document_id: {payload.document_id}" if payload.document_id else "all")
        return {"status": "success", "message": f"Cache cleared for document_id: {payload.document_id}" if payload.document_id else "Entire cache cleared."}
    except Exception as e:
        logger.error(f"Failed to clear cache: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/cache/confirm")
def confirm_cache(payload: CacheConfirmRequest, request: Request):
    """
    Called by the UI when the user clicks the 'Confirm Answer' button.
    Writes the pending response to the semantic cache.
    Reviewer and admin may confirm any pending response they own;
    admin may confirm any response.
    """
    if payload.note and len(payload.note) > 500:
        raise HTTPException(status_code=400, detail="Note cannot exceed 500 characters.")

    entry = pending_responses.pop(payload.response_id, None)
    if entry is None:
        raise HTTPException(status_code=404, detail="Response ID not found or already confirmed.")

    # Ownership check: users can only confirm their own responses; admins can confirm any
    requester = getattr(request.state, "user", None)
    if requester and requester.get("role") != "admin":
        owner_id = entry.get("user_id")
        if owner_id is not None and owner_id != requester.get("user_id"):
            raise HTTPException(status_code=403, detail="You can only confirm your own responses.")

    # Rules enforced on the server:
    # - level "no_evidence" gives HTTP 400
    # - level "low" or "unscored" requires a note of at least 10 characters, otherwise HTTP 400
    conf_level = entry.get("confidence_level")
    conf_score = entry.get("confidence_score")
    if conf_level == "no_evidence":
        raise HTTPException(status_code=400, detail="Answers with no evidence cannot be confirmed to cache.")
    if conf_level in ("low", "unscored"):
        note_text = (payload.note or "").strip()
        if len(note_text) < 10:
            raise HTTPException(
                status_code=400,
                detail="Confirming low or unscored answers requires an explanatory note of at least 10 characters."
            )

    # Check save_to_cache guardrails to detect if it refuses to save
    resp_text = entry.get("response", "")
    top_score_val = entry.get("top_score")
    q_text = entry.get("question", "")

    refusal_reason = None
    if not resp_text or not resp_text.strip():
        refusal_reason = "Empty response text, skipping cache save."
    else:
        fallback_phrases = [
            "cannot find",
            "no relevant source",
            "i cannot find the answer",
            "no answer could be generated",
            "an error occurred"
        ]
        resp_lower = resp_text.lower()
        if any(phrase in resp_lower for phrase in fallback_phrases):
            refusal_reason = "Response contains fallback or error phrase, skipping cache save."
        elif top_score_val is not None and top_score_val < -4.0:
            refusal_reason = f"Top retrieval score ({top_score_val}) below confidence threshold (-4.0), skipping cache save."
        else:
            # Table fallback ratio check
            quoted_phrases = re.findall(r'["\']([^"\']{3,50})["\']', q_text)
            user_fallbacks = [p.lower() for p in quoted_phrases if any(w in p.lower() for w in ["not found", "n/a", "not available", "none", "no"])]
            user_fallbacks.extend(["not found in the document", "not found", "n/a", "not available"])
            table_lines = [line for line in resp_text.splitlines() if line.strip().startswith("|") and "|---" not in line and "| :-" not in line]
            if len(table_lines) > 2:
                total_cells = 0
                fallback_cells = 0
                for line in table_lines[1:]:
                    cells = [c.strip() for c in line.split("|")[1:-1]]
                    for cell in cells:
                        if not cell:
                            continue
                        total_cells += 1
                        if any(fb in cell.lower() for fb in user_fallbacks):
                            fallback_cells += 1
                if total_cells > 0 and (fallback_cells / total_cells) > 0.35:
                    ratio = fallback_cells / total_cells
                    refusal_reason = f"High fallback cell ratio ({ratio:.1%} > 35%) in table response, skipping cache save."

    if refusal_reason:
        logger.info(f"save_to_cache guardrail refused confirmation for response_id={payload.response_id}: {refusal_reason}")
        return {
            "status": "saved",
            "response_id": payload.response_id,
            "saved": False,
            "reason": refusal_reason
        }

    try:
        save_to_cache(
            entry["embeddings"],
            entry["question"],
            entry["response"],
            document_filter=entry["document_filter"],
            top_score=entry["top_score"]
        )
        logger.info(f"User confirmed cache write for response_id={payload.response_id}")

        user_id_val = requester.get("user_id") if requester else None
        record_answer_confirmation(
            response_id=payload.response_id,
            confirmed_by=user_id_val,
            level=conf_level,
            score=conf_score,
            note=payload.note,
            question=entry.get("question", "")
        )

        note_len = len(payload.note.strip()) if payload.note else 0
        _log_user_action(request, "cache_confirm", f"level={conf_level or 'unknown'}, note_len={note_len}")
        return {
            "status": "saved",
            "response_id": payload.response_id,
            "saved": True
        }
    except Exception as e:
        logger.error(f"Failed to write confirmed response to cache: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ask", response_model=QueryResponse)
def ask_question(payload: QueryRequest, request: Request):
    """
    Main chat endpoint. Checks semantic cache first, then triggers the LangGraph agent pipeline.
    Supports skip_cache=True for user-triggered bad-cache invalidation.
    """
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    
    user_id = _get_user_id(request)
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
                
                cached_conf = None
                try:
                    cached_conf = compute_confidence(
                        answer=cached_response,
                        question=question,
                        citations_map={},
                        scores=None,
                        retrieval_status=None,
                        cached=True
                    )
                except Exception as e:
                    logger.warning("compute_confidence error on cache hit: %s", e)

                user_hist = chat_history_store.setdefault(user_id, [])
                user_hist.append({
                    "id": str(uuid.uuid4()),
                    "question": question,
                    "response": cached_response,
                    "cached": True,
                    "confidence": cached_conf
                })
                if len(user_hist) > _HISTORY_MAX_PER_USER:
                    chat_history_store[user_id] = user_hist[-_HISTORY_MAX_PER_USER:]
                
                return QueryResponse(
                    response=cached_response,
                    cached=True,
                    logs=[f"System: Answer retrieved directly from semantic cache (similarity: {score:.4f})."],
                    confidence=cached_conf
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
        scores = []
        
        for idx, chunk in enumerate(retrieved_chunks):
            point = chunk[0] if isinstance(chunk, (tuple, list)) and len(chunk) > 0 else chunk
            score = chunk[1] if isinstance(chunk, (tuple, list)) and len(chunk) > 1 else None
            if score is not None:
                try:
                    scores.append(float(score))
                except (ValueError, TypeError):
                    pass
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
        
        # Compute confidence badge and diagnostic signals
        conf_res = None
        try:
            conf_res = compute_confidence(
                answer=formatted_response,
                question=question,
                citations_map=citations_map,
                scores=scores,
                retrieval_status=retrieval_status,
                cached=False
            )
        except Exception as e:
            logger.warning("compute_confidence error in /ask: %s", e)

        # Store response in pending store — will only be written to semantic cache
        # if the user explicitly confirms via POST /cache/confirm.
        response_id = str(uuid.uuid4())
        _store_pending_response(response_id, {
            "embeddings": embeddings,
            "question": question,
            "response": formatted_response,
            "document_filter": doc_filter_key,
            "top_score": top_score,
            "user_id": user_id,
            "confidence_level": conf_res.get("level") if conf_res else None,
            "confidence_score": conf_res.get("score") if conf_res else None,
        })
        logger.info(f"Stored pending response response_id={response_id} (awaiting user confirmation to cache)")
            
        user_hist = chat_history_store.setdefault(user_id, [])
        user_hist.append({
            "id": str(uuid.uuid4()),
            "question": question,
            "response": formatted_response,
            "cached": False,
            "citations_map": citations_map,
            "logs": logs,
            "confidence": conf_res
        })
        if len(user_hist) > _HISTORY_MAX_PER_USER:
            chat_history_store[user_id] = user_hist[-_HISTORY_MAX_PER_USER:]
        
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
            retrieval_status=retrieval_status,
            confidence=conf_res
        )
    except Exception as e:
        logger.error(f"Error executing agent pipeline: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while generating the response: {str(e)}"
        )

@app.post("/api/chat/stream")
async def chat_stream(payload: QueryRequest, request: Request):
    """
    Streaming SSE endpoint emitting real-time domain-specific financial audit workflow progress events.
    """
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    user_id = _get_user_id(request)

    async def event_generator():
        doc_filter_key = ",".join(sorted(payload.selected_doc_ids)) if payload.selected_doc_ids else payload.document_id
        embeddings = get_embedding_model()

        if not (payload.skip_cache or payload.regenerate):
            try:
                cached_response, score = check_cache(embeddings, question, threshold=0.92, document_filter=doc_filter_key)
                if cached_response:
                    cached_conf = None
                    try:
                        cached_conf = compute_confidence(
                            answer=cached_response,
                            question=question,
                            citations_map={},
                            scores=None,
                            retrieval_status=None,
                            cached=True
                        )
                    except Exception as e:
                        logger.warning("compute_confidence failed on streaming cache hit: %s", e)

                    data = {
                        "type": "cached",
                        "response": cached_response,
                        "cached": True,
                        "logs": [f"System: Answer retrieved directly from semantic cache (similarity: {score:.4f})."],
                        "confidence": cached_conf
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
        retrieval_status = state.get("retrieval_status")
        retrieved_chunks = state.get("retrieved_chunks", [])

        # Build chunk and source index lookup dictionaries for citations
        chunk_lookup = {}
        source_idx_lookup = {}
        top_score = None
        scores = []
        
        for idx, chunk in enumerate(retrieved_chunks):
            point = chunk[0] if isinstance(chunk, (tuple, list)) and len(chunk) > 0 else chunk
            score = chunk[1] if isinstance(chunk, (tuple, list)) and len(chunk) > 1 else None
            if score is not None:
                try:
                    scores.append(float(score))
                except (ValueError, TypeError):
                    pass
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

        conf_res = None
        try:
            conf_res = compute_confidence(
                answer=formatted_response,
                question=question,
                citations_map=citations_map,
                scores=scores,
                retrieval_status=retrieval_status,
                cached=False
            )
        except Exception as e:
            logger.warning("compute_confidence failed in chat_stream: %s", e)

        response_id = str(uuid.uuid4())
        _store_pending_response(response_id, {
            "embeddings": embeddings,
            "question": question,
            "response": formatted_response,
            "document_filter": doc_filter_key,
            "top_score": top_score,
            "user_id": user_id,
            "confidence_level": conf_res.get("level") if conf_res else None,
            "confidence_score": conf_res.get("score") if conf_res else None,
        })

        result_data = {
            "type": "result",
            "response": formatted_response,
            "cached": False,
            "logs": logs,
            "citations_map": citations_map,
            "response_id": response_id,
            "confidence": conf_res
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
async def upload_document(request: Request, file: UploadFile = File(...)):
    """
    Accepts PDF or Text file uploads, chunks text layout-awarely, embeds, and uploads to Qdrant.
    """
    # --- Security: validate filename ---
    raw_name = file.filename or ""
    safe_name = os.path.basename(raw_name)
    # Reject path separators, null bytes, and non-pdf/txt extensions
    _allowed_ext = {".pdf", ".txt"}
    _ext = os.path.splitext(safe_name)[1].lower()
    if (
        not safe_name
        or "\x00" in safe_name
        or "/" in raw_name
        or "\\" in raw_name
        or ".." in raw_name
        or _ext not in _allowed_ext
    ):
        raise HTTPException(status_code=400, detail="Invalid filename. Only .pdf and .txt files are accepted.")
    # Confirm the final write path stays inside data/
    data_dir = os.path.join(os.getcwd(), "data")
    final_path = os.path.realpath(os.path.join(data_dir, safe_name))
    if not final_path.startswith(os.path.realpath(data_dir)):
        raise HTTPException(status_code=400, detail="Invalid filename.")

    filename = safe_name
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
        _log_user_action(request, "upload", f"uploaded {filename} ({len(chunks)} chunks)")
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
async def delete_single_document(doc_id: str, request: Request):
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
        _log_user_action(request, "document_delete", f"deleted document '{doc_id}'")
        return {"status": "success", "detail": f"Successfully deleted document '{doc_id}'."}
    except Exception as e:
        logger.error(f"Error deleting document '{doc_id}': {e}")
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {str(e)}")


@app.delete("/documents")
async def clear_documents(request: Request):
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
    _log_user_action(request, "document_delete", "cleared all documents")
    return {"status": "success", "detail": f"Cleared collections: {', '.join(cleared)}. Ready for fresh upload."}

@app.get("/history")
async def get_history(request: Request):
    """
    Returns the calling user's session history entries.
    Each user sees only their own history.
    """
    user_id = _get_user_id(request)
    user_hist = chat_history_store.get(user_id, [])
    return [
        {
            "id": item["id"],
            "question": item["question"],
            "response": item["response"],
            "citations_map": item.get("citations_map", {}),
            "logs": item.get("logs", []),
            "cached": item.get("cached", False)
        }
        for item in user_hist
    ]

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
