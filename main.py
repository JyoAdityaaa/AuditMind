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
from typing import List, Dict, Any, Optional, Tuple
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http import models

# Import lazy model getters and search utilities
from core.search import get_embedding_model, ensure_payload_indexes, QDRANT_COLLECTION
from core.rerank import get_reranker_model, get_active_reranker_kind
# Import our semantic cache functions
from core.semantic_cache import (
    check_cache, save_to_cache, delete_cache_entry, init_cache_collection,
    clear_cache, CACHE_COLLECTION, ensure_cache_payload_indexes,
)
# Import our agent graph app and catalog cache invalidation
from core.agent_graph import app as agent_app, invalidate_catalog_cache
# Import our layout-aware document chunker
from core.chunker import chunk_document
# Import our chunker for parsing and scanned PDF detection
from core.chunker import chunk_document, pdf_has_scanned_pages
# Ingestion job management
from core.ingest_jobs import create_job, get_job, start_worker, get_backup_file_path, recover_interrupted_jobs
# Auth system
from core.db import init_db, log_activity, record_answer_confirmation
from core.auth import get_user_from_token, check_api_key, bootstrap_admin
from core.auth_routes import router as auth_router
from core.review_routes import router as review_router
from core.confidence import compute_confidence

load_dotenv()

# --- Startup guard ---
_REQUIRED_ENV_VARS = {
    "QDRANT_URL":     "Qdrant Cloud cluster URL (e.g. https://xyz.qdrant.io)",
    "QDRANT_API_KEY": "Qdrant Cloud API key",
}
if not os.getenv("GROQ_API_KEY") and not os.getenv("GEMINI_API_KEY"):
    _REQUIRED_ENV_VARS["GROQ_API_KEY"] = "Groq Cloud API key (get one at https://console.groq.com/keys)"
_missing = [f"  {var}  â€” {desc}" for var, desc in _REQUIRED_ENV_VARS.items() if not os.getenv(var)]
if _missing:
    raise EnvironmentError(
        "\n\n[AuditMind] STARTUP FAILED â€” Missing required environment variables:\n"
        + "\n".join(_missing)
        + "\n\nFor local development: copy .env.example â†’ .env and fill in the values."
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
        col_name = QDRANT_COLLECTION
        existing = [c.name for c in qc.get_collections().collections]
        if col_name in existing:
            info = qc.get_collection(col_name)
            points_count = info.points_count
            logger.info(f"Qdrant collection '{col_name}' status: {points_count} indexed chunks ready in vector database.")
            ensure_payload_indexes(qc, target_collection=col_name)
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
    # Purge expired pending responses from SQLite at startup
    try:
        from core.state_store import purge_expired
        purge_expired()
        logger.info("state_store: startup purge of expired pending responses complete.")
    except Exception as e:
        logger.warning(f"state_store startup purge failed: {e}")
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
        if path.startswith("/review/"):
            continue
        if path.startswith("/upload/"):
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
    try:
        rec = recover_interrupted_jobs()
        if rec.get("recovered_jobs") or rec.get("removed_tmp") or rec.get("restored_backups"):
            logger.warning("Startup crash recovery cleaned up interrupted uploads: %s", rec)
    except Exception as _rec_err:
        logger.warning("Startup ingest recovery warning: %s", _rec_err)
    warn_missing_permission_routes(app)
    # Run background checks and model pre-warming asynchronously so server starts in <2 sec!
    if os.getenv("TESTING") != "1":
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
app.include_router(review_router)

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

_MAX_UPLOAD_FILENAME_LEN = 180
_WINDOWS_RESERVED_STEMS = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}
MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def _is_within_dir(base_dir: str, target_path: str) -> bool:
    """Return True iff target_path resolves strictly inside base_dir."""
    real_base = os.path.realpath(base_dir)
    real_target = os.path.realpath(target_path)
    try:
        return os.path.commonpath([real_base, real_target]) == real_base
    except ValueError:
        return False


def _validate_document_filename(raw_name: str, allowed_exts: set, invalid_ext_msg: str) -> str:
    """Validate an uploaded or served document filename against traversal and OS hazards."""
    from urllib.parse import unquote
    decoded_name = unquote(raw_name or "")
    for candidate in (raw_name, decoded_name):
        if (
            not candidate
            or "/" in candidate
            or "\\" in candidate
            or ".." in candidate
            or "\x00" in candidate
            or any(ord(ch) < 32 for ch in candidate)
        ):
            raise HTTPException(status_code=400, detail="Invalid filename.")
    safe_name = os.path.basename(raw_name)
    if (
        not safe_name
        or safe_name.startswith(".")
        or safe_name != safe_name.rstrip(" .")
        or len(safe_name) > _MAX_UPLOAD_FILENAME_LEN
        or any(ord(ch) < 32 or ch in '<>:"|?*' for ch in safe_name)
    ):
        raise HTTPException(status_code=400, detail="Invalid filename.")
    stem = safe_name.split(".", 1)[0].upper()
    if stem in _WINDOWS_RESERVED_STEMS:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    ext = os.path.splitext(safe_name)[1].lower()
    if ext not in allowed_exts:
        raise HTTPException(status_code=400, detail=invalid_ext_msg)
    return safe_name


def _validate_staged_upload(staging_path: str, ext: str, total_size: int) -> None:
    """Validate non-empty upload content and header/encoding before replacing target files."""
    if total_size <= 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if ext == ".pdf":
        with open(staging_path, "rb") as f:
            head = f.read(1024)
        stripped = head.lstrip(b"\xef\xbb\xbf \t\r\n")
        if not stripped.startswith(b"%PDF-"):
            raise HTTPException(status_code=400, detail="Invalid PDF file content.")
    elif ext == ".txt":
        import codecs
        decoder = codecs.getincrementaldecoder("utf-8")("strict")
        with open(staging_path, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                if b"\x00" in chunk:
                    raise HTTPException(status_code=400, detail="Invalid text file content.")
                try:
                    decoder.decode(chunk, final=False)
                except UnicodeDecodeError:
                    raise HTTPException(status_code=400, detail="Text file must be valid UTF-8.")
        try:
            decoder.decode(b"", final=True)
        except UnicodeDecodeError:
            raise HTTPException(status_code=400, detail="Text file must be valid UTF-8.")


@app.get("/pdf/{filename}")
async def serve_pdf(filename: str):
    """
    Serves PDF files for front-end PDF.js visual canvas rendering and bounding box highlighting.
    Restricted to verified PDF files inside data/ and temp/ only.
    """
    safe_name = _validate_document_filename(
        filename, {".pdf"}, "Only PDF files can be viewed."
    )

    allowed_dirs = [
        os.path.realpath(os.path.join(os.getcwd(), "data")),
        os.path.realpath(os.path.join(os.getcwd(), "temp")),
    ]
    for d in allowed_dirs:
        target_path = os.path.realpath(os.path.join(d, safe_name))
        if _is_within_dir(d, target_path) and os.path.isfile(target_path):
            return FileResponse(
                target_path,
                media_type="application/pdf",
                headers={"X-Content-Type-Options": "nosniff"},
            )
    raise HTTPException(status_code=404, detail=f"PDF file '{safe_name}' not found.")

@app.get("/document-status")
async def get_document_status():
    """
    Returns current active document indexing status and document list from Qdrant Cloud.
    Retries briefly with a fresh client on transient socket resets (e.g. WinError 10054).
    """
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    if not qdrant_url or not qdrant_api_key:
        return {"has_document": False, "documents": [], "total_chunks": 0, "status": "empty"}

    col_name = QDRANT_COLLECTION
    last_err = None
    for attempt in range(3):
        try:
            qdrant_client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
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
            last_err = e
            err_lower = str(e).lower()
            is_transient = any(tok in err_lower for tok in (
                "10054", "10053", "10060", "forcibly closed", "connection reset",
                "connection aborted", "connection error", "connecterror",
                "responsehandlingexception", "socket", "timeout", "timed out",
            ))
            if is_transient and attempt < 2:
                await asyncio.sleep(0.5 * (attempt + 1))
                continue
            break

    logger.warning(f"Could not check document status: {last_err}")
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
        logger.warning(f"Health check Qdrant error: {e}")
        qdrant_status = "unreachable"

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
              "/document-status", "/pdf/", "/pdfs", "/openapi.json",
              "/review")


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

    # /review routes role enforcement
    if path == "/review/queue" and method == "GET":
        if role not in ("admin", "reviewer"):
            return JSONResponse(status_code=403, content={"detail": "Reviewer or admin access required."})

    if path.startswith("/review/") and method == "POST":
        action = path.rstrip("/").split("/")[-1]
        if action in ("approve", "reject"):
            if role not in ("admin", "reviewer"):
                return JSONResponse(status_code=403, content={"detail": "Reviewer or admin access required."})
        elif action == "revoke":
            if role != "admin":
                return JSONResponse(status_code=403, content={"detail": "Admin access required."})

    return await call_next(request)

# Configure CORS â€” explicit origins required when allow_credentials=True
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

_HISTORY_MAX_PER_USER = 200

def _get_user_id(request) -> int:
    """Return the user_id for the current request (0 for service principal)."""
    user = getattr(request.state, "user", None)
    if user:
        return user.get("user_id") or user.get("id") or 0
    return 0

# pending_responses: SQLite-backed proxy via core/state_store (multi-worker safe)
class _PendingResponsesProxy(dict):
    """Proxy providing dict interface over SQLite state_store for backward compatibility."""
    def __getitem__(self, key: str) -> Dict[str, Any]:
        from core.state_store import get_pending
        val = get_pending(key)
        if val is None:
            raise KeyError(key)
        return val

    def __setitem__(self, key: str, value: Dict[str, Any]) -> None:
        from core.state_store import save_pending
        save_pending(key, value.get("user_id", 0), value)

    def __delitem__(self, key: str) -> None:
        from core.state_store import delete_pending
        delete_pending(key)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        from core.state_store import get_pending
        return get_pending(key) is not None

    def get(self, key: str, default: Any = None) -> Any:
        from core.state_store import get_pending
        val = get_pending(key)
        return val if val is not None else default

    def pop(self, key: str, default: Any = None) -> Any:
        from core.state_store import get_pending, delete_pending
        val = get_pending(key)
        if val is not None:
            delete_pending(key)
            return val
        return default

    def clear(self) -> None:
        from core.state_store import clear_all_pending
        clear_all_pending()


pending_responses = _PendingResponsesProxy()


def _store_pending_response(response_id: str, entry: Dict[str, Any]) -> None:
    """Persist a pending response to SQLite so all Gunicorn workers can read it."""
    from core.state_store import save_pending, maybe_purge
    maybe_purge()
    try:
        save_pending(response_id, entry.get("user_id", 0), entry, ttl_seconds=21600)
    except Exception as exc:
        logger.warning("state_store: failed to save pending response id=%s: %s", response_id, exc)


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
        raise HTTPException(status_code=500, detail="Failed to clear cache.")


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

    from core.state_store import get_pending, delete_pending
    entry = get_pending(payload.response_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Response ID not found or already confirmed.")
    delete_pending(payload.response_id)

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
        raise HTTPException(status_code=500, detail="Failed to confirm cache entry.")

def _prepare_confidence_and_pending(
    *,
    formatted_response: str,
    question: str,
    citations_map: Dict[str, Any],
    scores: List[float],
    retrieval_status: Optional[str],
    state: Dict[str, Any],
    embeddings: Any,
    doc_filter_key: Optional[str],
    top_score: Optional[float],
    user_id: Optional[int],
    context_label: str,
) -> Tuple[str, Optional[Dict[str, Any]], Dict[str, Any]]:
    """Compute answer confidence (forcing unscored for MiniLM except no_evidence) and build pending cache payload."""
    reranker_kind = state.get("reranker_kind") or get_active_reranker_kind()
    conf_res = None
    try:
        conf_res = compute_confidence(
            answer=formatted_response,
            question=question,
            citations_map=citations_map,
            scores=scores,
            retrieval_status=retrieval_status,
            cached=False,
            reranker_kind=reranker_kind,
        )
    except Exception as e:
        logger.warning("compute_confidence error in %s: %s", context_label, e)

    response_id = str(uuid.uuid4())
    pending_payload = {
        "embeddings": embeddings,
        "question": question,
        "response": formatted_response,
        "document_filter": doc_filter_key,
        "top_score": None if reranker_kind == "minilm" else top_score,
        "user_id": user_id,
        "confidence_level": conf_res.get("level") if conf_res else None,
        "confidence_score": conf_res.get("score") if conf_res else None,
    }
    return response_id, conf_res, pending_payload


def _build_confidence_and_store_pending(
    *,
    formatted_response: str,
    question: str,
    citations_map: Dict[str, Any],
    scores: List[float],
    retrieval_status: Optional[str],
    state: Dict[str, Any],
    embeddings: Any,
    doc_filter_key: Optional[str],
    top_score: Optional[float],
    user_id: Optional[int],
    context_label: str,
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Compute answer confidence and store pending confirmation entry."""
    response_id, conf_res, pending_payload = _prepare_confidence_and_pending(
        formatted_response=formatted_response,
        question=question,
        citations_map=citations_map,
        scores=scores,
        retrieval_status=retrieval_status,
        state=state,
        embeddings=embeddings,
        doc_filter_key=doc_filter_key,
        top_score=top_score,
        user_id=user_id,
        context_label=context_label,
    )
    _store_pending_response(response_id, pending_payload)
    return response_id, conf_res


def _save_chat_history(
    user_id: int,
    question: str,
    response: str,
    cached: bool,
    confidence: Any,
    citations_map: Optional[Dict[str, Any]] = None,
    logs: Optional[List[str]] = None,
    context: str = "chat",
) -> None:
    """Persist a completed Q&A entry to chat history; log and swallow save errors."""
    from core.state_store import append_history as _append_history

    entry: Dict[str, Any] = {
        "id": str(uuid.uuid4()),
        "question": question,
        "response": response,
        "cached": cached,
        "confidence": confidence,
    }
    if not cached:
        entry["citations_map"] = citations_map if citations_map is not None else {}
        entry["logs"] = logs if logs is not None else []

    try:
        _append_history(user_id, "default", entry)
    except Exception as _sh_exc:
        logger.warning("state_store: append_history failed (%s): %s", context, _sh_exc)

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

                _save_chat_history(
                    user_id=user_id,
                    question=question,
                    response=cached_response,
                    cached=True,
                    confidence=cached_conf,
                    context="cache hit",
                )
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
        # before citation resolution. Some LLMs (e.g. Groq models) emit ã€uuidã€‘ instead of [uuid]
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
        
        response_id, conf_res = _build_confidence_and_store_pending(
            formatted_response=formatted_response,
            question=question,
            citations_map=citations_map,
            scores=scores,
            retrieval_status=retrieval_status,
            state=state,
            embeddings=embeddings,
            doc_filter_key=doc_filter_key,
            top_score=top_score,
            user_id=user_id,
            context_label="/ask",
        )
        logger.info(f"Stored pending response response_id={response_id} (awaiting user confirmation to cache)")
            
        _save_chat_history(
            user_id=user_id,
            question=question,
            response=formatted_response,
            cached=False,
            confidence=conf_res,
            citations_map=citations_map,
            logs=logs,
            context="/ask",
        )
        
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
    disconnect_event = asyncio.Event()

    async def _is_client_disconnected() -> bool:
        if disconnect_event.is_set():
            return True
        # Yield once so an active disconnect watcher can process a queued http.disconnect
        await asyncio.sleep(0)
        if disconnect_event.is_set():
            return True
        checker = getattr(request, "is_disconnected", None)
        if callable(checker):
            try:
                if await checker():
                    disconnect_event.set()
                    return True
            except RuntimeError as exc:
                if "Receive channel has not been made available" not in str(exc):
                    raise
        return False

    async def _stream_events():
        doc_filter_key = ",".join(sorted(payload.selected_doc_ids)) if payload.selected_doc_ids else payload.document_id

        def _load_and_check_cache():
            embs = get_embedding_model()
            if payload.skip_cache or payload.regenerate:
                return embs, None, None, None

            c_resp = None
            c_conf = None
            c_payload = None
            try:
                c_resp, score = check_cache(embs, question, threshold=0.92, document_filter=doc_filter_key)
                if c_resp:
                    try:
                        c_conf = compute_confidence(
                            answer=c_resp,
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
                        "response": c_resp,
                        "cached": True,
                        "logs": [f"System: Answer retrieved directly from semantic cache (similarity: {score:.4f})."],
                        "confidence": c_conf
                    }
                    c_payload = f"data: {json.dumps(data)}\n\n"
            except Exception as e:
                logger.warning(f"Cache check error in streaming: {e}")

            return embs, c_resp, c_conf, c_payload

        embeddings, cached_response, cached_conf, cached_hit_payload = await asyncio.to_thread(_load_and_check_cache)

        if cached_hit_payload is not None:
            if await _is_client_disconnected():
                logger.info("Streaming client disconnected before cache-hit history save; skipping persistence.")
                return
            await asyncio.to_thread(
                _save_chat_history,
                user_id=user_id,
                question=question,
                response=cached_response,
                cached=True,
                confidence=cached_conf,
                context="stream cache hit",
            )
            yield cached_hit_payload
            return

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

        if await _is_client_disconnected():
            logger.info("Streaming client disconnected during generation; skipping persistence.")
            return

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
        # before citation resolution. Some LLMs (e.g. Groq models) emit ã€uuidã€‘ instead of [uuid]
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

        response_id, conf_res, pending_payload = _prepare_confidence_and_pending(
            formatted_response=formatted_response,
            question=question,
            citations_map=citations_map,
            scores=scores,
            retrieval_status=retrieval_status,
            state=state,
            embeddings=embeddings,
            doc_filter_key=doc_filter_key,
            top_score=top_score,
            user_id=user_id,
            context_label="chat_stream",
        )
        result_data = {
            "type": "result",
            "response": formatted_response,
            "cached": False,
            "logs": logs,
            "citations_map": citations_map,
            "response_id": response_id,
            "confidence": conf_res
        }
        result_payload = f"data: {json.dumps(result_data)}\n\n"

        if await _is_client_disconnected():
            logger.info("Streaming client disconnected before pending response save; skipping persistence.")
            return

        await asyncio.to_thread(_store_pending_response, response_id, pending_payload)

        if await _is_client_disconnected():
            logger.info("Streaming client disconnected before chat history save; skipping persistence.")
            return

        await asyncio.to_thread(
            _save_chat_history,
            user_id=user_id,
            question=question,
            response=formatted_response,
            cached=False,
            confidence=conf_res,
            citations_map=citations_map,
            logs=logs,
            context="stream",
        )
        yield result_payload

    async def event_generator():
        stream = _stream_events()
        watcher_task = None
        scope = getattr(request, "scope", None)
        spec_raw = scope.get("asgi", {}).get("spec_version", "2.0") if isinstance(scope, dict) else "2.0"
        try:
            spec_version = tuple(int(part) for part in str(spec_raw).split("."))
        except ValueError:
            spec_version = (2, 0)

        receive_fn = getattr(request, "receive", None)
        # Starlette skips listen_for_disconnect when ASGI spec_version >= 2.4, and
        # BaseHTTPMiddleware's task-group receive wrapper defeats zero-timeout polling
        # inside Request.is_disconnected(); watch receive() directly for >= 2.4.
        if spec_version >= (2, 4) and callable(receive_fn):
            async def _watch_disconnect():
                try:
                    while not disconnect_event.is_set():
                        msg = await receive_fn()
                        if isinstance(msg, dict) and msg.get("type") == "http.disconnect":
                            disconnect_event.set()
                            break
                except asyncio.CancelledError:
                    raise
                except Exception:
                    pass

            watcher_task = asyncio.create_task(_watch_disconnect())

        try:
            async for event_chunk in stream:
                yield event_chunk
        except asyncio.CancelledError:
            logger.info("Streaming chat cancelled.")
            raise
        except Exception:
            logger.exception("Error executing streaming chat pipeline")
            yield f"data: {json.dumps({'type': 'error', 'message': 'An error occurred while generating the response. Please try again.'})}\n\n"
        finally:
            if watcher_task is not None:
                watcher_task.cancel()
                try:
                    await watcher_task
                except BaseException:
                    pass
            await stream.aclose()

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

@app.post("/upload", status_code=202)
async def upload_document(request: Request, file: UploadFile = File(...)):
    """
    Accepts PDF or Text file uploads in streamed chunks, creates an ingest job,
    and returns HTTP 202 with job_id immediately.
    """
    safe_name = _validate_document_filename(
        file.filename or "",
        {".pdf", ".txt"},
        "Invalid filename. Only .pdf and .txt files are accepted.",
    )
    _ext = os.path.splitext(safe_name)[1].lower()
    data_dir = os.path.join(os.getcwd(), "data")
    final_path = os.path.realpath(os.path.join(data_dir, safe_name))
    if not _is_within_dir(data_dir, final_path):
        raise HTTPException(status_code=400, detail="Invalid filename.")

    os.makedirs(data_dir, exist_ok=True)
    target_path = os.path.join(data_dir, safe_name)
    job_id = str(uuid.uuid4())
    staging_path = os.path.join(data_dir, f".upload_{job_id}.tmp")

    # Stream in chunks (64KB) to staging file so any existing copy stays safe until validated
    total_size = 0
    max_size = MAX_UPLOAD_BYTES
    chunk_size = 64 * 1024

    try:
        with open(staging_path, "wb") as f:
            while True:
                chunk = await file.read(chunk_size)
                if not chunk:
                    break
                total_size += len(chunk)
                if total_size > max_size:
                    raise HTTPException(status_code=400, detail="File exceeds 50MB limit.")
                f.write(chunk)
        _validate_staged_upload(staging_path, _ext, total_size)
        if os.path.exists(target_path):
            backup_path = get_backup_file_path(data_dir, job_id, safe_name)
            os.replace(target_path, backup_path)
        os.replace(staging_path, target_path)
    except HTTPException:
        if os.path.exists(staging_path):
            try:
                os.remove(staging_path)
            except Exception:
                pass
        raise
    except Exception:
        logger.exception("Failed to save uploaded file '%s'", safe_name)
        if os.path.exists(staging_path):
            try:
                os.remove(staging_path)
            except Exception:
                pass
        raise HTTPException(status_code=500, detail="Failed to save uploaded file.")

    user = getattr(request.state, "user", None)
    user_id = user.get("user_id", 0) if user else 0

    create_job(job_id=job_id, user_id=user_id, filename=safe_name)
    start_worker()

    _log_user_action(request, "upload", f"queued {safe_name} as job {job_id}")

    return JSONResponse(
        status_code=202,
        content={
            "job_id": job_id,
            "status": "queued",
            "filename": safe_name
        }
    )

@app.get("/upload/status/{job_id}")
async def get_upload_status(job_id: str, request: Request):
    """
    Returns progress and status for an ingestion job.
    Accessible only by the job owner or an admin.
    """
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    user = getattr(request.state, "user", None)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required.")

    user_role = user.get("role")
    user_id = user.get("user_id")

    if user_role != "admin" and user_id != job["user_id"]:
        raise HTTPException(status_code=403, detail="Forbidden: You do not have access to this job.")

    raw_warnings = job.get("warnings", [])
    vision_raw = os.getenv("VISION_FALLBACK_PAGES", "").strip()
    vision_pages = [int(x.strip()) for x in vision_raw.split(",") if x.strip().isdigit()]

    adjusted_warnings = []
    low_conf_pages = []
    unreliable_pages = []

    for w in raw_warnings:
        m = re.match(r"Page\s+(\d+):", w)
        page_num = int(m.group(1)) if m else None

        if page_num and page_num in vision_pages and ("unreliable" in w or "ocr_number_risk" in w):
            w_adj = f"Page {page_num}: table recovered with vision"
        else:
            w_adj = w
        adjusted_warnings.append(w_adj)

        if "low OCR confidence" in w_adj or "confidence under" in w_adj:
            if page_num and page_num not in low_conf_pages:
                low_conf_pages.append(page_num)
        elif "unreliable" in w_adj or "ocr_number_risk" in w_adj:
            if page_num and page_num not in unreliable_pages:
                unreliable_pages.append(page_num)

    low_conf_str = ("pages " + ", ".join(str(p) for p in low_conf_pages)) if len(low_conf_pages) > 1 else (f"page {low_conf_pages[0]}" if low_conf_pages else "")
    unrel_str = ("pages " + ", ".join(str(p) for p in unreliable_pages)) if len(unreliable_pages) > 1 else (f"page {unreliable_pages[0]}" if unreliable_pages else "")
    summary_line = (
        f"{len(low_conf_pages)} pages have low OCR confidence ({low_conf_str}) and {len(unreliable_pages)} pages have unreliable numbers ({unrel_str})."
        if job["status"] != "failed"
        else None
    )

    err_msg = job.get("error")
    pages_done_val = job.get("pages_done", 0)
    pages_total_val = job.get("pages_total", 0)
    reason_val = err_msg
    if job["status"] == "failed" and err_msg and not re.search(r"pages?\s+processed", err_msg, re.IGNORECASE):
        reason_val = f"{err_msg} ({pages_done_val} of {pages_total_val} pages processed)"

    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "stage": job["stage"],
        "pages_done": pages_done_val,
        "pages_total": pages_total_val,
        "pages_processed": pages_done_val,
        "warnings": adjusted_warnings,
        "warnings_summary": summary_line,
        "reason": reason_val,
        "error": reason_val if job["status"] == "failed" else err_msg,
    }

@app.delete("/documents/{doc_id}")
async def delete_single_document(doc_id: str, request: Request):
    """
    Deletes a specific document from Qdrant vector store and clears its cache.
    """
    logger.info(f"Deleting single document '{doc_id}' from Qdrant...")
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    qdrant_client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
    col_name = QDRANT_COLLECTION
    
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
        raise HTTPException(status_code=500, detail="Failed to delete document.")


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
    
    for col_name in [QDRANT_COLLECTION, CACHE_COLLECTION]:
        try:
            existing = [c.name for c in qdrant_client.get_collections().collections]
            if col_name in existing:
                qdrant_client.delete_collection(collection_name=col_name)
                logger.info(f"Deleted collection '{col_name}'.")
            
            qdrant_client.create_collection(
                collection_name=col_name,
                vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE)
            )
            
            if col_name == QDRANT_COLLECTION:
                ensure_payload_indexes(qdrant_client, target_collection=col_name)
            elif col_name == CACHE_COLLECTION:
                ensure_cache_payload_indexes(qdrant_client, target_collection=col_name)
            
            cleared.append(col_name)
            logger.info(f"Recreated collection '{col_name}'.")
        except Exception as e:
            logger.error(f"Error clearing collection '{col_name}': {str(e)}")
            raise HTTPException(status_code=500, detail="Failed to clear collections.")
    
    from core.state_store import clear_all_history as _clear_all_history
    _clear_all_history()
    _log_user_action(request, "document_delete", "cleared all documents")
    return {"status": "success", "detail": f"Cleared collections: {', '.join(cleared)}. Ready for fresh upload."}

@app.get("/history")
async def get_history(request: Request):
    """
    Returns the calling user's session history entries.
    Each user sees only their own history.
    """
    user_id = _get_user_id(request)
    from core.state_store import get_history as _get_history
    user_hist = _get_history(user_id, "default", limit=_HISTORY_MAX_PER_USER)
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

