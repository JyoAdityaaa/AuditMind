# AuditMind Integration & Technical Architecture Report

---

## 1. Runtime

### 1.1 Python Version
| Source | Version Specification | Reference |
| :--- | :--- | :--- |
| Dockerfile | `python:3.13-slim` | [`Dockerfile:5`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/Dockerfile#L5) |
| Documentation | Python 3.11+ | [`README.md:111`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/README.md#L111) |
| `.python-version` | NOT FOUND | — |
| `runtime.txt` | NOT FOUND | — |

### 1.2 Pinned Dependency List
All dependencies from [`requirements.txt:15-67`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/requirements.txt#L15-L67) and actual usage across the codebase:

| Category | Package | Pinned Version | Code Import Reference |
| :--- | :--- | :--- | :--- |
| **Index URL** | `--extra-index-url` | `https://download.pytorch.org/whl/cpu` | [`requirements.txt:12`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/requirements.txt#L12) |
| **Web Server** | `fastapi` | `0.121.1` | [`main.py:15-18`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L15-L18) |
| | `uvicorn` | `0.38.0` | [`main.py:1059-1060`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L1059-L1060), [`Dockerfile:33`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/Dockerfile#L33) |
| | `gunicorn` | `23.0.0` | [`Procfile:1`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/Procfile#L1) |
| | `starlette` | `0.49.3` | Indirect dependency via FastAPI |
| | `python-multipart`| `0.0.9` | Form upload parsing in [`main.py:792`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L792) |
| **Validation** | `pydantic` | `2.11.7` | [`main.py:19`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L19) (`BaseModel`) |
| | `pydantic-settings`| `2.12.0` | Settings support |
| **Environment**| `python-dotenv` | `1.0.1` | [`main.py:20`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L20), [`core/search.py:8`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L8) (`load_dotenv`) |
| **LLM & Agents**| `google-genai` | `1.64.0` | [`core/synthesizer.py:6-7`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/synthesizer.py#L6-L7), [`core/chunker.py:1356`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L1356) (`from google import genai`) |
| | `groq` | `1.7.0` | [`core/synthesizer.py:173`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/synthesizer.py#L173), [`core/agent_graph.py:159`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L159) (`from groq import Groq`) |
| | `langchain` | `1.2.10` | LangChain framework core |
| | `langchain-core` | `1.4.9` | Prompts and runnable interfaces |
| | `langchain-huggingface` | `1.2.2` | [`core/search.py:9`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L9) (`HuggingFaceEmbeddings`) |
| | `langchain-community` | `0.3.31` | Supporting retrievers/loaders |
| | `langgraph` | `1.0.9` | [`core/agent_graph.py:9`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L9) (`StateGraph, END`) |
| | `langgraph-checkpoint` | `4.0.0` | State persistence engine |
| **Models & Rerank** | `torch` | `2.13.0` | PyTorch CPU runtime |
| | `sentence-transformers` | `5.4.1` | [`core/rerank.py:6`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/rerank.py#L6) (`CrossEncoder`) |
| | `huggingface-hub` | `0.35.0` | Model hub downloader |
| | `tokenizers` | `0.22.0` | Fast tokenizers |
| | `transformers` | `4.56.1` | [`core/rerank.py:26`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/rerank.py#L26) (`AutoTokenizer`) |
| | `safetensors` | `0.6.2` | Tensor storage format |
| | `onnxruntime` | `1.27.0` | [`core/rerank.py:24`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/rerank.py#L24) (`import onnxruntime`) |
| | `optimum[onnxruntime]` | `2.1.0` | [`core/rerank.py:25`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/rerank.py#L25) (`ORTModelForSequenceClassification`) |
| | `onnx` | `1.22.0` | ONNX model parser |
| **Vector Store**| `qdrant-client` | `1.18.0` | [`main.py:21-22`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L21-L22), [`core/search.py:6-7`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L6-L7) (`QdrantClient, models`) |
| **PDF Parsing** | `pypdf` | `6.14.2` | [`core/chunker.py:18`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L18) (`import pypdf`) |
| | `PyMuPDF` | `1.27.2.3` | [`core/chunker.py:13`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L13) (`import fitz`) |
| | `pdfplumber` | `0.11.0` | [`core/chunker.py:23`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L23) (`import pdfplumber`) |
| | `tiktoken` | `0.13.0` | [`core/synthesizer.py:65`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/synthesizer.py#L65) (`import tiktoken`) |
| **MCP Protocol**| `mcp` | `1.21.0` | [`mcp/mcp_server.py:3-6`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/mcp/mcp_server.py#L3-L6) (`Server, types, stdio_server`) |
| **HTTP Clients**| `httpx` | `0.28.1` | Used internally by Qdrant, Groq, and Gemini clients |
| | `requests` | `2.34.2` | [`reingest.py:1`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/reingest.py#L1) (`import requests`) |
| **Utilities** | `numpy` | `2.2.6` | Array manipulations |
| | `tqdm` | `4.67.1` | Loop progress indicator |

### 1.3 System Binaries Required
Specified in [`Dockerfile:11-16`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/Dockerfile#L11-L16):
- `build-essential` (C/C++ compiler and build chain)
- `tesseract-ocr` (OCR engine binary)
- `tesseract-ocr-eng` (English language training data)
- `ghostscript` (PostScript/PDF rendering interpreter)

### 1.4 Procfile & Dockerfile
- **Procfile** ([`Procfile:1`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/Procfile#L1)):
  ```text
  web: gunicorn main:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:$PORT
  ```
- **Dockerfile** ([`Dockerfile:1-33`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/Dockerfile#L1-L33)):
  - Base Image: `python:3.13-slim` ([`line 5`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/Dockerfile#L5))
  - Working directory: `/app` ([`line 8`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/Dockerfile#L8))
  - System installs: `build-essential`, `tesseract-ocr`, `tesseract-ocr-eng`, `ghostscript` ([`lines 11-16`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/Dockerfile#L11-L16))
  - Pre-created runtime directories: `data`, `logs`, `temp` ([`line 26`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/Dockerfile#L26))
  - Exposed Port: `7860` ([`line 29, 32`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/Dockerfile#L29))
  - Container Command: `CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]` ([`line 33`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/Dockerfile#L33))

### 1.5 Environment Variables
| Variable | Required / Optional | Code Reference | Purpose |
| :--- | :--- | :--- | :--- |
| `QDRANT_URL` | **Required** | [`main.py:35`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L35), [`core/search.py:14`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L14) | Qdrant Cloud cluster HTTPS endpoint |
| `QDRANT_API_KEY` | **Required** | [`main.py:36`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L36), [`core/search.py:15`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L15) | Qdrant Cloud access token |
| `GROQ_API_KEY` | **Required\*** | [`main.py:38-39`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L38-L39), [`core/synthesizer.py:170`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/synthesizer.py#L170) | Primary LLM provider key (\*either Groq or Gemini must be set) |
| `GROQ_MODEL` | Optional (default: `openai/gpt-oss-120b`) | [`core/agent_graph.py:163`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L163), [`core/synthesizer.py:186`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/synthesizer.py#L186) | Primary Groq model selection |
| `GEMINI_API_KEY` | **Required\*** | [`main.py:38`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L38), [`core/synthesizer.py:16`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/synthesizer.py#L16) | Fallback LLM & Document Card generator key |
| `GEMINI_MODEL` | Optional (default: `gemini-2.5-flash`) | [`core/agent_graph.py:203`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L203), [`core/chunker.py:1364`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L1364) | Google GenAI model selection |
| `API_KEY` | Optional (opt-in) | [`main.py:278`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L278) | Bearer token protecting write endpoints |
| `CATALOG_CACHE_TTL`| Optional (default: `300`) | [`core/agent_graph.py:62`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L62) | Document workspace metadata catalog cache lifetime in seconds |
| `DEBUG_RERANK` | Optional (debug) | [`core/rerank.py:118`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/rerank.py#L118) | Enables segment token length diagnostic logs in reranker |

---

## 2. Architecture

### 2.1 Directory Tree (2 Levels)
```text
.
├── core/
│   ├── __init__.py
│   ├── agent_graph.py
│   ├── chunker.py
│   ├── page_classifier.py
│   ├── rerank.py
│   ├── search.py
│   ├── semantic_cache.py
│   ├── synthesizer.py
│   └── table_extractor.py
├── data/
│   ├── .gitkeep
│   ├── Audit Report Signed 2020-21-KXHyWIvU.pdf
│   ├── Financial-Statements-2016-17.pdf
│   ├── RagTest-Independent-Auditors-Report1.pdf
│   └── sa-fy24-annual-auditorsreport.pdf
├── logs/
│   ├── auditmind.log
│   ├── gunicorn_smoke.log
│   └── gunicorn_smoke_err.log
├── mcp/
│   └── mcp_server.py
├── models/
│   └── bge-reranker-base-onnx-int8/
├── sample_docs/
│   ├── Synthetic_Annual_Report_TestCorp.pdf
│   └── sample_audit_2025.txt
├── scratch/
│   ├── configure_task.ps1
│   ├── push_to_github.bat
│   ├── rename_task.ps1
│   └── report_extracted_text.txt
├── static/
│   ├── css/
│   ├── js/
│   ├── app.html
│   ├── index.html
│   └── upload.html
├── temp/
│   └── ocr_Financial-Statements-2016-17.pdf
├── .dockerignore
├── .env.example
├── .gitattributes
├── .gitignore
├── AuditMind-Technical-Report.pdf
├── Dockerfile
├── PIPELINE_WALKTHROUGH.md
├── Procfile
├── README.md
├── check_qdrant.py
├── create_index.py
├── diagnose.py
├── diagnose_output.txt
├── diagnostic_output.txt
├── diagnostic_tables.py
├── index.html
├── index_output.txt
├── local_ingest.py
├── main.py
├── project_interview_guide.md
├── reindex_embeddings.py
├── reingest.py
├── requirements.txt
├── temp.py
├── test_chunking.py
├── test_serialize.py
├── test_serialize2.py
├── test_udin_chunking.py
└── verify.py
```

### 2.2 FastAPI Endpoints
Protected endpoints require `X-API-Key` header or `api_key` query param when `API_KEY` is configured ([`main.py:276-292`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L276-L292)).

| Method | Path | Request Schema | Response Schema | Auth | Reference |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `GET` | `/` | None | `FileResponse("static/index.html")` | None | [`main.py:128-130`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L128-L130) |
| `GET` | `/upload` | None | `FileResponse("static/upload.html")` | None | [`main.py:132-134`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L132-L134) |
| `GET` | `/app` | None | `FileResponse("static/app.html")` | None | [`main.py:136-138`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L136-L138) |
| `GET` | `/pdf/{filename}` | Path param `filename: str` | `FileResponse(media_type="application/pdf")` | None | [`main.py:140-154`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L140-L154) |
| `GET` | `/document-status`| None | `JSON {"has_document": bool, "documents": list, "total_chunks": int, "status": str}` | None | [`main.py:156-209`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L156-L209) |
| `GET` | `/workspace/documents` | None | `JSON List[Dict[str, Any]]` | None | [`main.py:210-216`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L210-L216) |
| `GET` | `/healthz`, `/health` | None | `JSON {"status": str, "components": {"api": str, "qdrant": str}}` | None | [`main.py:218-249`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L218-L249) |
| `POST` | `/clear-cache` | `ClearCacheRequest {document_id: Optional[str]}` | `JSON {"status": str, "message": str}` | API Key | [`main.py:323-331`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L323-L331) |
| `POST` | `/cache/confirm` | `CacheConfirmRequest {response_id: str}` | `JSON {"status": "saved", "response_id": str}` | API Key | [`main.py:333-354`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L333-L354) |
| `POST` | `/ask` | `QueryRequest {question: str, history: list, document_id: Optional[str], selected_doc_ids: Optional[list], skip_cache: bool, regenerate: bool}` | `QueryResponse {response: str, cached: bool, logs: list, citations_map: dict, response_id: Optional[str], retrieval_status: Optional[str]}` | API Key | [`main.py:356-560`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L356-L560) |
| `POST` | `/api/chat/stream` | `QueryRequest` (same as `/ask`) | `StreamingResponse(media_type="text/event-stream")` emitting JSON SSE | API Key | [`main.py:568-750`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L568-L750) |
| `POST` | `/query` | `QueryRequest` (same as `/ask`) | `JSON {"answer": str, "contexts": List[str]}` | None | [`main.py:752-789`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L752-L789) |
| `POST` | `/upload` | Multipart form `file: UploadFile` | `JSON {"status": str, "document_id": str, "filename": str, "entity_name": str, "chunks_count": int, "detail": str}` | API Key | [`main.py:791-949`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L791-L949) |
| `DELETE`| `/documents/{doc_id}` | Path param `doc_id: str` | `JSON {"status": str, "detail": str}` | API Key | [`main.py:957-985`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L957-L985) |
| `DELETE`| `/documents` | None | `JSON {"status": str, "detail": str}` | API Key | [`main.py:988-1039`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L988-L1039) |
| `GET` | `/history` | None | `JSON List[Dict[str, Any]]` | None | [`main.py:1041-1056`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L1041-L1056) |

### 2.3 LangGraph Nodes & Edges
Declared and compiled in [`core/agent_graph.py:625-638`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L625-L638):
- **Graph State Structure:** `AgentState` TypedDict ([`core/agent_graph.py:34-49`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L34-L49))
- **Nodes:**
  1. `"supervisor"`: `supervisor_node` ([`core/agent_graph.py:226-276`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L226-L276)) — Resolves workspace catalog, detects conversational references, triggers optional LLM rewrite, computes auto-scoping.
  2. `"planner_node"`: `planner_node` ([`core/agent_graph.py:278-425`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L278-L425)) — Evaluates comparison vs explicit subparts (Tier 1) vs question marks (Tier 2) vs compound audit topics (Tier 3) vs single search (Tier 4).
  3. `"rag_agent"`: `rag_agent_node` ([`core/agent_graph.py:526-623`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L526-L623)) — Executes parallel hybrid search per sub-task, isolated cross-encoder reranking, sibling expansion, structural protection injection, and synthesis.
- **Edges:**
  - Entry point: `"supervisor"` ([`core/agent_graph.py:631`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L631))
  - Directed Edge: `"supervisor"` $\to$ `"planner_node"` ([`core/agent_graph.py:633`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L633))
  - Directed Edge: `"planner_node"` $\to$ `"rag_agent"` ([`core/agent_graph.py:634`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L634))
  - Terminal Edge: `"rag_agent"` $\to$ `END` ([`core/agent_graph.py:635`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L635))

### 2.4 Entry Points
- **Ingestion Entry Points:**
  - Web API: `POST /upload` ([`main.py:791`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L791)) $\to$ calls `chunk_document()` ([`core/chunker.py:1260`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L1260)).
  - Local script: `run_local_ingest()` ([`local_ingest.py:13`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/local_ingest.py#L13)).
  - CLI reindexer: `reindex_embeddings()` ([`reindex_embeddings.py:17`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/reindex_embeddings.py#L17)).
- **Query Entry Points:**
  - Synchronous Web API: `POST /ask` ([`main.py:356`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L356)) $\to$ `agent_app.invoke()`.
  - Streaming Web API: `POST /api/chat/stream` ([`main.py:568`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L568)) $\to$ `agent_app.invoke()`.
  - Eval Endpoint: `POST /query` ([`main.py:752`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L752)) $\to$ `agent_app.invoke()`.
  - MCP Tool Server: `ask_audit_rag` tool ([`mcp/mcp_server.py:74`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/mcp/mcp_server.py#L74)) $\to$ `agent_app.invoke()`.

---

## 3. Data Layer

### 3.1 Qdrant Collections & Vector Configuration
1. `audit_documents` ([`main.py:890-911`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L890-L911), [`core/search.py:16`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L16)):
   - Vector Dimension: `384`
   - Distance Metric: `Cosine` ([`main.py:892`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L892))
2. `search_cache` ([`core/semantic_cache.py:27-37`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/semantic_cache.py#L27-L37)):
   - Vector Dimension: `384`
   - Distance Metric: `Cosine` ([`core/semantic_cache.py:31`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/semantic_cache.py#L31))

### 3.2 Payload Fields Stored Per Chunk
Populated in [`main.py:865-884`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L865-L884) and [`local_ingest.py:53-71`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/local_ingest.py#L53-L71):

| Field | Type | Indexed in Qdrant | Purpose |
| :--- | :--- | :--- | :--- |
| `text` | `str` | Text (Word Tokenizer) ([`main.py:896`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L896)) | Formatted display text with doc/section/page header banner |
| `embed_text` | `str` | None | Raw normalized text embedded by BGE-small & evaluated by reranker |
| `source_file` | `str` | Keyword ([`main.py:905`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L905)) | Original uploaded filename |
| `doc_id` | `str` | Keyword ([`main.py:905`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L905)) | Identifier key (filename stem or metadata ID) |
| `doc_name` | `str` | None | Document display name |
| `entity_name` | `str` | Keyword ([`main.py:905`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L905)) | Company legal name extracted from report |
| `fiscal_year` | `str` | Keyword ([`main.py:905`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L905)) | Fiscal year label (e.g. "FY 2024") |
| `report_type` | `str` | None | Classification string (e.g. "Auditor's Report") |
| `page_count` | `int` | None | Total pages in source document |
| `upload_timestamp`| `str`| None | ISO 8601 upload date |
| `chunk_index` | `int` | None | Sequential zero-based chunk index |
| `section` | `str` | None | Section or annexure title |
| `page` | `int` | None | 1-based page number where chunk text appears |
| `chunk_id` | `str` | None | UUID string tracking individual chunk |
| `bbox` | `list`| None | Visual bounding box coordinates `[x0, top, x1, bottom]` |
| `source_type` | `str` | Keyword ([`core/search.py:72`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L72)) | Origin layout category: `"prose"`, `"table_row"`, `"document_card"` |
| `table_title` | `str` | None | Header or title of table if chunk derived from a table |
| `group_id` | `str` | Keyword ([`main.py:905`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L905)) | Shared UUID linking multi-chunk split propositions for sibling retrieval |

### 3.3 Other Databases and Caches
1. **Document Workspace Catalog Cache:** In-memory global variables `_catalog_cache` and `_catalog_cache_time` in [`core/agent_graph.py:60-61`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L60-L61) with TTL from `CATALOG_CACHE_TTL` (default 300s).
2. **Pending Responses Memory Store:** In-memory dictionary `pending_responses` in [`main.py:299`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L299), keyed by UUID `response_id`.
3. **Session Chat History Store:** In-memory list `chat_history_store` in [`main.py:294`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L294).
4. **Document Card Disk Cache:** File `.cache/doc_cards.json` ([`core/chunker.py:1316-1330`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L1316-L1330)), key is sha256 hash of extracted text.

### 3.4 File Storage Locations
- Permanent PDF storage: `data/<filename>` ([`main.py:814`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L814)).
- Upload scratch processing: `temp/<filename>` ([`main.py:802`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L802)).
- Runtime logs: `logs/auditmind.log` ([`core/agent_graph.py:25`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L25)).
- Local disk models: `models/bge-reranker-base-onnx-int8/` ([`core/rerank.py:63`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/rerank.py#L63)).

---

## 4. Ingestion

### 4.1 Supported File Types
Determined in [`core/chunker.py:1260-1285`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L1260-L1285) and [`main.py:791-797`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L791-L797):
1. **PDF:** `.pdf` (routed to `chunk_pdf()`)
2. **Plaintext:** `.txt`, `.text` (routed to `chunk_plaintext()`)
Any other extension triggers plaintext file read or fallback.

### 4.2 Handling of Scanned or Image PDFs
- Inspected in [`core/chunker.py:27-46`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L27-L46) by `pdf_has_scanned_pages(file_path, min_chars_threshold=30)`.
- If any page yields $< 30$ extractable characters via PyMuPDF `page.get_text("text")`, it is flagged as scanned.
- Handling in [`core/chunker.py:1271-1272`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L1271-L1272):
  ```python
  if pdf_has_scanned_pages(file_path):
      raise ValueError("This document contains scanned/image pages that cannot be processed yet — OCR support is planned for a future phase.")
  ```
- Scanned PDFs are **rejected unconditionally with an HTTP 400 exception** ([`main.py:819-825`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L819-L825)). There is no active OCR fallback.

### 4.3 Exact Point Where OCR Would Plug In
In [`core/chunker.py:1270-1275`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L1270-L1275) inside `chunk_document()`:
```python
# Currently lines 1270-1273:
if file_path.lower().endswith('.pdf'):
    if pdf_has_scanned_pages(file_path):
        raise ValueError(...) # <-- OCR PREPROCESSOR INTERCEPTION POINT
    raw_chunks = chunk_pdf(file_path, max_chars, overlap_chars)
```
To plug in OCR without breaking downstream contracts: execute the OCR tool (e.g. `ocrmypdf` or `tesseract`) on `file_path` when `pdf_has_scanned_pages` returns `True`, generate a searchable temporary PDF, and pass the resulting OCR-layered file to `chunk_pdf(ocr_file_path, max_chars, overlap_chars)`.

### 4.4 Table and Layout Extraction
1. **Page Classification** ([`core/page_classifier.py:21-88`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/page_classifier.py#L21-L88)):
   - Calculates dynamic baseline font size.
   - Detects 2-column layouts via vertical gutters (minimum 10pt whitespace band).
   - Computes `table_density` using PyMuPDF `find_tables()` rects and vector drawing paths (`page.get_drawings()`).
2. **Dual-Library Table Parsing & Scoring** ([`core/table_extractor.py:235-325`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/table_extractor.py#L235-L325)):
   - Runs both PyMuPDF (`fitz_page.find_tables()`) and `pdfplumber` (`plumber_page.find_tables()`).
   - Ranks extractions using `_score_table()` ([`core/table_extractor.py:26-47`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/table_extractor.py#L26-L47)) (50% row count up to 8, 50% modal column count consistency).
   - Merges vertically stacked and overlapping regions ([`core/table_extractor.py:267`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/table_extractor.py#L267)).
   - Fallback for 1-row tables (`best.row_count <= 1`): extracts rows via Y-coordinate text line clustering (`_extract_y_cluster_table`).
3. **Table Row Serialization** ([`core/chunker.py:331-429`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L331-L429)):
   - Standard tables: serializes each row into a natural language sentence: `{table_title}: {subject} — {header}: {value}, ...`.
   - Pivoted tables: detected when column headers contain proper nouns/corporate suffixes (`LLP`, `& Co`). Iterates vertically down columns to serialize per entity.
4. **Multi-Page Table Continuation** ([`core/chunker.py:1018-1051`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L1018-L1051)):
   - Preserves state across pages (`last_table_headers`, `last_table_col_count`, `last_page_text_below_table`).
   - If adjacent page continues table without headers, prepends `last_table_headers` to the continuing cells.
5. **Non-Table Layout & Section Segmentation** ([`core/chunker.py:1096-1160`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L1096-L1160)):
   - Masks out blocks overlapping tables (`_bboxes_overlap`).
   - Discards repeating header/footer blocks in outer 20% vertical margins.
   - Detects section headings (`Section \d+`, `Clause \d+`, `Note \d+`).
   - Identifies enumerated clauses and applies labeled proposition prefixing (`split_labeled_propositions()`, [`core/chunker.py:286-322`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L286-L322)).

---

## 5. Resource Profile

### 5.1 Models Loaded at Startup
Pre-warmed in FastAPI lifespan handler ([`main.py:84-118`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L84-L118)):

| Model | Source Path / Name | Role | Disk Footprint | Estimated In-Memory RAM | Reference |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **BGE-small** | `BAAI/bge-small-en-v1.5` | Dense Embedding (384d) | ~133 MB (HuggingFace cache) | ~200 MB | [`core/search.py:113`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L113) |
| **BGE-Reranker** | `models/bge-reranker-base-onnx-int8/` | Cross-Encoder Reranker | **295.9 MB** total:<br>• `model_quantized.onnx`: 278.9 MB<br>• `tokenizer.json`: 17.1 MB | ~350 MB (ONNX Runtime session) | [`core/rerank.py:28-37`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/rerank.py#L28-L37) |

### 5.2 Concurrency & Workers
- **Web Workers:**
  - Docker deployment: **1 worker** (`uvicorn main:app --port 7860`, [`Dockerfile:33`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/Dockerfile#L33)).
  - Gunicorn Procfile: **4 workers** (`gunicorn main:app -w 4`, [`Procfile:1`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/Procfile#L1)).
- **Sub-Task Thread Pool:** Up to **4 worker threads** concurrently executing sub-queries in [`core/agent_graph.py:545`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L545):
  `ThreadPoolExecutor(max_workers=min(len(sub_tasks), 4))`
- **ONNX Runtime Threading:** Configured in [`core/rerank.py:29-30`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/rerank.py#L29-L30):
  `intra_op_num_threads = 4`, `inter_op_num_threads = 2`.

### 5.3 Timeouts
- Qdrant Health Check Client Timeout: `3.0s` ([`main.py:231`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L231)).
- Qdrant Client Operations: Default client timeout (no explicit timeout configured in [`core/search.py:18`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L18)).
- Remote Groq & Gemini API Calls: Default SDK timeouts (HTTPX default 60s).
- API Retry Backoff Delays:
  - Qdrant Cloud transient retry: `wait = 1.0 * (2 ** attempt)` (max 3 retries) ([`core/search.py:49`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L49)).
  - Gemini API retry: `wait_time = 2 * (attempt + 1)` (max 5 retries) ([`core/synthesizer.py:253`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/synthesizer.py#L253)).
  - Groq API retry: `time.sleep(2)` on 429 ([`core/synthesizer.py:218`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/synthesizer.py#L218)).

### 5.4 Peak Memory Profile
- **Baseline Idle RAM:** ~750 MB to 850 MB (Python interpreter + PyTorch runtime + BGE-small weights + ONNX session).
- **Peak Query RAM:** ~1.1 GB to 1.4 GB during parallel 4-subtask cross-encoder inference and PDF extraction.
- **Risk Constraint:** Running Gunicorn with 4 workers (`Procfile:1`) multiplies model memory per worker process (~3.2 GB to 4.5 GB total), which will crash free-tier containers (e.g. 512MB–1GB RAM limits). `Dockerfile:31-33` restricts execution to 1 Uvicorn worker to stay within free-tier limits.

---

## 6. Extension Points

### 6.1 Where to Add Extensions
1. **New Document Type:**
   - Add parsing routine in [`core/chunker.py`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py) (e.g. `chunk_docx()`, `chunk_xlsx()`).
   - Plug into the format router in `chunk_document()` ([`core/chunker.py:1260-1285`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L1260-L1285)) and `extract_document_metadata()` ([`core/chunker.py:51-114`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L51-L114)).
2. **New Agent Node:**
   - Define node function in [`core/agent_graph.py`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py): `def my_node(state: AgentState) -> Dict[str, Any]:`.
   - Update `AgentState` TypedDict ([`core/agent_graph.py:34-49`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L34-L49)) if state fields are added.
   - Register node and edges in the graph builder ([`core/agent_graph.py:625-638`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L625-L638)): `workflow.add_node("my_node", my_node)`.
3. **New API Endpoint:**
   - Define endpoint in [`main.py`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py) with `@app.get(...)` or `@app.post(...)`.
   - If write-protected, add the route path to `_WRITE_PREFIXES` ([`main.py:274`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L274)).
4. **Authentication Expansion:**
   - Edit `api_key_auth` middleware in [`main.py:276-292`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L276-L292). Replace or augment token equality check with JWT decoder, OAuth2 bearer validation, or database session lookup.
5. **Human-in-the-Loop Review Queue:**
   - Intercept generated answers at [`main.py:530-536`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L530-L536) where responses are written to `pending_responses[response_id]`.
   - Persist review items to an external queue/database, and wire approval through `POST /cache/confirm` ([`main.py:333-354`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L333-L354)).

### 6.2 Files and Functions That Must NOT Be Touched
- [`core/search.py:351-415`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L351-L415) (`hybrid_search`): Core interface contract returning `List[Tuple[PointStruct, float]]` consumed by agent graph, reranker, and cache.
- [`core/rerank.py:88-160`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/rerank.py#L88-L160) (`rerank_candidates`): Cross-encoder scoring and sliding-window MaxP aggregation contract.
- [`core/synthesizer.py:160-268`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/synthesizer.py#L160-L268) (`synthesize_answer`): Grounding prompt template and citation formatting rules.
- [`core/table_extractor.py:235-325`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/table_extractor.py#L235-L325) (`extract_tables`): Upstream parsing dependency for PDF table layout preservation.

---

## 7. Known Open Issues & Failure Points

### 7.1 TODO / FIXME / XXX
- Direct search for `TODO`, `FIXME`, or `XXX` across `core/`, `main.py`, and `mcp/` returns **NOT FOUND** (zero occurrences).

### 7.2 Bare Except & Silent Pass Blocks
1. [`core/chunker.py:84-85`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L84-L85):
   ```python
   except Exception:
       pass
   ```
   Silently ignores non-PDF text file read errors during metadata extraction.
2. [`core/chunker.py:1322-1323`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L1322-L1323):
   ```python
   except Exception:
       pass
   ```
   Silently swallows read/parse corruption errors when loading `.cache/doc_cards.json`.
3. [`core/chunker.py:1398-1399`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L1398-L1399):
   ```python
   except Exception:
       raw_text = ""
   ```
   Silently sets raw text to empty string if PyMuPDF fails during regex fallback in chunking.
4. [`core/synthesizer.py:68-69`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/synthesizer.py#L68-L69):
   ```python
   except Exception:
       def count_toks(s): return len(s) // 4
   ```
   Silently swallows failure if tiktoken encoding cannot be initialized.
5. [`main.py:954-955`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L954-L955):
   ```python
   except Exception:
       pass
   ```
   Silently ignores OS errors when attempting to delete temporary upload files.

### 7.3 Missing Error & Rate-Limit Handling
1. **Unbounded Memory Growth:**
   - `chat_history_store` ([`main.py:294, 388, 539`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L294)): List grows indefinitely with every user question; no LRU eviction or maximum length.
   - `pending_responses` ([`main.py:299, 530`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L299)): In-memory dictionary accumulates unconfirmed answers indefinitely until process restart.
2. **Missing Endpoint Rate Limiting:**
   - No request throttling or IP-based rate limiting on `/upload`, `/ask`, or `/api/chat/stream`.
3. **Scanned PDF Ingestion Abort:**
   - Scanned PDFs raise `ValueError` ([`core/chunker.py:1271`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L1271)) and fail with HTTP 400 without an automated OCR fallback path.
4. **Silent Degradation on Gemini Document Card Failure:**
   - In [`core/chunker.py:1373-1376`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L1373-L1376), if the Gemini call fails all 5 attempts, it prints a message and proceeds with `doc_card_text = "{}"`, silently producing an empty document card.
5. **Section Header Regex Blind Spot:**
   - [`core/chunker.py:1118-1120`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L1118-L1120) only detects sections starting with `Section`, `Clause`, `Note`, or numbered digits. Major audit headings ("Opinion", "Report on Other Legal and Regulatory Requirements", "Annexure 1") fail matching and fall back to `"Document Body"`.

---

## 8. Security

### 8.1 Document Storage Locations
1. **Local Server Disk:**
   - Raw binary uploads are written to `temp/<filename>` ([`main.py:802`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L802)) and copied permanently to `data/<filename>` ([`main.py:814`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L814)).
   - Files in `data/` are served statically over HTTP via `/pdf/{filename}` ([`main.py:140-154`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L140-L154)) without authentication if `API_KEY` is not set.
2. **Local Cache Files:**
   - `.cache/doc_cards.json` ([`core/chunker.py:1316-1378`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L1316-L1378)) stores full JSON auditor credentials and entity names on disk in plaintext.

### 8.2 External API Calls & Transmitted Data
Three external cloud providers receive data from the system:

```text
AuditMind Instance
  ├── (1) Qdrant Cloud (QDRANT_URL)
  │       └── Vectors + Chunk Text + Entity Names + Page Bounding Boxes
  ├── (2) Groq Cloud (api.groq.com)
  │       └── Chat History + Document Catalog + Retrieved Passages + User Query
  └── (3) Google AI Studio (generativelanguage.googleapis.com)
          └── First 2 & Last 4 PDF Pages (Raw) + Retrieved Passages + User Query
```

| External Service | Endpoint / Library | Trigger Point | Data Transmitted Outside the Machine | Reference |
| :--- | :--- | :--- | :--- | :--- |
| **Qdrant Cloud** | `QDRANT_URL` via `qdrant-client` | Ingestion (`POST /upload`), Local ingest, Deletions | **Full Document Content & Metadata:** Raw chunk text (`text`, `embed_text`), filenames, entity names, fiscal years, page numbers, and bounding-box coordinates. | [`main.py:861-920`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L861-L920), [`core/search.py:186-193`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L186-L193) |
| | | Query execution (`/ask`, `/stream`, `/query`) | 384-dimensional dense vector embeddings of user queries + filter IDs (`doc_id`, `group_id`). | [`core/search.py:186`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L186) |
| | | Semantic cache check & save | Query vector, raw user question string, and full synthesized LLM response text. | [`core/semantic_cache.py:96-104, 177-184`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/semantic_cache.py#L96-L104) |
| **Groq Cloud** | `api.groq.com` via `groq.Groq` | Query Rewriter (`supervisor_node`) | User question, previous 3 chat turns, and workspace catalog metadata (document filenames and entity names). | [`core/agent_graph.py:164-177`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L164-L177) |
| | | Answer Synthesizer (`synthesize_answer`) | **Sensitive Financial Disclosures:** Assembled context block containing top retrieved document passages, serialized table figures, entity names, page numbers, and user question. | [`core/synthesizer.py:193-206`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/synthesizer.py#L193-L206) |
| **Google GenAI** | `generativelanguage.googleapis.com` via `google.genai` | Ingestion (`chunk_document`) | **Raw PDF Text:** Combined text from the first 2 and last 4 pages of the uploaded PDF (~50,000 characters) sent to extract signature blocks and auditor metadata. | [`core/chunker.py:1360-1372`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L1360-L1372) |
| | | Query Rewriter (Fallback) | User question, chat history, and document catalog if Groq is unavailable. | [`core/agent_graph.py:207-218`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L207-L218) |
| | | Answer Synthesizer (Fallback) | Assembled context block of retrieved document chunks and user question if Groq fails or exceeds retry limits. | [`core/synthesizer.py:237-248`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/synthesizer.py#L237-L248) |

