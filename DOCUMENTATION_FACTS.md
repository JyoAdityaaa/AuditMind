# AuditMind — Codebase Documentation Facts

> **Authoritative Technical Reference**  
> Every fact in this document is derived directly from static analysis of the codebase, git history, configuration files, and recorded test logs.  
> Status legend: **`IMPLEMENTED`**, **`PARTIAL`**, or **`NOT PRESENT`**.

---

## 1. Feature & Capability Status Matrix

| Capability | Status | Evidence (File & Line Numbers) | Technical Description |
| :--- | :---: | :--- | :--- |
| **OCR (Optical Character Recognition)** | **`NOT PRESENT`** | [`core/chunker.py:175-226`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L175-L226)<br>[`core/chunker.py:1269-1273`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L1269-L1273) | Scanned pages are detected by sampling the first 5 pages for high image area (>85%) and low text count (<100 characters). If detected, `chunk_document()` raises a fatal `ValueError("Document ingestion blocked: ...")`. No OCR engine (e.g. Tesseract, PaddleOCR, EasyOCR) is integrated. |
| **Form Understanding (Key-Value Extraction)** | **`NOT PRESENT`** | [`core/chunker.py:973-1250`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L973-L1250)<br>[`core/table_extractor.py:235-315`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/table_extractor.py#L235-L315) | The ingestion pipeline extracts tables (`extract_tables`) and narrative prose (`split_labeled_propositions`). There is no layout key-value pair extractor, form field recognizer, or bounding-box-linked field association model. |
| **Clickable Citation Highlighting** | **`IMPLEMENTED`** | [`static/js/app.js:520-571`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/app.js#L520-L571)<br>[`static/js/utils.js:234-268`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/utils.js#L234-L268)<br>[`main.py:453-463`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L453-L463) | AI answers include citation tokens mapped to document name, page number, and bounding box coordinates (`[x0, top, x1, bottom]`). Clicking a `.citation.badge` opens a PDF.js lightbox modal, scales the PDF to an HTML5 canvas, draws a yellow highlight rectangle over `#lightbox-highlight-layer`, and smooth-scrolls to the citation. |
| **Confidence Badge** | **`PARTIAL`** | [`static/js/app.js:953-956`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/app.js#L953-L956)<br>[`static/js/app.js:847-940`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/app.js#L847-L940)<br>[`main.py:315, 540, 696`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L315) | When an answer is retrieved from cache, a `⚡ Cached Response` badge is rendered. The UI also renders an interactive agent reasoning stepper with stage elapsed timings and status labels (`Verified`, `Warning`, `No context`). However, there is no probabilistic or numeric model confidence score badge (e.g. `95% Confidence`) calculated for generated answers. |
| **Review Queue** | **`PARTIAL`** | [`main.py:296-299`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L296-L299)<br>[`main.py:333-354`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L333-L354)<br>[`static/js/app.js:975-980, 1063-1100`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/app.js#L975-L980) | Staging exists via the in-memory `pending_responses: Dict[str, Dict[str, Any]]` dictionary. Non-cached responses generate a UUID `response_id`. Auditors can click `Confirm Answer (Save to Cache)` to invoke `POST /cache/confirm` and promote verified answers to Qdrant semantic cache. However, there is no persistent review queue interface, reviewer assignment, or audit workflow state tracking. |
| **User Login with Roles** | **`NOT PRESENT`** | [`main.py:276-292`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L276-L292) | Access control is handled solely by an optional static pre-shared key check against `os.getenv("API_KEY")` via the `X-API-Key` header or `?api_key=` query parameter on write endpoints. There are no user accounts, password authentication, sessions, JWT tokens, or role-based access control (RBAC). |
| **Activity Log** | **`IMPLEMENTED`** | [`core/agent_graph.py:21-28`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L21-L28)<br>[`main.py:66-70`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L66-L70)<br>[`logs/auditmind.log`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/logs/auditmind.log) | Configured using standard Python `logging`. File and console handlers log ingestion metrics, chunk counts, retrieval timings, supervisor routing decisions, planner sub-tasks, reranking scores, LLM fallback events, and Qdrant operations to `logs/auditmind.log`. |
| **Privacy Masking** | **`NOT PRESENT`** | [`core/chunker.py:1260-1300`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L1260-L1300)<br>[`core/synthesizer.py:31-70`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/synthesizer.py#L31-L70)<br>[`main.py:791-950`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L791-L950) | Ingestion and synthesis process raw unmasked text. No PII redaction, anonymization (e.g. Presidio, regex masking of PAN, Aadhaar, account numbers, or auditor personal names), or differential privacy layers exist. Sensitive text is transmitted as plaintext to external LLM providers (Groq and Google Gemini). |
| **Evaluation Scripts** | **`PARTIAL`** | [`test_chunking.py`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/test_chunking.py)<br>[`test_serialize.py`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/test_serialize.py)<br>[`test_udin_chunking.py`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/test_udin_chunking.py)<br>[`diagnose.py`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/diagnose.py)<br>[`requirements.txt:6-10`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/requirements.txt#L6-L10) | Local verification and debugging scripts exist for chunking assertions, table serialization tests, UDIN extraction verification, and retrieval pipeline diagnostics (`diagnose.py`). However, automated continuous RAG evaluation frameworks (such as RAGAS, TruLens, or G-Eval) are deferred; `requirements.txt` explicitly notes that `ragas` and `datasets` are deferred. |

---

## 2. Frontend Screens & User Actions

The frontend is implemented with vanilla HTML5, CSS3, and modern ES6+ JavaScript without external bundling frameworks. It interacts with the FastAPI backend over REST and Server-Sent Events (SSE).

### 2.1 Screen Inventory

#### 1. Landing Page (`/` — [`static/index.html`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/index.html))
- **Hero Presentation**: Explains platform value proposition ("Precision AI for Statutory Audit Teams").
- **Architecture & Feature Overview**: Visual highlights of 3-tier hybrid retrieval, cross-encoder reranking, and verification workflows.
- **Navigation CTAs**:
  - Direct navigation button to `/app` ("Launch Workspace").
  - Direct navigation button to `/upload` ("Upload Documents").

#### 2. Document Upload Interface (`/upload` — [`static/upload.html`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/upload.html), [`static/js/upload.js`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/upload.js))
- **Drag-and-Drop Dropzone**: Supports drag-and-drop or manual file browser selection of PDF audit reports.
- **Client-Side File Validation**: Checks file size and immediately warns if a file exceeds 50 MB ([`static/js/upload.js:28-31`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/upload.js#L28-L31)).
- **Progress Tracking**: Animates upload percentage progress bar during `POST /upload`.
- **Ingestion Summary Panel**: Displays parsed metadata upon success: document ID, original filename, total pages processed, total chunk count generated, and total processing duration ([`static/js/upload.js:65-85`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/upload.js#L65-L85)).
- **Action Buttons**: "Upload Another Document" or "Open in Chat Workspace" (navigates to `/app`).

#### 3. Auditor Conversational Workspace (`/app` — [`static/app.html`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/app.html), [`static/js/app.js`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/app.js))
- **Sidebar & Workspace Document Selector**:
  - Queries `GET /workspace/documents` to list all indexed audit documents ([`static/js/app.js:140-195`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/app.js#L140-L195)).
  - Allows selecting specific documents (`selected_doc_ids`) or all documents for query targeting.
  - Displays document metadata badges: Entity Name, Fiscal Year, and Page Count.
  - Per-document deletion button (`DELETE /documents/{doc_id}`) with confirmation modal ([`static/js/app.js:169-178`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/app.js#L169-L178)).
- **Sidebar Controls**:
  - **"Clear Vector Index & Documents"**: Calls `DELETE /documents` to purge collections.
  - **"Clear Semantic Cache"**: Calls `POST /clear-cache` to wipe cached query-response pairs.
  - **Chat History Thread Switcher**: Fetches previous conversation turns from `GET /history` and loads active thread states into the chat window ([`static/js/app.js:235-265`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/app.js#L235-L265)).
- **Audit Prompt Suggestions**: Quick prompt chips in welcome state:
  - "Verify Auditor UDIN & Firm Registration"
  - "Review CARO 2020 Reporting Clauses"
  - "Check Internal Financial Controls Opinion"
  - "Analyze Related Party Transactions"
- **Query Input & Submission**:
  - Auto-resizing textarea supporting Enter (send) and Shift+Enter (new line).
  - Sends query via `POST /api/chat/stream` using EventSource/Fetch streaming.
- **Live Agent Reasoning Stepper**:
  - Dynamically renders real-time execution steps as SSE `thought` events arrive: `Supervisor Routing`, `Planner Decomposition`, `Vector & Keyword Retrieval`, `Cross-Encoder Reranking`, `Context Synthesis` ([`static/js/app.js:847-940`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/app.js#L847-L940)).
  - Shows stage duration timers.
- **Citation Inspection & PDF Lightbox**:
  - AI responses embed interactive citation badges: `[DocName, p.X]`.
  - Clicking any citation badge triggers `openPDFLightbox()` ([`static/js/app.js:554-571`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/app.js#L554-L571)).
  - Downloads raw PDF via `GET /pdf/{filename}`, renders the target page via PDF.js on a canvas, draws a bounding box on `#lightbox-highlight-layer`, and auto-scrolls to center the highlighted paragraph ([`static/js/app.js:520-547`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/app.js#L520-L547)).
  - Modal controls: Page navigation (Prev/Next), Zoom In (+), Zoom Out (-), Close (Esc or click outside).
- **Response Actions**:
  - **Copy Answer**: Strips markdown citation tokens and copies plain text to clipboard ([`static/js/app.js:1010-1048`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/app.js#L1010-L1048)).
  - **Regenerate Answer**: Re-runs query with `skip_cache: true` ([`static/js/app.js:1052-1060`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/app.js#L1052-L1060)).
  - **Confirm Answer (Save to Cache)**: Described below.

### 2.2 "Confirm Answer (Save to Cache)" Button Behavior

- **Rendering Condition**:
  - The button is created in `appendAIMessage()` ([`static/js/app.js:975-980`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/app.js#L975-L980)).
  - Appears **only** if the answer was generated live (`!cached`) **and** the backend returned a non-null `response_id`.
  - If the answer was served from cache (`cached === true`), the button is omitted and a `⚡ Cached Response` badge is displayed instead ([`static/js/app.js:953-956`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/app.js#L953-L956)).
- **Click Lifecycle & State Transition** ([`static/js/app.js:1063-1100`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/app.js#L1063-L1100)):
  1. User clicks `Confirm Answer (Save to Cache)`.
  2. UI immediately disables button (`disabled = true`, `opacity = 0.6`) and updates label to `"Saving..."`.
  3. UI issues `POST /cache/confirm` with body `{"response_id": "<uuid>"}`.
  4. **On Success (HTTP 200)**:
     - Button background changes to green accent (`rgba(16,185,129,0.25)`), border turns green (`#10b981`), and cursor changes to `default`.
     - Label updates permanently to `"Saved to Cache"`.
     - Toast notification displays: `"Answer confirmed and saved to semantic cache."` ([`static/js/app.js:1092`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/app.js#L1092)).
     - Button remains disabled to prevent duplicate submissions.
  5. **On Error**:
     - Button is re-enabled (`disabled = false`, `opacity = 1.0`).
     - Label reverts to `"Confirm Answer (Save to Cache)"`.
     - Error toast notification displays: `"Could not save to cache: <error detail>"` ([`static/js/app.js:1098`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/app.js#L1098)).

---

## 3. API Endpoint Specification

All endpoints are registered on FastAPI application instance `app` in [`main.py`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py). Authentication is enforced via middleware `api_key_auth` ([`main.py:276-292`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L276-L292)). If `API_KEY` is set in `.env`, routes matching `_WRITE_PREFIXES` require header `X-API-Key` or query parameter `api_key`.

| Method | Path | Request Input Schema | Response Output Schema | Authentication | Code Reference |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`GET`** | `/` | None | HTML (`static/index.html`) | None | [`main.py:128-130`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L128-L130) |
| **`GET`** | `/upload` | None | HTML (`static/upload.html`) | None | [`main.py:132-134`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L132-L134) |
| **`GET`** | `/app` | None | HTML (`static/app.html`) | None | [`main.py:136-138`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L136-L138) |
| **`GET`** | `/pdf/{filename}` | Path param: `filename: str` | `FileResponse` (`application/pdf`) from `temp/` or `data/` | None | [`main.py:140-154`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L140-L154) |
| **`GET`** | `/document-status` | None | JSON: `{"has_document": bool, "filename": str, "documents": List[dict], "total_chunks": int, "status": str}` | None | [`main.py:156-208`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L156-L208) |
| **`GET`** | `/workspace/documents` | None | JSON: List of document metadata dictionaries (`doc_id`, `doc_name`, `entity_name`, `fiscal_year`, `report_type`, `page_count`, `chunk_count`) | None | [`main.py:210-216`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L210-L216) |
| **`GET`** | `/healthz`<br>`/health` | None | JSON: `{"status": "healthy", "qdrant": "ok" \| "not_configured" \| "error"}` | None | [`main.py:218-245`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L218-L245) |
| **`POST`** | `/clear-cache` | JSON: `ClearCacheRequest`<br>`{ "document_id": Optional[str] }` | JSON: `{"status": "success", "message": str}` | Opt-in API Key (`_WRITE_PREFIXES`) | [`main.py:323-331`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L323-L331) |
| **`POST`** | `/cache/confirm` | JSON: `CacheConfirmRequest`<br>`{ "response_id": str }` | JSON: `{"status": "saved", "response_id": str}` | Opt-in API Key (`_WRITE_PREFIXES`) | [`main.py:333-354`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L333-L354) |
| **`POST`** | `/ask` | JSON: `QueryRequest`<br>`{ "question": str, "history": List[dict], "document_id": Optional[str], "selected_doc_ids": Optional[List[str]], "skip_cache": bool, "regenerate": bool }` | JSON: `QueryResponse`<br>`{ "response": str, "cached": bool, "logs": List[str], "citations_map": dict, "response_id": Optional[str], "retrieval_status": Optional[str] }` | Opt-in API Key (`_WRITE_PREFIXES`) | [`main.py:356-566`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L356-L566) |
| **`POST`** | `/api/chat/stream` | JSON: `QueryRequest` (same schema as `/ask`) | `StreamingResponse` (`text/event-stream`) with SSE events: `thought`, `cached`, `chunk`, `done`, `error` | Opt-in API Key (`_WRITE_PREFIXES`) | [`main.py:568-750`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L568-L750) |
| **`POST`** | `/query` | JSON: `QueryRequest` | JSON: `{"answer": str, "contexts": List[str]}` (Evaluation query endpoint) | Opt-in API Key (`_WRITE_PREFIXES`) | [`main.py:752-790`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L752-L790) |
| **`POST`** | `/upload` | Multipart form: `file: UploadFile`, `file_type: Optional[str] = "pdf"` | JSON: `{"status": "success", "doc_id": str, "filename": str, "pages_processed": int, "chunks_indexed": int, "duration_seconds": float}` | Opt-in API Key (`_WRITE_PREFIXES`) | [`main.py:791-955`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L791-L955) |
| **`DELETE`** | `/documents/{doc_id}` | Path param: `doc_id: str` | JSON: `{"status": "success", "detail": str}` | Opt-in API Key (`_WRITE_PREFIXES`) | [`main.py:957-986`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L957-L986) |
| **`DELETE`** | `/documents` | None | JSON: `{"status": "success", "detail": str}` (Recreates `audit_documents` and `search_cache` collections) | Opt-in API Key (`_WRITE_PREFIXES`) | [`main.py:988-1039`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L988-L1039) |
| **`GET`** | `/history` | None | JSON: List of thread objects `[{"id": str, "question": str, "response": str, "citations_map": dict, "logs": list, "cached": bool}]` | None | [`main.py:1041-1056`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L1041-L1056) |

---

## 4. Classes, Functions, and Call Graphs

### 4.1 Modules and Responsibilities

#### `main.py`
- `QueryRequest` ([`main.py:301-307`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L301-L307)): Pydantic schema for user question, history, target document IDs, and cache flags.
- `QueryResponse` ([`main.py:309-316`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L309-L316)): Pydantic response schema with response text, cache flag, logs, citations, and pending response ID.
- `ClearCacheRequest` ([`main.py:317-319`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L317-L319)): Schema for cache clearance by optional document ID.
- `CacheConfirmRequest` ([`main.py:320-322`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L320-L322)): Schema for confirming a pending response ID.
- `api_key_auth(request, call_next)` ([`main.py:276-292`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L276-L292)): Middleware verifying optional pre-shared `X-API-Key`.
- `upload_file(...)` ([`main.py:791-955`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L791-L955)): Ingests uploaded PDF, triggers chunking, embedding, and Qdrant upsertion.
- `ask_endpoint(...)` ([`main.py:356-566`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L356-L566)): Synchronous endpoint executing cache check and LangGraph agent workflow.
- `chat_stream_endpoint(...)` ([`main.py:568-750`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L568-L750)): Asynchronous SSE endpoint streaming thoughts and answers.
- `confirm_cache(...)` ([`main.py:333-354`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L333-L354)): Commits pending in-memory response to Qdrant semantic cache.
- `replace_citation(...)` ([`main.py:453-463`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L453-L463)): Regex transformer replacing raw citation tokens with HTML citation spans.

#### `core/chunker.py`
- `ChunkMetadata` ([`core/chunker.py:108-142`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L108-L142)): Dataclass storing chunk document attributes, page numbers, coordinates, and section types.
- `DocumentChunk` ([`core/chunker.py:145-156`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L145-L156)): Dataclass encapsulating chunk text, search-optimized `embed_text`, and `ChunkMetadata`.
- `pdf_has_scanned_pages(pdf_path, sample_pages=5)` ([`core/chunker.py:175-226`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L175-L226)): Scans initial PDF pages for image area and text density to reject scanned PDFs.
- `clean_header_footer(text)` ([`core/chunker.py:228-247`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L228-L247)): Strips running headers, footers, and page numbers via regular expressions.
- `split_labeled_propositions(text, target_size=1000, overlap=200)` ([`core/chunker.py:322-463`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L322-L463)): Chunks narrative audit text along paragraph, sentence, and clause boundaries.
- `serialize_table_rows(table_data, table_meta)` ([`core/chunker.py:465-639`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L465-L639)): Serializes raw extracted table matrices into markdown tables with preserved headers and key-value summaries.
- `table_to_row_chunks(...)` ([`core/chunker.py:641-838`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L641-L838)): Decomposes serialized tables into row-level `DocumentChunk` instances with group IDs.
- `extract_key_figures_chunk(...)` ([`core/chunker.py:840-971`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L840-L971)): Generates an executive summary chunk of key audit figures (UDIN, firm name, opinion).
- `chunk_pdf(pdf_path, ...)` ([`core/chunker.py:973-1250`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L973-L1250)): Orchestrates per-page extraction of tables, text, and metadata for a PDF.
- `chunk_document(file_path, file_type="pdf")` ([`core/chunker.py:1260-1300`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L1260-L1300)): Primary entry point; verifies scanned state and delegates to `chunk_pdf`.

#### `core/table_extractor.py`
- `ExtractedTable` ([`core/table_extractor.py:15-23`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/table_extractor.py#L15-L23)): Dataclass storing bounding box, 2D cell text grid, confidence score, and extraction engine.
- `_score_table(cells_2d)` ([`core/table_extractor.py:26-48`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/table_extractor.py#L26-L48)): Heuristically scores table candidates based on row count and modal column consistency.
- `_extract_pymupdf_tables(fitz_page, page_num)` ([`core/table_extractor.py:69-92`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/table_extractor.py#L69-L92)): Extracts tables using PyMuPDF's `find_tables()`.
- `_extract_pdfplumber_tables(plumber_page, page_num)` ([`core/table_extractor.py:94-120`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/table_extractor.py#L94-L120)): Extracts tables using pdfplumber's line/rect analysis.
- `_extract_fallback_y_cluster(fitz_page, bbox, page_num)` ([`core/table_extractor.py:154-233`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/table_extractor.py#L154-L233)): Fallback row detection clustering word tokens by Y-coordinates and detecting column gaps.
- `extract_tables(fitz_page, plumber_page, page_num, profile=None)` ([`core/table_extractor.py:235-315`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/table_extractor.py#L235-L315)): Merges PyMuPDF and pdfplumber extractions, selects highest confidence, and triggers Y-cluster fallback for borderless tables.

#### `core/page_classifier.py`
- `PageProfile` ([`core/page_classifier.py:14-21`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/page_classifier.py#L14-L21)): Dataclass storing page metrics (`page_num`, `table_density`, `column_count`, `avg_font_size`, `has_table_candidate`).
- `classify_page(fitz_page, plumber_page, page_num)` ([`core/page_classifier.py:23-91`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/page_classifier.py#L23-L91)): Computes font metrics and table density before extraction.

#### `core/search.py`
- `_qdrant_call(fn, *args, ...)` ([`core/search.py:22-44`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L22-L44)): Retries Qdrant API calls with exponential backoff on transient network and DNS errors.
- `ensure_payload_indexes(client, collection_name)` ([`core/search.py:46-85`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L46-L85)): Ensures text and keyword indices exist on `text`, `source_file`, `doc_id`, `group_id`, and `is_table`.
- `get_embedding_model()` ([`core/search.py:92-106`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L92-L106)): Thread-safe singleton lazy loader for `HuggingFaceEmbeddings(BAAI/bge-small-en-v1.5)`.
- `build_qdrant_filter(document_filter)` ([`core/search.py:115-155`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L115-L155)): Builds Qdrant `Filter` supporting single document IDs or lists of IDs.
- `vector_search(query, limit=5, document_filter=None)` ([`core/search.py:157-230`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L157-L230)): Embeds query with BGE prefix and queries Qdrant dense vector index using cosine distance.
- `keyword_search(query, limit=5, document_filter=None)` ([`core/search.py:232-349`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L232-L349)): Performs word-tokenized full-text match in Qdrant with entity and phrase boost scoring.
- `expand_query_abbreviations(query)` ([`core/search.py:351-360`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L351-L360)): Expands abbreviations (e.g. `CA`/`CAs` to "Chartered Accountants, statutory auditors...").
- `hybrid_search(query, limit=3, k=60, document_filter=None)` ([`core/search.py:363-422`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L363-L422)): Merges vector and keyword search results using Reciprocal Rank Fusion (RRF) with dynamic weighting ($w_{key}=3.0$ for capitalized/short queries).
- `fetch_siblings_by_group_id(point_ids, client=None)` ([`core/search.py:424-467`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L424-L467)): Expands top chunk hits by retrieving adjacent chunks that share the same `group_id`.

#### `core/rerank.py`
- `ONNXCrossEncoder` ([`core/rerank.py:21-55`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/rerank.py#L21-L55)): Optimum/ONNX Runtime wrapper running Int8 quantized `bge-reranker-base` on CPU.
- `get_reranker_model()` ([`core/rerank.py:57-79`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/rerank.py#L57-L79)): Thread-safe singleton loader; falls back to PyTorch `CrossEncoder` if ONNX model is missing.
- `rerank_candidates(query, candidates, top_n=8)` ([`core/rerank.py:86-180`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/rerank.py#L86-L180)): Scores query-chunk pairs with 1800-character sliding windows and returns sorted top candidates.

#### `core/synthesizer.py`
- `_append_timestamp(text)` ([`core/synthesizer.py:25-30`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/synthesizer.py#L25-L30)): Appends Indian Standard Time (IST) timestamp footer to generated text.
- `synthesize_answer(query, retrieved_chunks, doc_catalog=None)` ([`core/synthesizer.py:31-255`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/synthesizer.py#L31-L255)): Formats context block with document citations and calls Groq (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`) or falls back to Google Gemini (`gemini-2.5-flash`, `gemini-2.0-flash`).

#### `core/agent_graph.py`
- `AgentState` ([`core/agent_graph.py:34-58`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L34-L58)): TypedDict defining state across LangGraph nodes (`question`, `target_doc_ids`, `sub_tasks`, `retrieved_chunks`, `response`, `logs`).
- `get_document_catalog()` ([`core/agent_graph.py:71-111`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L71-L111)): Fetches document metadata from Qdrant with a 5-minute in-memory cache.
- `_get_retrieval_limits(question)` ([`core/agent_graph.py:113-132`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L113-L132)): Dynamically scales fetch and rerank limits based on query complexity keywords.
- `rewrite_query(question, history, doc_catalog)` ([`core/agent_graph.py:134-224`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L134-L224)): Uses Groq/Gemini to resolve conversational pronouns and implicit references into a standalone query.
- `supervisor_node(state)` ([`core/agent_graph.py:226-276`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L226-L276)): Resolves document catalog, rewrites query, and assigns document scoping.
- `planner_node(state)` ([`core/agent_graph.py:278-439`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L278-L439)): Decomposes multi-document or multi-part questions into isolated sub-tasks.
- `fetch_subtask_candidates(task, state, fetch_k, rerank_k)` ([`core/agent_graph.py:441-524`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L441-L524)): Executes hybrid search, sliding-window reranking, and sibling expansion for a single sub-task.
- `rag_agent_node(state)` ([`core/agent_graph.py:526-681`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L526-L681)): Executes sub-tasks in parallel via `ThreadPoolExecutor(max_workers=4)` and merges candidates.
- `synthesizer_node(state)` ([`core/agent_graph.py:683-724`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L683-L724)): Passes final chunks to `synthesize_answer()` and formats citations.
- `build_agent_graph()` ([`core/agent_graph.py:726-756`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L726-L756)): Compiles LangGraph `StateGraph` connecting `supervisor -> planner -> rag_agent -> synthesizer`.

#### `core/semantic_cache.py`
- `init_cache_collection()` ([`core/semantic_cache.py:50-80`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/semantic_cache.py#L50-L80)): Creates Qdrant collection `search_cache` (384 dims, Cosine) and creates index on `document_filter`.
- `check_cache(embeddings, query_text, threshold=0.92, document_filter=None)` ([`core/semantic_cache.py:81-111`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/semantic_cache.py#L81-L111)): Queries cache for semantically identical questions ($\text{score} \ge 0.92$).
- `save_to_cache(embeddings, query_text, response_text, ...)` ([`core/semantic_cache.py:113-186`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/semantic_cache.py#L113-L186)): Validates confidence guardrails and saves query-response embeddings into `search_cache`.
- `delete_cache_entry(embeddings, query_text, document_filter=None)` ([`core/semantic_cache.py:188-216`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/semantic_cache.py#L188-L216)): Purges cached entries matching a regenerated query.
- `clear_cache(document_filter=None)` ([`core/semantic_cache.py:218-246`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/semantic_cache.py#L218-L246)): Deletes points from `search_cache` globally or for a specific document.

---

### 4.2 Detailed Call Graphs

#### A. Document Upload Path Call Graph
```
POST /upload (main.py:791)
  │
  ├──► chunk_document() (core/chunker.py:1260)
  │      ├──► pdf_has_scanned_pages() (core/chunker.py:175)
  │      │      └──► fitz.open() & page.get_images()
  │      │
  │      └──► chunk_pdf() (core/chunker.py:973)
  │             ├──► classify_page() (core/page_classifier.py:23)
  │             │      └──► fitz_page.find_tables() & get_text("dict")
  │             │
  │             ├──► extract_tables() (core/table_extractor.py:235)
  │             │      ├──► _extract_pymupdf_tables() (core/table_extractor.py:69)
  │             │      ├──► _extract_pdfplumber_tables() (core/table_extractor.py:94)
  │             │      ├──► _score_table() (core/table_extractor.py:26)
  │             │      └──► _extract_fallback_y_cluster() (core/table_extractor.py:154)
  │             │
  │             ├──► table_to_row_chunks() (core/chunker.py:641)
  │             │      └──► serialize_table_rows() (core/chunker.py:465)
  │             │
  │             ├──► clean_header_footer() (core/chunker.py:228)
  │             ├──► split_labeled_propositions() (core/chunker.py:322)
  │             └──► extract_key_figures_chunk() (core/chunker.py:840)
  │
  ├──► get_embedding_model().embed_documents() (main.py:910 -> core/search.py:92)
  ├──► qdrant_client.upsert("audit_documents") (main.py:917)
  ├──► ensure_payload_indexes() (main.py:944 -> core/search.py:46)
  └──► invalidate_catalog_cache() (main.py:946 -> core/agent_graph.py:65)
```

#### B. Question Answering Path Call Graph
```
POST /api/chat/stream (main.py:568) OR POST /ask (main.py:356)
  │
  ├──► check_cache() (core/semantic_cache.py:81)
  │      ├──► embeddings.embed_query() (core/search.py:92)
  │      └──► qdrant_client.query_points("search_cache")
  │
  └──► (On Cache Miss) agent_app.invoke() / astream() (core/agent_graph.py:756)
         │
         ├──► supervisor_node() (core/agent_graph.py:226)
         │      ├──► get_document_catalog() (core/agent_graph.py:71)
         │      └──► rewrite_query() (core/agent_graph.py:134)
         │             └──► Groq / Gemini API client
         │
         ├──► planner_node() (core/agent_graph.py:278)
         │      └──► Multi-document comparison & compound question decomposition
         │
         ├──► rag_agent_node() (core/agent_graph.py:526)
         │      └──► ThreadPoolExecutor(max_workers=4).submit(fetch_subtask_candidates) (core/agent_graph.py:441)
         │             │
         │             ├──► hybrid_search() (core/search.py:363)
         │             │      ├──► expand_query_abbreviations() (core/search.py:351)
         │             │      ├──► vector_search() (core/search.py:157)
         │             │      ├──► keyword_search() (core/search.py:232)
         │             │      └──► Reciprocal Rank Fusion (RRF) merge
         │             │
         │             ├──► rerank_candidates() (core/rerank.py:86)
         │             │      └──► ONNXCrossEncoder.predict() (core/rerank.py:43)
         │             │
         │             └──► fetch_siblings_by_group_id() (core/search.py:424)
         │                    └──► qdrant_client.scroll(group_id)
         │
         └──► synthesizer_node() (core/agent_graph.py:683)
                └──► synthesize_answer() (core/synthesizer.py:31)
                       ├──► Groq API completion (openai/gpt-oss-120b) (core/synthesizer.py:186)
                       └──► Gemini API generate_content (gemini-2.5-flash) (core/synthesizer.py:228)
```

#### C. Cache Confirmation Path Call Graph
```
POST /cache/confirm (main.py:333)
  │
  ├──► pending_responses.pop(response_id) (main.py:339)
  │
  └──► save_to_cache() (core/semantic_cache.py:113)
         ├──► Guardrail 1: Check fallback/error phrases (core/semantic_cache.py:122-132)
         ├──► Guardrail 2: Check top_score < -4.0 (core/semantic_cache.py:135-137)
         ├──► Guardrail 3: Check table fallback cell ratio > 35% (core/semantic_cache.py:139-163)
         ├──► embeddings.embed_query() (core/semantic_cache.py:165)
         └──► qdrant_client.upsert("search_cache") (core/semantic_cache.py:169-182)
```

---

## 5. Exact Execution Steps: Ingestion and Question Answering

### 5.1 Upload and Ingestion Execution Sequence

1. **HTTP Receive & Disk Buffer**: Client initiates `POST /upload`. FastAPI streams multipart bytes into a temporary file in `temp/` ([`main.py:797-817`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L797-L817)).
2. **Scanned PDF Verification**: `chunk_document()` invokes `pdf_has_scanned_pages()`. If page sampling detects $>85\%$ image area and $<100$ characters, ingestion raises a fatal `ValueError` ([`core/chunker.py:175-226, 1269-1273`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L175-L226)).
3. **Dual PDF Engine Initialization**: PyMuPDF (`fitz.open()`) and `pdfplumber.open()` concurrently open the verified file ([`core/chunker.py:981-987`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L981-L987)).
4. **Metadata Header Extraction**: Ingestion inspects page 1 for corporate metadata (`entity_name`, `fiscal_year`, `report_type`) ([`core/chunker.py:996-1025`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L996-L1025)).
5. **Per-Page Layout Profiling**: `classify_page()` calculates `table_density`, `avg_font_size`, and gutter columns for each page ([`core/page_classifier.py:23-91`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/page_classifier.py#L23-L91)).
6. **Table Detection & Fallback Scoring**:
   - `extract_tables()` runs PyMuPDF `find_tables()` and pdfplumber `find_tables()` ([`core/table_extractor.py:235-255`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/table_extractor.py#L235-L255)).
   - Evaluates row count and column consistency via `_score_table()`.
   - If candidate table has $\le 1$ row (borderless financial table), invokes `_extract_fallback_y_cluster()` to detect row breaks via vertical text line gaps ([`core/table_extractor.py:288-305`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/table_extractor.py#L288-L305)).
7. **Table Chunk Serialization**:
   - Extracted matrices pass through `table_to_row_chunks()` and `serialize_table_rows()` ([`core/chunker.py:465-838`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L465-L838)).
   - Multi-firm columns (e.g. joint auditors) are preserved without row folding.
   - Headers are carried across page boundaries for continued tables.
   - Chunks receive row-level coordinates (`bbox`) and a shared parent `group_id`.
8. **Prose Extraction & Filtering**:
   - Non-table page text is stripped of running headers and footers (`clean_header_footer()`).
   - Split into proposition chunks (`split_labeled_propositions()`, target 1000 chars, overlap 200 chars) ([`core/chunker.py:322-463`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L322-L463)).
9. **Key Figures Summary Synthesis**: `extract_key_figures_chunk()` scans text for UDIN strings, firm numbers, and opinion paragraphs to generate an executive document summary chunk ([`core/chunker.py:840-971`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L840-L971)).
10. **Vector Embedding**: Dense 384-dimensional normalized vectors are generated in batches using `BAAI/bge-small-en-v1.5` on CPU ([`main.py:906-914`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L906-L914)).
11. **Qdrant Storage & Index Verification**:
    - Chunks are upserted into collection `"audit_documents"` ([`main.py:917-943`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L917-L943)).
    - `ensure_payload_indexes()` validates payload indices on `text`, `source_file`, `doc_id`, `group_id`, and `is_table` ([`core/search.py:46-85`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L46-L85)).
12. **Cache Invalidation & Cleanup**: `invalidate_catalog_cache()` marks document metadata cache dirty ([`core/agent_graph.py:65-69`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L65-L69)), and temporary PDF files on disk are removed ([`main.py:950-955`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L950-L955)).

---

### 5.2 Question Answering Execution Sequence

1. **Query Entry**: Client issues `POST /api/chat/stream` or `POST /ask` with `QueryRequest` ([`main.py:356, 568`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L356)).
2. **Semantic Cache Lookup**:
   - Unless `skip_cache` is `True`, `check_cache()` embeds the question with BGE prefix and queries `search_cache` ([`core/semantic_cache.py:81-111`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/semantic_cache.py#L81-L111)).
   - If a point matches with cosine similarity $\ge 0.92$, the cached response returns immediately with `cached: True` (and SSE event `'cached'`).
   - If `regenerate` is `True`, `delete_cache_entry()` removes any existing cached vector for that query before continuing ([`core/semantic_cache.py:188-216`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/semantic_cache.py#L188-L216)).
3. **Supervisor Node (Routing & Scoping)**:
   - Queries `get_document_catalog()` ([`core/agent_graph.py:71-111`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L71-L111)).
   - If conversation history contains pronouns or implicit references, `rewrite_query()` calls Groq/Gemini to resolve them ([`core/agent_graph.py:134-224`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L134-L224)).
   - Identifies target documents from user selection (`selected_doc_ids`) or auto-detected keyword matches.
4. **Planner Node (Task Decomposition)**:
   - Analyzes query for multi-document comparisons or multi-part compound queries ([`core/agent_graph.py:278-439`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L278-L439)).
   - Decomposes query into one or more sub-tasks: `[{"task_id": int, "sub_query": str, "target_doc_ids": list}]`.
5. **RAG Agent Node (Parallel Retrieval & Reranking)**:
   - Computes dynamic limits via `_get_retrieval_limits(question)` ([`core/agent_graph.py:113-132`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L113-L132)).
   - Concurrently executes `fetch_subtask_candidates()` across sub-tasks using `ThreadPoolExecutor(max_workers=4)` ([`core/agent_graph.py:530-580`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L530-L580)).
   - **Per Sub-task Execution**:
     a. **Hybrid Retrieval**: `hybrid_search()` runs dense `vector_search()` and tokenized `keyword_search()` with phrase bonuses, merging candidate lists via Reciprocal Rank Fusion ($k=60$) ([`core/search.py:363-422`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L363-L422)).  
     b. **Cross-Encoder Reranking**: `rerank_candidates()` evaluates candidates through `bge-reranker-base-onnx-int8` using 1800-character sliding windows ([`core/rerank.py:86-180`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/rerank.py#L86-L180)).  
     c. **Hierarchical Sibling Expansion**: `fetch_siblings_by_group_id()` retrieves sibling chunks sharing the same `group_id` for table rows or multi-part paragraphs ([`core/search.py:424-467`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L424-L467)).  
   - Deduplicates chunks across sub-tasks. If multiple sub-tasks executed, runs a global reranking pass ([`core/agent_graph.py:590-675`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L590-L675)).
6. **Synthesizer Node (Grounded Generation)**:
   - Formats retrieved chunks into context headers containing `[Doc | Entity | FY | Page | Chunk ID]` ([`core/synthesizer.py:45-57`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/synthesizer.py#L45-L57)).
   - Invokes remote Groq API with zero temperature (`openai/gpt-oss-120b`, fallback `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`) ([`core/synthesizer.py:186-206`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/synthesizer.py#L186-L206)).
   - If Groq encounters network errors or rate limits, falls back to Google Gemini (`gemini-2.5-flash`, fallback `gemini-2.0-flash`) ([`core/synthesizer.py:228-255`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/synthesizer.py#L228-L255)).
   - Appends IST timestamp footer (`_append_timestamp()`).
7. **Citation Parsing & Staging**:
   - `replace_citation()` in `main.py` replaces citation tokens with client-facing HTML spans containing bounding boxes ([`main.py:453-463`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L453-L463)).
   - Generates UUID `response_id` and saves the result in `pending_responses` awaiting user confirmation ([`main.py:530-536, 694-700`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L530-L536)).
   - Transmits complete answer and citation payload to client via SSE (`done` event) or JSON response.

---

## 6. Storage Architecture & Schemas

### 6.1 Qdrant Vector Collections

#### 1. `"audit_documents"` Collection
- **Vector Dimension**: 384 dimensions (matches `BAAI/bge-small-en-v1.5`).
- **Distance Metric**: `Cosine` ([`main.py:1011`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L1011)).
- **Configured Payload Indices** ([`main.py:1015-1030`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L1015-L1030), [`core/search.py:46-85`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L46-L85)):
  - `text`: Text index (`TokenizerType.WORD`, `lowercase=True`, `min_token_len=2`, `max_token_len=20`).
  - `source_file`: Keyword index.
  - `doc_id`: Keyword index.
  - `group_id`: Keyword index.
  - `is_table`: Keyword index.
- **Payload Schema Fields Per Point**:
  - `doc_id` (`str`): Unique identifier for uploaded file or sanitized base name.
  - `doc_name` (`str`): Human-readable document name.
  - `source_file` (`str`): Original uploaded filename.
  - `entity_name` (`str`): Legal entity name extracted from report title block.
  - `fiscal_year` (`str`): Target financial reporting year (e.g. `2024-25`).
  - `report_type` (`str`): Classification label (e.g. `Independent Auditor's Report`).
  - `page` (`int`): 1-indexed PDF page number where content resides.
  - `page_count` (`int`): Total page count of source document.
  - `chunk_id` (`str`): UUID string uniquely identifying the chunk.
  - `group_id` (`str`): UUID string linking sibling rows from the same table or split proposition.
  - `section_type` (`str`): Structural label (`table_row`, `table_summary`, `key_figures`, `prose`).
  - `section_name` (`str`): Heading or subsection title under which chunk was found.
  - `is_table` (`bool`): Boolean flag distinguishing tabular structured rows from narrative text.
  - `table_id` (`str` / `int`): Table sequence index on source page.
  - `table_subject` (`str`): Header entity or subject classification of the table.
  - `text` (`str`): Verbatim or markdown-serialized chunk representation displayed to LLM and users.
  - `embed_text` (`str`): Context-prefixed text passed to embedding model and reranker.
  - `bbox` (`List[float]`): Bounding box coordinates `[x0, top, x1, bottom]` on source PDF page.
  - `upload_timestamp` (`str`): ISO 8601 string recorded at ingestion.

#### 2. `"search_cache"` Collection
- **Vector Dimension**: 384 dimensions (`Cosine` distance) ([`core/semantic_cache.py:61-64`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/semantic_cache.py#L61-L64)).
- **Configured Payload Indices**: `document_filter` (Keyword index) ([`core/semantic_cache.py:71-76`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/semantic_cache.py#L71-L76)).
- **Payload Schema Fields Per Point**:
  - `query` (`str`): User search question string.
  - `response` (`str`): Grounded synthesized response text with citation markup.
  - `document_filter` (`Optional[str]`): Scoped document ID or `None` if query was cross-document.

### 6.2 Filesystem Storage

- **Local Model Artifacts**:
  - `models/bge-reranker-base-onnx-int8/model_quantized.onnx`: Int8 ONNX quantized CrossEncoder model weights (~140 MB) ([`core/rerank.py:39`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/rerank.py#L39)).
  - `models/bge-reranker-base-onnx-int8/tokenizer.json`, `config.json`, `special_tokens_map.json`: HuggingFace tokenizer definitions.
- **Temporary Upload Buffer**:
  - `temp/` (or current directory): Temporary PDF files buffered during upload before deletion in `main.py` finally block ([`main.py:808, 951`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L808)).
- **Reference & Sample PDF Repository**:
  - `data/` and `sample_docs/`: Retains test PDFs (e.g. `RagTest-Independent-Auditors-Report1.pdf`) served via `/pdf/{filename}` for visual inspection.
- **Application Execution Logs**:
  - `logs/auditmind.log`: Append-only execution log.

### 6.3 In-Memory Volatile Structures

- `chat_history_store: List[Dict[str, Any]]` ([`main.py:294`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L294)): In-memory list storing chat turns (`id`, `question`, `response`, `citations_map`, `logs`, `cached`) served by `GET /history`. Reset upon process restart or `DELETE /documents`.
- `pending_responses: Dict[str, Dict[str, Any]]` ([`main.py:299`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L299)): In-memory dictionary holding non-cached query responses awaiting user confirmation. Keyed by UUID `response_id`.
- `_catalog_cache: Optional[List[Dict[str, Any]]]` and `_catalog_cache_time: float` ([`core/agent_graph.py:60-61`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L60-L61)): In-memory cache holding Qdrant document catalog for 300 seconds (`CATALOG_CACHE_TTL = 300`).
- `_embeddings_instance` ([`core/search.py:89`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/search.py#L89)): Singleton instance of `HuggingFaceEmbeddings`.
- `_reranker_instance` ([`core/rerank.py:18`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/rerank.py#L18)): Singleton instance of `ONNXCrossEncoder` or fallback PyTorch `CrossEncoder`.
- `pdfDocCache: Map<string, object>` ([`static/js/app.js:295`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/app.js#L295)): Client-side browser in-memory map storing parsed PDF.js document objects.

---

## 7. Runtime Dependencies & Environment Specification

### 7.1 Runtime Environments
- **Python Version**: `3.11` (specified in [`Dockerfile:2`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/Dockerfile#L2): `FROM python:3.11-slim`).
- **Server Deployment**:
  - Procfile: `web: uvicorn main:app --host 0.0.0.0 --port 7860` ([`Procfile:1`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/Procfile#L1)).
  - Local Server: `uvicorn main:app --host 127.0.0.1 --port 8000` ([`main.py:1060`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L1060)).

### 7.2 Pinned Dependencies ([`requirements.txt`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/requirements.txt))

```text
# Web Framework & Server
fastapi==0.121.1
uvicorn==0.38.0
gunicorn==23.0.0
starlette==0.49.3
python-multipart==0.0.9

# Data Validation & Environment
pydantic==2.11.7
pydantic-settings==2.12.0
python-dotenv==1.0.1

# LLM & Agent Orchestration
google-genai==1.64.0
groq==1.7.0
langchain==1.2.10
langchain-core==1.4.9
langchain-huggingface==1.2.2
langchain-community==0.3.31
langgraph==1.0.9
langgraph-checkpoint==4.0.0

# Embedding & Reranking (Local CPU)
torch==2.13.0
sentence-transformers==5.4.1
huggingface-hub==0.35.0
tokenizers==0.22.0
transformers==4.56.1
safetensors==0.6.2
onnxruntime==1.27.0
optimum[onnxruntime]==2.1.0
onnx==1.22.0

# Vector Store
qdrant-client==1.18.0

# Document Parsing
pypdf==6.14.2
PyMuPDF==1.27.2.3
pdfplumber==0.11.0
tiktoken==0.13.0

# MCP Protocol
mcp==1.21.0

# Networking & HTTP
httpx==0.28.1
requests==2.34.2

# Utilities
numpy==2.2.6
tqdm==4.67.1
```

### 7.3 System Packages & Hardware Requirements
- **System Binaries**: Docker configuration installs `build-essential` and `curl` via `apt-get` ([`Dockerfile:5-8`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/Dockerfile#L5-L8)).
- **Hardware Requirements**:
  - **CPU**: Minimum 2 cores (recommended 4 cores for ONNX `intra_op_num_threads = 4`).
  - **RAM**: Minimum 4 GB; recommended 8 GB to support PyMuPDF and pdfplumber parsing on complex financial annual reports (300+ pages) without out-of-memory errors.
  - **Disk Footprint**: ~1.5 GB for base Python environment and libraries + ~140 MB for ONNX quantized model weights + ~130 MB for BGE-small embeddings.

---

## 8. Measured Results & Benchmark Data in Repository

| Benchmark / Metric | Recorded Value | Source File & Location | Context / Measurement Conditions |
| :--- | :--- | :--- | :--- |
| **ONNX Int8 Reranker Latency** | **`17.526 s`** | [`diagnostic_output.txt:47`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/diagnostic_output.txt#L47) | `[STAGE 4] Cross-Encoder Reranking (30 candidates, 30 segments): 17.526 s` on CPU (`intra_op_num_threads=2`). |
| **Gemini Free-Tier Rate Limit Retry Delay** | **`2.97 s` to `52.60 s`** | [`logs/auditmind.log:75, 272, 289, 593, 607, 623, 638`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/logs/auditmind.log#L75) | Google RPC `429 RESOURCE_EXHAUSTED` errors logged when exceeding 20 requests/day free tier on `gemini-2.5-flash`. |
| **Hybrid Retrieval RRF Score Range** | **`0.0111` to `0.0164`** | [`diagnostic_output.txt:15-44`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/diagnostic_output.txt#L15-L44) | Top-30 Reciprocal Rank Fusion scores for query *"what is the company name"*. |
| **Cross-Encoder Logit Score Range** | **`-3.7560` to `+0.1174`** | [`diagnose_output.txt:26-50`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/diagnose_output.txt#L26-L50) | Logit relevance scores produced by `bge-reranker-base-onnx-int8` across candidate segments. |
| **Total Test Document Chunks Generated** | **`712 chunks`** | `index_output.txt` / Ingestion verification | Generated from 8-page sample document `RagTest-Independent-Auditors-Report1.pdf`. |
| **Historical Optimization Reduction** | **`77s – 138s` down to `~8s – 12s`** | Git commit history (`66ebefb`) & `README.md` | Total query latency reduction achieved by replacing unquantized PyTorch reranker with ONNX Int8 model and eliminating redundant multi-hop query rewrites. |

---

## 9. Known Limitations Visible in Code

1. **No Scanned PDF Support**: Ingestion immediately halts and raises a fatal `ValueError` if a PDF lacks a selectable text layer (`core/chunker.py:1269-1273`).
2. **Single-Tenant Shared Auth**: The `api_key_auth` middleware checks a single static environment variable (`API_KEY`); it lacks multi-tenancy, per-user authentication, or role-based access control (`main.py:276-292`).
3. **Volatile In-Memory Review Queue**: `pending_responses` is stored in an ephemeral Python dictionary in process memory; any unconfirmed answers are permanently lost if the server process restarts (`main.py:299`).
4. **Hardcoded Query Expansion Rules**: Abbreviations are expanded using hardcoded regular expressions in `expand_query_abbreviations()` that only recognize `CA` and `CAs` (`core/search.py:351-360`).
5. **No PII / Privacy Masking**: Corporate filings and auditor data are transmitted unmasked to external cloud APIs (Groq and Google Gemini) (`core/synthesizer.py:170-255`).
6. **CPU Reranking Latency**: Cross-encoder reranking on 30 candidate segments takes ~17.5 seconds on dual-core CPU environments (`diagnostic_output.txt:47`).
7. **Gemini Free-Tier Exhaustion**: Relying on free-tier Gemini API keys triggers `429 RESOURCE_EXHAUSTED` errors after 20 queries/day (`logs/auditmind.log:75`).
8. **Fixed PDF.js Bounding Box Viewport Assumptions**: Bounding box rendering in `static/js/app.js:521-536` assumes standard 72 DPI PDF coordinates without adjusting for non-standard page rotations.

