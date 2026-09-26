# AuditMind: End-to-End Architecture & Query Lifecycle Walkthrough

This document outlines the complete lifecycle of a document and query within **AuditMind**—from initial document upload, layout-aware chunking, and vector indexing, to agentic query planning, hybrid retrieval, cross-encoder reranking, grounded LLM synthesis, and interactive PDF bounding-box visualization.

---

## 1. High-Level Pipeline Architecture

```mermaid
flowchart TD
    subgraph INGESTION["1. Ingestion & Indexing"]
        A[User Uploads PDF/TXT] --> B[Selective OCR Preprocessor]
        B --> C[Layout-Aware Chunker]
        C --> D[BGE-small Embedding Model]
        D --> E[(Qdrant Cloud Vector Store)]
    end

    subgraph QUERY["2. Query & Agent Workflow"]
        F[User Submits Audit Query] --> G{Semantic Cache Check}
        G -- "Hit (>= 0.92)" --> H[Instant Cached Response]
        G -- "Miss" --> I[LangGraph Supervisor Node]
        I --> J[Planner Node]
        J --> K[Parallel Hybrid Retrieval]
    end

    subgraph RETRIEVAL["3. Search & Rerank"]
        K --> L1[Dense Vector Search]
        K --> L2[Lexical BM25 Keyword Search]
        L1 & L2 --> M[Reciprocal Rank Fusion - RRF]
        M --> N[ONNX Cross-Encoder Reranker]
    end

    subgraph SYNTHESIS["4. Synthesis & Grounding"]
        N --> O[Grounded Context Assembler]
        O --> P[Groq / Gemini LLM Generation]
        P --> Q[Citation Resolver & Bounding Box Mapper]
        Q --> R[Interactive UI & PDF.js Lightbox View]
    end
```

---

## 2. Complete Summary of System Phases

* **Phase 1: Document Upload & Ingestion**
  * File selection & drag-and-drop (`.pdf`, `.txt`, `.text`)
  * Client-side validation (file type, duplicate detection, 50MB file size check)
  * Multipart form upload dispatch (`POST /upload`)
  * Local storage & workspace persistence (`temp/` and `data/` directories)
  * File format routing (PDF vs. Plaintext)

* **Phase 2: PDF Inspection & Selective OCR Preprocessing**
  * Scanned and low-text page detection (`pdfplumber` / `pypdf` character threshold check)
  * Selective optical character recognition (`ocrmypdf` with `skip_text=True`)
  * Searchable text layer injection into image pages
  * Graceful fallback to original PDF on OCR failure or complete digital text

* **Phase 3: Layout-Aware Parsing & Chunking**
  * High-level metadata extraction (Entity Name, Fiscal Year, Report Type, Page Count, Timestamp)
  * Table extraction and coordinate detection (`find_tables`)
  * Non-table text isolation and line grouping
  * Dynamic baseline font size calculation
  * Header and section boundary identification (regex patterns and font heuristics)
  * Natural language table row serialization (`table_to_row_chunks`)
  * Table-to-Markdown summary conversion
  * Enumerated clause and paragraph detection (e.g., Para 2 vs. Para 3)
  * Labeled proposition splitting (in-text sub-clause prefixing)
  * Recursive character splitting with sliding overlap
  * Bounding box aggregation and coordinate mapping (`bbox`)
  * Document and page metadata header injection per chunk
  * Post-ingestion chunk quality verification

* **Phase 4: Vector Embedding & Database Indexing**
  * Cleanup of previous document chunks from Qdrant
  * Semantic cache invalidation for updated document IDs
  * Dense vector embedding generation (`BAAI/bge-small-en-v1.5`)
  * Qdrant point struct construction (UUID, 384-dimensional vector, payload)
  * Qdrant collection initialization (`audit_documents` with Cosine distance)
  * Full-text payload index creation (`text` field tokenization)
  * Keyword payload index creation (`doc_id`, `source_file`, `entity_name`, `fiscal_year`)
  * Batch vector upsert into Qdrant Cloud
  * In-memory workspace catalog cache invalidation

* **Phase 5: Query Submission & Pre-Flight Verification**
  * User query input and document target selection (All Documents or individual document checkboxes)
  * Streaming connection initiation (SSE stream `/api/chat/stream` or `/ask` fallback)
  * Semantic cache lookup in Qdrant (`search_cache` collection at threshold $\ge 0.92$)
  * Cache-hit short-circuit response delivery
  * Real-time audit workflow stepper event emission to frontend

* **Phase 6: Supervisor & Agent Query Planning**
  * Live workspace document catalog fetching
  * Pronoun and reference detection
  * Contextual query rewriting using chat history and catalog metadata via LLM
  * Automatic target document scope resolution (`resolve_auto_scope`)
  * Domain aliasing and statutory acronym expansion (CARO, IFCoFR, Rule 11, UDIN)
  * Footer instruction cleaning
  * Multi-document comparison detection
  * Multi-intent / multi-question decomposition into parallel sub-tasks

* **Phase 7: Parallel Hybrid Retrieval**
  * Parallel execution of sub-task searches (`ThreadPoolExecutor`)
  * Dynamic retrieval limit calculation (Summary vs. Multi-Hop vs. Default)
  * Filtered dense semantic vector search (BGE prefix query embeddings in Qdrant)
  * Filtered lexical/sparse keyword search with term-frequency scoring in Qdrant
  * Reciprocal Rank Fusion (RRF) candidate merging
  * Text normalization and whitespace deduplication
  * Structural candidate protection (Key Audit Matters and Auditor Signature blocks)

* **Phase 8: Cross-Encoder Reranking**
  * Query-passage pair construction (`[query, chunk_text]`)
  * Neural cross-encoder scoring (`BAAI/bge-reranker-base` via ONNX Int8 runtime or PyTorch)
  * Sub-task candidate reordering by relevance score
  * Top candidate stratification and deduplication across sub-tasks
  * Protected passage injection (ensuring critical compliance blocks are retained)

* **Phase 9: Grounded Answer Synthesis**
  * Source context block compilation with chunk IDs, page numbers, and fiscal year tags
  * Workspace catalog summary injection
  * System prompt construction enforcing grounding, calibrated depth, and financial reasoning
  * Primary LLM inference call via Groq Cloud API (`openai/gpt-oss-120b`)
  * Chain-of-thought `<think>` tag stripping
  * Fallback LLM inference (Groq `qwen` / Google Gemini `gemini-2.5-flash` with exponential backoff)

* **Phase 10: Citation Mapping & Post-Processing**
  * Chunk ID and source index lookup dictionary compilation
  * Citation tag regex extraction and sequential re-indexing (`[1]`, `[2]`, etc.)
  * Citation metadata dictionary generation (linking tag numbers to file, page, text, and bounding box)
  * Pending cache entry storage awaiting user confirmation
  * Conversation history updating

* **Phase 11: User Output Delivery & Grounded Visualization**
  * Real-time SSE progress step completion in UI stepper
  * Markdown rendering of answer text and comparative tables
  * Interactive citation badge injection
  * Copy answer and regenerate query controls
  * "Confirm Answer (Save to Cache)" action triggering cache persistence with guardrails
  * Interactive PDF.js visual canvas lightbox launch on citation click
  * Grounded visual bounding box highlight rendering over source document pages
  * Automatic viewport scrolling to source paragraphs inside the PDF

---

## 3. Step-by-Step Concrete Example Walkthrough

### Example Context
* **Uploaded Document:** `IndianOil_Auditor_Report_FY2024.pdf`
* **User Query:** `"What discrepancy was noticed during physical verification of inventory under CARO?"`

---

### Phase 1: Document Upload & Ingestion
1. **Frontend Action (`static/js/upload.js`):**
   * The user selects `IndianOil_Auditor_Report_FY2024.pdf` via drag-and-drop.
   * Client-side checks pass: file type is `.pdf`, size is under the 50 MB threshold.
   * Upload progress is displayed, and a `POST /upload` request is initiated.
2. **Backend Handling (`main.py`):**
   * The server streams file bytes to two directories:
     * `temp/IndianOil_Auditor_Report_FY2024.pdf` (used for preprocessing and parsing)
     * `data/IndianOil_Auditor_Report_FY2024.pdf` (used to serve pages to the frontend PDF viewer)

---

### Phase 2: PDF Inspection & Selective OCR Preprocessing (`core/ocr_preprocessor.py`)
1. **Page Inspection:**
   * `pdf_has_scanned_pages()` opens the document with `pdfplumber` and counts extracted characters per page.
   * **Result:** All 18 pages contain extractable digital text (> 30 characters per page).
   * OCR is skipped, avoiding unnecessary processing latency.

---

### Phase 3: Metadata Extraction & Layout-Aware Chunking (`core/chunker.py`)
1. **Metadata Discovery:**
   * `extract_document_metadata()` evaluates file content and names:
     ```json
     {
       "doc_id": "IndianOil_Auditor_Report_FY2024",
       "doc_name": "IndianOil_Auditor_Report_FY2024.pdf",
       "entity_name": "IndianOil Corporation Limited",
       "fiscal_year": "FY 2024",
       "report_type": "Auditor's Report",
       "page_count": 18,
       "upload_timestamp": "2026-09-09T16:20:00Z"
     }
     ```
2. **Layout-Aware Extraction:**
   * On **Page 4**, the chunker detects:
     * Section header: `"Annexure A to the Independent Auditor's Report - CARO 2020 Clause (ii)"`
     * Visual coordinates: `bbox = [72.0, 310.5, 540.0, 385.2]` (Points: `[x0, top, x1, bottom]`)
3. **Generated Chunk Data Structure:**
   ```python
   {
       "chunk_id": "c7d41f92-5b91-4e78-9e5c-09756182c103",
       "doc_id": "IndianOil_Auditor_Report_FY2024",
       "doc_name": "IndianOil_Auditor_Report_FY2024.pdf",
       "source_file": "IndianOil_Auditor_Report_FY2024.pdf",
       "entity_name": "IndianOil Corporation Limited",
       "fiscal_year": "FY 2024",
       "report_type": "Auditor's Report",
       "section": "Annexure A - CARO Clause (ii)",
       "page": 4,
       "bbox": [72.0, 310.5, 540.0, 385.2],
       "source_type": "prose",
       "embed_text": "Clause (ii)(a): The management has conducted physical verification of inventory at reasonable intervals. In our opinion, the coverage and procedure of such verification is appropriate. No discrepancies of 10% or more in aggregate for each class of inventory were noticed during such physical verification.",
       "text": "[Document: IndianOil_Auditor_Report_FY2024.pdf | Section: Annexure A - CARO Clause (ii) | Page: 4]\n\nClause (ii)(a): The management has conducted physical verification of inventory at reasonable intervals. In our opinion, the coverage and procedure of such verification is appropriate. No discrepancies of 10% or more in aggregate for each class of inventory were noticed during such physical verification."
   }
   ```

---

### Phase 4: Vector Embedding & Database Indexing (`main.py`, `core/search.py`)
1. **Dense Embedding:**
   * `embed_text` is encoded using `BAAI/bge-small-en-v1.5` on the CPU.
   * Produces a 384-dimensional normalized vector:
     `[0.0214, -0.0531, 0.0891, ..., 0.0112]`
2. **Qdrant Cloud Upsert:**
   * Any existing points for `IndianOil_Auditor_Report_FY2024` are deleted from collection `audit_documents`.
   * Point upsert payload:
     ```python
     models.PointStruct(
         id="c7d41f92-5b91-4e78-9e5c-09756182c103",
         vector=[0.0214, -0.0531, ...],
         payload={
             "text": "...",
             "source_file": "IndianOil_Auditor_Report_FY2024.pdf",
             "doc_id": "IndianOil_Auditor_Report_FY2024",
             "entity_name": "IndianOil Corporation Limited",
             "fiscal_year": "FY 2024",
             "page": 4,
             "bbox": [72.0, 310.5, 540.0, 385.2],
             "section": "Annexure A - CARO Clause (ii)"
         }
     )
     ```
   * Full-text payload indexes on `text` and keyword indexes on `entity_name`, `fiscal_year`, and `doc_id` are verified.

---

### Phase 5: Query Submission & Semantic Cache Check (`main.py`, `core/semantic_cache.py`)
1. **User Action:**
   * User enters: `"What discrepancy was noticed during physical verification of inventory under CARO?"`
   * Frontend opens SSE connection to `/api/chat/stream`.
2. **Semantic Cache Lookup:**
   * Prefix is appended: `"Represent this sentence for searching relevant passages: What discrepancy..."`
   * Query is embedded and compared against `search_cache` in Qdrant with cosine similarity threshold $0.92$.
   * **Result:** No prior matching query exists $\rightarrow$ **Cache Miss** (score: 0.0000).
3. **Streaming Step 1 Notification:**
   * Backend emits SSE event:
     ```json
     {"type": "step", "step": 1, "phase": "scope", "title": "Identifying Entity & Fiscal Period", "details": "Targeting workspace audit catalog..."}
     ```

---

### Phase 6: Supervisor & Agent Query Planning (`core/agent_graph.py`)
1. **Supervisor Execution (`supervisor_node`):**
   * Retrieves active workspace catalog: `IndianOil_Auditor_Report_FY2024.pdf` is present.
   * Scans for conversational pronouns (`it`, `this`, `they`). None found $\rightarrow$ standalone query, skips query rewrite.
   * `resolve_auto_scope()` matches the statutory term `CARO` to IndianOil's catalog metadata:
     * `target_doc_ids = ["IndianOil_Auditor_Report_FY2024"]`
2. **Planner Execution (`planner_node`):**
   * Single-document inquiry (no comparison required).
   * Domain Enrichment expands domain acronyms:
     * **Enriched Query:** `"What discrepancy was noticed during physical verification of inventory under CARO? (Companies Auditor's Report Order)"`
   * Emits execution plan with 1 focused sub-task.

---

### Phase 7: Parallel Hybrid Retrieval (`core/search.py`)
Both vector and lexical searches execute against Qdrant filtered by `doc_id == "IndianOil_Auditor_Report_FY2024"`:

1. **Dense Vector Search:**
   * Embedding matches chunks with high semantic similarity to inventory verification procedures.
2. **Lexical Keyword Search:**
   * Stopwords stripped $\rightarrow$ tokens: `["discrepancy", "noticed", "physical", "verification", "inventory", "caro"]`.
   * Qdrant matches tokens against the full-text `text` index with term-frequency scoring.
3. **Reciprocal Rank Fusion (RRF):**
   * Combines dense and lexical ranks:
     $$\text{RRF Score} = \frac{1}{\text{VectorRank} + 60} + \frac{3}{\text{KeywordRank} + 60}$$
   * The chunk for Page 4 (CARO Clause ii) scores rank #1 in both methods and leads the candidate list.
   * Produces a candidate pool of 15 top passages.

---

### Phase 8: Cross-Encoder Reranking (`core/rerank.py`)
1. **Query-Passage Pairing:**
   Constructs direct token evaluation pairs:
   * **Pair 1:** `[Query, "Clause (ii)(a): Management conducted physical verification... no discrepancies of 10% or more... noticed"]`
   * **Pair 2:** `[Query, "Note 1.4: Inventories are valued at lower of cost and net realizable value..."]`
   * **Pair 3:** `[Query, "Clause (i)(c): Title deeds of all immovable properties are held in the name of the Company..."]`
2. **Neural Cross-Attention (`BAAI/bge-reranker-base`):**
   * Evaluates bi-directional attention across query and passage tokens.
   * **Pair 1 Score:** `+4.85` (Direct match for inventory verification and discrepancy)
   * **Pair 2 Score:** `+0.12` (Mentions inventory, but focuses on valuation rather than count discrepancies)
   * **Pair 3 Score:** `-3.45` (Fixed assets; unrelated)
3. **Top Evidence Selection:**
   * Ranks candidates by score and retains the top high-confidence passages.

---

### Phase 9: Grounded Answer Synthesis (`core/synthesizer.py`)
1. **Context Block Assembly:**
   ```text
   --- SOURCE 1 [Doc: IndianOil_Auditor_Report_FY2024.pdf | Entity: IndianOil Corporation Limited | FY: FY 2024 | Page: 4 | Chunk ID: c7d41f92-5b91-4e78-9e5c-09756182c103] ---
   [Document: IndianOil_Auditor_Report_FY2024.pdf | Section: Annexure A - CARO Clause (ii) | Page: 4]
   Clause (ii)(a): The management has conducted physical verification of inventory at reasonable intervals. In our opinion, the coverage and procedure of such verification is appropriate. No discrepancies of 10% or more in aggregate for each class of inventory were noticed during such physical verification.
   ```
2. **LLM Generation (Groq Cloud `openai/gpt-oss-120b`):**
   * Synthesizes a factual, grounded response adhering to audit guidelines without unnecessary commentary:
   ```text
   According to Annexure A (CARO 2020 Clause (ii)(a)) of the Independent Auditor's Report for IndianOil Corporation Limited (FY 2024), physical verification of inventory was conducted by management at reasonable intervals, and no discrepancies of 10% or more in aggregate for each class of inventory were noticed during such verification [c7d41f92-5b91-4e78-9e5c-09756182c103].
   ```

---

### Phase 10: Citation Resolution & Post-Processing (`main.py`)
1. **Citation Replacement:**
   * RegEx replaces UUID `[c7d41f92-5b91-4e78-9e5c-09756182c103]` with sequential marker `[1]`.
2. **Citations Map Generation:**
   ```json
   {
     "1": {
       "chunk_id": "c7d41f92-5b91-4e78-9e5c-09756182c103",
       "doc_name": "IndianOil_Auditor_Report_FY2024.pdf",
       "source_file": "IndianOil_Auditor_Report_FY2024.pdf",
       "entity_name": "IndianOil Corporation Limited",
       "fiscal_year": "FY 2024",
       "page": 4,
       "text": "Clause (ii)(a): The management has conducted physical verification of inventory at reasonable intervals...",
       "bbox": [72.0, 310.5, 540.0, 385.2]
     }
   }
   ```
3. **Pending Cache Record:**
   * Stored in `pending_responses` waiting for optional user confirmation before permanent cache storage.

---

### Phase 11: User Output Delivery & Interactive Grounding (`static/js/app.js`)
1. **Final Event Streamed to UI:**
   ```json
   {
     "type": "result",
     "response": "According to Annexure A (CARO 2020 Clause (ii)(a)) of the Independent Auditor's Report for IndianOil Corporation Limited (FY 2024), physical verification of inventory was conducted by management at reasonable intervals, and no discrepancies of 10% or more in aggregate for each class of inventory were noticed during such verification [1].",
     "citations_map": { ... },
     "response_id": "e4f8b912-32a1-4321-9988-aabbccddeeff"
   }
   ```
2. **UI Action & Rendering:**
   * Renders the formatted answer text with an interactive badge: `[1 IndianOil... p. 4]`.
   * Displays the **Confirm Answer (Save to Cache)** and **Copy Answer** buttons.
3. **PDF Canvas Lightbox Interaction:**
   * When the user clicks the citation badge `[1]`:
     1. PDF.js loads `IndianOil_Auditor_Report_FY2024.pdf` directly to **Page 4**.
     2. Coordinates `[72.0, 310.5, 540.0, 385.2]` are scaled to the canvas.
     3. An amber bounding box overlay is drawn directly over the Clause (ii)(a) paragraph.
     4. The viewer automatically scrolls so the cited paragraph is centered in the viewport.

---

## 4. Data Transformation Summary

| Pipeline Stage | Input Representation | Output Representation | Processing Component |
| :--- | :--- | :--- | :--- |
| **Upload** | Raw PDF binary stream | Disk files (`temp/`, `data/`) | `main.py` (`POST /upload`) |
| **Parsing** | PDF pages & vector text | Text blocks + tables + Bounding Box coordinates | `core/chunker.py` (`pdfplumber`) |
| **Embedding** | Plain text string | 384-dimensional dense vector | `BAAI/bge-small-en-v1.5` |
| **Indexing** | Vectors + JSON metadata | Searchable collection in vector database | `Qdrant Cloud` (`audit_documents`) |
| **Query Planning** | Raw natural language query | Rewritten query + target document IDs + sub-tasks | `core/agent_graph.py` |
| **Retrieval** | Sub-queries | Fused candidate passage pool (Vector + Keyword) | `core/search.py` (`RRF`) |
| **Reranking** | `[Query, Passage]` text pairs | Logit relevance score per passage | `core/rerank.py` (`bge-reranker-base`) |
| **Synthesis** | Filtered passages + Audit system prompt | Grounded answer with embedded UUID tags | `core/synthesizer.py` (`Groq/Gemini`) |
| **Post-Processing** | Raw UUID citations | Sequential `[1]` tags + `citations_map` metadata | `main.py` RegEx resolver |
| **UI Presentation** | JSON response & SSE stream | Formatted text + interactive PDF bounding box | `static/js/app.js` (`PDF.js`) |
