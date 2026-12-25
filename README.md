---
title: AuditMind
emoji: 🔍
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
---

# AuditMind — Agentic RAG for Complex Financial & Audit Analysis
> Accurate, cited answers grounded in complex, multi-page financial statements and statutory audit reports.

---

## What It Does

Financial audit reports and statutory filings (such as 10-Ks, CARO annexures, and annual financial statements) span dozens or hundreds of dense, unstructured pages filled with embedded tables, statutory clauses, and fine-print disclosures. Traditional keyword search misses semantic context, while naive text chunking breaks financial tables apart and loses critical section hierarchies.

AuditMind is an agentic Retrieval-Augmented Generation (RAG) system engineered specifically for auditing workflows. It ingests complex financial PDFs, preserves tabular structures and section metadata, executes agentic query planning, and returns factual answers with strict inline citations directly tied to source pages and visual bounding-box coordinates.

---

## Key Features

- **Layout-Aware PDF Chunking:** Extracts text, tables, and section headers while preserving visual layout and document hierarchy. Tables are converted into naturally serialized row chunks with Markdown representations, keeping column headers coupled with numerical values.
- **Hybrid Retrieval (Dense + Sparse):** Combines dense semantic vector search (`BAAI/bge-small-en-v1.5`) with full-text keyword retrieval in Qdrant Cloud, merged using Reciprocal Rank Fusion (RRF).
- **Cross-Encoder Reranking (ONNX Int8 Quantized):** Employs `BAAI/bge-reranker-base` optimized with ONNX Runtime Int8 quantization. Performs deep cross-attention over query-passage pairs on standard CPU infrastructure without requiring an expensive GPU.
- **Deterministic Retrieval:** Eliminates flaky candidate ranking across repeated runs by enforcing deterministic tie-breaking on Qdrant point IDs during sorting and RRF fusion.
- **Grounded Answer Synthesis with Citations:** Formulates answers strictly grounded in retrieved evidence. Generates sequential citation badges (`[1]`, `[2]`) mapped to document filenames, page numbers, and exact visual bounding boxes.
- **Semantic Caching:** Hashes query embeddings against a dedicated `search_cache` Qdrant collection (cosine similarity threshold $\ge 0.92$) to deliver sub-second responses and save LLM token costs on repeated or paraphrased questions.
- **Agentic Query Planning:** Powered by LangGraph to dynamically decompose multi-part questions, expand statutory acronyms (such as CARO, IFCoFR, UDIN), and resolve entity scope across multiple uploaded documents.

---

## Architecture

```text
[ Upload PDF / TXT ]
        │
        ▼
[ Layout-Aware Chunking ] ──► (Tables, Section Headers, Bounding Boxes)
        │
        ▼
[ Embedding & Indexing ]  ──► (BGE-small 384d Dense + Sparse Payloads in Qdrant Cloud)
        │
        ▼
[ User Audit Query ]
        │
        ├─► [ Semantic Cache Check ] ──(Hit ≥ 0.92)──► [ Instant Response ]
        │         │ (Miss)
        ▼         ▼
[ LangGraph Query Planner ] ──► (Scope Resolution, Acronym Expansion, Sub-queries)
        │
        ▼
[ Parallel Hybrid Retrieval ]
        ├─► Dense Vector Search (Cosine Similarity)
        └─► Lexical Keyword Search (BM25 / TF-IDF Token Matching)
        │
        ▼
[ Reciprocal Rank Fusion (RRF) ]
        │
        ▼
[ ONNX Int8 Cross-Encoder Reranker ] ──► (Top Evidence Scored & Filtered)
        │
        ▼
[ Grounded Synthesis (Groq / Gemini) ]
        │
        ▼
[ Cited Answer + PDF Bounding Box Coordinates ]
```

---

## Tech Stack

| Component | Technology | Details |
| :--- | :--- | :--- |
| **API & Web Server** | FastAPI, Uvicorn, Gunicorn | Async REST endpoints, SSE streaming, static asset serving |
| **Agent Orchestration** | LangGraph | Multi-step agent graph (Supervisor, Planner, Retrieval nodes) |
| **Vector Database** | Qdrant Cloud | Dense vector indexing (Cosine, 384d) + full-text payload indexes |
| **Embedding Model** | BAAI/bge-small-en-v1.5 | Fast, CPU-friendly dense sentence representations |
| **Reranker Model** | BAAI/bge-reranker-base | ONNX Runtime Int8 quantized neural cross-encoder (CPU-only) |
| **Primary LLM** | Groq Cloud (`openai/gpt-oss-120b`) | Ultra-fast inference with temperature `0.0` for factual consistency |
| **Fallback LLM** | Google Gemini (`gemini-2.5-flash`) | Automatic fallback with exponential backoff on transient errors |
| **Document Processing** | PyMuPDF (`fitz`), pdfplumber, pypdf | Layout parsing, coordinate extraction, PDF text density inspection |
| **Containerization** | Docker | Multi-stage build on `python:3.13-slim` (HuggingFace Spaces ready) |

---

## Performance

- **End-to-End Query Latency:** Optimized from **77–138s** down to **10–25s typical** for complete multi-hop retrieval and generation cycles.
- **Optimization Strategy:**
  - Quantized the cross-encoder reranker from full PyTorch FP32 down to an **ONNX Int8 engine**, reducing reranking latency by **~70%** on CPU.
  - Tuned candidate retrieval pool sizes into the reranker, focusing cross-attention solely on top candidate pairs rather than broad unfocused sweeps.
  - Asynchronous background pre-warming of both embedding and reranker models at server startup, eliminating cold-start penalties for incoming user queries.

---

## Known Limitations

- **OCR for Scanned PDFs:** The chunker inspects page text density to detect scanned pages. However, full optical character recognition (OCR) fallback for pure raster scans is not yet implemented; the pipeline expects text-based digital PDFs.
- **RAGAS Evaluation Framework:** Automated RAGAS metric evaluation (context precision, faithfulness, answer relevancy) is currently deferred and not part of the active production deployment.
- **Inference Non-Determinism:** On complex multi-item extraction queries across large tabular documents, minor formatting variations can occasionally occur due to the underlying hosted LLM inference backend, even with temperature set to `0.0`.

---

## Setup / Running Locally

### Prerequisites
- Python 3.11+ or Docker
- Free API keys from:
  - [Qdrant Cloud](https://cloud.qdrant.io)
  - [Groq Cloud](https://console.groq.com/keys)
  - [Google AI Studio](https://aistudio.google.com) (Gemini fallback)

---

### Option 1: Run with Docker (Recommended)

1. **Clone the repository:**
   ```bash
   git clone https://github.com/JyoAdityaaa/AuditMind.git
   cd AuditMind
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   # Fill in QDRANT_URL, QDRANT_API_KEY, GROQ_API_KEY, and GEMINI_API_KEY in .env
   ```

3. **Build and run the container:**
   ```bash
   docker build -t auditmind .
   docker run -p 7860:7860 --env-file .env auditmind
   ```

4. **Access the application:**
   Open [http://localhost:7860](http://localhost:7860) in your browser.

---

### Option 2: Run with Python Virtual Environment

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows:
   .\venv\Scripts\activate
   # Linux/macOS:
   source venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   ```bash
   cp .env.example .env
   # Fill in your real API keys in .env
   ```

4. **Launch the server:**
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 7860
   ```

5. **Access the web interface:**
   Visit [http://localhost:7860](http://localhost:7860).

### Optional: Local MiniLM Reranker (`RERANKER_MODEL=minilm`)

By default, AuditMind uses the tracked BGE ONNX Int8 reranker (`models/bge-reranker-base-onnx-int8/`). To use the lighter `cross-encoder/ms-marco-MiniLM-L-6-v2` ONNX Int8 reranker instead, download only the required quantized ONNX and tokenizer files locally (kept untracked under `models/`):

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('cross-encoder/ms-marco-MiniLM-L-6-v2', local_dir='models/ms-marco-MiniLM-L-6-v2-onnx-int8', allow_patterns=['config.json', 'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.txt', 'onnx/model_quint8_avx2.onnx'])"
```

Then set `RERANKER_MODEL=minilm` in `.env` (missing MiniLM files automatically log a warning and fall back to BGE). While MiniLM confidence thresholds are uncalibrated, non-refusal answers report `unscored` so confirming them to cache requires an explanatory human note (`no_evidence` behavior stays unchanged).

---

## Authentication & Role-Based Access Control

AuditMind includes a built-in SQLite-backed authentication and session system (`db/auditmind.db`) with standard-library `scrypt` password hashing, timing-equalized validation, and brute-force throttling:

### First Run & Bootstrap
Set `ADMIN_USERNAME` and `ADMIN_PASSWORD` (min 10 characters) in `.env`. On first startup, if the database has no users, AuditMind automatically provisions this bootstrap administrator account.

### Roles & Permissions
- **admin**: Full system control. Can upload documents, delete documents, clear caches, confirm cache writes, manage users, and view audit activity logs (`/admin`).
- **reviewer**: Audit analyst. Can ask questions, view workspace documents, access own query history, and confirm verified answers to the semantic cache (`POST /cache/confirm`).
- **user**: Read-only auditor. Can ask questions, view workspace documents, and access own personal query history.

### Service Principal (API Key)
External systems, MCP servers, and automation pipelines can authenticate by passing `X-API-Key: <API_KEY>` header or `?api_key=<API_KEY>` query parameter matching the configured `API_KEY` in `.env`. Service calls operate with administrative privileges for automated ingestion and queries.
