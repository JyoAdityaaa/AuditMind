# AuditMind — Feature Build & Architectural Facts

> Authoritative, code-verified technical report compiled via static analysis, test runs, and CLI inspections.  
> Every statement is referenced to exact files and line numbers. Secret values are never displayed.

---

## SECTION A. Environment and Safety

### 1. Python Environment & Dependency Check
- **Python Version Used**: Python 3.13.5 (Active System Interpreter: `C:\Program Files\Python313\python.exe`; Docker Target: Python 3.11-slim in [`Dockerfile:2`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/Dockerfile#L2)).
- **Virtual Environment Path**: `C:\Users\mjyot\OneDrive\Desktop\AuditMind\venv` (`venv\Scripts\python.exe` exists in workspace).
- **`pip check` Results**:
  - Running `pip check` in the workspace `venv` (`venv\Scripts\pip.exe check`):
    ```text
    No broken requirements found.
    ```
  - Running `pip check` under the system Python interpreter (`C:\Program Files\Python313\python.exe`):
    ```text
    duckduckgo-search 8.1.1 has requirement click>=8.1.8, but you have click 8.1.7.
    googletrans 4.0.0rc1 has requirement httpx==0.13.3, but you have httpx 0.28.1.
    google-adk 1.18.0 has requirement click<9.0.0,>=8.1.8, but you have click 8.1.7.
    google-adk 1.18.0 has requirement opentelemetry-api<=1.37.0,>=1.37.0, but you have opentelemetry-api 1.43.0.
    google-adk 1.18.0 has requirement opentelemetry-sdk<=1.37.0,>=1.37.0, but you have opentelemetry-sdk 1.43.0.
    opentelemetry-exporter-gcp-logging 1.11.0a0 has requirement opentelemetry-sdk<1.39.0,>=1.35.0, but you have opentelemetry-sdk 1.43.0.
    opentelemetry-exporter-otlp-proto-http 1.37.0 has requirement opentelemetry-exporter-otlp-proto-common==1.37.0, but you have opentelemetry-exporter-otlp-proto-common 1.43.0.
    opentelemetry-exporter-otlp-proto-http 1.37.0 has requirement opentelemetry-proto==1.37.0, but you have opentelemetry-proto 1.43.0.
    opentelemetry-exporter-otlp-proto-http 1.37.0 has requirement opentelemetry-sdk~=1.37.0, but you have opentelemetry-sdk 1.43.0.
    ```

### 2. Git Status & History
- **Current Branch**: `main`
- **Uncommitted Changes** (`git status --short`):
  - Modified: `.env.example`, `core/agent_graph.py`, `core/chunker.py`, `core/rerank.py`, `core/search.py`, `core/synthesizer.py`
  - Untracked: `AUDITMIND_INTEGRATION_REPORT.md`, `DOCUMENTATION_FACTS.md`, `check_qdrant.py`, `create_index.py`, `diagnose.py`, `diagnose_output.txt`, `diagnostic_output.txt`, `index.html`, `index_output.txt`, `local_ingest.py`, `project_interview_guide.md`, `reingest.py`, `verify.py`
- **Last 5 Commits** (`git log -n 5 --oneline`):
  - `e23c383` Update README with clear architecture and setup docs
  - `66ebefb` Add ONNX model, pin dependencies, fix deploy config
  - `e01701e` Initial commit: AuditMind RAG agent with HF Spaces deployment
  *(Total commits in repository history: 3)*

### 3. Tesseract & Pytesseract Inspection
- **`tesseract --version` Command Output**:
  ```text
  tesseract v5.5.3.20260724
   leptonica-1.87.0
    libgif 5.2.2 : libjpeg 8d (libjpeg-turbo 3.1.3) : libpng 1.6.58 : libtiff 4.7.2 : zlib 1.3.1 : libwebp 1.6.0 : libopenjp2 2.5.4
  ```
  *(Tesseract executable **is present** on the system PATH).*
- **`pytesseract` Python Package**: **`NOT FOUND`** (`pip show pytesseract` outputs `WARNING: Package(s) not found: pytesseract`).

### 4. Environment Variables ([`.env.example:1-40`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/.env.example#L1-L40), [`main.py:34-48`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L34-L48))

| Variable Name in `.env.example` | Purpose in Code | Required to Start Server? | Default / Fallback |
| :--- | :--- | :---: | :--- |
| `API_KEY` | Header/query token for write endpoint authentication (`main.py:278`) | No | Unset (open dev mode) |
| `CATALOG_CACHE_TTL` | Document catalog caching TTL in seconds (`core/agent_graph.py:62`) | No | `300` |
| `QDRANT_URL` | Vector store endpoint (`main.py:35`) | **Yes** | None (raises `EnvironmentError`) |
| `QDRANT_API_KEY` | Vector store auth token (`main.py:36`) | **Yes** | None (raises `EnvironmentError`) |
| `GROQ_API_KEY` | Primary remote LLM API key (`main.py:39`, `core/synthesizer.py:170`) | **Yes (Conditional)** | Required if `GEMINI_API_KEY` unset |
| `GROQ_MODEL` | Groq model identifier (`core/synthesizer.py:186`) | No | `openai/gpt-oss-120b` |
| `GEMINI_API_KEY` | Fallback remote LLM API key (`main.py:38`, `core/synthesizer.py:16`) | **Yes (Conditional)** | Required if `GROQ_API_KEY` unset |
| `GEMINI_MODEL` | Gemini model identifier (`core/synthesizer.py:228`) | No | `gemini-2.5-flash` |

*Note: Lines 38-47 of `main.py` mandate that both `QDRANT_URL` and `QDRANT_API_KEY` must be set, and at least one LLM key (`GROQ_API_KEY` or `GEMINI_API_KEY`) must be configured.*

### 5. PDF Inventory & Scanned Verification
Verified using PyMuPDF (`fitz.open`) and `pdf_has_scanned_pages` ([`core/chunker.py:27-47`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L27-L47)):

| Directory | File Name | Page Count | Scanned PDF? (`pdf_has_scanned_pages`) |
| :--- | :--- | :---: | :---: |
| `data/` | `Audit Report Signed 2020-21-KXHyWIvU.pdf` | 10 | `False` |
| `data/` | `Financial-Statements-2016-17.pdf` | 35 | `False` |
| `data/` | `RagTest-Independent-Auditors-Report1.pdf` | 10 | `False` |
| `data/` | `sa-fy24-annual-auditorsreport.pdf` | 18 | `False` |
| `sample_docs/` | `Synthetic_Annual_Report_TestCorp.pdf` | 3 | `False` |
| `temp/` | `ocr_Financial-Statements-2016-17.pdf` | 35 | `False` |

### 6. Test Suite & Diagnostic Execution

| Test Script | Execution Command | Result | Summary / Failure Cause |
| :--- | :--- | :---: | :--- |
| `test_chunking.py` | `python test_chunking.py` | **FAIL** | Failed on `chunk_document()` because `test_chunking.py` does not call `load_dotenv()`, resulting in Gemini document card generation failing with `Missing key inputs argument`. |
| `test_serialize.py` | `python test_serialize.py` | **PASS** | Successfully serialized 4 joint-auditor signatory columns into tabular prose sentences. |
| `test_serialize2.py` | `python test_serialize2.py` | **PASS** | Verified pivoted signatory serialization across 4 auditor columns. |
| `test_udin_chunking.py` | `python -c "import dotenv; dotenv.load_dotenv(); import test_udin_chunking"` | **PASS** | Extracted and printed UDIN chunks across all `data/*.pdf` files. |
| `diagnose.py` | `python diagnose.py` | **PASS (Graceful Fallback)** | Traced queries `"what is the company name"` and `"who are the CAs"`. Since network to Qdrant Cloud is blocked in standard sandbox mode, handled transient retry errors and fell back cleanly to standard domain refusal. |

---

## SECTION B. Base Fix Check

### 7. Single-Question Path in `core/agent_graph.py` & `main.py`

#### A. Does it discard sibling chunks fetched by `fetch_siblings_by_group_id`?
**NO.** Sibling chunks are explicitly retained up to a 40-chunk cap.  
In `fetch_subtask_candidates` ([`core/agent_graph.py:450-463`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L450-L463)), sibling chunks are assigned score `0.0`:
```python
450:     if group_ids:
451:         from core.search import fetch_siblings_by_group_id
452:         siblings = fetch_siblings_by_group_id(group_ids, task_targets)
453:         
454:         # Deduplicate and merge
455:         existing_chunk_ids = {c[0].payload.get("chunk_id") for c in top_per_task}
456:         for sibling in siblings:
457:             chunk_id = sibling.payload.get("chunk_id")
458:             if chunk_id and chunk_id not in existing_chunk_ids:
459:                 # Add with a dummy score (0.0) since it didn't pass the reranker directly,
460:                 # but we want it in the final context block.
461:                 top_per_task.append((sibling, 0.0))
462:                 existing_chunk_ids.add(chunk_id)
```
On the single sub-task branch in `rag_agent_node` ([`core/agent_graph.py:581-594`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L581-L594)), direct chunks (score $> 0.0$) and siblings (score $\le 0.0$) are separated, and siblings are appended to fill remaining slots up to 40 chunks:
```python
581:     else:
582:         res = fetch_subtask_candidates(sub_tasks[0], resolved_query)
583:         # Apply the same logic for single sub-task to enforce the 40 hard cap
584:         all_items = res.get("reranked_top", [])
585:         reranked_direct = [item for item in all_items if (item[1] if isinstance(item, (list, tuple)) else 1.0) > 0.0]
586:         reranked_siblings = [item for item in all_items if (item[1] if isinstance(item, (list, tuple)) else 1.0) <= 0.0]
587:         
588:         reranked = reranked_direct
589:         remaining_slots = 40 - len(reranked)
590:         if remaining_slots > 0:
591:             reranked.extend(reranked_siblings[:remaining_slots])
592:             
593:         all_protected = res.get("protected", [])
```

#### B. Does reranking run twice for one sub-task or for a single question?
**NO.** Reranking runs **only once** for a single question or sub-task.  
It executes inside `fetch_subtask_candidates` at line 442 ([`core/agent_graph.py:442`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L442)):
```python
442:     top_per_task = rerank_candidates(sub_q, candidates[:search_limit], top_n=rerank_limit)
```
In `rag_agent_node` (lines 582-594), `res.get("reranked_top", [])` is consumed directly without triggering a second `rerank_candidates()` call.

---

## SECTION C. Citations

### 8. `replace_citation` & Produced Citation Payload ([`main.py:444-525`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L444-L525))

```python
444:         def get_or_create_citation_num(c_payload):
445:             nonlocal citation_counter
446:             cid = c_payload.get("chunk_id") or str(uuid.uuid4())
447:             if cid in cid_to_num:
448:                 return cid_to_num[cid]
449:             num = str(citation_counter)
450:             citation_counter += 1
451:             cid_to_num[cid] = num
452:             doc_label = c_payload.get("doc_name") or c_payload.get("source_file", "Doc")
453:             citations_map[num] = {
454:                 "chunk_id": cid,
455:                 "doc_name": doc_label,
456:                 "entity_name": c_payload.get("entity_name", "Unknown Entity"),
457:                 "fiscal_year": c_payload.get("fiscal_year", "N/A"),
458:                 "source_file": c_payload.get("source_file"),
459:                 "page": c_payload.get("page"),
460:                 "text": c_payload.get("text"),
461:                 "bbox": c_payload.get("bbox", [])
462:             }
463:             return num
464:         
465:         def replace_citation(match):
466:             raw_inside = match.group(1).strip()
467:             tokens = [t.strip() for t in re.split(r'[,;]\s*', raw_inside) if t.strip()]
468:             resolved_tags = []
469:             
470:             for token in tokens:
471:                 # 1. 36-char UUID matching
472:                 uuids = re.findall(r'[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}', token, re.I)
473:                 if uuids:
474:                     for cid in uuids:
475:                         if cid in chunk_lookup:
476:                             num = get_or_create_citation_num(chunk_lookup[cid])
477:                             tag = f"[{num}]"
478:                             if tag not in resolved_tags:
479:                                 resolved_tags.append(tag)
480:                     continue
481: 
482:                 # 2. [SOURCE N] or [uuid-N]
483:                 src_num_match = re.match(r'^(?:SOURCE|Source|uuid)[\s\-_]*(\d+)$', token, re.I)
484:                 if src_num_match:
485:                     s_idx = int(src_num_match.group(1))
486:                     if s_idx in source_idx_lookup:
487:                         num = get_or_create_citation_num(source_idx_lookup[s_idx])
488:                         tag = f"[{num}]"
489:                         if tag not in resolved_tags:
490:                             resolved_tags.append(tag)
491:                     continue
492: 
493:                 # 3. Direct digit reference [1], [2]
494:                 if token.isdigit():
495:                     d_idx = int(token)
496:                     if d_idx in source_idx_lookup:
497:                         num = get_or_create_citation_num(source_idx_lookup[d_idx])
498:                         tag = f"[{num}]"
499:                         if tag not in resolved_tags:
500:                             resolved_tags.append(tag)
501:                     continue
502: 
503:             if resolved_tags:
504:                 return " ".join(resolved_tags)
505:                 
506:             # If it was an unresolved UUID or fake uuid-tag, strip it cleanly
507:             if re.search(r'[a-f0-9]{8}-[a-f0-9]{4}|^(?:SOURCE|Source|uuid)[\s\-_]*\d+$', raw_inside, re.I):
508:                 return ""
509:             # Preserve normal brackets like [Note 7]
510:             return match.group(0)
```
- **Produced Citation Payload Fields** (`citations_map[num]`): `chunk_id`, `doc_name`, `entity_name`, `fiscal_year`, `source_file`, `page`, `text`, `bbox`.

### 9. Lightbox & Citation Helpers

#### A. Lightbox Rendering & Highlighting ([`static/js/app.js:520-571`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/app.js#L520-L571))
```javascript
520:       highlightLayer.innerHTML = '';
521:       if (Array.isArray(currentLightboxState.bbox) && currentLightboxState.bbox.length === 4) {
522:         const [x0, top, x1, bottom] = currentLightboxState.bbox;
523:         const hLeft = x0 * scale;
524:         const hTop = top * scale;
525:         const hWidth = Math.max((x1 - x0) * scale, 24);
526:         const hHeight = Math.max((bottom - top) * scale, 14);
527: 
528:         const highlightRect = document.createElement('div');
529:         highlightRect.className = 'lightbox-highlight-rect';
530:         highlightRect.style.left = `${hLeft}px`;
531:         highlightRect.style.top = `${hTop}px`;
532:         highlightRect.style.width = `${hWidth}px`;
533:         highlightRect.style.height = `${hHeight}px`;
534: 
535:         highlightLayer.appendChild(highlightRect);
536: 
537:         // Smooth scroll to center the highlighted paragraph on initial open
538:         if (!isZoomOnly && stage) {
539:           setTimeout(() => {
540:             const highlightTop = hTop;
541:             stage.scrollTo({
542:               top: Math.max(0, highlightTop - stage.clientHeight / 2 + hHeight / 2),
543:               behavior: 'smooth'
544:             });
545:           }, 60);
546:         }
547:       }
548:     } catch (err) {
549:       console.error('Error rendering page in lightbox:', err);
550:     }
551:   }
552: 
553:   // === CITATION CLICK HANDLERS ===
554:   function setupCitationClickHandlers() {
555:     if (!messagesInner) return;
556: 
557:     messagesInner.addEventListener('click', (e) => {
558:       const badge = e.target.closest('.citation.badge');
559:       if (badge) {
560:         const cid = badge.dataset.id;
561:         const docName = badge.dataset.doc || 'Document';
562:         const pageNum = parseInt(badge.dataset.page, 10) || 1;
563:         let bbox = [];
564:         try {
565:           bbox = JSON.parse(badge.dataset.bbox || '[]');
566:         } catch (_) {}
567: 
568:         openPDFLightbox(docName, pageNum, bbox, cid);
569:       }
570:     });
571:   }
```

#### B. Badge Generation Helper ([`static/js/utils.js:221-239`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/utils.js#L221-L239))
```javascript
221:     // ── STEP 5: Replace resolved [1], [2], … with clickable citation badges ──
222:     html = html.replace(
223:       /\[(\d+)\]/g,
224:       (match, p1) => {
225:         const cid = p1;
226:         if (!citationsMap[cid]) return match;
227: 
228:         const meta = citationsMap[cid];
229:         const docName  = escapeHtml(meta.source_file || meta.doc_name || 'Unknown');
230:         const pageNum  = escapeHtml(meta.page?.toString() || '');
231:         const excerpt  = escapeHtml(meta.text || '');
232:         const bboxStr  = escapeHtml(JSON.stringify(meta.bbox || []));
233: 
234:         return `<span class="citation badge" data-id="${cid}" data-doc="${docName}" data-page="${pageNum}" data-excerpt="${excerpt}" data-bbox="${bboxStr}">[${cid}]</span>`;
235:       }
236:     );
237: 
238:     return html;
239: }
```

### 10. Parser Origin & Bounding Box Transformations
- **Parser Origin**:
  - Text proposition chunks: Derived from **PyMuPDF** text blocks `fitz_page.get_text("blocks")` and merged line bboxes via `merge_bboxes()` ([`core/chunker.py:535-546, 1125, 1158`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L535-L546)).
  - Tabular chunks: Derived from **PyMuPDF** `find_tables()` or **pdfplumber** `find_tables()` or the fallback Y-clustering extractor via `ext_table.bbox` ([`core/table_extractor.py:77, 104, 233`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/table_extractor.py#L77)).
- **Coordinate Origin**: Top-left origin `[x0, top, x1, bottom]`, where `x0` and `top` represent distances from the top-left corner of the page in points (72 DPI).
- **Page Rotation or Crop Box Handling**: **`NOT FOUND`**. Rotation angle, MediaBox, and CropBox adjustments are not handled in either the ingestion pipeline (`core/chunker.py`) or the frontend PDF.js canvas renderer (`static/js/app.js`).

### 11. PDF Storage and Retrieval Path for `GET /pdf/{filename}`
- **Endpoint Lookup Logic** ([`main.py:140-154`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L140-L154)):
  ```python
  candidates = [
      os.path.join(os.getcwd(), "temp", safe_name),
      os.path.join(os.getcwd(), "data", safe_name),
      os.path.join(os.getcwd(), safe_name),
  ]
  ```
- **Existence After Upload**:
  - In `upload_document` ([`main.py:814-815`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L814-L815)), the file is written to **both** `temp/{filename}` and `data/{filename}`.
  - While `temp/{filename}` is deleted in the `finally` block ([`main.py:950-955`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L950-L955)), the copy in `data/{filename}` **still exists on disk** and is not removed unless ingestion raises a `ValueError` ([`main.py:821-824`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L821-L824)).
  - Therefore, `GET /pdf/{filename}` successfully resolves and serves the uploaded PDF from `data/{filename}`.

---

## SECTION D. Badge and Cache Gating

### 12. Full Guard Logic in `save_to_cache` ([`core/semantic_cache.py:113-164`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/semantic_cache.py#L113-L164))

```python
113: def save_to_cache(embeddings, query_text, response_text, document_filter: str = None, top_score: float = None):
114:     """
115:     Saves a query-response pair to the semantic cache collection with Confidence Guardrails.
116:     """
117:     if not response_text or not response_text.strip():
118:         print("[CACHE SKIP] Empty response text, skipping cache save.")
119:         return
120:         
121:     # Guardrail 1: Do not cache generic fallback or error responses
122:     fallback_phrases = [
123:         "cannot find",
124:         "no relevant source",
125:         "i cannot find the answer",
126:         "no answer could be generated",
127:         "an error occurred"
128:     ]
129:     resp_lower = response_text.lower()
130:     if any(phrase in resp_lower for phrase in fallback_phrases):
131:         print(f"[CACHE SKIP] Response contains fallback/error phrase, skipping cache save.")
132:         return
133:         
134:     # Guardrail 2: Low reranker score check
135:     if top_score is not None and top_score < -4.0:
136:         print(f"[CACHE SKIP] Top retrieval score ({top_score}) below confidence threshold, skipping cache save.")
137:         return
138: 
139:     # Guardrail 3: Dynamic Fallback Ratio Check for Markdown Tables
140:     # Extract any user-specified fallback string from quotes in query
141:     quoted_phrases = re.findall(r'["\']([^"\']{3,50})["\']', query_text)
142:     user_fallbacks = [p.lower() for p in quoted_phrases if any(w in p.lower() for w in ["not found", "n/a", "not available", "none", "no"])]
143:     user_fallbacks.extend(["not found in the document", "not found", "n/a", "not available"])
144: 
145:     table_lines = [line for line in response_text.splitlines() if line.strip().startswith("|") and "|---" not in line and "| :-" not in line]
146:     if len(table_lines) > 2:
147:         total_cells = 0
148:         fallback_cells = 0
149:         for line in table_lines[1:]:  # Skip table header
150:             cells = [c.strip() for c in line.split("|")[1:-1]]
151:             for cell in cells:
152:                 if not cell:
153:                     continue
154:                 total_cells += 1
155:                 cell_lower = cell.lower()
156:                 if any(fb in cell_lower for fb in user_fallbacks):
157:                     fallback_cells += 1
158:         
159:         if total_cells > 0:
160:             ratio = fallback_cells / total_cells
161:             if ratio > 0.35:
162:                 print(f"[CACHE SKIP] High fallback cell ratio ({ratio:.1%} > 35%) in table response, skipping cache save.")
163:                 return
```

### 13. `confirm_cache` & Staging in `ask_endpoint` and `chat_stream_endpoint`

#### A. `confirm_cache` Endpoint ([`main.py:333-354`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L333-L354))
```python
333: @app.post("/cache/confirm")
334: def confirm_cache(payload: CacheConfirmRequest):
335:     """
336:     Called by the UI when the user clicks the 'Confirm Answer' button.
337:     Writes the pending response to the semantic cache.
338:     """
339:     entry = pending_responses.pop(payload.response_id, None)
340:     if entry is None:
341:         raise HTTPException(status_code=404, detail="Response ID not found or already confirmed.")
342:     try:
343:         save_to_cache(
344:             entry["embeddings"],
345:             entry["question"],
346:             entry["response"],
347:             document_filter=entry["document_filter"],
348:             top_score=entry["top_score"]
349:         )
350:         logger.info(f"User confirmed cache write for response_id={payload.response_id}, question='{entry['question']}'")
351:         return {"status": "saved", "response_id": payload.response_id}
352:     except Exception as e:
353:         logger.error(f"Failed to write confirmed response to cache: {e}")
354:         raise HTTPException(status_code=500, detail=str(e))
```

#### B. Staging in `ask_endpoint` ([`main.py:527-560`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L527-L560))
```python
527:         # Store response in pending store — will only be written to semantic cache
528:         # if the user explicitly confirms via POST /cache/confirm.
529:         response_id = str(uuid.uuid4())
530:         pending_responses[response_id] = {
531:             "embeddings": embeddings,
532:             "question": question,
533:             "response": formatted_response,
534:             "document_filter": doc_filter_key,
535:             "top_score": top_score,
536:         }
537:         logger.info(f"Stored pending response response_id={response_id} (awaiting user confirmation to cache)")
...
553:         return QueryResponse(
554:             response=formatted_response,
555:             cached=False,
556:             logs=logs,
557:             citations_map=citations_map,
558:             response_id=response_id,
559:             retrieval_status=retrieval_status
560:         )
```

#### C. Staging and `done` Payload in `chat_stream_endpoint` ([`main.py:731-748`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L731-L748))
```python
731:         response_id = str(uuid.uuid4())
732:         pending_responses[response_id] = {
733:             "embeddings": embeddings,
734:             "question": question,
735:             "response": formatted_response,
736:             "document_filter": doc_filter_key,
737:             "top_score": top_score,
738:         }
739: 
740:         result_data = {
741:             "type": "result",
742:             "response": formatted_response,
743:             "cached": False,
744:             "logs": logs,
745:             "citations_map": citations_map,
746:             "response_id": response_id
747:         }
748:         yield f"data: {json.dumps(result_data)}\n\n"
```

### 14. Response-Time Doubt Signals
1. **`retrieval_status` Values**:
   - `"no_candidates"`: Set in [`core/agent_graph.py:600`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L600) when candidate count is zero.
   - `"candidates_insufficient"`: Set in [`core/agent_graph.py:617`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L617) when the generated answer contains `"insufficient_context"` or phrases such as `"not present in the retrieved context"`, `"not specified in report"`, `"cannot find the answer"`, or `"unavailable in the provided document"`.
   - `"success"`: Set in [`core/agent_graph.py:614`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L614) when sufficient context exists.
2. **Reranker Scores**:
   - `top_score` is parsed in `main.py:431-432` from `retrieved_chunks[0][1]`.
   - It reaches `pending_responses[response_id]["top_score"]` ([`main.py:535, 737`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L535)), but is **not returned in `QueryResponse` or the SSE payload to the client**.
3. **Fallback Phrases in the Synthesizer Answer**:
   - Checked in [`core/semantic_cache.py:122-128`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/semantic_cache.py#L122-L128): `"cannot find"`, `"no relevant source"`, `"i cannot find the answer"`, `"no answer could be generated"`, `"an error occurred"`.
   - Rejection string in [`core/agent_graph.py:599`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L599): `"This assistant only answers questions about the uploaded audit/tax documents. I don't have relevant information to answer this."`
4. **Execution Logs**:
   - `logs` array returned in `QueryResponse.logs` and SSE `result_data["logs"]` exposes warnings such as `"Synthesizer: Retrieval returned zero candidates."` ([`core/agent_graph.py:598`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L598)).

### 15. `appendAIMessage` in `static/js/app.js` ([`static/js/app.js:949-982`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/app.js#L949-L982))

```javascript
949:   function appendAIMessage(responseText, logs, cached, citationsMap = {}, userQuestion = '', responseId = null) {
950:     const div = document.createElement('div');
951:     div.className = 'message message-ai';
952: 
953:     let cacheBadge = '';
954:     if (cached) {
955:       cacheBadge = '<div class="cache-badge" style="display:inline-flex;align-items:center;gap:6px;font-size:12px;color:var(--text-muted,#aaa);background:rgba(255,255,255,0.06);padding:3px 8px;border-radius:12px;margin-bottom:8px;">⚡ Cached Response</div>';
956:     }
957: 
958:     const citationHTML = parseCitations(responseText, citationsMap);
959:     const logHTML = createAgentLogHTML(logs);
960:     
961:     const actionHTML = `
962:       <div class="message-actions" style="margin-top:12px;display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
963:         <button class="btn-copy-response" style="background:var(--bg-base, #F8FAFC);border:1px solid var(--border-subtle, #E2E8F0);color:var(--text-secondary, #475569);padding:5px 12px;border-radius:6px;font-size:12px;font-weight:600;cursor:pointer;display:inline-flex;align-items:center;gap:5px;transition:all 0.2s ease;">
964:           <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
965:             <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
966:             <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
967:           </svg>
968:           <span class="copy-text">Copy Answer</span>
969:         </button>
970:         ${userQuestion ? `
971:         <button class="btn-regenerate" data-question="${escapeHtml(userQuestion)}" style="background:var(--bg-base, #F8FAFC);border:1px solid var(--border-subtle, #E2E8F0);color:var(--text-secondary, #475569);padding:5px 12px;border-radius:6px;font-size:12px;font-weight:600;cursor:pointer;display:inline-flex;align-items:center;gap:5px;transition:all 0.2s ease;">
972:           Regenerate Answer
973:         </button>
974:         ` : ''}
975:         ${(!cached && responseId) ? `
976:         <button class="btn-confirm-cache" data-response-id="${escapeHtml(responseId)}" title="Save this answer to the semantic cache for future queries" style="background:rgba(16,185,129,0.12);border:1px solid rgba(16,185,129,0.4);color:#10b981;padding:5px 12px;border-radius:6px;font-size:12px;font-weight:600;cursor:pointer;display:inline-flex;align-items:center;gap:5px;transition:all 0.2s ease;">
977:           <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>
978:           <span class="confirm-text">Confirm Answer (Save to Cache)</span>
979:         </button>
980:         ` : ''}
981:       </div>
982:     `;
```

---

## SECTION E. Review Queue

### 16. `pending_responses` Storage Specification ([`main.py:530-536, 732-738`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L530-L536))
- **Stored Keys and Data Types**:
  - `"embeddings"`: `LazyEmbeddingsProxy` (object/callable proxy to embedding model)
  - `"question"`: `str` (raw user question string)
  - `"response"`: `str` (final synthesized answer with bracketed citation numbers)
  - `"document_filter"`: `Optional[str]` (string of comma-separated doc IDs or single doc ID)
  - `"top_score"`: `Optional[float]` (highest CrossEncoder logit score among retrieved chunks)
- **Inclusion Checklist**:
  - Question included? **Yes**
  - Citations (`citations_map`) included? **No**
  - Retrieved chunks (`retrieved_chunks`) included? **No**
  - Document IDs included? **Partially** (stored as flat filter string `doc_filter_key` in `document_filter`, not structured metadata).

### 17. Static Serving & Design Tokens
- **Routes & Mounts** ([`main.py:124-139`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L124-L139)):
  - Static files mount: `app.mount("/static", StaticFiles(directory="static"), name="static")`
  - PDF files mount: `app.mount("/pdfs", StaticFiles(directory="data"), name="pdfs")`
  - Explicit HTML routes: `GET /` (`static/index.html`), `GET /upload` (`static/upload.html`), `GET /app` (`static/app.html`).
- **File List in `static/`**:
  - HTML: `static/index.html`, `static/upload.html`, `static/app.html`
  - CSS: `static/css/variables.css`, `static/css/app.css`, `static/css/landing.css`, `static/css/upload.css`, `static/css/animations.css`
  - JavaScript: `static/js/app.js`, `static/js/landing.js`, `static/js/upload.js`, `static/js/utils.js`
- **Main Design Tokens** ([`static/css/variables.css:6-59`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/css/variables.css#L6-L59)):
  - Backgrounds: `--bg-base: #F8FAFC`, `--bg-surface: #FFFFFF`
  - Primary Text: `--text-primary: #0F172A`, `--text-secondary: #334155`, `--text-muted: #64748B`
  - Accents: `--accent-indigo: #4F46E5`, `--accent-emerald: #059669`, `--accent-amber: #D97706`, `--accent-rose: #E11D48`
  - Borders: `--border-subtle: #E2E8F0`, `--border-focus: #4F46E5`
  - Fonts: `--font-sans: 'Plus Jakarta Sans', -apple-system, sans-serif`, `--font-mono: 'JetBrains Mono', monospace`
  - Font Sizes: `--fs-xs: 11px`, `--fs-sm: 12.5px`, `--fs-base: 14.5px`, `--fs-md: 16px`, `--fs-lg: 20px`, `--fs-xl: 28px`
- **Script Loading**: Loaded using plain `<script src="...">` tags with cache-busting version params (`?v=1.0.9`), **not** ES modules ([`static/app.html:210-212`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/app.html#L210-L212)).

### 18. Extension for New Review Screen
- **Feasibility**: Yes. Adding `static/review.html` requires:
  1. Creating `static/review.html` referencing `variables.css` and relevant scripts.
  2. Registering route in `main.py`:
     ```python
     @app.get("/review")
     async def serve_review():
         return FileResponse("static/review.html")
     ```
- **Existing Navigation Links Across Pages**:
  - `static/index.html`: CTA link to `/app`, CTA link to `/upload`.
  - `static/upload.html`: Header link to `/`, action button to `/app`.
  - `static/app.html`: Header logo link to `/`, header button to `/upload`.

---

## SECTION F. Login and Logging

### 19. Auth Middleware & Open Endpoints ([`main.py:270-292`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L270-L292))

```python
270: # ---------------------------------------------------------------------------
271: # API Key Auth Middleware
272: # Protects write endpoints: /upload, /documents DELETE, /ask, /api/chat/stream
273: # Set API_KEY in .env to enable. If unset, auth is skipped (local dev mode).
274: # ---------------------------------------------------------------------------
275: _WRITE_PREFIXES = ("/upload", "/documents", "/ask", "/api/chat", "/cache", "/confirm-response")
276: 
277: @app.middleware("http")
278: async def api_key_auth(request, call_next):
279:     api_key = os.getenv("API_KEY")
280:     if api_key:  # Auth is opt-in — if API_KEY not set, all requests pass through
281:         path = request.url.path
282:         method = request.method
283:         # Only protect write/query paths; let GET static/UI routes through
284:         is_protected = (
285:             any(path.startswith(p) for p in _WRITE_PREFIXES)
286:             or (path.startswith("/documents") and method == "DELETE")
287:         )
288:         if is_protected:
289:             provided = request.headers.get("X-API-Key") or request.query_params.get("api_key")
290:             if provided != api_key:
291:                 from fastapi.responses import JSONResponse
292:                 return JSONResponse(status_code=401, content={"detail": "Unauthorized: invalid or missing API key."})
293:     return await call_next(request)
```

#### Routes Open Without Any Key
1. **When `API_KEY` is unset**: All 15 endpoints in `main.py` are open.
2. **When `API_KEY` is set in `.env`**:
   - `GET /`
   - `GET /upload`
   - `GET /app`
   - `GET /pdf/{filename}`
   - `GET /document-status`
   - `GET /workspace/documents`
   - `GET /healthz` and `GET /health`
   - `GET /history`
   - `GET /static/*`
   - `GET /pdfs/*`
   - `POST /clear-cache` *(Bypasses auth because path starts with `/clear`, not in `_WRITE_PREFIXES`)*
   - `POST /query` *(Bypasses auth because path starts with `/query`, not in `_WRITE_PREFIXES`)*

### 20. Logging Configuration & Recorded Events
- **Configuration**:
  - `main.py:49-57`: Configures `logging.basicConfig` writing to `logs/auditmind.log` (`utf-8`) and `StreamHandler()`.
  - `core/agent_graph.py:21-28`: Creates `"auditmind"` logger.
- **Events Logged**:
  - Startup checks, collection point counts, and pre-warm timings (`main.py:80-107`).
  - File upload attempts, byte sizes, chunk yields, and Qdrant deletions (`main.py:798, 829, 852`).
  - Incoming questions on `/ask`, `/api/chat/stream`, and `/query` (`main.py:361, 761`).
  - Cache hits, misses, guardrail rejections, and write confirmations (`core/semantic_cache.py:106, 131, 162, 184`, `main.py:350`).
  - Supervisor routing decisions and query rewrite completions (`core/agent_graph.py:246, 268`).
  - Planner sub-task generation and decomposition trees (`core/agent_graph.py:326`).
  - RAG sub-task retrieval limits, candidate counts, and ThreadPool progress (`core/agent_graph.py:541, 595`).
  - CrossEncoder reranking timings and segment counts (`core/rerank.py:117`).
  - Remote Groq / Gemini API invocations, retries, model switches, and 429 quota exhaustion errors (`core/synthesizer.py:195, 203, 210, 220, 223`, `logs/auditmind.log`).
  - Document deletions and collection purges (`main.py:962, 984, 993, 1007`).

---

## SECTION G. OCR

### 21. `pdf_has_scanned_pages` & Ingestion Error Quote

#### A. `pdf_has_scanned_pages` ([`core/chunker.py:27-47`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L27-L47))
```python
27: def pdf_has_scanned_pages(file_path: str, min_chars_threshold: int = 30) -> bool:
28:     """
29:     Fast check to determine if a PDF contains any scanned or image-only pages.
30:     Returns True if at least one page has less than `min_chars_threshold` characters.
31:     """
32:     if not file_path.lower().endswith(".pdf") or not os.path.exists(file_path):
33:         return False
34:     if fitz is None:
35:         return False
36:     try:
37:         doc = fitz.open(file_path)
38:         for page in doc:
39:             text = page.get_text("text").strip()
40:             if len(text) < min_chars_threshold:
41:                 doc.close()
42:                 return True
43:         doc.close()
44:         return False
45:     except Exception as e:
46:         logger.warning(f"PyMuPDF page inspection failed on {file_path}: {e}")
47:         return False
```

#### B. Ingestion Error in `chunk_document` ([`core/chunker.py:1268-1270`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L1268-L1270))
```python
1268:         if pdf_has_scanned_pages(file_path):
1269:             raise ValueError("This document contains scanned/image pages that cannot be processed yet — OCR support is planned for a future phase.")
1270:         raw_chunks = chunk_pdf(file_path, max_chars, overlap_chars)
```

### 22. Page Output, Bounding Box Assignment & OCR Injection Point
- **What `chunk_pdf` Returns Per Page** ([`core/chunker.py:973-1250`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L973-L1250)):
  Returns a list of dictionaries (`chunks: List[Dict[str, Any]]`) representing:
  - Tabular chunks: Serialized markdown rows (`serialize_table_rows`), summary chunks, with `bbox` taken from `ext_table.bbox` (from `PyMuPDF` or `pdfplumber` or `_extract_y_cluster_table`).
  - Prose chunks: Non-table narrative propositions (`split_labeled_propositions`), with `bbox` derived from PyMuPDF text line bounding boxes merged via `merge_bboxes(section_bboxes)`.
- **Function Assigning `page` and `bbox`**:
  Directly assigned inside `chunk_pdf` in `core/chunker.py` (lines 1040-1180) where dictionaries are populated with `'page': page_num` and `'bbox': merged_bbox` or `'bbox': table_bbox`.
- **Smallest Injection Point for OCR**:
  In `chunk_document` ([`core/chunker.py:1268-1270`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/chunker.py#L1268-L1270)). Instead of raising `ValueError`, an `if pdf_has_scanned_pages(file_path):` branch can invoke an OCR parser (e.g. `ocr_pdf(file_path)`) that returns the standard `DocumentChunk` / dictionary structure with `'text'`, `'page'`, and `'bbox'`, passing directly into vector embedding.

### 23. `upload_document` Endpoint Steps & Ingestion Errors ([`main.py:791-955`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L791-L955))

1. **Filename & MIME Extraction** (`main.py:796-798`): Logs incoming filename and content type.
2. **Buffer to Disk** (`main.py:800-815`): Reads `file_bytes`, checks size limit (rejects if $>50$ MB with HTTP 400), and writes to both `temp/{filename}` and `data/{filename}`.
3. **Layout-Aware Chunking** (`main.py:817-825`): Calls `chunk_document(temp_file_path, ...)` inside a `try/except ValueError` block.
   - **Ingestion Error Point**: If `chunk_document` raises `ValueError` (e.g. scanned PDF detected), lines 819-824 delete `temp_file_path` and `data/{filename}` and return `HTTPException(status_code=400, detail=str(ve))`.
4. **Empty Chunk Validation** (`main.py:826-827`): If `chunks` is empty, raises `HTTPException(status_code=400, detail="Uploaded file is empty or could not be parsed.")`.
5. **Deduplication / Purge Existing** (`main.py:840-856`): Deletes any existing points for `filename` or `doc_id` from Qdrant collection `audit_documents` and purges semantic cache for that document.
6. **Vector Embedding** (`main.py:858-859`): Generates 384-dimensional dense vectors using `embeddings.embed_documents(texts_to_embed)`.
7. **Point Assembly & Upsert** (`main.py:861-943`): Constructs Qdrant `models.PointStruct` items with payload fields and executes batch `qdrant_client.upsert(collection_name="audit_documents", points=points)`.
8. **Index & Catalog Maintenance** (`main.py:944-946`): Invokes `ensure_payload_indexes()` and `invalidate_catalog_cache()`.
9. **Disk Cleanup** (`main.py:950-955`): The `finally` block deletes `temp/{filename}`, while leaving `data/{filename}` for PDF viewing.

---

## SECTION H. Evaluation

### 24. `/query` Endpoint & Headless Script Execution

#### A. `/query` Endpoint Code ([`main.py:752-790`](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L752-L790))
```python
752: @app.post("/query")
753: def query_endpoint(payload: QueryRequest):
754:     """
755:     Evaluation query endpoint. Runs the RAG agent pipeline and returns answer and contexts.
756:     """
757:     question = payload.question.strip()
758:     if not question:
759:         raise HTTPException(status_code=400, detail="Question cannot be empty.")
760:         
761:     logger.info(f"API Evaluation Query: '{question}'")
762:     
763:     try:
764:         state = agent_app.invoke({"question": question, "chat_history": payload.history, "logs": [], "document_id": payload.document_id})
765:         response_text = state.get("response", "No answer could be generated.")
766:         
767:         try:
768:             save_to_cache(embeddings, question, response_text, document_filter=payload.document_id)
769:         except Exception as e:
770:             logger.warning(f"Failed to save to cache in evaluation query: {str(e)}")
771:             
772:         retrieved_chunks = state.get("retrieved_chunks", [])
773:         contexts = []
774:         for chunk in retrieved_chunks:
775:             if isinstance(chunk, tuple) and len(chunk) > 0:
776:                 point = chunk[0]
777:                 if hasattr(point, "payload") and "text" in point.payload:
778:                     contexts.append(point.payload["text"])
779:             elif hasattr(chunk, "payload") and "text" in chunk.payload:
780:                 contexts.append(chunk.payload["text"])
781:                 
782:         return {"answer": response_text, "contexts": contexts}
783:         
784:     except Exception as e:
785:         logger.error(f"Error executing agent pipeline in evaluation query: {str(e)}")
786:         raise HTTPException(
787:             status_code=500,
788:             detail=f"An error occurred during evaluation query: {str(e)}"
789:         )
```
- **What it Returns**: A JSON dictionary `{"answer": str, "contexts": List[str]}` containing the synthesized answer and a list of verbatim text strings from each retrieved chunk payload.

#### B. Headless Script Execution (Without Web Server)
Retrieval and synthesis **can be executed directly from a script without starting the FastAPI web server**.  
Both `verify.py` and `diagnose.py` demonstrate this capability.

**Approach 1: Compiled LangGraph Agent**
```python
from core.agent_graph import app as agent_app

state = agent_app.invoke({
    "question": "What is the physical count discrepancy for inventory?",
    "chat_history": [],
    "logs": [],
    "document_id": None
})
answer = state["response"]
chunks = state["retrieved_chunks"]
```

**Approach 2: Component-Level Invocation**
```python
from core.search import hybrid_search, fetch_siblings_by_group_id
from core.rerank import rerank_candidates
from core.synthesizer import synthesize_answer

# 1. Hybrid Search
candidates = hybrid_search(query="who signed for K G Somani", limit=30, document_filter="doc_id")

# 2. Cross-Encoder Reranking
top_candidates = rerank_candidates(query="who signed for K G Somani", candidates=candidates, top_n=8)

# 3. Sibling Expansion (Optional)
group_ids = list({c[0].payload.get("group_id") for c in top_candidates if c[0].payload.get("group_id")})
siblings = fetch_siblings_by_group_id(group_ids=group_ids, document_filter="doc_id")

# 4. Grounded LLM Synthesis
answer = synthesize_answer(query="who signed for K G Somani", retrieved_chunks=top_candidates, doc_catalog=[])
```

