# AuditMind Architecture & Cache Discovery Report

This report documents verified code facts regarding reranker score propagation, cache confirmation, semantic cache lookup, streaming SSE architecture, citation generation, document cache invalidation, and frontend UI rendering.

---

## 1. Per-Chunk Reranker Scores

### File and Function Locations
- **`core/rerank.py`**:
  - `ONNXCrossEncoder.predict(pairs)` ([core/rerank.py:43-55](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/rerank.py#L43-L55)):
    - Computes sequence classification logits: `outputs.logits.squeeze(-1).detach().cpu().numpy()`.
  - `rerank_candidates(query, candidates, top_n=8)` ([core/rerank.py:86-160](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/rerank.py#L86-L160)):
    - Line 128: `scores = model.predict(flat_pairs)` executes the cross-encoder.
    - Lines 133-138: Aggregates multiple sliding-window passage segment scores into a single point score via MaxP (`max_scores[pt_idx] = score`).
    - Lines 141-145: Constructs tuples `(point_obj, float(score))`.
    - Line 149: Sorts candidate points descending by score: `scored_results.sort(key=lambda x: (x[1], str(x[0].id)), reverse=True)`.
    - Lines 153-159: Filters candidates using `score >= (best_score - RERANK_MARGIN) and score >= RERANK_FLOOR`.
    - Line 160: Returns `reranked_results[:RERANK_TOP_N]` as a list of tuples: `List[Tuple[Record, float]]`.

- **`core/agent_graph.py`**:
  - `fetch_subtask_candidates(task, resolved_query)` ([core/agent_graph.py:427-524](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L427-L524)):
    - Line 442: Calls `top_per_task = rerank_candidates(sub_q, candidates[:search_limit], top_n=rerank_limit)`.
    - Line 461: During sibling expansion, adds adjacent chunks with a dummy score `0.0`: `top_per_task.append((sibling, 0.0))`.
    - Line 522: Returns dictionary containing `"reranked_top": top_per_task`.
  - `rag_agent_node(state: AgentState)` ([core/agent_graph.py:526-624](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/agent_graph.py#L526-L624)):
    - Lines 564-573 & 585-586: Reads `score = item[1] if isinstance(item, (list, tuple)) else 1.0` to separate direct reranked evidence (`score > 0.0`) from sibling context (`score <= 0.0`).
    - Lines 574-580 & 588-591: Caps direct evidence to 15 chunks and total passages to 40 chunks into `reranked`.
    - Line 608: Inserts protected chunks (KAM/auditor/card chunks) into `reranked`.
    - Line 612: Passes `reranked` to `synthesize_answer(resolved_query, reranked, doc_catalog=doc_catalog)`. (In `core/synthesizer.py:48`, `item[0]` is extracted and `item[1]` is discarded).
    - Line 623: Returns `{"retrieved_chunks": reranked, ...}` in graph state.

- **`main.py`**:
  - `ask_question` (`POST /ask`) ([main.py:626-638, 735-743, 763-770](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L626-L638)):
    - Line 626: Retrieves `retrieved_chunks = state.get("retrieved_chunks", [])`.
    - Lines 634-638: Iterates over `retrieved_chunks`. Extracts `score = chunk[1]` and assigns `if idx == 0 and score is not None: top_score = score`. Scores for `idx > 0` are not stored.
    - Lines 735-743: Stores `top_score` into `pending_responses[response_id]["top_score"]`.
    - Lines 763-770: Returns `QueryResponse`. The schema does not include individual chunk scores or `top_score`.
  - `chat_stream` (`POST /api/chat/stream`) ([main.py:837-849, 943-951, 953-961](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L837-L849)):
    - Line 837: Retrieves `retrieved_chunks = state.get("retrieved_chunks", [])`.
    - Lines 844-848: Iterates over `retrieved_chunks`. Only extracts `if idx == 0 and score is not None: top_score = score`.
    - Lines 943-951: Stores `top_score` into `pending_responses[response_id]["top_score"]`.
    - Lines 953-961: Emits `result_data` SSE event. It does not contain per-chunk scores or `top_score`.

### Score Range and Type
- **Type**: Raw logits (`float` / `numpy.float32`), unnormalised.
- **Range**: Unbounded real numbers ($-\infty$ to $+\infty$), typically observed between $-15.0$ and $+10.0+$ for `BAAI/bge-reranker-base`.
- **Documented in Code**:
  - `core/rerank.py:10`: `RERANK_MARGIN = 8.0`
  - `core/rerank.py:11`: `RERANK_FLOOR = -15.0`
  - `core/rerank.py:180`: *"bge-reranker-base scores are raw logits, but higher values always indicate stronger relevance"*.

### Whether Scores Reach Client Routes
- Per-chunk reranker scores for individual passages do **not** reach `main.py` `/ask` (`QueryResponse`) or `/api/chat/stream` (`result_data`), nor are they included in `citations_map`.
- Only the score of the top-ranked passage (`idx == 0`) is extracted as `top_score`.
- `top_score` reaches only:
  1. `pending_responses[response_id]["top_score"]` in `main.py:741` and `main.py:949` (read by `save_to_cache` for guardrail evaluation).
  2. Diagnostic console logs / print statements (e.g., `core/rerank.py:130`, `core/rerank.py:181`, `core/semantic_cache.py:136`).

---

## 2. Path of POST /cache/confirm

### Function Flow
1. **Endpoint Handler**: `confirm_cache(payload: CacheConfirmRequest, request: Request)` ([main.py:526-556](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L526-L556)).
2. **Pending Entry Retrieval**:
   - `entry = pending_responses.pop(payload.response_id, None)` ([main.py:534](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L534)). If `entry is None`, raises HTTP 404 (`"Response ID not found or already confirmed."`).
3. **Role & Ownership Verification**:
   - Lines 538-542: If caller role is not `"admin"`, verifies `entry.get("user_id") == requester.get("user_id")`. Raises HTTP 403 if mismatched.
4. **Cache Execution**:
   - Lines 544-550: Calls `save_to_cache(entry["embeddings"], entry["question"], entry["response"], document_filter=entry["document_filter"], top_score=entry["top_score"])`.
5. **Activity Logging**:
   - Line 552: Calls `_log_user_action(request, "cache_confirm", f"response_id={payload.response_id}")`.
6. **Response**:
   - Line 553: Returns `{"status": "saved", "response_id": payload.response_id}`.

### What is Written to Qdrant `search_cache`
In `core/semantic_cache.py` `save_to_cache` ([core/semantic_cache.py:113-186](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/semantic_cache.py#L113-L186)):
- **Guardrails Pre-check**:
  - Lines 121-132: Skips if response contains fallback phrases (`"cannot find"`, `"no relevant source"`, `"i cannot find the answer"`, `"no answer could be generated"`, `"an error occurred"`).
  - Lines 134-137: Skips if `top_score is not None and top_score < -4.0`.
  - Lines 139-164: Skips if Markdown table fallback cell ratio > 35%.
- **Vector Embedding**:
  - Line 165: `query_vector = embeddings.embed_query(BGE_PREFIX + query_text)` where `BGE_PREFIX = "Represent this sentence for searching relevant passages: "` (384-dimensional dense vector).
- **Point ID Scheme**:
  - Line 166: `point_id = str(uuid.uuid4())` (standard random UUID v4 string).
- **Point Structure & Payload Fields**:
  - Lines 172-180: Upserted to collection `"search_cache"` via `models.PointStruct`:
    - `id`: `point_id` (str, UUID v4)
    - `vector`: `query_vector` (List[float], length 384)
    - `payload`:
      - `"query"`: `query_text` (str)
      - `"response"`: `response_text` (str)
      - `"document_filter"`: `document_filter` (Optional[str], string of doc_id or comma-separated doc_ids)

### Creation, Storage, and Expiration of `pending_responses`
- **Creation**:
  - In `main.py` `ask_question` ([main.py:735-743](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L735-L743)):
    ```python
    response_id = str(uuid.uuid4())
    pending_responses[response_id] = {
        "embeddings": embeddings,
        "question": question,
        "response": formatted_response,
        "document_filter": doc_filter_key,
        "top_score": top_score,
        "user_id": user_id,
    }
    ```
  - In `main.py` `chat_stream` ([main.py:943-951](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L943-L951)): identical dictionary creation.
- **Storage**:
  - [main.py:491](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L491): `pending_responses: Dict[str, Dict[str, Any]] = {}` (global in-memory Python dictionary).
- **Expiration**:
  - Popped on confirmation: `pending_responses.pop(payload.response_id, None)` ([main.py:534](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L534)).
  - No background task, TTL timer, or eviction policy exists. Entries persist in process RAM until popped or until process termination/restart ([main.py:489-490](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L489-L490)).

---

## 3. Cache Lookup Path (core/semantic_cache.py)

### Function Names
- `check_cache(embeddings, query_text, threshold=0.92, document_filter: str = None)` ([core/semantic_cache.py:81-111](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/semantic_cache.py#L81-L111)).
- Called from:
  - `main.py:585` in `ask_question`.
  - `main.py:795` in `chat_stream`.

### Similarity Threshold
- Default parameter: `threshold=0.92` ([core/semantic_cache.py:81](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/semantic_cache.py#L81)).
- Passed explicitly: `threshold=0.92` in `main.py:585` and `main.py:795`.
- Evaluated at `core/semantic_cache.py:105`: `if top_match.score >= threshold:`.

### Filters Applied
- [core/semantic_cache.py:88-92](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/semantic_cache.py#L88-L92):
  ```python
  search_filter = None
  if document_filter:
      search_filter = models.Filter(
          must=[models.FieldCondition(key="document_filter", match=models.MatchValue(value=document_filter))]
      )
  ```
- Evaluated against Qdrant keyword index on payload field `"document_filter"` (created in `init_cache_collection` at [core/semantic_cache.py:72-76](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/semantic_cache.py#L72-L76)).
- Filter key generation in `main.py:571` & `main.py:790`:
  `doc_filter_key = ",".join(sorted(payload.selected_doc_ids)) if payload.selected_doc_ids else payload.document_id`.

### What a Cache Hit Returns
- [core/semantic_cache.py:107](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/semantic_cache.py#L107):
  `return top_match.payload.get("response"), top_match.score` (tuple of `(cached_response: str, score: float)`).
- If no hit or score < threshold: `return None, 0.0` ([core/semantic_cache.py:111](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/semantic_cache.py#L111)).

### How the "cached" Flag is Set
- **In `POST /ask`**:
  - Cache hit path ([main.py:596, 603](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L596)):
    - Saved to caller history: `chat_history_store[user_id].append({..., "cached": True})`.
    - Returned in HTTP response: `QueryResponse(response=cached_response, cached=True, ...)`.
  - Cache miss path ([main.py:751, 765](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L751)):
    - Saved to caller history: `chat_history_store[user_id].append({..., "cached": False})`.
    - Returned in HTTP response: `QueryResponse(response=formatted_response, cached=False, ...)`.
- **In `POST /api/chat/stream`**:
  - Cache hit path ([main.py:797-803](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L797-L803)):
    - Yields SSE event: `data: {"type": "cached", "response": cached_response, "cached": True, "logs": [...]}\n\n`.
  - Cache miss path ([main.py:956](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L956)):
    - Yields SSE event: `data: {"type": "result", "response": formatted_response, "cached": False, ...}\n\n`.

---

## 4. Streaming Path (/api/chat/stream)

### Handler and Processing Steps
- **Endpoint**: `chat_stream(payload: QueryRequest, request: Request)` ([main.py:778-963](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L778-L963)).
- **Event Generator**: `event_generator()` ([main.py:789-961](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L789-L961)).

### Where Final Answer and Citations are Assembled
1. **Agent Invocation**:
   - [main.py:819-828](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L819-L828): `state = await loop.run_in_executor(None, lambda: agent_app.invoke(...))` runs the synchronous LangGraph RAG pipeline in a thread pool executor.
2. **State Extraction**:
   - [main.py:835-837](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L835-L837):
     `response_text = state.get("response", "No answer could be generated.")`
     `retrieved_chunks = state.get("retrieved_chunks", [])`
3. **Lookup Construction**:
   - [main.py:840-854](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L840-L854): Iterates `retrieved_chunks`, populating `chunk_lookup[chunk_id]` and `source_idx_lookup[idx + 1]`.
4. **Citation Replacement and Map Generation**:
   - [main.py:860-879](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L860-L879): `get_or_create_citation_num(c_payload)` assigns sequential citation numbers and constructs `citations_map`.
   - [main.py:881-926](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L881-L926): `replace_citation(match)` parses bracketed references.
   - [main.py:931-934](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L931-L934): Normalizes fullwidth Unicode bracket characters to standard ASCII brackets `[` and `]`.
   - [main.py:937-941](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L937-L941): Formats final answer via `formatted_response = re.sub(r'\[([^\]]+)\]', replace_citation, response_text)`.
5. **Pending Cache Registration**:
   - [main.py:943-951](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L943-L951): Assigns `pending_responses[response_id]`.

### Events Sent Over SSE
- **Media Type**: `text/event-stream` ([main.py:963](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L963)).
- **Event 1 (Optional - Cache Hit only)** ([main.py:797-803](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L797-L803)):
  ```json
  {"type": "cached", "response": "<text>", "cached": true, "logs": ["System: Answer retrieved directly from semantic cache..."]}
  ```
- **Events 2–6 (Cache Miss - Workflow Stepper Events)**:
  - Step 1 ([main.py:809](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L809)):
    `{"type": "step", "step": 1, "phase": "scope", "title": "Identifying Entity & Fiscal Period", "details": "Targeting workspace audit catalog..."}`
  - Step 2 ([main.py:812](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L812)):
    `{"type": "step", "step": 2, "phase": "planner", "title": "Structuring Audit Review Areas", "details": "Decomposing query into audit focus areas..."}`
  - Step 3 ([main.py:815](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L815)):
    `{"type": "step", "step": 3, "phase": "retrieval", "title": "Retrieving Audit Schedules & CARO Clauses", "details": "Searching Key Audit Matters & Annexures..."}`
  - Step 4 ([main.py:830](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L830)):
    `{"type": "step", "step": 4, "phase": "reranking", "title": "Cross-Referencing Disclosures & Financial Figures", "details": "Validating exact numbers & Note references..."}`
  - Step 5 ([main.py:833](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L833)):
    `{"type": "step", "step": 5, "phase": "synthesis", "title": "Compiling Grounded Audit Report", "details": "Formulating verified, cited audit conclusion..."}`
- **Event 7 (Final Result)** ([main.py:953-961](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L953-L961)):
  ```json
  {
    "type": "result",
    "response": "<formatted_response>",
    "cached": false,
    "logs": ["..."],
    "citations_map": { ... },
    "response_id": "<uuid>"
  }
  ```
- *Note*: Token streaming is not implemented; text is emitted in one payload within `"result"`.

---

## 5. How citations_map is Built and What Each Entry Contains

### Assembly Mechanism
- **Code Locations**: [main.py:646-731](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L646-L731) (`/ask`) and [main.py:856-941](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L856-L941) (`/api/chat/stream`).
- **Indices Built**:
  - `chunk_lookup[chunk_id] = point.payload`
  - `source_idx_lookup[idx + 1] = point.payload`
- **Dynamic Number Allocation**:
  - `get_or_create_citation_num(c_payload)` checks `cid = c_payload.get("chunk_id") or str(uuid.uuid4())`.
  - If `cid` is already assigned, returns `cid_to_num[cid]`.
  - Otherwise, assigns `num = str(citation_counter)`, increments `citation_counter += 1`, and creates `citations_map[num]`.
- **Parsing**:
  - Resolves 3 formats:
    1. 36-character UUID strings (`[a-f0-9-]{36}`).
    2. `[SOURCE N]` or `[uuid-N]`.
    3. Direct digit reference `[N]`.

### Entry Contents
Each value in `citations_map` is keyed by its 1-based string citation number (`"1"`, `"2"`, etc.) and contains ([main.py:659-668, 869-878](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L659-L668)):
```python
{
    "chunk_id": cid,                                     # str (UUID)
    "doc_name": doc_label,                               # str (doc_name or source_file, default "Doc")
    "entity_name": c_payload.get("entity_name", "Unknown Entity"), # str
    "fiscal_year": c_payload.get("fiscal_year", "N/A"), # str
    "source_file": c_payload.get("source_file"),         # Optional[str]
    "page": c_payload.get("page"),                       # Optional[int] (1-based)
    "text": c_payload.get("text"),                       # Optional[str]
    "bbox": c_payload.get("bbox", [])                    # List[float] bounding box coordinates
}
```

---

## 6. Document Cache Linking and Invalidation Functions

### Linking Mechanism
- A cache entry is linked to document identification via the `"document_filter"` payload field in Qdrant collection `"search_cache"`.
- When an answer is submitted to cache ([main.py:544-550](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L544-L550)), `document_filter` is saved directly into Qdrant point payload ([core/semantic_cache.py:178](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/semantic_cache.py#L178)).
- A keyword payload index exists on `"document_filter"` in `"search_cache"` ([core/semantic_cache.py:72-76](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/semantic_cache.py#L72-L76)).

### Deletion Functions Executed Today
1. **`delete_single_document(doc_id: str, request: Request)`** ([main.py:1192-1220](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L1192-L1220)):
   - Handles route `DELETE /documents/{doc_id}`.
   - Line 1214: Calls `clear_cache(document_filter=doc_id)`.
2. **`upload_document(...)`** ([main.py:1005-1188](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L1005-L1188)):
   - Handles route `POST /upload`.
   - Lines 1086-1087: During file overwrite/re-upload, invalidates stale cache:
     ```python
     clear_cache(document_filter=filename)
     clear_cache(document_filter=doc_id)
     ```
3. **`api_clear_cache(payload: ClearCacheRequest, request: Request)`** ([main.py:516-524](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L516-L524)):
   - Handles route `POST /clear-cache`.
   - Line 518: Calls `clear_cache(document_filter=payload.document_id)`.
4. **`clear_cache(document_filter: str = None)`** in `core/semantic_cache.py` ([core/semantic_cache.py:218-246](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/core/semantic_cache.py#L218-L246)):
   - Lines 224-235: Executes Qdrant point deletion on `"search_cache"`:
     ```python
     client.delete(
         collection_name=cache_collection_name,
         points_selector=models.FilterSelector(
             filter=models.Filter(
                 must=[models.FieldCondition(key="document_filter", match=models.MatchValue(value=document_filter))]
             )
         )
     )
     ```
   - If `document_filter is None` (lines 242-243), deletes and recreates the entire `"search_cache"` collection.
5. **`clear_documents(request: Request)`** ([main.py:1224-1275](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/main.py#L1224-L1275)):
   - Handles route `DELETE /documents`.
   - Lines 1237-1247: Deletes and recreates the `"search_cache"` collection.

---

## 7. Frontend Locations Rendering Confirm Answer & Cached Response

### static/app.html
- Neither the "Confirm Answer" button nor the "Cached Response" label is statically defined in `static/app.html`.
- `static/app.html` provides only the dynamic parent container:
  - Lines 126-129 ([static/app.html:126-129](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/app.html#L126-L129)):
    ```html
    <div class="messages-container" id="messages-container">
      <div class="messages-inner" id="messages-inner">
        <!-- Messages get appended here dynamically -->
      </div>
    </div>
    ```

### static/js/app.js
1. **Cached-Response Label (`.cache-badge`)**:
   - **Generation**:
     - [static/js/app.js:962-965](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/app.js#L962-L965):
       ```javascript
       let cacheBadge = '';
       if (cached) {
         cacheBadge = '<div class="cache-badge" style="display:inline-flex;align-items:center;gap:6px;font-size:12px;color:var(--text-muted,#aaa);background:rgba(255,255,255,0.06);padding:3px 8px;border-radius:12px;margin-bottom:8px;">⚡ Cached Response</div>';
       }
       ```
     - Line 1004: Injected into AI message template string `${cacheBadge}` above the response text.
   - **Call Sites**:
     - Line 259 (History sidebar thread restore): `appendAIMessage(threadData.response, threadData.logs, threadData.cached, threadData.citationsMap, threadData.question)`
     - Line 710 (Non-streaming POST /ask response): `appendAIMessage(data.response, data.logs, data.cached, data.citations_map, query, data.response_id || null)`
     - Line 739 (SSE streaming cached event): `appendAIMessage(event.response, event.logs || [], true, {}, query)`

2. **Confirm Answer Button (`.btn-confirm-cache`)**:
   - **HTML Template Rendering**:
     - [static/js/app.js:984-989](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/app.js#L984-L989):
       ```javascript
       ${(!cached && responseId && (!window.AuditAuth || !window.AuditAuth.currentUser || window.AuditAuth.currentUser()?.role !== 'user')) ? `
       <button class="btn-confirm-cache" data-response-id="${escapeHtml(responseId)}" title="Save this answer to the semantic cache for future queries" style="background:rgba(16,185,129,0.12);border:1px solid rgba(16,185,129,0.4);color:#10b981;padding:5px 12px;border-radius:6px;font-size:12px;font-weight:600;cursor:pointer;display:inline-flex;align-items:center;gap:5px;transition:all 0.2s ease;">
         <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>
         <span class="confirm-text">Confirm Answer (Save to Cache)</span>
       </button>
       ` : ''}
       ```
   - **Click Event Handler**:
     - [static/js/app.js:1072-1110](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/app.js#L1072-L1110):
       - Line 1074: `confirmBtn.addEventListener('click', async () => { ... })`
       - Line 1084: Sends `POST /cache/confirm` with payload `JSON.stringify({ response_id: rid })`.
       - Lines 1095-1101: On successful response, mutates button style and sets `.confirm-text` to `"Saved to Cache"`.

3. **Role-Based Suppression**:
   - In [static/js/auth.js:167-171](file:///c:/Users/mjyot/OneDrive/Desktop/AuditMind/static/js/auth.js#L167-L171) (`applyRoleUI`):
     ```javascript
     if (user.role === 'user') {
       // Hide Confirm Answer (Save to Cache) button for user role
       document.querySelectorAll('.btn-confirm-cache').forEach(el => {
         el.style.display = 'none';
       });
     }
     ```
