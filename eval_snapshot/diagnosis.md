# Ingestion Diagnosis: 41-Page Document Scan

## STEP 1: Log Analysis (auditmind.log, 11:37 - 11:42)
- **a. OCR'd vs Cache Hits**: 31 pages OCR'd, 10 cache hits (pages 6-9, 11-14, 19, 20). Cumulative reported OCR time summed across pages: **367 seconds** (wall clock ~203s across 2 threads).
- **b. Pass 2 Evaluation**: Pass 2 ran on **31 pages** (100% of OCR'd pages). Selected: **21**, Retained Pass 1: **10**. Average gain in high-confidence numeric tokens when selected: **3.62 tokens**.
- **c. Re-recognition**: **15 pages** hit the 15-attempt cap (pages 21, 22, 24-32, 34-37). Total attempted: **292**, accepted: **65** (22.3% acceptance rate). Estimated time spent on re-recognition: **114.2 seconds**.
- **d. 20s Time Budget**: Pages **38** (20s) and **40** (24s) hit the 20s budget and stopped re-recognition.
- **e. Weak Pages (21–38 & 40)**: Spent **283s** out of 367s (**77.1%** of total OCR time). Mean confidence: **66.03%**.
- **f. Cold Run Estimate**: Average readable page OCR time is 7.20s. Cold run adds 10 * 7.20s = 72s thread time. Total cold OCR thread time: **439.0s** (~219.5s wall clock on 2 threads). Total cold ingestion pipeline wall clock: **~273 seconds** (~4.5 minutes).

---

## STEP 2: Code Reading
- **a. Stale Check & Timestamps (`core/ingest_jobs.py`)**:
  - Stale check is in `get_job()` (`core/ingest_jobs.py:57-73`); runs on client status read, NOT in a background loop.
  - `updated_at` written at job creation (`line 37`), worker pickup (`line 180`), timeout (`line 63`), and stage changes (`lines 216, 223, 225, 228, 231, 239, 246, 377`). Not updated during OCR/chunking.
  - Worker never checks its own job status before stages or before Qdrant write.
  - Qdrant delete at 11:40:49 ran via `cleanup_partial_qdrant()` in `get_job:68` on 181.1s timeout.
  - Qdrant delete at 11:41:50 ran via `process_ingest_job:257-267` in worker before upserting.
- **b. OCR Triggers (`core/ocr.py`)**:
  - Pass 2 trigger (`ocr.py:946-951`): `pass1_mean_conf < 85.0 or pass1_num_low_ratio > 0.10 or len(words1) < 20` when `time.time() - t0 < time_budget`.
  - Numeric low-conf ratio (`ocr.py:888-890`): Numerator = count of tokens with `\d` and conf < 80.0; Denominator = total tokens with `\d`; Numeric token = `re.search(r'\d', w['text'])`.
  - Re-recognition selection (`ocr.py:581-587`): `line_conf < 75.0 or has_low_conf_num` (where low-conf num has `conf < 80.0`), skipping prior gain < 5.0, capped at 15 lowest-confidence lines.
- **c. Document Card to Qdrant Upsert Path**:
  1. `generate_document_card()` (Gemini API POST) -> 2. `chunk_pdf()` builds chunk dicts -> 3. `update_job(stage="embed")` -> 4. `get_embedding_model()` lazy load -> 5. `embed_documents()` -> 6. `update_job(stage="index")` -> 7. `QdrantClient` init -> 8. Qdrant delete old points -> 9. PointStruct assembly -> 10. Qdrant upsert -> 11. Cache clear -> 12. Warning compilation -> 13. `update_job(status="done")`.
- **d. Warnings in SQLite (`db/auditmind.db`)**:
  - `warnings_json` is saved in `ingest_jobs` row for job `0f40c967-b322-4369-8cba-9067e8a3ff28`.
  - Total warnings: **48** (34 "numbers flagged unreliable", 14 "mean OCR confidence under 70", 0 "zero words read").

---

## STEP 3: Measurements
- **a. Embedding Model**:
  - Model load time: **22.49s** (`BAAI/bge-small-en-v1.5` cold load).
  - Encode 62 chunks (~890 chars): **3.35s**.
  - Total embedding time: **25.84s** (matches 24.3s gap from 11:41:26 to 11:41:50).
- **b. Page Dimensions & DPI**:
  - Page 3: 555x759 px, 8.26 x 11.69 in (595x842 pt), `effective_dpi = 67.2`.
  - Page 22: 555x735 px, 8.26 x 11.69 in (595x842 pt), `effective_dpi = 67.2`.
  - Page 38: 1050x1646 px, 8.26 x 11.69 in (595x842 pt), `effective_dpi = 127.1`.
  - `effective_dpi` formula `max_pixel_width / (width_pts / 72)` is **correctly computed**.
  - Resolution difference: **No**. Both pages 1–20 and 21–38 share base 555 px width (~67.2 DPI) with occasional 1150 px pages (e.g. p5=139.9 DPI, p21=138.9 DPI). Weakness is scan/contrast quality, not DPI.

---

## STEP 4: Diagnosis Report

| ID | Symptom | Evidence | Root Cause (Status) | Seconds Wasted | One-Line Fix | Risk of the Fix |
|---|---|---|---|---|---|---|
| 1 | Low-payoff selective re-recognition | `ocr.py:598`, log 11:37:54-11:40:55 | Low-gain re-recognition runs up to 15 times/page with 22% accept rate (**CONFIRMED**) | ~57s wall (114s thread) | Tighten trigger to conf < 65 and reduce cap to 5 lines | Marginal drop in OCR edge-case recall |
| 2 | Premature job failure & duplicate delete | `ingest_jobs.py:57`, log 11:40:46 | Monolithic OCR lacks progress callback, triggering 180s stale check (**CONFIRMED**) | ~203s (stalled UI) | Pass progress callback from ingest worker to OCR and raise stale limit | Minimal; requires atomic SQL update |
| 3 | Unnecessary Pass 2 on 100% of pages | `ocr.py:946`, log 11:37:53-11:41:11 | Trigger threshold `num_low_ratio > 0.10` fires even on 92% conf pages (**CONFIRMED**) | ~35s wall (70s thread) | Raise pass 2 trigger to `num_low_ratio > 0.25` or mean conf < 80 | Small risk of missing minor number fixes |
| 4 | 24s freeze before Qdrant write | `ingest_jobs.py:240`, timing test | Embedding model loaded lazily inside ingestion worker rather than on startup (**CONFIRMED**) | 22.5s | Warm up embedding model at application startup | ~22s added to server boot time |
| 5 | Pass 2 rejected on 10 weak pages | `ocr.py:974`, log 11:38:03-11:40:53 | Ruling line preprocessing degrades low-contrast scans, causing pass 1 retention (**HYPOTHESIS**) | ~15s wall (30s thread) | Only apply ruling line removal if table ruling lines are actually detected | Slightly lower score on clean bordered tables |

### Cold-Run Estimate & Stage Time Budget
- **Cold-Run Estimate (0% cache)**: **~273s wall clock** (~4.5 min) on 2 workers (439s cumulative OCR thread time).
- **Time Budget Table (Actual Run)**:

| Pipeline Stage | Wall Clock Time (s) | Notes |
|---|---|---|
| Classify (41 pages) | 4.4s | PyMuPDF page scan and DPI computation |
| OCR (31 OCR + 10 cache) | 203.0s | 2 threads (367s CPU time; 114s in re-recognition) |
| Chunking & Prep | 6.0s | PyMuPDF block parsing, table skip, text assembly |
| Document Card | 8.5s | Gemini API HTTP call |
| Embed (62 chunks) | 25.8s | 22.5s cold model load + 3.35s encoding |
| Index & Qdrant Upsert | 4.3s | Delete old chunks + upsert 62 points |
| **Total Ingestion Pipeline** | **252.0s** | UI failed at 181.1s due to issue ID 2 |
