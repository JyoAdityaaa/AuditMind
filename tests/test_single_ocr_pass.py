"""
tests/test_single_ocr_pass.py — Regression & behavioral tests for single-pass OCR ingestion.

Verifies that process_ingest_job() reads each OCR-requiring page at most once per upload
via chunk_document() -> ocr_document(), preserves progress/limit/cleanup behavior, skips
already-cached pages on re-upload (while exposing any uncached fallback pages), and avoids
any real network, cache, database, or log side effects.
"""

import io
import os
import socket
import sys
import threading
import time
import types
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import fitz
import pytest

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Prevent import-time network side effects in core.search / core.semantic_cache if imported fresh
_IMPORT_ENV_DEFAULTS = {
    "TESTING": "1",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "QDRANT_URL": "",
    "QDRANT_API_KEY": "",
    "GEMINI_API_KEY": "",
    "GOOGLE_API_KEY": "",
    "GROQ_API_KEY": "",
    "VISION_FALLBACK_PAGES": "",
}
_PRE_IMPORT_ENV: Dict[str, Optional[str]] = {}
_DEFERRED_CORE_IMPORT = "core.search" not in sys.modules
if _DEFERRED_CORE_IMPORT:
    for _k, _v in _IMPORT_ENV_DEFAULTS.items():
        _PRE_IMPORT_ENV[_k] = os.environ.get(_k)
        os.environ[_k] = _v

import core.chunker as chunker_mod
import core.db as db_mod
import core.ingest_jobs as ingest_jobs_mod
import core.ocr as ocr_mod
import core.ocr_rapid as ocr_rapid_mod
from core.ingest_jobs import create_job, get_job, process_ingest_job

if _DEFERRED_CORE_IMPORT:
    for _k, _orig in _PRE_IMPORT_ENV.items():
        if _orig is None:
            os.environ.pop(_k, None)
        else:
            os.environ[_k] = _orig


# ---------------------------------------------------------------------------
# Helpers: synthetic documents (200-DPI crisp scanned raster, native, mixed, rotated, blank, txt)
# ---------------------------------------------------------------------------

def _render_text_page_to_png(lines: List[str], width: float = 595.0, height: float = 842.0, dpi: int = 200, rotate_deg: int = 0) -> bytes:
    """Renders crisp Helvetica text lines onto an in-memory PDF page and rasterizes to PNG bytes."""
    src_doc = fitz.open()
    pg = src_doc.new_page(width=width, height=height)
    y = 72
    for line in lines:
        pg.insert_text((54, y), line, fontsize=13, fontname="helv", color=(0, 0, 0))
        y += 28
        if y > height - 54:
            break
    mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    if rotate_deg:
        mat = mat.prerotate(rotate_deg)
    pix = pg.get_pixmap(matrix=mat, alpha=False)
    png_bytes = pix.tobytes("png")
    src_doc.close()
    return png_bytes


def _add_scanned_page(doc: fitz.Document, lines: List[str], dpi: int = 200, rotate_deg: int = 0) -> None:
    png_bytes = _render_text_page_to_png(lines, dpi=dpi, rotate_deg=rotate_deg)
    if rotate_deg in (90, 270):
        page = doc.new_page(width=842.0, height=595.0)
    else:
        page = doc.new_page(width=595.0, height=842.0)
    page.insert_image(page.rect, stream=png_bytes)


def _add_native_page(doc: fitz.Document, paragraphs: List[str]) -> None:
    page = doc.new_page(width=595.0, height=842.0)
    y = 72
    for para in paragraphs:
        page.insert_text((54, y), para, fontsize=11, fontname="helv", color=(0, 0, 0))
        y += 24


def make_scanned_pdf(path: Path, pages_lines: List[List[str]]) -> None:
    doc = fitz.open()
    for lines in pages_lines:
        _add_scanned_page(doc, lines)
    doc.save(str(path))
    doc.close()


def make_selectable_pdf(path: Path, pages_paragraphs: List[List[str]]) -> None:
    doc = fitz.open()
    for paras in pages_paragraphs:
        _add_native_page(doc, paras)
    doc.save(str(path))
    doc.close()


def make_mixed_pdf(path: Path) -> None:
    """Page 1 = native selectable (>= 250 chars), Page 2 = scanned raster, Page 3 = blank."""
    doc = fitz.open()
    _add_native_page(
        doc,
        [
            "INDEPENDENT AUDITOR REPORT - NATIVE PAGE ONE",
            "We have audited the standalone financial statements of Acme Infrastructure Limited for FY 2025-26.",
            "Total Revenue from Operations stood at Rs. 4,520.50 Crores while Net Profit after Tax was Rs. 312.80 Crores.",
            "Management is responsible for preparation of financial statements in accordance with Ind AS standards.",
        ],
    )
    _add_scanned_page(
        doc,
        [
            "SCANNED ANNEXURE BALANCE SHEET PAGE TWO",
            "Property Plant and Equipment 1850000",
            "Cash and Cash Equivalents 245000",
            "Trade Receivables Current 610000",
            "Total Non Current Liabilities 920000",
            "Firm Regn No 113817W Chartered Accountants",
        ],
    )
    doc.new_page(width=595.0, height=842.0)  # Blank page 3
    doc.save(str(path))
    doc.close()


def make_rotated_scanned_pdf(path: Path) -> None:
    """Creates a 1-page scanned PDF rotated 90 degrees with clear readable lines."""
    lines = [
        f"Audit Line {i:02d}: Revenue Verification Account Code {1000 + i * 37} Amount {25000 + i * 111}"
        for i in range(1, 22)
    ]
    doc = fitz.open()
    _add_scanned_page(doc, lines, dpi=200, rotate_deg=90)
    doc.save(str(path))
    doc.close()


def make_blank_pdf(path: Path, num_pages: int = 1) -> None:
    doc = fitz.open()
    for _ in range(num_pages):
        doc.new_page(width=595.0, height=842.0)
    doc.save(str(path))
    doc.close()


# ---------------------------------------------------------------------------
# Reader spy & full isolation environment
# ---------------------------------------------------------------------------

class ReaderSpy:
    """Thread-safe instrumentation counting ocr_page dispatches and real engine reads per page."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch):
        self._lock = threading.Lock()
        self._tls = threading.local()

        self.dispatch_calls: Dict[int, int] = {}
        self.rapid_exec_calls: Dict[int, int] = {}
        self.tesseract_exec_calls: Dict[int, int] = {}
        self.page_engines: Dict[int, List[str]] = {}
        self.progress_events: List[Tuple[Optional[str], Optional[int], Optional[int], float]] = []

        orig_ocr_page = ocr_mod.ocr_page
        orig_run_rapid = ocr_rapid_mod.run_rapid_ocr_page
        orig_tess_page = ocr_mod._ocr_page_tesseract
        orig_update_job = ingest_jobs_mod.update_job
        orig_image_to_data = ocr_mod.pytesseract.image_to_data if ocr_mod.pytesseract else None

        spy = self

        def wrapped_ocr_page(page, *args, **kwargs):
            p_idx = getattr(page, "number", 0)
            prev_page = getattr(spy._tls, "page_idx", None)
            prev_tess_ran = getattr(spy._tls, "tess_ran", False)
            spy._tls.page_idx = p_idx
            spy._tls.tess_ran = False
            with spy._lock:
                spy.dispatch_calls[p_idx] = spy.dispatch_calls.get(p_idx, 0) + 1
            try:
                res = orig_ocr_page(page, *args, **kwargs)
                engine = (res.quality or {}).get("engine") or "tesseract"
                with spy._lock:
                    spy.page_engines.setdefault(p_idx, []).append(engine)
                return res
            finally:
                spy._tls.page_idx = prev_page
                spy._tls.tess_ran = prev_tess_ran

        def wrapped_run_rapid(page, *args, **kwargs):
            p_idx = getattr(page, "number", getattr(spy._tls, "page_idx", 0))
            with spy._lock:
                spy.rapid_exec_calls[p_idx] = spy.rapid_exec_calls.get(p_idx, 0) + 1
            return orig_run_rapid(page, *args, **kwargs)

        def wrapped_tess_page(page, *args, **kwargs):
            p_idx = getattr(page, "number", getattr(spy._tls, "page_idx", 0))
            prev_in_tess = getattr(spy._tls, "in_tess", False)
            prev_tess_ran = getattr(spy._tls, "tess_ran", False)
            spy._tls.in_tess = True
            spy._tls.tess_ran = False
            try:
                return orig_tess_page(page, *args, **kwargs)
            finally:
                if getattr(spy._tls, "tess_ran", False):
                    with spy._lock:
                        spy.tesseract_exec_calls[p_idx] = spy.tesseract_exec_calls.get(p_idx, 0) + 1
                spy._tls.in_tess = prev_in_tess
                spy._tls.tess_ran = prev_tess_ran

        def wrapped_image_to_data(*args, **kwargs):
            if getattr(spy._tls, "in_tess", False):
                spy._tls.tess_ran = True
            return orig_image_to_data(*args, **kwargs)

        def wrapped_update_job(job_id, status=None, stage=None, pages_done=None, pages_total=None, **kwargs):
            res = orig_update_job(
                job_id, status=status, stage=stage, pages_done=pages_done, pages_total=pages_total, **kwargs
            )
            with spy._lock:
                spy.progress_events.append((stage, pages_done, pages_total, time.time()))
            return res

        monkeypatch.setattr(ocr_mod, "ocr_page", wrapped_ocr_page)
        monkeypatch.setattr(ocr_rapid_mod, "run_rapid_ocr_page", wrapped_run_rapid)
        monkeypatch.setattr(ocr_mod, "_ocr_page_tesseract", wrapped_tess_page)
        if orig_image_to_data is not None:
            monkeypatch.setattr(ocr_mod.pytesseract, "image_to_data", wrapped_image_to_data)
        monkeypatch.setattr(ingest_jobs_mod, "update_job", wrapped_update_job)

    def reset_counts(self) -> None:
        with self._lock:
            self.dispatch_calls.clear()
            self.rapid_exec_calls.clear()
            self.tesseract_exec_calls.clear()
            self.page_engines.clear()
            self.progress_events.clear()

    def total_actual_reads(self, page_idx: int) -> int:
        return self.rapid_exec_calls.get(page_idx, 0) + self.tesseract_exec_calls.get(page_idx, 0)

    def fallback_pages_executed(self) -> List[int]:
        """Pages where Tesseract executed on an OCR page when RapidOCR was the configured default."""
        return sorted(p for p, cnt in self.tesseract_exec_calls.items() if cnt > 0)


@pytest.fixture
def isolated_ingest_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """
    Sets up isolated temp data/, db/, logs/, ocr_cache/, doc_cards cache,
    blocks real outbound network calls, and mocks Qdrant, embeddings, and Gemini LLM.
    """
    (tmp_path / "data").mkdir()
    (tmp_path / "db").mkdir()
    (tmp_path / "logs").mkdir()
    (tmp_path / "ocr_cache").mkdir()
    (tmp_path / "core").mkdir()
    (tmp_path / ".cache").mkdir()

    monkeypatch.chdir(tmp_path)

    # Environment isolation
    db_file = str(tmp_path / "db" / "test_ingest.db")
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("SQLITE_DB_PATH", db_file)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("QDRANT_URL", "")
    monkeypatch.setenv("QDRANT_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("VISION_FALLBACK_PAGES", "")
    monkeypatch.setenv("OCR_CACHE_DISABLED", "0")
    monkeypatch.delenv("OCR_ENGINE", raising=False)

    # Cache and path isolation
    monkeypatch.setattr(ocr_mod, "_OCR_CACHE_DIR", str(tmp_path / "ocr_cache"))
    monkeypatch.setattr(chunker_mod, "__file__", str(tmp_path / "core" / "chunker.py"))

    # Temporary SQLite DB
    orig_db_path = db_mod.get_db_path()
    db_mod.set_db_path(db_file)
    db_mod.init_db()
    user_id = db_mod.create_user("test_admin", "hashed_pw_unused", "admin")

    # Block real network sockets (allowing Python internal stdlib socketpair if needed)
    import inspect

    def _is_internal_socketpair() -> bool:
        for frame_info in inspect.stack()[1:6]:
            if frame_info.function == "socketpair" and frame_info.filename.endswith("socket.py"):
                return True
        return False

    def _blocked_connect(*args, **kwargs):
        if _is_internal_socketpair():
            return _ORIG_CONNECT(*args, **kwargs)
        raise RuntimeError(f"Real network call blocked in test: connect{args}")

    def _blocked_connect_ex(*args, **kwargs):
        if _is_internal_socketpair():
            return _ORIG_CONNECT_EX(*args, **kwargs)
        raise RuntimeError(f"Real network call blocked in test: connect_ex{args}")

    def _blocked_create_connection(*args, **kwargs):
        raise RuntimeError(f"Real network call blocked in test: create_connection{args}")

    def _blocked_getaddrinfo(*args, **kwargs):
        raise RuntimeError(f"Real network call blocked in test: getaddrinfo{args}")

    _ORIG_CONNECT = socket.socket.connect
    _ORIG_CONNECT_EX = socket.socket.connect_ex
    monkeypatch.setattr(socket.socket, "connect", _blocked_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked_connect_ex)
    monkeypatch.setattr(socket, "create_connection", _blocked_create_connection)
    monkeypatch.setattr(socket, "getaddrinfo", _blocked_getaddrinfo)

    # Mock Qdrant and record upserted payloads for strict parity/text assertions
    upserted_points: List[Any] = []
    mock_qdrant = MagicMock()
    col_obj = MagicMock()
    col_obj.name = ingest_jobs_mod.QDRANT_COLLECTION
    mock_qdrant.get_collections.return_value.collections = [col_obj]

    def _capture_upsert(collection_name, points, **kwargs):
        upserted_points.extend(points)
        return None

    mock_qdrant.upsert.side_effect = _capture_upsert

    monkeypatch.setattr("qdrant_client.QdrantClient", lambda *a, **kw: mock_qdrant, raising=False)
    monkeypatch.setattr("core.search.client", mock_qdrant, raising=False)
    monkeypatch.setattr("core.semantic_cache.client", mock_qdrant, raising=False)
    monkeypatch.setattr("core.semantic_cache.clear_cache", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr("core.search.ensure_payload_indexes", lambda *a, **kw: None, raising=False)

    # Isolate core.agent_graph cleanly so it never opens real logs/auditmind.log
    if "core.agent_graph" in sys.modules:
        monkeypatch.setattr("core.agent_graph.invalidate_catalog_cache", lambda: None, raising=False)
    else:
        monkeypatch.setitem(
            sys.modules,
            "core.agent_graph",
            types.SimpleNamespace(invalidate_catalog_cache=lambda: None),
        )

    # Mock Embedding model
    dummy_embed = MagicMock()
    dummy_embed.embed_documents.side_effect = lambda texts: [[0.01] * 384 for _ in texts]
    monkeypatch.setattr("core.search.get_embedding_model", lambda: dummy_embed, raising=False)

    # Mock Gemini LLM client cleanly so document card generation makes zero network calls
    dummy_llm = MagicMock()
    dummy_resp = MagicMock()
    dummy_resp.text = '{"company_name": "MockAudit Ltd", "report_date": "2026-03-31", "place": "Mumbai", "auditors": []}'
    dummy_llm.models.generate_content.return_value = dummy_resp
    monkeypatch.setattr("google.genai.Client", lambda *a, **kw: dummy_llm, raising=False)

    spy = ReaderSpy(monkeypatch)

    yield {
        "tmp_path": tmp_path,
        "data_dir": tmp_path / "data",
        "ocr_cache_dir": tmp_path / "ocr_cache",
        "user_id": user_id,
        "spy": spy,
        "upserted_points": upserted_points,
        "mock_qdrant": mock_qdrant,
    }

    db_mod.set_db_path(orig_db_path)


def _run_job(env: Dict[str, Any], filename: str, pages_total: int = 1) -> Dict[str, Any]:
    job_id = f"job-{uuid.uuid4().hex[:10]}"
    create_job(job_id=job_id, user_id=env["user_id"], filename=filename, pages_total=pages_total)
    env["upserted_points"].clear()
    job = get_job(job_id)
    assert job is not None
    process_ingest_job(job)
    final_job = get_job(job_id)
    assert final_job is not None
    return final_job


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_scanned_pdf_ocr_runs_once_per_page(isolated_ingest_env):
    """
    Scanned 2-page PDF: each page must be dispatched to ocr_page once and read once,
    while progress updates stage='ocr' with updated_at per completed page.
    (Fails on main where Stage 2 + Stage 3 dispatch and read every scanned page twice.)
    """
    filename = "scanned_2p.pdf"
    pdf_path = isolated_ingest_env["data_dir"] / filename
    make_scanned_pdf(
        pdf_path,
        [
            ["AUDIT REPORT SCANNED PAGE 1", "Revenue 1234567", "Expenses 765432"],
            ["BALANCE SHEET SCANNED PAGE 2", "Total Assets 9876543", "Net Worth 5432100"],
        ],
    )

    spy: ReaderSpy = isolated_ingest_env["spy"]
    job = _run_job(isolated_ingest_env, filename, pages_total=2)

    assert job["status"] == "done"
    assert job["stage"] == "done"
    assert job["pages_done"] == 2

    # Exactly 1 ocr_page call and 1 actual reader execution per page
    assert spy.dispatch_calls == {0: 1, 1: 1}, f"Expected 1 dispatch/page, got {spy.dispatch_calls}"
    assert spy.total_actual_reads(0) == 1, f"Page 0 actual reads={spy.total_actual_reads(0)}"
    assert spy.total_actual_reads(1) == 1, f"Page 1 actual reads={spy.total_actual_reads(1)}"

    # Progress updates during OCR prevent stale timeout
    ocr_events = [e for e in spy.progress_events if e[0] == "ocr"]
    assert len(ocr_events) == 2
    assert sorted(e[1] for e in ocr_events) == [1, 2]
    assert all(e[2] == 2 for e in ocr_events)


def test_selectable_text_pdf_never_runs_ocr(isolated_ingest_env):
    """Selectable-text PDF executes zero OCR calls."""
    filename = "native_2p.pdf"
    pdf_path = isolated_ingest_env["data_dir"] / filename
    make_selectable_pdf(
        pdf_path,
        [
            [
                "Independent Auditor Report Page One on Standalone Financial Statements of Meridian Steel Ltd.",
                "We audited the balance sheet as of 31 March 2026 and the statement of profit and loss and cash flows.",
                "In our opinion the accompanying financial statements give a true and fair view in conformity with Ind AS.",
            ],
            [
                "Emphasis of Matter and Key Audit Matters Page Two for Meridian Steel Ltd FY 2025-26.",
                "Revenue recognition across long term EPC contracts involves significant management judgment and estimates.",
                "Our audit procedures included testing internal financial controls over financial reporting effectiveness.",
            ],
        ],
    )

    spy: ReaderSpy = isolated_ingest_env["spy"]
    job = _run_job(isolated_ingest_env, filename, pages_total=2)

    assert job["status"] == "done"
    assert spy.dispatch_calls == {}
    assert spy.rapid_exec_calls == {}
    assert spy.tesseract_exec_calls == {}
    assert any(p.payload.get("page") == 2 for p in isolated_ingest_env["upserted_points"])


def test_mixed_pdf_only_ocrs_scanned_pages(isolated_ingest_env):
    """Mixed PDF (page 1 native, page 2 scanned, page 3 blank) reads only page 2 once."""
    filename = "mixed_3p.pdf"
    pdf_path = isolated_ingest_env["data_dir"] / filename
    make_mixed_pdf(pdf_path)

    spy: ReaderSpy = isolated_ingest_env["spy"]
    job = _run_job(isolated_ingest_env, filename, pages_total=3)

    assert job["status"] == "done"
    assert spy.dispatch_calls == {1: 1}, f"Only scanned index 1 should run OCR once, got {spy.dispatch_calls}"
    assert spy.total_actual_reads(0) == 0
    assert spy.total_actual_reads(1) == 1
    assert spy.total_actual_reads(2) == 0


def test_rotated_pdf_ocr_runs_once_per_page(isolated_ingest_env):
    """Rotated 90-deg scanned PDF dispatches ocr_page exactly once per page."""
    filename = "rotated_90.pdf"
    pdf_path = isolated_ingest_env["data_dir"] / filename
    make_rotated_scanned_pdf(pdf_path)

    spy: ReaderSpy = isolated_ingest_env["spy"]
    job = _run_job(isolated_ingest_env, filename, pages_total=1)

    assert job["status"] == "done"
    assert spy.dispatch_calls == {0: 1}, f"Rotated page should be dispatched once, got {spy.dispatch_calls}"
    assert spy.rapid_exec_calls.get(0, 0) == 1


def test_blank_pdf_never_runs_ocr(isolated_ingest_env):
    """Blank PDF dispatches zero OCR calls."""
    filename = "blank_1p.pdf"
    pdf_path = isolated_ingest_env["data_dir"] / filename
    make_blank_pdf(pdf_path, num_pages=1)

    spy: ReaderSpy = isolated_ingest_env["spy"]
    job = _run_job(isolated_ingest_env, filename, pages_total=1)

    assert job["status"] == "failed"
    assert "no readable text" in (job.get("error") or "").lower()
    assert spy.dispatch_calls == {}
    assert spy.rapid_exec_calls == {}
    assert spy.tesseract_exec_calls == {}


def test_plaintext_never_runs_ocr(isolated_ingest_env):
    """Plain text (.txt) upload skips PDF classification and runs zero OCR calls."""
    filename = "notes.txt"
    txt_path = isolated_ingest_env["data_dir"] / filename
    txt_path.write_text(
        "Audit Working Paper Note 1\nRevenue confirmed against ledger entries totaling Rs 550000.\n",
        encoding="utf-8",
    )

    spy: ReaderSpy = isolated_ingest_env["spy"]
    job = _run_job(isolated_ingest_env, filename, pages_total=1)

    assert job["status"] == "done"
    assert spy.dispatch_calls == {}
    assert spy.rapid_exec_calls == {}
    assert spy.tesseract_exec_calls == {}
    all_text = "\n".join(p.payload["text"] for p in isolated_ingest_env["upserted_points"])
    assert "Rs 550000" in all_text


def test_changed_content_same_filename_re_reads_once(isolated_ingest_env):
    """Replacing file bytes under the same filename busts the SHA256 cache and reads the new file once."""
    filename = "quarterly_statement.pdf"
    pdf_path = isolated_ingest_env["data_dir"] / filename

    make_scanned_pdf(pdf_path, [["VERSION ALPHA AUDIT REPORT", "STATEMENT ALPHA ONE HUNDRED"]])
    job1 = _run_job(isolated_ingest_env, filename, pages_total=1)
    assert job1["status"] == "done"
    v1_text = "\n".join(p.payload["text"] for p in isolated_ingest_env["upserted_points"])
    assert "ALPHA" in v1_text.upper()

    spy: ReaderSpy = isolated_ingest_env["spy"]
    spy.reset_counts()

    # Overwrite with distinct scanned content under the SAME filename
    make_scanned_pdf(pdf_path, [["VERSION OMEGA AUDIT REPORT", "STATEMENT OMEGA NINE HUNDRED"]])
    job2 = _run_job(isolated_ingest_env, filename, pages_total=1)
    assert job2["status"] == "done"

    assert spy.dispatch_calls == {0: 1}
    assert spy.total_actual_reads(0) == 1
    v2_text = "\n".join(p.payload["text"] for p in isolated_ingest_env["upserted_points"])
    assert "OMEGA" in v2_text.upper()
    assert "ALPHA" not in v2_text.upper()


def test_reupload_skips_saved_pages_and_reports_fallback_pages(isolated_ingest_env, monkeypatch):
    """
    1. Cold upload of crisp 2p scanned PDF reads each page once and saves RapidOCR cache.
       Re-uploading the exact same PDF dispatches once per page via chunk_pdf but executes
       ZERO actual reader runs for cached pages (all saved pages skipped).
    2. When Page 2 triggers a fallback to Tesseract (simulated <20 lines + exceeded time budget),
       Page 1 is skipped via RapidOCR cache on re-upload, while uncached fallback Page 2 re-runs.
    """
    filename = "reupload_test.pdf"
    pdf_path = isolated_ingest_env["data_dir"] / filename
    make_scanned_pdf(
        pdf_path,
        [
            ["SAVED PAGE ONE HEADER", "Operating Profit 441200", "Auditor Note Clean"],
            ["SAVED PAGE TWO HEADER", "Capital Reserve 882100", "Clean Opinion Stated"],
        ],
    )

    spy: ReaderSpy = isolated_ingest_env["spy"]

    # --- Part A: normal RapidOCR pages cache cleanly and are NOT re-read on re-upload ---
    job_cold = _run_job(isolated_ingest_env, filename, pages_total=2)
    assert job_cold["status"] == "done"
    assert spy.dispatch_calls == {0: 1, 1: 1}
    assert spy.rapid_exec_calls == {0: 1, 1: 1}
    assert spy.tesseract_exec_calls == {}
    cold_chunks = [
        (p.payload["page"], p.payload["text"])
        for p in isolated_ingest_env["upserted_points"]
    ]

    spy.reset_counts()
    job_reupload = _run_job(isolated_ingest_env, filename, pages_total=2)
    assert job_reupload["status"] == "done"
    assert spy.dispatch_calls == {0: 1, 1: 1}
    # Crucial: zero actual reader runs because saved pages hit disk cache
    assert spy.rapid_exec_calls == {}, f"Saved RapidOCR pages should not be read again: {spy.rapid_exec_calls}"
    assert spy.tesseract_exec_calls == {}, f"No fallback execution expected: {spy.tesseract_exec_calls}"
    assert [
        (p.payload["page"], p.payload["text"])
        for p in isolated_ingest_env["upserted_points"]
    ] == cold_chunks

    # --- Part B: budget-fallback page (<20 lines & time budget exceeded) re-runs on re-upload ---
    fallback_pdf = "reupload_with_fallback.pdf"
    make_scanned_pdf(
        isolated_ingest_env["data_dir"] / fallback_pdf,
        [
            ["NORMAL RAPID PAGE ONE", "Total Equity Seven Hundred", "Unqualified Opinion"],
            ["FALLBACK PAGE TWO", "Short Note Budget Test"],
        ],
    )

    orig_run_rapid = ocr_rapid_mod.run_rapid_ocr_page

    def fake_rapid_with_budget_exceeded(page, *args, **kwargs):
        out = orig_run_rapid(page, *args, **kwargs)
        if getattr(page, "number", 0) == 1:
            # Simulates <20 lines & time_budget exceeded -> _ocr_page_rapid falls back to Tesseract
            return None
        return out

    monkeypatch.setattr(ocr_rapid_mod, "run_rapid_ocr_page", fake_rapid_with_budget_exceeded)

    orig_tess = ocr_mod._ocr_page_tesseract
    tess_fallback_calls: List[int] = []

    def tracked_tess(page, *args, **kwargs):
        tess_fallback_calls.append(getattr(page, "number", 0))
        return orig_tess(page, *args, **kwargs)

    monkeypatch.setattr(ocr_mod, "_ocr_page_tesseract", tracked_tess)
    tess_fallback_calls.clear()
    spy.reset_counts()

    job_fb_cold = _run_job(isolated_ingest_env, fallback_pdf, pages_total=2)
    assert job_fb_cold["status"] == "done"
    assert spy.rapid_exec_calls.get(0, 0) == 1
    assert tess_fallback_calls == [1]  # Page index 1 fell back to Tesseract on cold run

    # Re-upload identical fallback_pdf
    tess_fallback_calls.clear()
    spy.reset_counts()
    job_fb_reupload = _run_job(isolated_ingest_env, fallback_pdf, pages_total=2)
    assert job_fb_reupload["status"] == "done"

    # Saved Page 0 is NOT read again (RapidOCR cache hit -> rapid_exec_calls skips page 0),
    # whereas fallback Page 1 was never cached under RapidOCR's cache key and therefore re-runs once.
    assert spy.rapid_exec_calls.get(0, 0) == 0, "Saved Page 0 must not be read again on re-upload"
    assert tess_fallback_calls == [1], f"Expected fallback Page 1 to re-run once, got {tess_fallback_calls}"


def test_page_limit_and_error_cleanup_preserved(isolated_ingest_env, monkeypatch):
    """
    1. OCR_MAX_PAGES check inside chunk_pdf prevents OCR dispatch when exceeded.
    2. Fatal exception in chunk_document cleans up partial Qdrant points and marks job 'failed'.
    """
    filename = "limit_2p.pdf"
    make_scanned_pdf(
        isolated_ingest_env["data_dir"] / filename,
        [["PAGE ONE", "Data 111"], ["PAGE TWO", "Data 222"]],
    )

    monkeypatch.setattr(chunker_mod, "OCR_MAX_PAGES", 1)
    spy: ReaderSpy = isolated_ingest_env["spy"]
    job = _run_job(isolated_ingest_env, filename, pages_total=2)
    assert job["status"] == "failed"
    assert job["pages_done"] == 0
    assert "60" in (job.get("error") or "") or "limit" in (job.get("error") or "").lower()
    assert spy.dispatch_calls == {}, f"Expected 0 OCR calls when OCR_MAX_PAGES exceeded, got {spy.dispatch_calls}"

    # Verify error cleanup path when chunk_document raises
    cleanup_calls: List[str] = []
    monkeypatch.setattr(ingest_jobs_mod, "cleanup_partial_qdrant", lambda fn: cleanup_calls.append(fn))
    monkeypatch.setattr(chunker_mod, "chunk_document", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("Simulated chunk failure")))

    err_job = _run_job(isolated_ingest_env, filename, pages_total=2)
    assert err_job["status"] == "failed"
    assert err_job["stage"] == "failed"
    assert "Simulated chunk failure" in (err_job["error"] or "")
    assert cleanup_calls == [filename]
