"""
tests/test_incomplete_ingest.py — Regression tests for incomplete extraction /
>60-page OCR rejection and preservation of existing good indexed documents.

All tests run strictly offline using temporary SQLite DB, temporary data/
and ocr_cache/ directories, in-memory Qdrant (:memory:), and mocked embeddings/LLM.
"""

import hashlib
import inspect
import logging
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock

import fitz
import pytest

logging.basicConfig(handlers=[logging.NullHandler()], level=logging.INFO, force=True)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

_IMPORT_ENV_DEFAULTS = {
    "TESTING": "1",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "QDRANT_URL": "http://localhost:6333",
    "QDRANT_API_KEY": "test-key",
    "GROQ_API_KEY": "test-groq-key",
    "GEMINI_API_KEY": "test-gemini-key",
}
_PRE_ENV: Dict[str, Any] = {}
for _k, _v in _IMPORT_ENV_DEFAULTS.items():
    if _k not in os.environ:
        _PRE_ENV[_k] = None
        os.environ[_k] = _v

import core.agent_graph as agent_graph_mod
import core.chunker as chunker_mod
import core.db as db_mod
import core.ingest_jobs as ingest_jobs_mod
import core.ocr as ocr_mod
import core.semantic_cache as cache_mod
import main
from core.auth import hash_password
from qdrant_client import QdrantClient, models as qmodels
from starlette.datastructures import UploadFile
from starlette.requests import Request
from fastapi import HTTPException
from fastapi.responses import JSONResponse

for _k, _orig in _PRE_ENV.items():
    if _orig is None:
        os.environ.pop(_k, None)


def _make_scanned_pdf(path: Path, num_pages: int, prefix: str = "SCAN") -> bytes:
    """Create a multi-page scanned PDF classified as 'ocr' (<200 chars text, >=50% image coverage)."""
    import io
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (600, 800), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((40, 80), f"{prefix} Audit Statement", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    doc = fitz.open()
    for i in range(num_pages):
        page = doc.new_page(width=595, height=842)
        page.insert_image(page.rect, stream=img_bytes)
    doc.save(str(path))
    doc.close()
    return path.read_bytes()


def _make_native_text_pdf(path: Path, num_pages: int, prefix: str = "NATIVE") -> bytes:
    """Create a multi-page native text PDF (>=200 chars per page -> classified as 'native')."""
    doc = fitz.open()
    for i in range(num_pages):
        page = doc.new_page(width=595, height=842)
        body = (
            f"{prefix} Audit Report Page {i + 1}\n"
            + ("Financial disclosure line confirming balances, ledgers, schedules, and audit evidence for statutory compliance. " * 4)
        )
        page.insert_textbox(fitz.Rect(50, 50, 545, 790), body, fontsize=11)
    doc.save(str(path))
    doc.close()
    return path.read_bytes()


def _fake_ocr_result(page, **kwargs) -> ocr_mod.PageOCRResult:
    pno = getattr(page, "number", 0) + 1
    lines = [
        {
            "block_num": 1,
            "par_num": 1,
            "line_num": 1,
            "text": f"Scanned Schedule Entry Page {pno} Revenue INR 1,500,000",
            "words": [
                {"text": "Scanned", "bbox": [50.0, 80.0, 110.0, 95.0], "conf": 95.0},
                {"text": "1,500,000", "bbox": [250.0, 80.0, 330.0, 95.0], "conf": 95.0},
            ],
            "bbox": [50.0, 80.0, 330.0, 95.0],
            "confidence": 95.0,
            "corrections": 0,
            "has_columns": False,
            "ocr_number_risk": False,
            "is_unreadable": False,
            "identifier_risk": False,
        }
    ]
    return ocr_mod.PageOCRResult(lines, {"page": pno, "mean_confidence": 95.0, "numeric_low_confidence_ratio": 0.0})


def _call_upload(filename: str, content_bytes: bytes, cookies: Dict[str, str]):
    import asyncio
    import tempfile

    sf = tempfile.SpooledTemporaryFile()
    sf.write(content_bytes)
    sf.seek(0)
    uf = UploadFile(file=sf, filename=filename)
    headers = [(b"host", b"testserver"), (b"cookie", f"auditmind_session={cookies['auditmind_session']}".encode())]
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/upload",
        "raw_path": b"/upload",
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 80),
    }

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    req = Request(scope, receive)

    async def downstream(r: Request):
        try:
            return await main.upload_document(r, uf)
        except HTTPException as exc:
            return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    return asyncio.run(main.auth_enforcement(req, downstream))


def _call_status(job_id: str, cookies: Dict[str, str]) -> Dict[str, Any]:
    import asyncio
    import json

    headers = [(b"host", b"testserver"), (b"cookie", f"auditmind_session={cookies['auditmind_session']}".encode())]
    scope = {
        "type": "http",
        "method": "GET",
        "path": f"/upload/status/{job_id}",
        "raw_path": f"/upload/status/{job_id}".encode(),
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 80),
    }

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    req = Request(scope, receive)

    async def downstream(r: Request):
        res = await main.get_upload_status(job_id, r)
        return JSONResponse(status_code=200, content=res)

    resp = asyncio.run(main.auth_enforcement(req, downstream))
    return json.loads(resp.body.decode("utf-8"))


@pytest.fixture
def isolated_memory_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Set up temp DB, temp data/ocr_cache, real Qdrant(:memory:), blocked sockets, and mocked embeddings/LLM."""
    orig_db_path = db_mod.get_db_path()
    orig_cwd = os.getcwd()

    work_dir = tmp_path / "workspace"
    (work_dir / "data").mkdir(parents=True)
    (work_dir / "ocr_cache").mkdir(parents=True)
    (work_dir / "db").mkdir(parents=True)
    db_file = str(work_dir / "db" / "test_ingest.db")

    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("AUDITMIND_DB_PATH", db_file)
    monkeypatch.setenv("QDRANT_URL", "http://localhost:6333")
    monkeypatch.setenv("QDRANT_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    db_mod.set_db_path(db_file)
    db_mod.init_db()
    admin_id = db_mod.create_user("admin_inc", hash_password("AdminPass1234!"), "admin")
    tok = "inc_admin_token"
    db_mod.create_session(hashlib.sha256(tok.encode()).hexdigest(), admin_id, "2099-12-31T23:59:59.000Z", "127.0.0.1", "pytest")

    # Block outbound sockets while keeping asyncio socketpair working on Windows
    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex

    def _is_socketpair() -> bool:
        for fi in inspect.stack()[1:8]:
            if fi.function in ("socketpair", "_fallback_socketpair") and fi.filename.endswith("socket.py"):
                return True
        return False

    monkeypatch.setattr(
        socket.socket,
        "connect",
        lambda *a, **k: orig_connect(*a, **k) if _is_socketpair() else (_ for _ in ()).throw(OSError("Net blocked")),
    )
    monkeypatch.setattr(
        socket.socket,
        "connect_ex",
        lambda *a, **k: orig_connect_ex(*a, **k) if _is_socketpair() else (_ for _ in ()).throw(OSError("Net blocked")),
    )

    # Real in-memory Qdrant shared across search, semantic_cache, ingest_jobs, and main
    mem_qdrant = QdrantClient(":memory:")
    mem_qdrant.create_collection(
        collection_name="audit_documents",
        vectors_config=qmodels.VectorParams(size=384, distance=qmodels.Distance.COSINE),
    )
    mem_qdrant.create_collection(
        collection_name="search_cache",
        vectors_config=qmodels.VectorParams(size=384, distance=qmodels.Distance.COSINE),
    )
    monkeypatch.setattr("qdrant_client.QdrantClient", lambda *a, **k: mem_qdrant, raising=False)
    monkeypatch.setattr("core.ingest_jobs.QdrantClient", lambda *a, **k: mem_qdrant, raising=False)
    monkeypatch.setattr("core.semantic_cache.QdrantClient", lambda *a, **k: mem_qdrant, raising=False)
    monkeypatch.setattr("main.QdrantClient", lambda *a, **k: mem_qdrant, raising=False)
    monkeypatch.setattr(cache_mod, "client", mem_qdrant, raising=False)
    monkeypatch.setattr("core.search.client", mem_qdrant, raising=False)

    # Deterministic offline embeddings
    dummy_emb = MagicMock()
    dummy_emb.embed_documents.side_effect = lambda texts: [[0.1] * 384 for _ in texts]
    dummy_emb.embed_query.side_effect = lambda text: [0.1] * 384
    monkeypatch.setattr("core.search.get_embedding_model", lambda: dummy_emb, raising=False)
    monkeypatch.setattr("main.get_embedding_model", lambda: dummy_emb, raising=False)

    # Prevent doc-card LLM network call or repo .cache write
    monkeypatch.setattr(ocr_mod, "_OCR_CACHE_DIR", str(work_dir / "ocr_cache"))
    monkeypatch.setenv("OCR_CACHE_DISABLED", "1")
    monkeypatch.setattr("core.agent_graph.invalidate_catalog_cache", lambda: None)
    monkeypatch.setattr(time, "sleep", lambda *a, **k: None)

    orig_join = os.path.join

    def _safe_join(a, *p):
        res = orig_join(a, *p)
        if ".cache" in res and "doc_cards.json" in res:
            dc_dir = str(work_dir / ".cache")
            os.makedirs(dc_dir, exist_ok=True)
            return orig_join(dc_dir, "doc_cards.json")
        return res

    monkeypatch.setattr(chunker_mod.os.path, "join", _safe_join, raising=False)
    # Neutralize genai Client inside doc-card generation cleanly without replacing sys.modules
    from google import genai as real_genai
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value.text = '{"company_name": "Test Entity"}'
    monkeypatch.setattr(real_genai, "Client", lambda *a, **k: fake_client, raising=False)

    # Synchronously run upload worker on demand without background races
    monkeypatch.setattr("main.start_worker", lambda: None)
    monkeypatch.setattr(ocr_mod, "ocr_page", _fake_ocr_result)
    monkeypatch.setattr(chunker_mod, "ocr_page", _fake_ocr_result)

    os.chdir(str(work_dir))
    try:
        yield {
            "work_dir": work_dir,
            "data_dir": work_dir / "data",
            "admin_id": admin_id,
            "cookies": {"auditmind_session": tok},
            "qdrant": mem_qdrant,
            "embeddings": dummy_emb,
        }
    finally:
        os.chdir(orig_cwd)
        db_mod.set_db_path(orig_db_path)


def _snapshot_doc_points(qdrant: QdrantClient, doc_id: str) -> List[tuple]:
    pts, _ = qdrant.scroll("audit_documents", limit=500, with_payload=True, with_vectors=False)
    matched = [
        (str(p.id), p.payload.get("text"), p.payload.get("page"), p.payload.get("source_type"), p.payload.get("ingest_job_id"))
        for p in pts
        if p.payload.get("doc_id") == doc_id or p.payload.get("source_file", "").startswith(doc_id)
    ]
    return sorted(matched)


def _run_upload_job(env: Dict[str, Any], filename: str, pdf_bytes: bytes) -> Dict[str, Any]:
    resp = _call_upload(filename, pdf_bytes, env["cookies"])
    assert resp.status_code == 202
    import json
    job_id = json.loads(resp.body.decode())["job_id"]
    with db_mod.get_conn() as conn:
        conn.execute(
            "UPDATE ingest_jobs SET status='running', stage='starting' WHERE job_id=?",
            (job_id,),
        )
    ingest_jobs_mod.process_ingest_job(ingest_jobs_mod.get_job(job_id))
    return _call_status(job_id, env["cookies"])


def test_59_and_60_page_scanned_pdfs_succeed(isolated_memory_env):
    for count in (59, 60):
        fn = f"scanned_{count}.pdf"
        raw = _make_scanned_pdf(isolated_memory_env["work_dir"] / f"src_{count}.pdf", count, prefix=f"DOC{count}")
        st = _run_upload_job(isolated_memory_env, fn, raw)
        assert st["status"] == "done", f"{count}p scanned PDF should succeed: {st}"
        assert st["pages_done"] == count
        assert st["pages_total"] == count
        pts = _snapshot_doc_points(isolated_memory_env["qdrant"], f"scanned_{count}")
        content_pts = [p for p in pts if p[3] != "document_card"]
        assert len(content_pts) >= count


def test_61_page_first_time_upload_fails_no_summary_only_index(isolated_memory_env):
    fn = "scanned_61_first.pdf"
    raw = _make_scanned_pdf(isolated_memory_env["work_dir"] / "src_61.pdf", 61, prefix="TOO_MANY")
    st = _run_upload_job(isolated_memory_env, fn, raw)

    assert st["status"] == "failed", f"61p scanned PDF silently reported {st['status']}: {st}"
    assert st["stage"] == "failed"
    assert st["pages_done"] == 0
    assert st["pages_total"] == 61
    assert st["pages_processed"] == 0
    assert "60" in (st["error"] or "") and "61" in (st["error"] or "")
    assert "0 of 61 pages processed" in (st["error"] or "")

    pts = _snapshot_doc_points(isolated_memory_env["qdrant"], "scanned_61_first")
    assert pts == [], f"Failed first-time 61p upload must index 0 chunks (not doc card): {pts}"


def test_61_page_reupload_fails_and_preserves_good_copy_and_records(isolated_memory_env):
    fn = "good_then_61.pdf"
    good_raw = _make_scanned_pdf(isolated_memory_env["work_dir"] / "good.pdf", 3, prefix="GOOD_COPY")
    st_good = _run_upload_job(isolated_memory_env, fn, good_raw)
    assert st_good["status"] == "done"

    cache_mod.save_to_cache(
        isolated_memory_env["embeddings"],
        "What is the good copy answer?",
        "Good cached answer [1].",
        document_filter="good_then_61",
    )

    good_points_before = _snapshot_doc_points(isolated_memory_env["qdrant"], "good_then_61")
    cache_before, _ = isolated_memory_env["qdrant"].scroll("search_cache", limit=50, with_payload=True)
    with db_mod.get_conn() as conn:
        jobs_before = [dict(r) for r in conn.execute("SELECT job_id, filename, status, pages_done, pages_total FROM ingest_jobs ORDER BY created_at").fetchall()]

    bad_raw = _make_scanned_pdf(isolated_memory_env["work_dir"] / "bad61.pdf", 61, prefix="BAD_61")
    st_bad = _run_upload_job(isolated_memory_env, fn, bad_raw)

    assert st_bad["status"] == "failed", f"61p re-upload must fail, got: {st_bad}"
    assert st_bad["pages_processed"] == 0
    assert st_bad["pages_total"] == 61
    assert "60" in (st_bad["error"] or "")

    # Gate: old chunks, cache, good DB record, and disk file remain unchanged
    assert _snapshot_doc_points(isolated_memory_env["qdrant"], "good_then_61") == good_points_before
    cache_after, _ = isolated_memory_env["qdrant"].scroll("search_cache", limit=50, with_payload=True)
    assert [(p.id, p.payload) for p in cache_after] == [(p.id, p.payload) for p in cache_before]
    disk_bytes = (isolated_memory_env["data_dir"] / fn).read_bytes()
    assert len(disk_bytes) == len(good_raw)
    assert hashlib.sha256(disk_bytes).hexdigest() == hashlib.sha256(good_raw).hexdigest()
    with db_mod.get_conn() as conn:
        old_row = dict(conn.execute("SELECT job_id, filename, status, pages_done, pages_total FROM ingest_jobs WHERE job_id=?", (st_good["job_id"],)).fetchone())
    assert old_row == jobs_before[0]


def test_partial_ocr_failure_partway_fails_and_preserves_existing_copy(isolated_memory_env, monkeypatch):
    fn = "good_then_partial_fail.pdf"
    good_raw = _make_scanned_pdf(isolated_memory_env["work_dir"] / "good_p.pdf", 4, prefix="GOOD_PARTIAL")
    st_good = _run_upload_job(isolated_memory_env, fn, good_raw)
    assert st_good["status"] == "done"

    good_points_before = _snapshot_doc_points(isolated_memory_env["qdrant"], "good_then_partial_fail")

    # On re-upload, OCR succeeds on pages 1-2 and fails on page 3 (out of 5)
    def failing_mid_ocr(page, **kwargs):
        if getattr(page, "number", 0) == 2:  # 1-based page 3
            raise RuntimeError("Simulated OCR crash on page 3")
        return _fake_ocr_result(page, **kwargs)

    monkeypatch.setattr(ocr_mod, "ocr_page", failing_mid_ocr)
    monkeypatch.setattr(chunker_mod, "ocr_page", failing_mid_ocr)

    reup_raw = _make_scanned_pdf(isolated_memory_env["work_dir"] / "bad5.pdf", 5, prefix="PARTIAL_5")
    st_fail = _run_upload_job(isolated_memory_env, fn, reup_raw)

    assert st_fail["status"] == "failed", f"Partial OCR failure must not mark done: {st_fail}"
    assert st_fail["pages_total"] == 5
    assert st_fail["pages_processed"] == 4
    assert "page" in (st_fail["error"] or "").lower() and "3" in (st_fail["error"] or "")
    assert "4 of 5 pages processed" in (st_fail["error"] or "")

    assert _snapshot_doc_points(isolated_memory_env["qdrant"], "good_then_partial_fail") == good_points_before
    disk_bytes = (isolated_memory_env["data_dir"] / fn).read_bytes()
    assert len(disk_bytes) == len(good_raw)
    assert hashlib.sha256(disk_bytes).hexdigest() == hashlib.sha256(good_raw).hexdigest()


def test_normal_text_pdf_over_60_pages_succeeds_and_reupload_replaces_cleanly(isolated_memory_env):
    fn = "large_native.pdf"
    raw_65 = _make_native_text_pdf(isolated_memory_env["work_dir"] / "native65.pdf", 65, prefix="FIRST_RUN")
    st1 = _run_upload_job(isolated_memory_env, fn, raw_65)
    assert st1["status"] == "done"
    assert st1["pages_done"] == 65
    assert st1["pages_total"] == 65
    pts1 = _snapshot_doc_points(isolated_memory_env["qdrant"], "large_native")
    assert any("FIRST_RUN" in (p[1] or "") for p in pts1)

    # Valid re-upload cleanly replaces old chunks without leaving stale ones
    raw_3 = _make_native_text_pdf(isolated_memory_env["work_dir"] / "native3.pdf", 3, prefix="SECOND_RUN")
    st2 = _run_upload_job(isolated_memory_env, fn, raw_3)
    assert st2["status"] == "done"
    assert st2["pages_done"] == 3
    pts2 = _snapshot_doc_points(isolated_memory_env["qdrant"], "large_native")
    assert any("SECOND_RUN" in (p[1] or "") for p in pts2)
    assert not any("FIRST_RUN" in (p[1] or "") for p in pts2)


def test_chunk_document_never_emits_summary_only_card(isolated_memory_env, monkeypatch):
    pdf_path = isolated_memory_env["work_dir"] / "empty_extract.pdf"
    _make_native_text_pdf(pdf_path, 2, prefix="EMPTY_GUARD")
    monkeypatch.setattr(chunker_mod, "chunk_pdf", lambda *a, **k: [])

    with pytest.raises(chunker_mod.IncompleteExtractionError) as exc_info:
        chunker_mod.chunk_document(str(pdf_path))
    assert "0 of 2" in str(exc_info.value) or "incomplete" in str(exc_info.value).lower()


def test_mid_upsert_qdrant_failure_rolls_back_new_chunks_and_keeps_good_copy(isolated_memory_env, monkeypatch):
    fn = "mid_upsert_doc.pdf"
    good_raw = _make_native_text_pdf(isolated_memory_env["work_dir"] / "good_u.pdf", 3, prefix="STABLE_GOOD_COPY")
    st_good = _run_upload_job(isolated_memory_env, fn, good_raw)
    assert st_good["status"] == "done"

    pts_before = _snapshot_doc_points(isolated_memory_env["qdrant"], "mid_upsert_doc")
    assert any("STABLE_GOOD_COPY" in (p[1] or "") for p in pts_before)

    # Create a large native PDF (>100 chunks) so Qdrant upsert spans multiple batches
    reup_raw = _make_native_text_pdf(isolated_memory_env["work_dir"] / "fail_u.pdf", 80, prefix="PARTIAL_NEW_FAIL")
    mem_qdrant = isolated_memory_env["qdrant"]
    orig_upsert = mem_qdrant.upsert
    doc_upsert_calls = {"count": 0}

    def flaky_upsert(*args, **kwargs):
        col = kwargs.get("collection_name") if "collection_name" in kwargs else (args[0] if args else None)
        if col == "audit_documents":
            doc_upsert_calls["count"] += 1
            if doc_upsert_calls["count"] >= 2:
                raise ConnectionResetError(10054, "An existing connection was forcibly closed by the remote host")
        return orig_upsert(*args, **kwargs)

    monkeypatch.setattr(mem_qdrant, "upsert", flaky_upsert)

    st_fail = _run_upload_job(isolated_memory_env, fn, reup_raw)
    assert st_fail["status"] == "failed", f"Expected failed on Qdrant batch 2 crash, got {st_fail}"
    assert doc_upsert_calls["count"] >= 2

    # Rollback must remove partial batch 1 of the failed job and preserve STABLE_GOOD_COPY + disk file
    pts_after = _snapshot_doc_points(isolated_memory_env["qdrant"], "mid_upsert_doc")
    assert pts_after == pts_before
    assert not any("PARTIAL_NEW_FAIL" in (p[1] or "") for p in pts_after)
    disk_bytes = (isolated_memory_env["data_dir"] / fn).read_bytes()
    assert len(disk_bytes) == len(good_raw)
    assert hashlib.sha256(disk_bytes).hexdigest() == hashlib.sha256(good_raw).hexdigest()


def test_upload_js_displays_failure_reason_and_pages_processed():
    node_exe = shutil.which("node") or r"C:\Program Files\nodejs\node.exe"
    if not os.path.exists(node_exe):
        pytest.skip("Node.js not available to execute static/js/upload.js")

    upload_js_path = os.path.join(ROOT, "static", "js", "upload.js")
    harness = r"""
const fs = require('fs');
const vm = require('vm');

function makeClassList(initial = '') {
  const set = new Set(initial.split(/\s+/).filter(Boolean));
  return {
    add: (...c) => c.forEach(x => set.add(x)),
    remove: (...c) => c.forEach(x => set.delete(x)),
    toggle: (c, f) => (f === undefined ? (set.has(c) ? set.delete(c) : set.add(c)) : (f ? set.add(c) : set.delete(c))),
    contains: (c) => set.has(c),
    toString: () => Array.from(set).join(' '),
  };
}

function makeEl(id = '', tag = 'div') {
  const el = {
    id,
    tagName: tag.toUpperCase(),
    style: {},
    dataset: {},
    className: '',
    textContent: '',
    _innerHTML: '',
    disabled: false,
    files: [],
    children: [],
    classList: makeClassList(),
    addEventListener: () => {},
    querySelector: () => makeEl(),
    querySelectorAll: () => [],
    closest: () => null,
    appendChild: (c) => { el.children.push(c); return c; },
    remove: () => {},
  };
  Object.defineProperty(el, 'innerHTML', {
    get() { return el._innerHTML; },
    set(v) {
      el._innerHTML = String(v);
      if (v === '') el.children = [];
    },
  });
  return el;
}

const byId = new Map();
const getEl = (id) => {
  if (!byId.has(id)) byId.set(id, makeEl(id));
  return byId.get(id);
};

const docListeners = {};
const document = {
  getElementById: getEl,
  querySelector: () => makeEl(),
  querySelectorAll: () => [],
  createElement: (tag) => makeEl('', tag),
  addEventListener: (ev, fn) => { docListeners[ev] = fn; },
};

const storage = new Map([
  ['auditmind_active_upload_job', JSON.stringify({ job_id: 'job_ui_fail', filename: 'big_scan.pdf' })],
]);
const localStorage = {
  getItem: (k) => (storage.has(k) ? storage.get(k) : null),
  setItem: (k, v) => storage.set(k, String(v)),
  removeItem: (k) => storage.delete(k),
};

const intervals = new Map();
let nextIntervalId = 1;
const fetchCalls = [];

const context = {
  console,
  Math,
  Date,
  alert: () => {},
  setTimeout: (fn) => 0,
  clearTimeout: () => {},
  setInterval: (fn) => { const id = nextIntervalId++; intervals.set(id, fn); return id; },
  clearInterval: (id) => intervals.delete(id),
  localStorage,
  document,
  FormData: function() { this.append = () => {}; },
  window: {
    location: { href: 'http://localhost/' },
    addEventListener: () => {},
    AuditAuth: {
      me: async () => ({ username: 'admin', role: 'admin' }),
      applyRoleUI: () => {},
    },
  },
  fetch: async (url) => {
    fetchCalls.push(url);
    if (String(url).startsWith('/upload/status/')) {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          job_id: 'job_ui_fail',
          status: 'failed',
          stage: 'failed',
          pages_done: 0,
          pages_total: 61,
          pages_processed: 0,
          reason: 'Scanned PDF requires 61 OCR pages, exceeding the 60-page limit.',
          error: 'Scanned PDF requires 61 OCR pages, exceeding the 60-page limit. (0 of 61 pages processed)',
          warnings: [],
          warnings_summary: null,
        }),
      };
    }
    return { ok: true, status: 200, json: async () => [] };
  },
};
context.window.AuditAuth = context.window.AuditAuth;

const code = fs.readFileSync(process.argv[1], 'utf8');
vm.runInNewContext(code, context, { filename: 'upload.js' });

(async () => {
  if (typeof docListeners.DOMContentLoaded !== 'function') {
    throw new Error('DOMContentLoaded listener not registered');
  }
  await docListeners.DOMContentLoaded();
  const cbs = Array.from(intervals.values());
  if (cbs.length === 0) {
    throw new Error('Expected pollJobStatus to register an interval');
  }
  await cbs[0]();

  const fileList = getEl('file-list');
  const itemHtml = fileList.children.map((c) => c.innerHTML).join('\n');
  process.stdout.write(JSON.stringify({
    childCount: fileList.children.length,
    itemHtml,
    fetchCalls,
    clearedStorage: !storage.has('auditmind_active_upload_job'),
  }));
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    import json
    proc = subprocess.run(
        [node_exe, "-e", harness, upload_js_path],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"upload.js execution failed: stderr={proc.stderr}"
    data = json.loads(proc.stdout)
    html = data["itemHtml"]
    assert data["childCount"] == 1
    assert data["clearedStorage"] is True
    assert "60-page limit" in html or "61" in html, f"Failure reason missing in UI HTML: {html}"
    assert "0 of 61 pages processed" in html, f"Pages processed missing in UI HTML: {html}"
    assert "status-error" in html
    assert ">Failed<" in html
    assert ">Done<" not in html
    assert "Completed (" not in html
