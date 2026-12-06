def clean_vision_transcription(raw_text: str) -> str:
    """
    Strips leading conversational preambles (e.g. 'Here is the table...')
    and markdown code block fences (```markdown / ```).
    """
    if not raw_text:
        return ""
    text = raw_text.strip()

    fence_match = re.search(r"```(?:markdown|md)?\s*\n(.*?)\n```", text, re.DOTALL | re.IGNORECASE)
    if fence_match:
        content = fence_match.group(1).strip()
    else:
        content = re.sub(r"^```(?:markdown|md)?\s*\n", "", text, flags=re.IGNORECASE)
        content = re.sub(r"\n```\s*$", "", content).strip()

    lines = content.splitlines()
    start_idx = 0
    for idx, line in enumerate(lines):
        if line.strip().startswith("|"):
            start_idx = idx
            break
    if start_idx > 0:
        content = "\n".join(lines[start_idx:]).strip()

    content = re.sub(r"```\s*$", "", content).strip()
    return content

"""
core/vision_fallback.py — Vision-based transcription fallback outside frozen OCR.
"""
import os
import sys
import time
import re
import hashlib
import sqlite3
import logging
from typing import List, Dict, Any, Optional

import fitz
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger("AuditMind_VisionFallback")


def get_cache_key(file_bytes: bytes, page: int) -> str:
    """Computes sha256(file bytes) + page + 300 + 'v1' cache key."""
    file_sha256 = hashlib.sha256(file_bytes).hexdigest()
    return f"{file_sha256}_{page}_300_v1"


def init_cache_table(conn: sqlite3.Connection):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS vision_cache (
            cache_key TEXT PRIMARY KEY,
            transcription TEXT,
            created_at REAL
        )
    """)


def get_db_connection() -> sqlite3.Connection:
    custom_path = os.getenv("SQLITE_DB_PATH")
    if custom_path:
        return sqlite3.connect(custom_path)
    try:
        from core.db import get_conn
        return get_conn()
    except Exception:
        return sqlite3.connect("auditmind.db")


def get_cached_transcription(cache_key: str) -> Optional[str]:
    try:
        with get_db_connection() as conn:
            init_cache_table(conn)
            row = conn.execute("SELECT transcription FROM vision_cache WHERE cache_key = ?", (cache_key,)).fetchone()
            if row:
                if isinstance(row, (tuple, list)):
                    return row[0]
                elif hasattr(row, "__getitem__"):
                    return row["transcription"]
    except Exception as e:
        logger.warning(f"Error reading vision cache: {e}")
    return None


def set_cached_transcription(cache_key: str, transcription: str):
    try:
        with get_db_connection() as conn:
            init_cache_table(conn)
            conn.execute(
                "INSERT OR REPLACE INTO vision_cache (cache_key, transcription, created_at) VALUES (?, ?, ?)",
                (cache_key, transcription, time.time())
            )
    except Exception as e:
        logger.warning(f"Error writing vision cache: {e}")


def get_fallback_pages() -> List[int]:
    raw = os.getenv("VISION_FALLBACK_PAGES", "").strip()
    if not raw:
        return []
    pages = []
    for part in raw.split(","):
        p = part.strip()
        if p.isdigit():
            pages.append(int(p))
    return pages


def is_vision_fallback_enabled() -> bool:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return False
    return len(get_fallback_pages()) > 0


def call_gemini_vision(image_bytes: bytes, prompt: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Neither GEMINI_API_KEY nor GOOGLE_API_KEY configured.")

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                prompt
            ]
        )
        if getattr(response, "text", None):
            return response.text
        if hasattr(response, "candidates") and response.candidates:
            parts = response.candidates[0].content.parts
            return "".join(getattr(p, "text", "") for p in parts if hasattr(p, "text"))
        return ""
    except Exception as e:
        if isinstance(e, (ImportError, AttributeError)):
            import google.generativeai as legacy_genai
            from PIL import Image
            import io
            legacy_genai.configure(api_key=api_key)
            model = legacy_genai.GenerativeModel("gemini-2.5-flash")
            img = Image.open(io.BytesIO(image_bytes))
            resp = model.generate_content([prompt, img])
            return resp.text or ""
        raise e


def transcribe_page(pdf_path: str, page_index: int) -> str:
    """
    Transcribe a PDF page at 300 DPI using gemini-2.5-flash with SQLite caching
    and exponential backoff retry on 429 and 5xx errors.
    """
    if not os.path.exists(pdf_path):
        logger.error(f"File not found: {pdf_path}")
        return ""

    with open(pdf_path, "rb") as f:
        file_bytes = f.read()

    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    if total_pages == 0:
        doc.close()
        return ""

    if 0 <= page_index < total_pages:
        idx = page_index
        page_num_1based = page_index + 1
    elif 1 <= page_index <= total_pages:
        idx = page_index - 1
        page_num_1based = page_index
    else:
        logger.error(f"Page index {page_index} out of bounds for {pdf_path} ({total_pages} pages)")
        doc.close()
        return ""

    cache_key = get_cache_key(file_bytes, page_num_1based)

    # 1. Check cache: never call Gemini twice for the same key
    cached = get_cached_transcription(cache_key)
    if cached is not None:
        doc.close()
        return cached

    # 2. Check if API key is present
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        logger.info("Gemini API key is missing; vision fallback disabled.")
        doc.close()
        return ""

    # 3. Rasterize at 300 DPI
    page = doc[idx]
    try:
        pix = page.get_pixmap(dpi=300)
    except TypeError:
        mat = fitz.Matrix(300.0 / 72.0, 300.0 / 72.0)
        pix = page.get_pixmap(matrix=mat)
    img_bytes = pix.tobytes("png")
    doc.close()

    prompt = "Transcribe every table on this page as markdown. Preserve all numbers exactly."

    delay = 2.0
    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        try:
            result = call_gemini_vision(img_bytes, prompt)
            if result:
                set_cached_transcription(cache_key, result)
            return result or ""
        except Exception as e:
            err_type = type(e).__name__
            err_msg = str(e)

            status_code = getattr(e, "code", None) or getattr(e, "status_code", None)
            is_429_or_5xx = False
            if status_code is not None:
                try:
                    sc = int(status_code)
                    if sc == 429 or (500 <= sc < 600):
                        is_429_or_5xx = True
                except (ValueError, TypeError):
                    pass

            if not is_429_or_5xx:
                markers = ["429", "resource_exhausted", "rate limit", "500", "502", "503", "504", "internal", "unavailable"]
                if any(m in err_msg.lower() for m in markers):
                    is_429_or_5xx = True

            if is_429_or_5xx and attempt < max_attempts:
                logger.warning(f"Vision fallback attempt {attempt} failed ({err_type}: {err_msg}). Retrying in {delay}s...")
                time.sleep(delay)
                delay *= 2
            else:
                logger.error(f"Final failure on attempt {attempt}: {err_type}: {err_msg}")
                return ""
    return ""


def process_vision_fallback_for_document(file_path: str, chunks: List[Dict[str, Any]], meta: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Ingestion hook: For pages in VISION_FALLBACK_PAGES, adds vision text as an extra chunk
    with matching metadata and a deterministic chunk ID.
    Disabled when GEMINI key is missing or page list is empty.
    Ingestion succeeds even if fallback fails.
    """
    if not is_vision_fallback_enabled():
        return chunks

    if not file_path.lower().endswith(".pdf") or not os.path.exists(file_path):
        return chunks

    target_pages = get_fallback_pages()
    if not target_pages:
        return chunks

    try:
        with open(file_path, "rb") as f:
            file_bytes = f.read()
    except Exception as e:
        logger.warning(f"Could not read {file_path} for vision fallback: {e}")
        return chunks

    updated_chunks = list(chunks)
    for p in target_pages:
        try:
            vision_text = transcribe_page(file_path, page_index=p - 1)
            if vision_text and vision_text.strip():
                cache_key = get_cache_key(file_bytes, p)
                chunk_id = f"vision-{cache_key}"
                bare_file_name = os.path.basename(file_path)
                cleaned_table = clean_vision_transcription(vision_text)
                header = f"[Document: {bare_file_name} | Section: Table | Page: {p}]\n"
                chunk_text = header + cleaned_table
                extra_chunk = {
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "embed_text": chunk_text,
                    "source": bare_file_name,
                    "source_file": bare_file_name,
                    "section": "Table",
                    "table_title": f"Page {p} table",
                    "doc_id": meta.get("doc_id", os.path.splitext(bare_file_name)[0]),
                    "doc_name": meta.get("doc_name", bare_file_name),
                    "entity_name": meta.get("entity_name", "Unknown Entity"),
                    "fiscal_year": meta.get("fiscal_year", "N/A"),
                    "report_type": meta.get("report_type", "Auditor's Report"),
                    "page_count": meta.get("page_count", 1),
                    "upload_timestamp": meta.get("upload_timestamp", ""),
                    "page": p,
                    "source_type": "vision_fallback",
                    "extraction_method": "vision_fallback",
                    "ocr_confidence": 100.0,
                    "bbox": [],
                }
                updated_chunks.append(extra_chunk)
        except Exception as e:
            logger.warning(f"Vision fallback failed for page {p}: {type(e).__name__}: {e}")

    return updated_chunks
