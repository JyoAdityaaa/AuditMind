import os
import sys
import time
import re
import fitz  # PyMuPDF
from dotenv import load_dotenv

load_dotenv()


def find_sample_pdf() -> str:
    """Locate the sample PDF from command-line arguments, diagnosis reports, or repository paths."""
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        return sys.argv[1]

    # Check report documents in eval_snapshot
    for report_file in [
        "eval_snapshot/diagnosis.md",
        "eval_snapshot/confidence_report.md",
        "eval_snapshot/benchmark_report.md",
    ]:
        if os.path.exists(report_file):
            with open(report_file, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
                matches = re.findall(r"[\w\-\\/\.]+\.pdf", content)
                for candidate in matches:
                    candidate_clean = os.path.normpath(candidate.strip("`'\"()[]"))
                    if os.path.exists(candidate_clean):
                        try:
                            d = fitz.open(candidate_clean)
                            if len(d) >= 42:
                                d.close()
                                return candidate_clean
                            d.close()
                        except Exception:
                            pass

    # Search standard data directories for candidates with at least 42 pages
    candidates = []
    for search_root in ["data", "sample_docs", "."]:
        if not os.path.exists(search_root):
            continue
        for root, _, files in os.walk(search_root):
            if any(ignored in root for ignored in [".git", "venv", ".venv", "__pycache__"]):
                continue
            for fname in files:
                if fname.lower().endswith(".pdf"):
                    pdf_path = os.path.normpath(os.path.join(root, fname))
                    try:
                        d = fitz.open(pdf_path)
                        n_pages = len(d)
                        d.close()
                        if n_pages >= 42:
                            candidates.append((pdf_path, n_pages))
                    except Exception:
                        pass

    for path, _ in candidates:
        if "financial-statements" in path.lower():
            return path
    for path, _ in candidates:
        if "data" in path.lower():
            return path
    if candidates:
        return candidates[0][0]

    raise FileNotFoundError("Could not find a sample PDF with at least 42 pages.")


def call_gemini_vision(image_bytes: bytes, prompt: str) -> str:
    """Send an image to gemini-2.5-flash with the specified prompt."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Neither GEMINI_API_KEY nor GOOGLE_API_KEY is configured in environment.")

    os.environ["GEMINI_API_KEY"] = api_key
    os.environ["GOOGLE_API_KEY"] = api_key

    # Try modern google.genai SDK
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                prompt,
            ],
        )
        if getattr(response, "text", None):
            return response.text
        if hasattr(response, "candidates") and response.candidates:
            parts = response.candidates[0].content.parts
            return "".join(getattr(p, "text", "") for p in parts if hasattr(p, "text"))
        return ""
    except Exception as e:
        # Fallback to google.generativeai if google.genai failed on imports/attributes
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


def send_with_retry(image_bytes: bytes, prompt: str, max_attempts: int = 3) -> str:
    """Wrap API call in exponential backoff retry on 429 and 5xx errors; log on final failure."""
    delay = 2.0
    for attempt in range(1, max_attempts + 1):
        try:
            return call_gemini_vision(image_bytes, prompt)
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
                retry_markers = [
                    "429",
                    "resource_exhausted",
                    "rate limit",
                    "500",
                    "502",
                    "503",
                    "504",
                    "internal",
                    "unavailable",
                ]
                if any(m in err_msg.lower() for m in retry_markers):
                    is_429_or_5xx = True

            if is_429_or_5xx and attempt < max_attempts:
                print(f"Attempt {attempt} failed ({err_type}: {err_msg}). Retrying in {delay:.1f}s...")
                time.sleep(delay)
                delay *= 2
            else:
                print(f"Final failure on attempt {attempt}: {err_type}: {err_msg}")
                return ""
    return ""


def main():
    pdf_path = find_sample_pdf()
    print(f"Sample PDF: {pdf_path}")

    doc = fitz.open(pdf_path)

    # Step 1: Rasterize pages 16 and 41 at 300 DPI (0-indexed pages 15 and 40)
    def rasterize_page(page_num: int) -> bytes:
        page = doc[page_num - 1]
        try:
            pix = page.get_pixmap(dpi=300)
        except TypeError:
            zoom = 300.0 / 72.0
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
        return pix.tobytes("png")

    p16_bytes = rasterize_page(16)
    p41_bytes = rasterize_page(41)
    doc.close()

    prompt = "Transcribe every table on this page as markdown. Preserve all numbers exactly."

    # Steps 2 & 3: Send to gemini-2.5-flash with retry
    out_p16 = send_with_retry(p16_bytes, prompt, max_attempts=3)
    out_p41 = send_with_retry(p41_bytes, prompt, max_attempts=3)

    # Step 4: Save outputs to eval_snapshot/vision_p16.md and eval_snapshot/vision_p41.md
    os.makedirs("eval_snapshot", exist_ok=True)
    p16_file = os.path.join("eval_snapshot", "vision_p16.md")
    p41_file = os.path.join("eval_snapshot", "vision_p41.md")

    with open(p16_file, "w", encoding="utf-8") as f:
        f.write(out_p16)
    with open(p41_file, "w", encoding="utf-8") as f:
        f.write(out_p41)

    # Step 5: Check whether 16241800 and 5400900 appear in the outputs (ignore commas and spaces)
    def clean(s: str) -> str:
        return re.sub(r"[\s,]", "", s)

    combined = clean(out_p16) + clean(out_p41)

    found_16241800 = "16241800" in combined
    found_5400900 = "5400900" in combined

    print(f"16241800 present: {found_16241800}")
    print(f"5400900 present: {found_5400900}")


if __name__ == "__main__":
    main()
