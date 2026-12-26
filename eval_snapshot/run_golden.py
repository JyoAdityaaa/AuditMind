"""
Golden question set evaluator for AuditMind.
Rate-limit safe, resumable, and sandbox-aware.
"""
import sys
import os
import json
import time
import re
import argparse
import logging
from typing import Dict, Any, List, Optional, Tuple, Set

# ── path / env setup ────────────────────────────────────────────────────────
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)
os.environ.setdefault("TESTING", "1")   # suppress background warmup threads

from dotenv import load_dotenv
load_dotenv()

SNAP_DIR     = os.path.join(ROOT, "eval_snapshot")
GOLDEN_SET   = os.path.join(SNAP_DIR, "golden_set.json")
LITE_IDS_FILE = os.path.join(SNAP_DIR, "golden_lite_ids.json")
RESULTS_FILE = os.path.join(SNAP_DIR, "golden_results.jsonl")
ERRORS_FILE  = os.path.join(SNAP_DIR, "golden_errors.jsonl")

logger = logging.getLogger("run_golden")

# ── helper classes & functions ──────────────────────────────────────────────

class SynthesisLogCapture(logging.Handler):
    """Capture model invocation logs from core.synthesizer & core.agent_graph."""
    def __init__(self):
        super().__init__()
        self.messages: List[str] = []

    def emit(self, record):
        try:
            self.messages.append(self.format(record))
        except Exception:
            pass


def is_blank_answer(answer: Optional[str]) -> bool:
    if not answer:
        return True
    cleaned = re.sub(r'\*Generated at:.*?\*', '', answer).strip()
    return len(cleaned) == 0


def classify_legacy_row(row: Dict[str, Any]) -> str:
    """Classify status for existing rows that lack an explicit 'status' field."""
    err = str(row.get("error") or "")
    ans = str(row.get("answer") or "")
    if ans.startswith("ERROR:"):
        err = err or ans

    if err:
        err_lower = err.lower()
        if any(tok in err_lower for tok in ["getaddrinfo", "connection", "connect", "timeout", "network", "unreachable"]):
            return "error_network"
        if any(tok in err_lower for tok in ["429", "rate limit", "rate_limit", "tpd", "too many requests"]):
            return "error_rate_limit"
        return "error_other"

    if is_blank_answer(ans):
        return "error_other"

    return "ok"


def migrate_existing_results(results_path: str = RESULTS_FILE, errors_path: str = ERRORS_FILE) -> Set[str]:
    """
    On start: read existing results. Move non-ok rows to golden_errors.jsonl.
    Rewrite golden_results.jsonl with only ok rows.
    Return set of completed ok IDs.
    """
    if not os.path.exists(results_path):
        return set()

    ok_rows = []
    error_rows = []
    seen_ok_ids = set()

    with open(results_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue

            status = row.get("status")
            if not status:
                status = classify_legacy_row(row)
                row["status"] = status

            if status == "ok":
                # Ensure answer is not blank (unless row came from retrieval-only mode)
                if is_blank_answer(row.get("answer")) and not row.get("retrieval_only"):
                    row["status"] = "error_other"
                    error_rows.append(row)
                else:
                    ok_rows.append(row)
                    seen_ok_ids.add(row["id"])
            else:
                error_rows.append(row)

    # Append non-ok rows to errors file
    if error_rows:
        err_dir = os.path.dirname(errors_path)
        if err_dir:
            os.makedirs(err_dir, exist_ok=True)
        with open(errors_path, "a", encoding="utf-8") as f:
            for erow in error_rows:
                if "error_type" not in erow and erow.get("error"):
                    m = re.match(r'\[([^\]]+)\]\s*(.*)', str(erow["error"]))
                    if m:
                        erow["error_type"] = m.group(1)
                        erow["error_message"] = m.group(2)
                    else:
                        erow["error_type"] = "Exception"
                        erow["error_message"] = str(erow["error"])
                f.write(json.dumps(erow) + "\n")
        print(f"Moved {len(error_rows)} non-ok rows to {errors_path}")

    # Rewrite results file with only ok rows
    res_dir = os.path.dirname(results_path)
    if res_dir:
        os.makedirs(res_dir, exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        for orow in ok_rows:
            f.write(json.dumps(orow) + "\n")

    return seen_ok_ids


# ── preflight checks ────────────────────────────────────────────────────────

def run_preflight(qdrant_timeout: float = 20.0, groq_timeout: float = 20.0, check_groq: bool = True):
    """Fail-fast check for Qdrant and Groq before running evaluation."""
    print("Running preflight checks...")

    # 1. Qdrant check
    try:
        from dotenv import load_dotenv
        from qdrant_client import QdrantClient
    except (ImportError, ModuleNotFoundError) as exc:
        exc_type = type(exc).__name__
        msg = f"Import error: [{exc_type}] {exc}"
        print(f"ERROR: {msg}")
        raise RuntimeError(msg)

    try:
        load_dotenv()
        qdrant_url = os.getenv("QDRANT_URL")
        qdrant_api_key = os.getenv("QDRANT_API_KEY")
        if not qdrant_url or not qdrant_api_key:
            msg = "Environment error: [EnvironmentError] QDRANT_URL and QDRANT_API_KEY must be set in environment or .env"
            print(f"ERROR: {msg}")
            raise RuntimeError(msg)
        qclient = QdrantClient(
            url=qdrant_url,
            api_key=qdrant_api_key,
            timeout=qdrant_timeout,
        )
        qclient.get_collections()
        print("  [Preflight] Qdrant connection: OK")
    except (ImportError, ModuleNotFoundError) as exc:
        exc_type = type(exc).__name__
        msg = f"Import error: [{exc_type}] {exc}"
        print(f"ERROR: {msg}")
        raise RuntimeError(msg)
    except Exception as exc:
        exc_type = type(exc).__name__
        msg = f"Qdrant unreachable: [{exc_type}] {exc}"
        print(f"ERROR: {msg}")
        raise RuntimeError(msg)

    # 2. Groq check
    if check_groq:
        try:
            from groq import Groq
        except (ImportError, ModuleNotFoundError) as exc:
            exc_type = type(exc).__name__
            msg = f"Import error: [{exc_type}] {exc}"
            print(f"ERROR: {msg}")
            raise RuntimeError(msg)

        try:
            groq_key = os.getenv("GROQ_API_KEY")
            if not groq_key:
                msg = "Environment error: [EnvironmentError] GROQ_API_KEY is not set in environment or .env"
                print(f"ERROR: {msg}")
                raise RuntimeError(msg)
            gclient = Groq(api_key=groq_key, timeout=groq_timeout)
            gclient.chat.completions.create(
                model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=1,
            )
            print("  [Preflight] Groq API check: OK")
        except (ImportError, ModuleNotFoundError) as exc:
            exc_type = type(exc).__name__
            msg = f"Import error: [{exc_type}] {exc}"
            print(f"ERROR: {msg}")
            raise RuntimeError(msg)
        except Exception as exc:
            exc_type = type(exc).__name__
            msg = f"Groq unreachable: [{exc_type}] {exc}"
            print(f"ERROR: {msg}")
            raise RuntimeError(msg)

    print("Preflight checks passed.\n")


# ── rate limit & network error handlers ─────────────────────────────────────

def parse_retry_after(exc: Exception) -> Optional[float]:
    """Extract Retry-After value from exception response or message if available."""
    # Check headers
    resp = getattr(exc, "response", None)
    if resp is not None and hasattr(resp, "headers"):
        ra = resp.headers.get("Retry-After") or resp.headers.get("retry-after")
        if ra:
            try:
                return float(ra)
            except (ValueError, TypeError):
                pass
    # Regex search in error text
    m = re.search(r'retry[- ]after[:= ]*(\d+(?:\.\d+)?)', str(exc), re.I)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    return None


def is_rate_limit_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True
    exc_s = str(exc).lower()
    return "429" in exc_s or "rate limit" in exc_s or "too many requests" in exc_s


def is_daily_limit(exc: Exception, retry_after: Optional[float]) -> bool:
    if retry_after is not None and retry_after > 300:
        return True
    exc_s = str(exc).lower()
    return any(p in exc_s for p in ["per day", "daily", "tpd", "tokens per day", "requests per day"])


def is_network_error(exc: Exception) -> bool:
    exc_s = str(exc).lower()
    return any(tok in exc_s for tok in ["getaddrinfo", "connection", "connect", "timeout", "timed out", "unreachable"])


# ── question runner ─────────────────────────────────────────────────────────

def run_single_question(
    q_item: Dict[str, Any],
    doc_id: str,
    agent_app: Any,
    hard_limit_s: float = 90.0,
    retrieval_only: bool = False,
) -> Dict[str, Any]:
    """
    Executes a single golden question with full rate-limit, network retry,
    and metadata tracking logic.
    """
    qid = q_item["id"]
    retries = 0
    seconds_waited = 0.0
    status = "ok"
    state: Dict[str, Any] = {}
    err: Optional[str] = None
    err_type: Optional[str] = None
    err_msg: Optional[str] = None

    import concurrent.futures as _cf

    # Setup log interceptor for LLM model / call tracking
    interceptor = SynthesisLogCapture()
    formatter = logging.Formatter("%(name)s - %(levelname)s - %(message)s")
    interceptor.setFormatter(formatter)
    interceptor.setLevel(logging.DEBUG)
    syn_logger = logging.getLogger("AuditMind")
    syn_logger.setLevel(logging.DEBUG)
    syn_logger.addHandler(interceptor)

    patched_synthesizers = []
    if retrieval_only:
        def _noop_synthesize(query, retrieved_chunks, doc_catalog=None):
            return ""
        for _mod_name in ("core.synthesizer", "core.agent_graph"):
            _mod = sys.modules.get(_mod_name)
            if _mod is not None and hasattr(_mod, "synthesize_answer"):
                patched_synthesizers.append((_mod, getattr(_mod, "synthesize_answer")))
                setattr(_mod, "synthesize_answer", _noop_synthesize)

    t_start = time.time()
    try:
        attempt = 0
        while True:
            try:
                with _cf.ThreadPoolExecutor(max_workers=1) as _ex:
                    _future = _ex.submit(
                        agent_app.invoke,
                        {
                            "question": q_item["question"],
                            "chat_history": [],
                            "logs": [],
                            "document_id": doc_id,
                            "selected_doc_ids": [doc_id],
                        },
                    )
                    try:
                        state = _future.result(timeout=hard_limit_s)
                    except _cf.TimeoutError:
                        raise TimeoutError(f"Pipeline timed out after {hard_limit_s}s")
                err = None
                break  # success!
            except Exception as exc:
                err_type = type(exc).__name__
                err_msg = str(exc)
                err = f"[{err_type}] {err_msg}"

                # 0. Missing Python dependencies are never retryable
                if isinstance(exc, (ImportError, ModuleNotFoundError)):
                    status = "error_other"
                    break

                # 1. Rate limit check (429)
                if is_rate_limit_error(exc):
                    ra = parse_retry_after(exc)
                    if is_daily_limit(exc, ra):
                        print("\nDaily limit reached. Resume after reset.")
                        sys.exit(3)

                    # Per-minute rate limit: retry up to 4 times
                    if attempt < 4:
                        backoffs = [15.0, 30.0, 60.0, 120.0]
                        wait_s = ra if (ra is not None and ra <= 300) else backoffs[min(attempt, 3)]
                        print(f"  [429 rate limit] {qid} retry {attempt+1}/4: waiting {wait_s:.1f}s...")
                        time.sleep(wait_s)
                        seconds_waited += wait_s
                        retries += 1
                        attempt += 1
                        continue
                    else:
                        status = "error_rate_limit"
                        break

                # 2. Network error check
                if is_network_error(exc):
                    if attempt < 3:
                        wait_s = 10.0
                        print(f"  [Network error] {qid} retry {attempt+1}/3: waiting {wait_s}s ({err[:60]})...")
                        time.sleep(wait_s)
                        seconds_waited += wait_s
                        retries += 1
                        attempt += 1
                        continue
                    else:
                        status = "error_network"
                        break

                # 3. Other errors
                status = "error_other"
                break
    finally:
        for _mod, _orig_fn in patched_synthesizers:
            setattr(_mod, "synthesize_answer", _orig_fn)
        syn_logger.removeHandler(interceptor)

    elapsed = time.time() - t_start

    # Extract model used & llm call count
    actual_model_used = None
    llm_call_count = 0
    groq_calls = 0
    finish_reason = None
    log_retries = 0
    log_waited = 0.0

    has_429 = any("429" in m or "rate limit" in m.lower() for m in interceptor.messages)

    for msg in interceptor.messages:
        msg_lower = msg.lower()
        m_groq = re.search(r"Calling Groq API \(([^)]+)\)", msg)
        if m_groq:
            actual_model_used = m_groq.group(1)
            llm_call_count += 1
            groq_calls += 1
        m_gem = re.search(r"Calling Gemini \(([^)]+)\)", msg)
        if m_gem:
            actual_model_used = m_gem.group(1)
            llm_call_count += 1
        m_gem_fall = re.search(r"fallback model ([^ .]+)", msg)
        if m_gem_fall:
            actual_model_used = m_gem_fall.group(1)
        m_finish = re.search(r"finish_reason=([^\s,]+)", msg)
        if m_finish:
            fr = m_finish.group(1)
            if fr != "None":
                finish_reason = fr
        m_groq_done = re.search(r"Remote Groq API Call \(([^)]+)\)", msg)
        if m_groq_done:
            actual_model_used = m_groq_done.group(1)
        m_gem_done = re.search(r"Remote Gemini API Call \(([^)]+)\)", msg)
        if m_gem_done:
            actual_model_used = m_gem_done.group(1)

        # Record retries and waited seconds from logs "Retrying request" and "Attempt 2" for 429
        if "retrying request" in msg_lower or (has_429 and ("attempt 2" in msg_lower or "attempt 3" in msg_lower)):
            log_retries += 1
            m_wait = re.search(r"(?:in|waiting|wait)\s+(\d+(?:\.\d+)?)\s*(?:seconds|second|s)\b", msg, re.I)
            if m_wait:
                log_waited += float(m_wait.group(1))
            else:
                m_wait2 = re.search(r"(\d+(?:\.\d+)?)\s*(?:seconds|second|s)\b", msg, re.I)
                if m_wait2:
                    log_waited += float(m_wait2.group(1))
        elif has_429 and "retrying in" in msg_lower:
            log_retries += 1
            m_wait = re.search(r"retrying in\s+(\d+(?:\.\d+)?)\s*(?:seconds|second|s)?\b", msg, re.I)
            if m_wait:
                log_waited += float(m_wait.group(1))

    if log_retries > retries:
        retries = log_retries
    if log_waited > seconds_waited:
        seconds_waited = log_waited

    if retrieval_only:
        actual_model_used = "retrieval_only"
    elif not actual_model_used:
        if state.get("retrieval_status") == "no_candidates":
            actual_model_used = "none"
        else:
            actual_model_used = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    model_used = actual_model_used

    # If error occurred or running retrieval-only, NEVER store error/fake text as answer
    if status != "ok" or retrieval_only:
        answer = ""
    else:
        raw_answer = state.get("response", "")
        if is_blank_answer(raw_answer) or (isinstance(raw_answer, str) and raw_answer.startswith("ERROR:")):
            status = "error_other"
            answer = ""
            err = raw_answer if isinstance(raw_answer, str) and raw_answer.startswith("ERROR:") else "Blank answer received"
        else:
            answer = raw_answer

    chunks = state.get("retrieved_chunks", [])
    pages_hit = []
    scores = []
    chunk_lookup = {}
    source_idx_lookup = {}

    for idx, c in enumerate(chunks):
        pt = c[0] if isinstance(c, (list, tuple)) and len(c) > 0 else c
        sc = c[1] if isinstance(c, (list, tuple)) and len(c) > 1 else None
        if sc is not None:
            try:
                scores.append(float(sc))
            except (ValueError, TypeError):
                pass
        payload = getattr(pt, "payload", {}) if hasattr(pt, "payload") else (pt if isinstance(pt, dict) else {})
        if payload:
            pg = payload.get("page")
            if pg is not None:
                pages_hit.append(pg)
            cid = payload.get("chunk_id")
            if cid:
                chunk_lookup[cid] = payload
            source_idx_lookup[idx + 1] = payload

    # Build citations_map and formatted answer matching main.py
    import uuid
    citations_map = {}
    citation_counter = 1
    cid_to_num = {}

    def get_or_create_citation_num(c_payload):
        nonlocal citation_counter
        cid = c_payload.get("chunk_id") or str(uuid.uuid4())
        if cid in cid_to_num:
            return cid_to_num[cid]
        num = str(citation_counter)
        citation_counter += 1
        cid_to_num[cid] = num
        doc_label = c_payload.get("doc_name") or c_payload.get("source_file", "Doc")
        citations_map[num] = {
            "chunk_id": cid,
            "doc_name": doc_label,
            "entity_name": c_payload.get("entity_name", "Unknown Entity"),
            "fiscal_year": c_payload.get("fiscal_year", "N/A"),
            "source_file": c_payload.get("source_file"),
            "page": c_payload.get("page"),
            "text": c_payload.get("text"),
            "bbox": c_payload.get("bbox", [])
        }
        return num

    def replace_citation(match):
        raw_inside = match.group(1).strip()
        tokens = [t.strip() for t in re.split(r'[,;]\s*', raw_inside) if t.strip()]
        resolved_tags = []
        for token in tokens:
            uuids = re.findall(r'[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}', token, re.I)
            if uuids:
                for cid in uuids:
                    if cid in chunk_lookup:
                        num = get_or_create_citation_num(chunk_lookup[cid])
                        tag = f"[{num}]"
                        if tag not in resolved_tags:
                            resolved_tags.append(tag)
                continue
            src_num_match = re.match(r'^(?:SOURCE|Source|uuid)[\s\-_]*(\d+)$', token, re.I)
            if src_num_match:
                s_idx = int(src_num_match.group(1))
                if s_idx in source_idx_lookup:
                    num = get_or_create_citation_num(source_idx_lookup[s_idx])
                    tag = f"[{num}]"
                    if tag not in resolved_tags:
                        resolved_tags.append(tag)
                continue
            if token.isdigit():
                d_idx = int(token)
                if d_idx in source_idx_lookup:
                    num = get_or_create_citation_num(source_idx_lookup[d_idx])
                    tag = f"[{num}]"
                    if tag not in resolved_tags:
                        resolved_tags.append(tag)
                continue
        if resolved_tags:
            return " ".join(resolved_tags)
        if re.search(r'[a-f0-9]{8}-[a-f0-9]{4}|^(?:SOURCE|Source|uuid)[\s\-_]*\d+$', raw_inside, re.I):
            return ""
        return match.group(0)

    _OPEN_BRACKETS  = '\u3010\u3014\uff3b\u27e6\u2045\u2768\u276a\u276c\u276e\u2770\u2772\u2774'
    _CLOSE_BRACKETS = '\u3011\u3015\uff3d\u27e7\u2046\u2769\u276b\u276d\u276f\u2771\u2773\u2775'
    formatted_answer = answer
    for _ob, _cb in zip(_OPEN_BRACKETS, _CLOSE_BRACKETS):
        formatted_answer = formatted_answer.replace(_ob, '[').replace(_cb, ']')
    formatted_answer = re.sub(r'\[([^\]]+)\]', replace_citation, formatted_answer)

    # Extract passed chunk IDs from log interceptor if available
    passed_cids = None
    for msg in interceptor.messages:
        m = re.search(r"Synthesizer Final Chunk IDs \(Count: \d+\): (\[.*?\])", msg)
        if m:
            try:
                import ast
                passed_cids = ast.literal_eval(m.group(1))
                break
            except Exception:
                pass

    # Build context string and context_chunks
    if "context" in state and state["context"]:
        context_str = state["context"]
        context_chunks = state.get("context_chunks", [])
        if not context_chunks:
            for idx, c in enumerate(chunks):
                pt = c[0] if isinstance(c, (list, tuple)) and len(c) > 0 else c
                payload = getattr(pt, "payload", {}) if hasattr(pt, "payload") else (pt if isinstance(pt, dict) else {})
                cid = payload.get("chunk_id", f"chunk-{idx+1}")
                context_chunks.append({
                    "id": cid,
                    "page": payload.get("page"),
                    "text": payload.get("text", "")
                })
    else:
        context_chunks = []
        context_parts = []
        for idx, c in enumerate(chunks):
            pt = c[0] if isinstance(c, (list, tuple)) and len(c) > 0 else c
            payload = getattr(pt, "payload", {}) if hasattr(pt, "payload") else (pt if isinstance(pt, dict) else {})
            cid = payload.get("chunk_id", f"chunk-{idx+1}")
            if passed_cids is not None and cid not in passed_cids:
                continue
            src = payload.get("doc_name") or payload.get("source_file", "Unknown")
            entity = payload.get("entity_name", "Unknown Entity")
            fy = payload.get("fiscal_year", "N/A")
            page = payload.get("page", "N/A")
            text = payload.get("text", "")
            context_chunks.append({
                "id": cid,
                "page": payload.get("page"),
                "text": text
            })
            context_parts.append(
                f"\n--- SOURCE {idx+1} [Doc: {src} | Entity: {entity} | FY: {fy} | Page: {page} | Chunk ID: {cid}] ---\n{text}\n"
            )
        context_str = "".join(context_parts)

    # Retrieval hit check from saved context
    gold_page = q_item.get("gold_page")
    gold_answers = q_item.get("gold_answers", [])
    answerable = q_item.get("answerable", True)
    q_type = q_item.get("type", "unknown")

    retrieval_hit = None
    if not answerable:
        retrieval_hit = "n/a"
    elif not context_str:
        retrieval_hit = "n/a (old row)"
    else:
        from eval_snapshot.score_golden import match_item
        if q_type == "list":
            found = sum(
                1 for g in gold_answers
                if (any(match_item(str(alt), context_str) for alt in g) if isinstance(g, (list, tuple))
                    else match_item(str(g), context_str))
            )
            retrieval_hit = f"{found}/{len(gold_answers)}"
        elif qid == "S10":
            retrieval_hit = any(match_item(str(g), context_str) for g in gold_answers)
        else:
            retrieval_hit = all(
                (any(match_item(str(alt), context_str) for alt in g) if isinstance(g, (list, tuple))
                 else match_item(str(g), context_str))
                for g in gold_answers
            ) if gold_answers else False

    # Confidence calculation: reuse compute_confidence with same inputs as main.py
    conf_level = "unscored"
    conf_score = None
    if answer:
        try:
            from core.confidence import compute_confidence
            conf = compute_confidence(
                answer=formatted_answer,
                question=q_item["question"],
                citations_map=citations_map,
                scores=scores,
                retrieval_status=state.get("retrieval_status"),
                cached=False,
                reranker_kind=state.get("reranker_kind"),
            )
            conf_level = conf.get("level", "unscored")
            conf_score = conf.get("score")
        except Exception:
            pass

    row = {
        "id":                 qid,
        "status":             status,
        "type":               q_item["type"],
        "answerable":         q_item["answerable"],
        "question":           q_item["question"],
        "answer":             answer,
        "error":              err,
        "error_type":         err_type,
        "error_message":      err_msg,
        "gold_page":          gold_page,
        "gold_answers":       q_item["gold_answers"],
        "pages_hit":          pages_hit,
        "retrieval_hit":      retrieval_hit,
        "context":            context_str,
        "context_chunks":     context_chunks,
        "conf_level":         conf_level,
        "conf_score":         conf_score,
        "model_used":         actual_model_used,
        "actual_model_used":  actual_model_used,
        "groq_calls":         groq_calls,
        "llm_call_count":     llm_call_count,
        "retries":            retries,
        "seconds_waited":     round(seconds_waited, 2),
        "finish_reason":      finish_reason,
        "elapsed_s":          round(elapsed, 2),
    }
    if retrieval_only:
        row["retrieval_only"] = True
    return row


# ── runner / batch coordinator ──────────────────────────────────────────────

def _load_target_questions(
    all_questions: List[Dict[str, Any]],
    ids_path: str,
) -> List[Dict[str, Any]]:
    """Load and validate an ordered subset of questions from a JSON ID list."""
    if not os.path.exists(ids_path):
        raise FileNotFoundError(f"Subset IDs file not found: {ids_path}")
    with open(ids_path, "r", encoding="utf-8") as f:
        selected_ids = json.load(f)
    if not isinstance(selected_ids, list):
        raise ValueError(f"Subset file must contain a JSON list of IDs: {ids_path}")

    q_by_id = {q["id"]: q for q in all_questions}
    selected = []
    for item in selected_ids:
        qid = item["id"] if isinstance(item, dict) else item
        if qid not in q_by_id:
            msg = f"Question ID '{qid}' missing from golden_set.json"
            print(f"ERROR: {msg}")
            raise ValueError(msg)
        selected.append(q_by_id[qid])
    return selected


def run_evaluation(
    golden_doc: str,
    batch_size: int = 8,
    only_ids: Optional[List[str]] = None,
    sleep_between: float = 8.0,
    skip_preflight: bool = False,
    lite: bool = False,
    force: bool = False,
    agent_app: Any = None,
    results_path: str = RESULTS_FILE,
    errors_path: str = ERRORS_FILE,
    prev_path: Optional[str] = None,
    golden_set_path: str = GOLDEN_SET,
    lite_ids_path: str = LITE_IDS_FILE,
    subset_path: Optional[str] = None,
    retrieval_only: bool = False,
) -> List[Dict[str, Any]]:
    """
    Main evaluation coordinator.
    Resumable, rate-limit safe, batches questions and reports summary.
    """
    if lite and subset_path:
        raise ValueError("Cannot specify both --lite and --subset")

    # 1. Clean existing results & get completed ok IDs
    done_ids = migrate_existing_results(results_path, errors_path)

    # 2. Load questions
    with open(golden_set_path, "r", encoding="utf-8") as f:
        all_questions = json.load(f)

    # If --subset or --lite is specified, select only those IDs in that order
    ids_file = subset_path or (lite_ids_path if lite else None)
    if ids_file:
        target_questions = _load_target_questions(all_questions, ids_file)
    else:
        target_questions = all_questions

    # Filter by --only if specified
    if only_ids:
        only_set = set(only_ids)
        target_questions = [q for q in target_questions if q["id"] in only_set]

    # If --force is specified with --lite, --subset, or --only, backup results file and re-run target IDs
    if force and (lite or subset_path or only_ids):
        backup_path = prev_path or os.path.join(os.path.dirname(os.path.abspath(results_path)), "golden_results.prev.jsonl")
        if os.path.exists(results_path):
            import shutil
            backup_dir = os.path.dirname(backup_path)
            if backup_dir:
                os.makedirs(backup_dir, exist_ok=True)
            shutil.copy2(results_path, backup_path)
            print(f"Backed up {results_path} to {backup_path}")
        target_id_set = {q["id"] for q in target_questions}
        done_ids = done_ids - target_id_set

    # Determine pending questions and already completed for this specific run
    target_ids = {q["id"] for q in target_questions}
    completed_for_run = [qid for qid in target_ids if qid in done_ids]
    pending = [q for q in target_questions if q["id"] not in done_ids]
    print(f"Total questions: {len(target_questions)} | Already completed (OK): {len(completed_for_run)} | Pending: {len(pending)}")

    if not pending:
        print("All target questions have status 'ok'. Nothing to run.")
        return []

    # 3. Preflight check before first question
    if not skip_preflight and not os.environ.get("SKIP_PREFLIGHT"):
        run_preflight(check_groq=not retrieval_only)

    # 4. Lazy-load pipeline if not provided
    if agent_app is None:
        print("Loading pipeline (LangGraph agent_app)...")
        from core.agent_graph import app as imported_app
        agent_app = imported_app

    doc_id = os.path.splitext(golden_doc)[0]
    batch_to_run = pending[:batch_size]
    print(f"Running batch of {len(batch_to_run)} questions (batch limit: {batch_size})...\n")

    res_dir = os.path.dirname(results_path)
    if res_dir:
        os.makedirs(res_dir, exist_ok=True)

    executed_results = []
    consecutive_network_errors = 0

    for i, q in enumerate(batch_to_run):
        qid = q["id"]
        row = run_single_question(q, doc_id=doc_id, agent_app=agent_app, retrieval_only=retrieval_only)

        # Save immediately to results file (atomic append)
        with open(results_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        # Save errored questions to golden_errors.jsonl immediately with exception type and message
        if row["status"] != "ok":
            err_dir = os.path.dirname(errors_path)
            if err_dir:
                os.makedirs(err_dir, exist_ok=True)
            with open(errors_path, "a", encoding="utf-8") as ef:
                ef.write(json.dumps(row) + "\n")

        executed_results.append(row)

        status_sym = "OK" if row["status"] == "ok" else f"ERR({row['status']})"
        print(
            f"[{i+1:02d}/{len(batch_to_run)}] {qid:3s} status={status_sym:15s} "
            f"model={row.get('model_used', 'n/a')} retries={row['retries']} "
            f"waited={row['seconds_waited']}s elapsed={row['elapsed_s']}s"
        )

        # Fail fast on missing Python dependencies instead of continuing the batch
        if row.get("error_type") in ("ModuleNotFoundError", "ImportError"):
            print(f"\n[ERROR] Missing dependency on {qid}: {row.get('error')}")
            print("Aborting batch immediately — install missing packages before re-running.")
            sys.exit(1)

        # Track network errors on first 3 questions
        if row["status"] == "error_network":
            consecutive_network_errors += 1
            if i < 3 and consecutive_network_errors == (i + 1):
                if consecutive_network_errors >= 3:
                    print("\n[ERROR] First 3 questions failed with network errors.")
                    print("Please run outside the sandbox (e.g. with network access enabled).")
                    sys.exit(1)
        else:
            consecutive_network_errors = 0

        if i < len(batch_to_run) - 1:
            time.sleep(sleep_between)

    # Calculate remaining
    remaining = len(pending) - len(batch_to_run)
    print(f"\nBatch completed ({len(batch_to_run)} questions processed). {remaining} questions remain.")

    # 5. Summary
    ok_count = sum(1 for r in executed_results if r["status"] == "ok")
    net_count = sum(1 for r in executed_results if r["status"] == "error_network")
    rate_count = sum(1 for r in executed_results if r["status"] == "error_rate_limit")
    other_count = sum(1 for r in executed_results if r["status"] == "error_other")
    tot_retries = sum(r["retries"] for r in executed_results)
    tot_waited = sum(r["seconds_waited"] for r in executed_results)

    models_count: Dict[str, int] = {}
    for r in executed_results:
        m = r.get("model_used", "unknown")
        models_count[m] = models_count.get(m, 0) + 1

    print("\n" + "=" * 55)
    print("RUN SUMMARY")
    print(f"Processed in this run : {len(executed_results)}")
    print(f"  OK                  : {ok_count}")
    print(f"  Network errors      : {net_count}")
    print(f"  Rate-limit errors   : {rate_count}")
    print(f"  Other errors        : {other_count}")
    print(f"Total retries         : {tot_retries}")
    print(f"Total wait time       : {tot_waited:.1f} s")
    print(f"Models used           : {models_count}")
    print(f"Questions remaining   : {remaining}")
    print("=" * 55 + "\n")

    return executed_results


# ── CLI entrypoint ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="AuditMind Golden Question Set Runner")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (default: 8)")
    parser.add_argument("--lite", action="store_true", help="Run lite evaluation subset (12 questions)")
    parser.add_argument("--subset", type=str, default=None, help="Path to JSON list of question IDs to run (e.g. eval_snapshot/subset_13.json)")
    parser.add_argument("--only", type=str, default=None, help="Comma-separated question IDs (e.g. S1,S2)")
    parser.add_argument("--sleep", type=float, default=8.0, help="Seconds between questions (default: 8.0)")
    parser.add_argument("--doc", type=str, default=None, help="Document filename")
    parser.add_argument("--skip-preflight", action="store_true", help="Skip preflight checks")
    parser.add_argument("--force", action="store_true", help="Re-run selected IDs even if already OK (with --lite, --subset, or --only)")
    parser.add_argument("--retrieval-only", action="store_true", help="Run retrieval and reranking only (skip LLM synthesis and Groq preflight)")
    parser.add_argument("--results", type=str, default=RESULTS_FILE, help="Path to results JSONL file (default: eval_snapshot/golden_results.jsonl)")
    parser.add_argument("--errors", type=str, default=ERRORS_FILE, help="Path to errors JSONL file (default: eval_snapshot/golden_errors.jsonl)")
    parser.add_argument("--prev", type=str, default=None, help="Path to backup results JSONL file for --force (default: golden_results.prev.jsonl in results dir)")
    args = parser.parse_args()

    doc_name = args.doc or os.environ.get("GOLDEN_DOC", "Publicdisclosure_24082018040049PM.pdf")
    only_list = [x.strip() for x in args.only.split(",")] if args.only else None

    try:
        run_evaluation(
            golden_doc=doc_name,
            batch_size=args.batch,
            only_ids=only_list,
            sleep_between=args.sleep,
            skip_preflight=args.skip_preflight,
            lite=args.lite,
            force=args.force,
            results_path=args.results,
            errors_path=args.errors,
            prev_path=args.prev,
            subset_path=args.subset,
            retrieval_only=args.retrieval_only,
        )
    except ValueError as e:
        sys.exit(1)


if __name__ == "__main__":
    main()
