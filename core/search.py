import os
import re
import time
import logging
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http import models
from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger("AuditMind")
# 1. Load environment and initialize clients
load_dotenv()
qdrant_url = os.getenv("QDRANT_URL")
qdrant_api_key = os.getenv("QDRANT_API_KEY")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "audit_documents")
collection_name = QDRANT_COLLECTION

import time as _time
client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)

# ---------------------------------------------------------------------------
# Qdrant call wrapper with exponential-backoff retry
# ---------------------------------------------------------------------------
_TRANSIENT_TOKENS = (
    "getaddrinfo", "connection error", "connecterror", "connection reset",
    "connection aborted", "forcibly closed", "broken pipe",
    "responsehandlingexception", "socket", "10053", "10054", "10060",
    "11001", "11002", "errno", "timeout", "timed out",
    "remoteprotocolerror", "remotepathreset",
)

def _qdrant_call(fn, *args, max_retries: int = 3, base_delay: float = 1.0, **kwargs):
    """
    Execute a callable that makes a Qdrant network call with exponential-backoff
    retry on transient DNS / connection errors.

    :param fn:          Callable to invoke, e.g. client.query_points
    :param max_retries: Maximum number of retry attempts (default 3).
    :param base_delay:  Initial wait in seconds; doubles each attempt (1 → 2 → 4).
    :raises:            Re-raises the last exception if all retries are exhausted.
    """
    attempt = 0
    last_exc = None
    while attempt <= max_retries:
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            err_lower = str(exc).lower()
            is_transient = any(tok in err_lower for tok in _TRANSIENT_TOKENS)
            if is_transient and attempt < max_retries:
                wait = base_delay * (2 ** attempt)
                logger.warning(
                    f"[Qdrant] Transient network error (attempt {attempt + 1}/{max_retries}): "
                    f"{exc}. Retrying in {wait:.1f}s..."
                )
                _time.sleep(wait)
                last_exc = exc
                attempt += 1
            else:
                raise
    raise last_exc
# ---------------------------------------------------------------------------

_indexes_ensured = False

def ensure_payload_indexes(client=None, target_collection: Optional[str] = None):
    """
    Ensure payload indexes exist for filtering fields in Qdrant.
    Creates keyword indexes on doc_id, doc_name, source_file, source_type, report_type,
    group_id, ingest_job_id, an integer index on page, and a full-text index on text.
    Skips any that already exist.
    """
    global _indexes_ensured
    try:
        target_client = client if client is not None else globals().get("client")
        target_col = target_collection or collection_name
        if not target_client:
            return
        if client is None and (not qdrant_url or not qdrant_api_key):
            return

        keyword_fields = [
            "doc_id", "doc_name", "source_file", "source_type",
            "report_type", "group_id", "ingest_job_id",
        ]
        for field in keyword_fields:
            try:
                target_client.create_payload_index(
                    collection_name=target_col,
                    field_name=field,
                    field_schema="keyword"
                )
            except Exception as idx_err:
                err_str = str(idx_err).lower()
                if "already exists" in err_str or "conflict" in err_str:
                    continue
                logger.warning(f"Payload index creation for '{field}' failed: {idx_err}")

        # Integer index on page
        try:
            target_client.create_payload_index(
                collection_name=target_col,
                field_name="page",
                field_schema="integer"
            )
        except Exception as idx_err:
            err_str = str(idx_err).lower()
            if "already exists" not in err_str and "conflict" not in err_str:
                logger.warning(f"Payload index creation for 'page' failed: {idx_err}")

        # Full-text index on text (WORD tokenizer, lowercase, 2..20 chars)
        try:
            target_client.create_payload_index(
                collection_name=target_col,
                field_name="text",
                field_schema=models.TextIndexParams(
                    type="text",
                    tokenizer=models.TokenizerType.WORD,
                    lowercase=True,
                    min_token_len=2,
                    max_token_len=20,
                ),
            )
        except Exception as idx_err:
            err_str = str(idx_err).lower()
            if "already exists" not in err_str and "conflict" not in err_str:
                logger.warning(f"Payload index creation for 'text' failed: {idx_err}")

        _indexes_ensured = True
    except Exception as e:
        logger.warning(f"ensure_payload_indexes failed: {e}")

# Call once on collection setup
try:
    if qdrant_url and qdrant_api_key:
        ensure_payload_indexes(client)
except Exception as _init_idx_err:
    logger.debug("Initial ensure_payload_indexes deferred: %s", _init_idx_err)

import threading

_embeddings_instance = None
_embeddings_lock = threading.Lock()

def get_embedding_model():
    """
    Thread-safe lazy loader for the HuggingFace embedding model.
    """
    global _embeddings_instance
    if _embeddings_instance is None:
        with _embeddings_lock:
            if _embeddings_instance is None:
                t0 = time.time()
                logger.info("Loading local embedding model (BAAI/bge-small-en-v1.5)...")
                _embeddings_instance = HuggingFaceEmbeddings(
                    model_name="BAAI/bge-small-en-v1.5",
                    model_kwargs={'device': 'cpu'},
                    encode_kwargs={'normalize_embeddings': True}
                )
                t_load = time.time() - t0
                logger.info("Embedding model loaded in %.2fs", t_load)
    return _embeddings_instance

def __getattr__(name):
    if name == "embeddings":
        return get_embedding_model()
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

BGE_PREFIX = "Represent this sentence for searching relevant passages: "

def build_qdrant_filter(document_filter):
    """
    Helper to construct Qdrant payload Filter supporting single doc_id string or list of doc_ids.
    """
    if not document_filter:
        return None
    if isinstance(document_filter, list):
        if len(document_filter) == 0:
            return None
        elif len(document_filter) == 1:
            val = document_filter[0]
            return models.Filter(
                should=[
                    models.FieldCondition(key="doc_id", match=models.MatchValue(value=val)),
                    models.FieldCondition(key="source_file", match=models.MatchValue(value=val))
                ]
            )
        else:
            return models.Filter(
                should=[
                    models.FieldCondition(key="doc_id", match=models.MatchAny(any=document_filter)),
                    models.FieldCondition(key="source_file", match=models.MatchAny(any=document_filter))
                ]
            )
    elif isinstance(document_filter, str):
        return models.Filter(
            should=[
                models.FieldCondition(key="doc_id", match=models.MatchValue(value=document_filter)),
                models.FieldCondition(key="source_file", match=models.MatchValue(value=document_filter))
            ]
        )
    return None

def resolve_auto_scope(query: str, available_docs: List[dict]) -> List[str]:
    """
    Auto-detects target document IDs from a query by comparing query tokens/phrases
    against known entity_names, doc_names, and fiscal_years in available_docs.
    """
    if not available_docs:
        return []
    
    query_lower = query.lower()
    matched_doc_ids = []
    
    for doc in available_docs:
        d_id = doc.get("doc_id") or doc.get("doc_name")
        e_name = (doc.get("entity_name") or "").lower()
        d_name = (doc.get("doc_name") or "").lower()
        
        # Check entity name matching (e.g., "indianoil", "infosys")
        e_tokens = [t for t in re.split(r'\s+', e_name) if len(t) > 3 and t not in {"corporation", "limited", "services", "private"}]
        if (e_name and e_name in query_lower) or any(t in query_lower for t in e_tokens):
            if d_id not in matched_doc_ids:
                matched_doc_ids.append(d_id)
                continue
                
        # Check doc_name substring match
        clean_d_name = os.path.splitext(d_name)[0]
        if clean_d_name and len(clean_d_name) > 3 and clean_d_name in query_lower:
            if d_id not in matched_doc_ids:
                matched_doc_ids.append(d_id)
                
    return matched_doc_ids

# 2. Vector Search (Semantic)
def vector_search(query, limit=3, document_filter=None):
    # Embed the text query into 384 numbers using instruction prefix
    query_vector = get_embedding_model().embed_query(BGE_PREFIX + query)

    search_filter = build_qdrant_filter(document_filter)

    results = _qdrant_call(
        client.query_points,
        collection_name=collection_name,
        query=query_vector,
        query_filter=search_filter,
        limit=limit
    )
    points = results.points
    points.sort(key=lambda x: (x.score, str(x.id)), reverse=True)
    return points

# Helper to clean natural language queries for keyword matching
def clean_query_for_keyword(query):
    stopwords = {"who", "are", "the", "of", "what", "is", "did", "how", "does", "by", "for", "in", "to", "a", "an", "and", "or", "on", "as", "with", "about", "at", "from"}
    words = []
    for w in query.split():
        clean_w = "".join(c for c in w if c.isalnum() or c in ".,%$-").lower().strip(".,")
        if clean_w and clean_w not in stopwords:
            words.append(clean_w)
    return words

def extract_entity_phrases(query):
    """
    Extracts multi-word proper noun phrases (2+ consecutive capitalized words)
    and key audit domain terms (Key Audit Matters, Rule 11, CARO 2020)
    from a query string for entity-aware retrieval boosting and entity guard recovery.
    """
    phrases = []

    # Domain specific audit patterns
    domain_patterns = [
        r'\bKey Audit Matters?\b',
        r'\bRule 11(?:\([a-z0-9]+\))?\b',
        r'\bCARO 2020\b',
        r'\bAnnexure [A-Z]\b',
        r'\bOther Matters?\b',
        r'\bAuditor\'s Report\b',
        r'\bTraceability Matrix\b',
        r'\bUDIN\b',
        r'\bFirm Registration\b',
        r'\bMembership No\w*\b',
        r'\bSigning Partner\b',
    ]
    for p in domain_patterns:
        for match in re.finditer(p, query, re.IGNORECASE):
            found = match.group(0)
            if found not in phrases:
                phrases.append(found)

    segments = re.split(r'[,;()\[\]]', query)

    skip_words = {
        "state", "list", "name", "what", "how", "who", "where", "when", "why",
        "explain", "describe", "define", "compare", "trace", "identify", "provide",
        "the", "all", "each", "every", "any", "some", "under", "report",
        "does", "did", "are", "is", "was", "were", "have", "has", "had",
        "do", "been", "being", "if", "or", "and", "for", "not", "no", "but",
        "also", "with", "from", "this", "that", "these", "those", "which",
    }

    for segment in segments:
        words = segment.strip().split()
        current_phrase = []
        for w in words:
            clean = re.sub(r'[^a-zA-Z]', '', w)
            if clean and clean[0].isupper() and clean.lower() not in skip_words:
                current_phrase.append(clean)
            else:
                if len(current_phrase) >= 2:
                    p_str = " ".join(current_phrase)
                    if p_str not in phrases:
                        phrases.append(p_str)
                current_phrase = []
        if len(current_phrase) >= 2:
            p_str = " ".join(current_phrase)
            if p_str not in phrases:
                phrases.append(p_str)

    return phrases

# 3. Native Qdrant Keyword Search
def keyword_search(query, limit=3, document_filter = None):
    keyword_tokens = clean_query_for_keyword(query)
    if not keyword_tokens:
        return []

    entity_phrases = extract_entity_phrases(query)

    should_conditions = [
        models.FieldCondition(key="text", match=models.MatchText(text=token))
        for token in keyword_tokens
    ]

    filter_obj = build_qdrant_filter(document_filter)
    
    if filter_obj:
        query_filter = models.Filter(
            should=should_conditions,
            must=[filter_obj],
        )
    else:
        query_filter = models.Filter(should=should_conditions)

    try:
        results = []
        offset = None
        MAX_SCROLL = 5000
        while True:
            scroll_res, offset = _qdrant_call(
                client.scroll,
                collection_name=collection_name,
                scroll_filter=query_filter,
                limit=1000,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )
            results.extend(scroll_res)
            if offset is None or len(results) >= MAX_SCROLL:
                break
    except Exception as e:
        print(f"Keyword search failed: {e}")
        return []
    
    if not results:
        return []
        
    # In-memory term-frequency scoring for retrieved points
    scored_points = []
    import math
    N = len(results)
    df = {}
    for token in keyword_tokens:
        if any(not c.isalnum() for c in token):
            df[token] = sum(1 for p in results if token in p.payload.get("text", "").lower())
        else:
            df[token] = sum(1 for p in results if re.search(rf"\b{re.escape(token)}\b", p.payload.get("text", "").lower()))
            
    for point in results:
        text_lower = point.payload.get("text", "").lower()
        # Also score against embed_text (contains context prefix for table chunks)
        embed_lower = point.payload.get("embed_text", "").lower()
        combined_lower = text_lower + " " + embed_lower if embed_lower != text_lower else text_lower
        score = 0.0
        for token in keyword_tokens:
            if any(not c.isalnum() for c in token):
                tf = combined_lower.count(token)
            else:
                tf = len(re.findall(rf"\b{re.escape(token)}\b", combined_lower))
                
            if tf > 0:
                idf = math.log((N + 1) / (df.get(token, 0) + 1)) + 1.0
                score += tf * idf
                
        # Bonus for full multi-word entity phrase matches
        for phrase in entity_phrases:
            if phrase.lower() in combined_lower:
                score += 5.0
        if score > 0:
            scored_points.append((score, point))
            
    scored_points.sort(key=lambda x: (x[0], str(x[1].id)), reverse=True)
    return [p for score, p in scored_points[:limit]]


def expand_query_abbreviations(query: str) -> str:
    """Expands specific abbreviations for better retrieval."""
    expansions = {
        r'\bCA\b': "Chartered Accountants, statutory auditors, audit firm, partner",
        r'\bCAs\b': "Chartered Accountants, statutory auditors, audit firm, partner"
    }
    expanded = query
    for pattern, replacement in expansions.items():
        expanded = re.sub(pattern, replacement, expanded, flags=re.IGNORECASE)
    return expanded

DEFAULT_RETRIEVAL_MODE = "vector_only"


# 4. Retrieval Entrypoint (Explicit vector-only default; optional RETRIEVAL_MODE=hybrid RRF)
def hybrid_search(query, limit=3, k=60, document_filter: str = None):
    query = expand_query_abbreviations(query)
    t_start = time.time()
    vec_results = vector_search(query, limit=limit * 2, document_filter=document_filter)
    t_vec = time.time() - t_start

    def _normalise(t: str) -> str:
        t = t.replace("\r\n", "\n").replace("\r", "\n")
        t = re.sub(r"\s+", " ", t)
        return t.strip()

    retrieval_mode = os.getenv("RETRIEVAL_MODE", DEFAULT_RETRIEVAL_MODE).strip().lower()
    if retrieval_mode != "hybrid":
        vector_only_results = []
        seen_normalised = set()
        for point in vec_results:
            raw_text = point.payload.get("text", "")
            normalised = _normalise(raw_text)
            if normalised not in seen_normalised:
                seen_normalised.add(normalised)
                vector_only_results.append((point, float(getattr(point, "score", 0.0) or 0.0)))
                if len(vector_only_results) >= limit:
                    break
        logger.info(f"  [STAGE 2]  Vector Search (vector_only): {t_vec:.3f} s")
        return vector_only_results

    t_key_start = time.time()
    key_results = keyword_search(query, limit=limit * 2, document_filter=document_filter)
    t_key = time.time() - t_key_start

    t_rrf_start = time.time()
    w_vec = 1.0
    w_key = 1.0
    
    words = query.split()
    is_short = len(words) < 8
    
    has_capitalized = False
    for i, w in enumerate(words):
        clean_w = "".join(c for c in w if c.isalnum())
        if clean_w and clean_w[0].isupper():
            if i > 0 or clean_w in ["Auditor", "Auditors", "GST", "EBITDA", "Hyderabad"]:
                has_capitalized = True
                break
                
    if is_short or has_capitalized:
        w_key = 3.0
        
    rrf_scores = {}
    doc_map = {}
    
    for rank, point in enumerate(vec_results):
        point_id = point.id
        doc_map[point_id] = point
        rrf_scores[point_id] = rrf_scores.get(point_id, 0.0) + (w_vec / (rank + 1 + k))
        
    for rank, point in enumerate(key_results):
        point_id = point.id
        doc_map[point_id] = point
        rrf_scores[point_id] = rrf_scores.get(point_id, 0.0) + (w_key / (rank + 1 + k))
        
    sorted_ids = sorted(rrf_scores.items(), key=lambda item: (item[1], str(item[0])), reverse=True)

    hybrid_results = []
    seen_normalised = set()
    for point_id, score in sorted_ids:
        point_obj = doc_map[point_id]
        raw_text = point_obj.payload.get("text", "")
        normalised = _normalise(raw_text)

        if normalised not in seen_normalised:
            seen_normalised.add(normalised)
            hybrid_results.append((point_obj, score))
            if len(hybrid_results) >= limit:
                break

    t_rrf = time.time() - t_rrf_start
    logger.info(f"  [STAGE 2a] Vector Search (Qdrant Cloud): {t_vec:.3f} s")
    logger.info(f"  [STAGE 2b] Keyword Search (TF-IDF):     {t_key:.3f} s")
    logger.info(f"  [STAGE 3]  RRF Candidate Fusion:         {t_rrf:.3f} s")
    return hybrid_results

def fetch_siblings_by_group_id(group_ids: List[str], document_filter: Any = None) -> List[Any]:
    """
    Fetches all Qdrant chunks that share a group_id with any of the provided group_ids.
    Used for sibling expansion to guarantee completeness of multi-chunk paragraphs.
    """
    if not group_ids:
        return []
        
    must_conditions = [
        models.FieldCondition(
            key="group_id", 
            match=models.MatchAny(any=group_ids)
        )
    ]
    
    doc_filter_obj = build_qdrant_filter(document_filter)
    if doc_filter_obj:
        must_conditions.append(doc_filter_obj)
        
    try:
        response = _qdrant_call(
            client.scroll,
            collection_name=collection_name,
            scroll_filter=models.Filter(must=must_conditions),
            limit=1000,
            with_payload=True,
            with_vectors=False
        )
        return response[0] if response else []
    except Exception as e:
        logger.error(f"Failed to fetch siblings: {e}")
        return []


def chunk_needs_next_continuation(text: str, source_type: str = "prose") -> bool:
    """
    Detect whether a chunk ends mid-table or on an orphaned table header stub,
    indicating critical trailing rows or summary totals may sit in chunk_index + 1.
    """
    if source_type == "document_card" or not text:
        return False
    body = text.split("]\n\n", 1)[-1] if text.startswith("[Document:") and "]\n\n" in text else text
    lines = []
    for ln in body.splitlines():
        s = ln.strip()
        if not s:
            continue
        if re.search(r"scanned by camscanner", s, re.I):
            continue
        lines.append(s)

    while lines and re.match(r"^\d{1,4}(?:\s*\|\s*\d{1,4})?$", lines[-1]):
        lines.pop()
    if not lines:
        return False

    # Case A: Chunk ends directly on a short table column header stub (no row values yet)
    last = lines[-1]
    if (
        len(last) <= 60
        and not last.endswith((".", "!", "?"))
        and re.search(r"\b(month|amount|particulars|year|deductor|description|sl\.?\s*no|qty|rate|balance)\b", last, re.I)
        and re.search(r"\s+\S+", last)
        and not re.search(r"\d+[.,]\d+|\btotal\b|\d{4}", last, re.I)
    ):
        return True

    # Case B: Tail of chunk contains tabular rows without a closing Total / Grand Total row
    def _is_table_row(ln: str) -> bool:
        if "|" in ln and re.search(r"\d", ln):
            return True
        if re.search(r"\b\d{4}-\d{2}\b.*\d+(?:\.\d{2})?\b", ln):
            return True
        if len(re.findall(r"\b\d+(?:\.\d{2})?\b", ln)) >= 2 and re.search(r"\d+\.\d{2}", ln):
            return True
        return False

    tail = lines[-6:]
    if sum(1 for ln in tail if _is_table_row(ln)) >= 2:
        has_total = any(re.search(r"\b(?:grand\s+)?total\b", ln, re.I) for ln in tail)
        if not has_total:
            return True
    return False


def is_table_continuation_chunk(text: str) -> bool:
    """
    Validate that a candidate chunk_index + 1 chunk begins with table rows or totals
    rather than starting a brand-new unrelated observation or note.
    """
    if not text:
        return False
    body = text.split("]\n\n", 1)[-1] if text.startswith("[Document:") and "]\n\n" in text else text
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    if not lines:
        return False
    if re.match(r"^(?:observation\s*#|note\s+\d+|annexure|independent auditor)", lines[0], re.I):
        return False
    head = lines[:4]
    return any(
        re.search(r"\b(?:grand\s+)?total\b|\|", ln, re.I)
        or re.search(r"\b\d{4}-\d{2}\b|\b(?:APR|MAY|JUNE?|JUL|AUG|SEP|OCT|NOV|DEC|JAN|FEB|MAR)-\d{2}\b", ln, re.I)
        for ln in head
    )


def fetch_next_continuation_chunks(
    seed_chunks: List[Any],
    document_filter: Any = None,
    max_seeds: int = 2,
) -> List[Any]:
    """
    For up to max_seeds leading chunks whose structure suggests a split table or stub,
    look up chunk_index + 1 on the same or immediately following page via indexed doc_id + page filters.
    Returns list of (seed_point, next_point) pairs.
    """
    if not seed_chunks:
        return []

    pairs = []
    checked = 0
    for item in seed_chunks:
        if checked >= max_seeds:
            break
        pt = item[0] if isinstance(item, (tuple, list)) else item
        pl = getattr(pt, "payload", None) or {}
        if pl.get("source_type") == "document_card":
            continue
        checked += 1

        if not chunk_needs_next_continuation(pl.get("text", ""), pl.get("source_type", "prose")):
            continue

        doc_id = pl.get("doc_id") or pl.get("source_file")
        seed_page = pl.get("page")
        seed_idx = pl.get("chunk_index")
        if not doc_id or seed_page is None or seed_idx is None:
            continue

        try:
            seed_page_i = int(seed_page)
            target_idx = int(seed_idx) + 1
        except (TypeError, ValueError):
            continue

        must_conditions = [
            models.FieldCondition(
                key="page",
                match=models.MatchAny(any=[seed_page_i, seed_page_i + 1]),
            )
        ]
        doc_filter_obj = build_qdrant_filter([doc_id] if isinstance(doc_id, str) else doc_id)
        if doc_filter_obj:
            must_conditions.append(doc_filter_obj)

        try:
            response = _qdrant_call(
                client.scroll,
                collection_name=collection_name,
                scroll_filter=models.Filter(must=must_conditions),
                limit=50,
                with_payload=True,
                with_vectors=False,
            )
            candidates = response[0] if response else []
        except Exception as e:
            logger.debug("Failed to fetch continuation chunk: %s", e)
            continue

        next_pt = next(
            (
                c
                for c in candidates
                if (getattr(c, "payload", None) or {}).get("chunk_index") == target_idx
                and (getattr(c, "payload", None) or {}).get("source_type") != "document_card"
            ),
            None,
        )
        if next_pt is not None:
            next_text = (getattr(next_pt, "payload", None) or {}).get("text", "")
            if is_table_continuation_chunk(next_text):
                pairs.append((pt, next_pt))

    return pairs

if __name__ == "__main__":
    test_query = "Section 194C"
    print(f"\nSearching for: '{test_query}'\n")
    hyb_res = hybrid_search(test_query, limit=2)
    for idx, (hit, rrf_score) in enumerate(hyb_res):
        print(f"Rank {idx+1} (RRF Score: {rrf_score:.5f}): {hit.payload['text'][:150]}...")
