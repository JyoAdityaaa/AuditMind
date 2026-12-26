import re
import os
import uuid
import logging
import time
import json
from typing import TypedDict, List, Dict, Any, Optional
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from qdrant_client import QdrantClient

# Import our retrieval and reranking logic
from core.search import hybrid_search, extract_entity_phrases, resolve_auto_scope, QDRANT_COLLECTION
from core.rerank import rerank_candidates, get_active_reranker_kind, RERANK_TOP_N, RERANK_TOP_N_WIDE

# Import our synthesizer logic
from core.synthesizer import synthesize_answer, client as gemini_client
from google.genai import types

# 0. Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] (%(filename)s:%(lineno)d): %(message)s',
    handlers=[
        logging.FileHandler("logs/auditmind.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("AuditMind")

load_dotenv()

# 1. Define the State structure
class AgentState(TypedDict):
    question: str
    chat_history: List[Dict[str, Any]]
    next_node: str
    retrieved_chunks: List[Dict[str, Any]]
    live_data: str
    response: str
    logs: List[str]
    document_id: Optional[str]
    selected_doc_ids: Optional[List[str]]
    doc_catalog: List[Dict[str, Any]]
    resolved_query: str
    target_doc_ids: List[str]
    execution_plan: Dict[str, Any]
    retrieval_status: Optional[str]
    reranker_kind: Optional[str]

# Dynamic Retrieval Constants
DEFAULT_RETRIEVAL_LIMIT = 30
DEFAULT_RERANK_TOP_K = 15

MULTI_HOP_RETRIEVAL_LIMIT = 50
MULTI_HOP_RERANK_TOP_K = 20

SUMMARY_RETRIEVAL_LIMIT = 50
SUMMARY_RERANK_TOP_K = 20

_catalog_cache = None
_catalog_cache_time = 0
CATALOG_CACHE_TTL = int(os.getenv("CATALOG_CACHE_TTL", "300"))  # 5 minutes default cache TTL

def invalidate_catalog_cache():
    """Invalidates the in-memory document catalog cache."""
    global _catalog_cache, _catalog_cache_time
    _catalog_cache = None
    _catalog_cache_time = 0

def fetch_workspace_catalog() -> List[Dict[str, Any]]:
    """
    Fetches the live list of uploaded documents and metadata from Qdrant vector store (cached in memory for 60s).
    """
    global _catalog_cache, _catalog_cache_time
    now = time.time()
    if _catalog_cache is not None and (now - _catalog_cache_time) < CATALOG_CACHE_TTL:
        return _catalog_cache

    try:
        qdrant_url = os.getenv("QDRANT_URL")
        qdrant_api_key = os.getenv("QDRANT_API_KEY")
        if not qdrant_url or not qdrant_api_key:
            return []
        qc = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        col_name = QDRANT_COLLECTION
        existing = [c.name for c in qc.get_collections().collections]
        if col_name not in existing:
            return []
            
        records, _ = qc.scroll(collection_name=col_name, limit=1000)
        doc_map = {}
        for r in records:
            p = getattr(r, "payload", {})
            d_id = p.get("doc_id") or p.get("source_file")
            if d_id and d_id not in doc_map:
                doc_map[d_id] = {
                    "doc_id": d_id,
                    "doc_name": p.get("doc_name") or p.get("source_file", "Document"),
                    "entity_name": p.get("entity_name", "Unknown Entity"),
                    "fiscal_year": p.get("fiscal_year", "N/A"),
                    "report_type": p.get("report_type", "Auditor's Report"),
                    "page_count": p.get("page_count", 1),
                    "upload_timestamp": p.get("upload_timestamp", "")
                }
        _catalog_cache = list(doc_map.values())
        _catalog_cache_time = now
        return _catalog_cache
    except Exception as e:
        logger.warning(f"Could not fetch workspace catalog: {e}")
        return []

def get_retrieval_limits(query: str):
    """
    Dynamically determines retrieval limits based on query heuristics.
    """
    query_lower = query.lower()
    summary_keywords = ["summarize", "executive summary", "overview", "throughout"]
    multi_hop_keywords = [
        "trace", "compare", "across", "explain", "calculate", "percentage", "rank", "proportion",
        "construct", "matrix", "identify", "list", "detail", "perform", "provide",
        "each", "every", "structured", "analysis", "complete", "comprehensive",
        "for each", "all", "specify", "cite", "state the", "what are",
        "key audit matter", "key audit matters", "kam", "traceability matrix", "sub-clause", "rule 11", "dispute", "not applicable",
    ]
    
    if any(kw in query_lower for kw in summary_keywords):
        return SUMMARY_RETRIEVAL_LIMIT, SUMMARY_RERANK_TOP_K
    elif any(kw in query_lower for kw in multi_hop_keywords):
        return MULTI_HOP_RETRIEVAL_LIMIT, MULTI_HOP_RERANK_TOP_K
    else:
        return DEFAULT_RETRIEVAL_LIMIT, DEFAULT_RERANK_TOP_K

def rewrite_query_with_llm(question: str, history: List[Dict[str, Any]], catalog: List[Dict[str, Any]]) -> str:
    """
    Step 1: Rewrites a follow-up query into a standalone query with explicit entity/document references.
    """
    if not history and not catalog:
        return question

    history_str = "\n".join([f"{msg.get('role', 'user')}: {msg.get('content', '')}" for msg in history[-3:]]) if history else "No previous chat history."
    cat_str = "\n".join([f"- {d.get('doc_name')} (Entity: {d.get('entity_name')}, FY: {d.get('fiscal_year')})" for d in catalog]) if catalog else "No catalog metadata."

    prompt = f"""You are a query rewriting assistant for a financial and audit RAG pipeline.
Given the conversation history, available workspace documents catalog, and a user question, rewrite the question into a standalone, context-complete search query that explicitly names the relevant entity, document title, or fiscal year when referenced implicitly (e.g. rewrite "compare both" into "Compare related party transaction disclosures between IndianOil FY2023 Report and IndianOil FY2024 Report").

Workspace Document Catalog:
{cat_str}

Conversation History:
{history_str}

User Question: {question}

Return ONLY the single rewritten standalone search query line. Do NOT answer the question."""

    groq_api_key = os.getenv("GROQ_API_KEY")
    if groq_api_key:
        try:
            import time
            import re
            from groq import Groq, APIConnectionError as GroqConnectionError
            groq_client = Groq(api_key=groq_api_key)
            g_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
            
            for attempt in range(3):
                try:
                    t_rewrite_start = time.time()
                    completion = groq_client.chat.completions.create(
                        model=g_model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.1,
                        max_tokens=300
                    )
                    t_rewrite_dur = time.time() - t_rewrite_start
                    print(f"  [STAGE 0] Remote Groq Query Rewrite ({g_model}) (Attempt {attempt+1}/3): {t_rewrite_dur:.3f} s")
                    rewritten = completion.choices[0].message.content or ""
                    rewritten = re.sub(r'<think>.*?</think>', '', rewritten, flags=re.DOTALL).strip()
                    if rewritten and len(rewritten) < 300:
                        return rewritten
                    break # if it succeeds but is > 300, it falls back
                except GroqConnectionError as e:
                    logger.warning(f"Groq Query Rewriter connection error (fast-fail to Gemini): {e}")
                    break
                except Exception as e:
                    err_str = str(e).lower()
                    _CONN_TOKENS = ("getaddrinfo", "connection error", "connecterror",
                                    "connection reset", "socket", "11001", "errno")
                    if any(tok in err_str for tok in _CONN_TOKENS):
                        logger.warning(f"Groq Query Rewriter network error (fast-fail to Gemini): {e}")
                        break
                    is_transient = any(token in err_str for token in ["503", "429", "timeout", "rate limit"])
                    if attempt < 2 and is_transient:
                        wait_time = 2 * (attempt + 1)
                        logger.warning(f"Groq Query Rewriter transient error (attempt {attempt+1}/3): {e}. Retrying in {wait_time}s...")
                        time.sleep(wait_time)
                    else:
                        logger.warning(f"Groq Query Rewriter fallback: {e}")
                        break
        except Exception as e:
            logger.warning(f"Groq Client init error: {e}")

    # Fallback to Gemini with retries
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    import time
    for attempt in range(3):
        try:
            t_rewrite_start = time.time()
            response = gemini_client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.1)
            )
            t_rewrite_dur = time.time() - t_rewrite_start
            print(f"  [STAGE 0] Remote LLM Query Rewrite ({model_name}) (Attempt {attempt+1}/3): {t_rewrite_dur:.3f} s")
            rewritten = response.text.strip()
            if rewritten and len(rewritten) < 300:
                return rewritten
            break
        except Exception as e:
            err_str = str(e).lower()
            is_transient = any(token in err_str for token in ["503", "429", "404", "getaddrinfo", "connecterror", "timeout", "connection reset", "11001", "remotepathreset"])
            if attempt < 2 and is_transient:
                wait_time = 2 * (attempt + 1)
                logger.warning(f"LLM Query Rewriter transient error (attempt {attempt+1}/3): {e}. Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                logger.warning(f"LLM Query Rewriter fallback: {e}")
                break
        
    return question

# 2. Define the Nodes

def supervisor_node(state: AgentState) -> Dict[str, Any]:
    """
    Step 1 & Step 2: Fetches document catalog, rewrites raw query, and auto-detects target scope.
    """
    logs = state.get("logs", [])
    question = state["question"]
    history = state.get("chat_history", [])
    selected_docs = state.get("selected_doc_ids") or []
    if state.get("document_id") and state.get("document_id") not in selected_docs:
        selected_docs.append(state.get("document_id"))

    doc_catalog = fetch_workspace_catalog()
    logs.append(f"Supervisor: Found {len(doc_catalog)} documents in workspace catalog.")

    # 1. Contextual Query Rewriting
    words = [w.strip("?,.!") for w in question.lower().split()]
    has_pointer = any(w in words for w in ["it", "its", "that", "this", "they", "them", "those", "former", "latter", "same", "both", "latest", "previous", "above"])
    
    resolved_query = question
    if has_pointer and history:
        resolved_query = rewrite_query_with_llm(question, history, doc_catalog)
        logs.append(f"Supervisor: Rewrote query -> '{resolved_query}'")
    else:
        logs.append("Supervisor: Standalone query detected — skipped LLM rewrite.")

    # 2. Auto-Scope Detection
    target_doc_ids = list(selected_docs)
    if not target_doc_ids:
        auto_scoped = resolve_auto_scope(resolved_query, doc_catalog)
        if auto_scoped:
            target_doc_ids = auto_scoped
            logs.append(f"Supervisor: Auto-scoped target document(s) -> {target_doc_ids}")
        else:
            target_doc_ids = [d["doc_id"] for d in doc_catalog]
            logs.append("Supervisor: Searching across all workspace documents.")

    return {
        "doc_catalog": doc_catalog,
        "resolved_query": resolved_query,
        "target_doc_ids": target_doc_ids,
        "next_node": "planner_node",
        "logs": logs
    }

def planner_node(state: AgentState) -> Dict[str, Any]:
    """
    Step 3: Multi-Hop & Multi-Intent Query Planner.
    Decomposes multi-document comparisons OR multi-part compound questions into fast parallel sub-tasks.
    """
    logs = state.get("logs", [])
    resolved_query = state.get("resolved_query", state["question"])
    target_doc_ids = state.get("target_doc_ids", [])
    doc_catalog = state.get("doc_catalog", [])
    q_lower = resolved_query.lower()

    is_comparison = any(w in q_lower for w in ["compare", "versus", "vs", "across", "both", "difference"])
    
    sub_tasks = []

    # Tier 0: Domain Aliasing & Acronym Enrichment Helper
    def enrich_sub_query_with_domain_aliases(query_text: str) -> str:
        text_lower = query_text.lower()
        additions = []
        if "ifcofr" in text_lower or ("internal financial control" in text_lower and "financial statement" not in text_lower):
            additions.append("Internal Financial Controls with reference to Financial Statements Annexure")
        if "caro" in text_lower and "order" not in text_lower:
            additions.append("Companies Auditor's Report Order")
        if "audit trail" in text_lower and "edit log" not in text_lower:
            additions.append("edit log accounting software Rule 11")
        if "rule 11" in text_lower and "audit and auditors" not in text_lower:
            additions.append("Companies Audit and Auditors Rules")
        if additions:
            return f"{query_text} ({', '.join(additions)})"
        return query_text

    # Tier 0: Footer instruction cleaner (strips prompt meta-instructions from sub-queries)
    def clean_query_footers(query_text: str) -> str:
        footer_patterns = [
            r'provide source citations.*$',
            r'provide citations.*$',
            r'explicitly state if.*$',
            r'state if any specific.*$',
            r'please cite.*$',
            r'note references.*$',
        ]
        cleaned = query_text
        for pat in footer_patterns:
            cleaned = re.sub(pat, '', cleaned, flags=re.IGNORECASE).strip(" ,;:-")
        return cleaned if cleaned else query_text

    # Case 1: Multi-document comparison
    if is_comparison and len(target_doc_ids) >= 2:
        logs.append(f"Planner: Detected multi-document comparison query across {len(target_doc_ids)} targets.")
        for idx, d_id in enumerate(target_doc_ids):
            matching_doc = next((d for d in doc_catalog if d["doc_id"] == d_id or d["doc_name"] == d_id), None)
            doc_name = matching_doc["doc_name"] if matching_doc else d_id
            entity_name = matching_doc["entity_name"] if matching_doc else d_id
            
            sub_tasks.append({
                "task_id": idx + 1,
                "target_doc_ids": [d_id],
                "sub_query": f"Extract disclosures, metrics, and figures for {entity_name} ({doc_name}): {clean_query_footers(resolved_query)}"
            })
    else:
        # Tier 1: Explicit Subparts Splitter (TOP PRIORITY)
        split_pattern = r'(?:^|\n|[\s,;]+)(?:\d+[\.\)]|\([a-h0-9]\)|\([ivx]{1,4}\)|[a-h][\.\)])\s+'
        split_segments = [s.strip(" ,;:-") for s in re.split(split_pattern, resolved_query) if s.strip(" ,;:-")]
        first_marker_match = re.search(r'^(?:\d+[\.\)]|\([a-h0-9]\)|\([ivx]{1,4}\)|[a-h][\.\)])\s+', resolved_query.strip())
        
        has_subparts = len(split_segments) >= 3 or (len(split_segments) == 2 and not resolved_query.startswith(split_segments[0])) or bool(first_marker_match and len(split_segments) >= 2)

        if has_subparts:
            lead_context = "" if first_marker_match else split_segments[0]
            raw_parts = split_segments if first_marker_match else split_segments[1:]
            
            # Clean footers from the last part
            clean_parts = []
            for idx, p in enumerate(raw_parts):
                cleaned_p = clean_query_footers(p) if idx == len(raw_parts) - 1 else p
                if cleaned_p and len(cleaned_p) > 3:
                    clean_parts.append(cleaned_p)
            
            logs.append(f"Planner: [Tier 1] Detected {len(clean_parts)} explicit sub-question(s) in prompt.")
            for idx, part in enumerate(clean_parts[:6]):
                sub_q = part.strip()
                if lead_context and len(lead_context) > 5 and lead_context not in sub_q:
                    sub_q = f"{lead_context}: {sub_q}"
                
                sub_q_enriched = enrich_sub_query_with_domain_aliases(sub_q)
                sub_tasks.append({
                    "task_id": idx + 1,
                    "target_doc_ids": target_doc_ids,
                    "sub_query": sub_q_enriched
                })

        # Tier 2: Multi-Question Mark Compound Splitter (e.g. "What is X? And what is Y?")
        elif "?" in resolved_query and len([q for q in resolved_query.split("?") if len(q.strip()) > 10]) >= 2:
            q_segments = [q.strip(" ,;:-") for q in resolved_query.split("?") if len(q.strip()) > 10]
            logs.append(f"Planner: [Tier 2] Detected {len(q_segments)} questions delimited by '?'.")
            for idx, q_seg in enumerate(q_segments[:4]):
                cleaned_seg = clean_query_footers(q_seg)
                sub_q_enriched = enrich_sub_query_with_domain_aliases(cleaned_seg)
                sub_tasks.append({
                    "task_id": idx + 1,
                    "target_doc_ids": target_doc_ids,
                    "sub_query": sub_q_enriched
                })

        # Tier 3: Un-enumerated Topic Extraction (Intent fallback without [:150] slicing)
        else:
            # Check specific audit section intents for compound natural-language queries
            has_kam = any(k in q_lower for k in ["key audit matter", "kam", "notes 1.4", "revenue recognition"])
            has_dispute = any(k in q_lower for k in ["statutory dispute", "stay order", "tax dispute", "forum", "cestat", "hmrc"])
            has_caro_rule = any(k in q_lower for k in ["caro", "rule 11", "clause 3", "audit trail"])
            has_auditor = any(k in q_lower for k in ["signing partner", "udin", "registration number", "membership number"])

            detected_intents = []
            if has_kam:
                detected_intents.append("Key Audit Matters, risk descriptions, and audit procedures")
            if has_dispute:
                detected_intents.append("Statutory disputes, forum litigation, tax liabilities, and stay orders")
            if has_caro_rule:
                detected_intents.append("CARO 2020 clauses, inventory verification, Rule 11 audit trail edit log")
            if has_auditor:
                detected_intents.append("Auditor firm name, registration number, signing partner, UDIN")

            if len(detected_intents) >= 2:
                logs.append(f"Planner: [Tier 3] Detected compound multi-intent query with {len(detected_intents)} topics.")
                cleaned_base = clean_query_footers(resolved_query)
                for idx, intent in enumerate(detected_intents):
                    sub_tasks.append({
                        "task_id": idx + 1,
                        "target_doc_ids": target_doc_ids,
                        "sub_query": f"{intent}: {cleaned_base}"
                    })
            else:
                # Tier 4: Direct Single Search
                cleaned_single = clean_query_footers(resolved_query)
                sub_q_enriched = enrich_sub_query_with_domain_aliases(cleaned_single)
                sub_tasks.append({
                    "task_id": 1,
                    "target_doc_ids": target_doc_ids,
                    "sub_query": sub_q_enriched
                })

    execution_plan = {
        "is_multi_hop": len(sub_tasks) > 1,
        "sub_tasks": sub_tasks
    }

    logs.append(f"Planner: Generated execution plan with {len(execution_plan['sub_tasks'])} sub-task(s).")
    return {"execution_plan": execution_plan, "next_node": "rag_agent", "logs": logs}

def fetch_subtask_candidates(task: Dict[str, Any], resolved_query: str) -> Dict[str, Any]:
    """
    Helper function executed in parallel for each sub-task:
    1. Performs targeted hybrid search for the specific sub-query.
    2. Reranks candidates directly against the focused sub-query (isolated intent scoring).
    """
    sub_q = task["sub_query"]
    task_targets = task.get("target_doc_ids")
    search_limit, rerank_limit = get_retrieval_limits(sub_q)

    candidates = hybrid_search(sub_q, limit=search_limit, document_filter=task_targets)
    if not candidates:
        return {
            "candidates": [],
            "reranked_top": [],
            "reranked_direct": [],
            "added_siblings": [],
            "reranker_kind": get_active_reranker_kind(),
            "protected": [],
        }

    # Isolated sub-task reranking: score candidates directly against the specific sub-query
    target_top_n = RERANK_TOP_N_WIDE if search_limit == 50 else RERANK_TOP_N
    top_per_task = rerank_candidates(sub_q, candidates[:search_limit], top_n=target_top_n)
    reranker_kind = getattr(top_per_task, "reranker_kind", "bge")
    reranked_direct = list(top_per_task)
    added_siblings = []

    # 0. Sibling Expansion (Group ID)
    group_ids = list(set(
        c[0].payload.get("group_id") for c in top_per_task 
        if c[0].payload.get("group_id")
    ))
    
    if group_ids:
        from core.search import fetch_siblings_by_group_id
        siblings = fetch_siblings_by_group_id(group_ids, task_targets)
        
        # Deduplicate and merge
        existing_chunk_ids = {c[0].payload.get("chunk_id") for c in top_per_task}
        for sibling in siblings:
            chunk_id = sibling.payload.get("chunk_id")
            if chunk_id and chunk_id not in existing_chunk_ids:
                # Add with a dummy score (0.0) since it didn't pass the reranker directly,
                # but we want it in the final context block.
                sib_item = (sibling, 0.0)
                top_per_task.append(sib_item)
                added_siblings.append(sib_item)
                existing_chunk_ids.add(chunk_id)

    # 1. Structural KAM Protection
    is_kam_query = any(k in sub_q.lower() for k in ["key audit matter", "key audit matters", "kam", "traceability matrix"])
    kam_protected = []
    if is_kam_query:
        for c in candidates:
            point = c[0] if isinstance(c, (list, tuple)) else c
            text = point.payload.get("text", "")
            if "key audit matter" in text.lower() or "principal audit procedures" in text.lower() or "recoverable amount" in text.lower():
                kam_protected.append(c)
                if len(kam_protected) >= 2:
                    break

    # 2. Auditor Signature Block Protection
    is_auditor_query = any(k in sub_q.lower() for k in ["auditor", "signing partner", "udin", "registration number", "firm name", "membership number"])
    auditor_protected = []
    if is_auditor_query:
        for c in candidates:
            point = c[0] if isinstance(c, (list, tuple)) else c
            text = point.payload.get("text", "")
            if "udin" in text.lower() or "chartered accountants" in text.lower() or "firm registration" in text.lower():
                auditor_protected.append(c)
                if len(auditor_protected) >= 2:
                    break

    # 3. Document Card Protection (Always include for every query)
    # Changed from checking who/what/when to always true as requested
    doc_card_protected = []
    for c in candidates:
        point = c[0] if isinstance(c, (list, tuple)) else c
        if point.payload.get("source_type") == "document_card":
            doc_card_protected.append(c)
            break
            
    # If it wasn't in candidates, we explicitly fetch it.
    if not doc_card_protected:
        from core.search import _qdrant_call, client, collection_name, models, build_qdrant_filter
        must_conds = [
            models.FieldCondition(key="source_type", match=models.MatchValue(value="document_card"))
        ]
        if task_targets:
            doc_filter = build_qdrant_filter(task_targets)
            if doc_filter:
                must_conds.append(doc_filter)
        try:
            res = _qdrant_call(
                client.scroll,
                collection_name=collection_name,
                scroll_filter=models.Filter(must=must_conds),
                limit=1,
                with_payload=True
            )
            if res and res[0]:
                doc_card_protected.append((res[0][0], 0.0))
        except Exception as e:
            logger.error(f"Failed to fetch document card: {e}")

    return {
        "candidates": candidates,
        "reranked_top": top_per_task,
        "reranked_direct": reranked_direct,
        "added_siblings": added_siblings,
        "reranker_kind": reranker_kind,
        "protected": kam_protected + auditor_protected + doc_card_protected
    }

def _attach_sequential_continuations(reranked: List[Any]) -> None:
    """
    Attach missing or displaced chunk_index + 1 continuations directly after leading split-table chunks.
    """
    try:
        from core.search import fetch_next_continuation_chunks
        cont_pairs = fetch_next_continuation_chunks(reranked, max_seeds=2)
    except Exception as _cont_err:
        logger.debug("Sequential continuation lookup skipped: %s", _cont_err)
        return

    def _cid_at(item: Any) -> Optional[str]:
        pt = item[0] if isinstance(item, (list, tuple)) else item
        return (getattr(pt, "payload", None) or {}).get("chunk_id")

    for seed_pt, next_pt in cont_pairs:
        seed_cid = (seed_pt.payload or {}).get("chunk_id")
        next_cid = (next_pt.payload or {}).get("chunk_id")
        if not seed_cid or not next_cid:
            continue
        s_pos = next((i for i, it in enumerate(reranked) if _cid_at(it) == seed_cid), None)
        if s_pos is None:
            continue
        n_pos = next((i for i, it in enumerate(reranked) if _cid_at(it) == next_cid), None)
        if n_pos is None:
            reranked.insert(s_pos + 1, (next_pt, 0.0))
            if len(reranked) > 40:
                reranked.pop()
        elif n_pos != s_pos + 1:
            existing_item = reranked[n_pos]
            existing_score = (
                float(existing_item[1])
                if isinstance(existing_item, (list, tuple)) and len(existing_item) > 1 and existing_item[1] is not None
                else 0.0
            )
            if existing_score <= 0.0:
                reranked.pop(n_pos)
                if n_pos < s_pos:
                    s_pos -= 1
                reranked.insert(s_pos + 1, existing_item)


def rag_agent_node(state: AgentState) -> Dict[str, Any]:
    """
    Step 4: Parallel Pre-filtered Retrieval & Distributed Intent-Aware Reranking (< 3s total latency).
    """
    import concurrent.futures
    logs = state.get("logs", [])
    resolved_query = state.get("resolved_query", state["question"])
    execution_plan = state.get("execution_plan", {})
    doc_catalog = state.get("doc_catalog", [])
    sub_tasks = execution_plan.get("sub_tasks", [])

    all_sub_results = []
    all_protected = []
    seen_chunk_ids = set()

    logs.append(f"RAG Agent: Executing {len(sub_tasks)} sub-task retrieval(s) with distributed reranking in parallel...")

    # Execute sub-task hybrid searches and isolated rerankings concurrently
    if len(sub_tasks) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(sub_tasks), 4)) as executor:
            futures = [
                executor.submit(fetch_subtask_candidates, task, resolved_query)
                for task in sub_tasks
            ]
            for future in futures:
                try:
                    res = future.result()
                    all_sub_results.append(res)
                    for p_item in res.get("protected", []):
                        all_protected.append(p_item)
                except Exception as e:
                    logger.warning(f"Parallel sub-task retrieval failed: {e}")
                    
        # Merge the stratified top candidates from every sub-task (guarantees per-sub-question evidence!)
        reranked_direct = []
        reranked_siblings = []
        for sub_res in all_sub_results:
            if sub_res.get("reranker_kind") == "minilm" and "reranked_direct" in sub_res:
                # Separate reranked chunks from added siblings by origin rather than score > 0
                for item in sub_res.get("reranked_direct", []):
                    point = item[0] if isinstance(item, (list, tuple)) else item
                    cid = point.payload.get("chunk_id") or point.payload.get("text", "")[:50]
                    if cid not in seen_chunk_ids:
                        seen_chunk_ids.add(cid)
                        reranked_direct.append(item)
                for item in sub_res.get("added_siblings", []):
                    point = item[0] if isinstance(item, (list, tuple)) else item
                    cid = point.payload.get("chunk_id") or point.payload.get("text", "")[:50]
                    if cid not in seen_chunk_ids:
                        seen_chunk_ids.add(cid)
                        reranked_siblings.append(item)
            else:
                for item in sub_res.get("reranked_top", []):
                    point = item[0] if isinstance(item, (list, tuple)) else item
                    score = item[1] if isinstance(item, (list, tuple)) else 1.0
                    cid = point.payload.get("chunk_id") or point.payload.get("text", "")[:50]
                    if cid not in seen_chunk_ids:
                        seen_chunk_ids.add(cid)
                        if score > 0.0:
                            reranked_direct.append(item)
                        else:
                            reranked_siblings.append(item)

        active_reranker_kind = (
            "minilm"
            if any(sub_res.get("reranker_kind") == "minilm" for sub_res in all_sub_results)
            else (all_sub_results[0].get("reranker_kind") if all_sub_results else get_active_reranker_kind())
        )
                    
        # Cap combined direct evidence to top 15 high-precision passages
        reranked = reranked_direct[:15]
        
        # Append siblings up to a hard cap of 40 total chunks
        remaining_slots = 40 - len(reranked)
        if remaining_slots > 0:
            reranked.extend(reranked_siblings[:remaining_slots])
    else:
        res = fetch_subtask_candidates(sub_tasks[0], resolved_query)
        active_reranker_kind = res.get("reranker_kind") or get_active_reranker_kind()
        # Apply the same logic for single sub-task to enforce the 40 hard cap
        if active_reranker_kind == "minilm" and "reranked_direct" in res:
            # Separate reranked chunks from added siblings by origin rather than score > 0
            reranked_direct = list(res.get("reranked_direct", []))
            reranked_siblings = list(res.get("added_siblings", []))
        else:
            all_items = res.get("reranked_top", [])
            reranked_direct = [item for item in all_items if (item[1] if isinstance(item, (list, tuple)) else 1.0) > 0.0]
            reranked_siblings = [item for item in all_items if (item[1] if isinstance(item, (list, tuple)) else 1.0) <= 0.0]
        
        reranked = reranked_direct
        remaining_slots = 40 - len(reranked)
        if remaining_slots > 0:
            reranked.extend(reranked_siblings[:remaining_slots])
            
        all_protected = res.get("protected", [])

    logs.append(f"RAG Agent: Total grounded passages compiled for synthesis: {len(reranked)}")

    if len(reranked) == 0:
        logs.append("Synthesizer: Retrieval returned zero candidates.")
        final_response = "This assistant only answers questions about the uploaded audit/tax documents. I don't have relevant information to answer this."
        return {"retrieved_chunks": [], "response": final_response, "logs": logs, "retrieval_status": "no_candidates", "reranker_kind": active_reranker_kind}

    _attach_sequential_continuations(reranked)

    # Force-merge protected section chunks
    protected_cids = { (item[0].payload.get("chunk_id") if isinstance(item, (list, tuple)) else item.payload.get("chunk_id")) for item in reranked }
    for p_item in all_protected:
        p_point = p_item[0] if isinstance(p_item, (list, tuple)) else p_item
        p_cid = p_point.payload.get("chunk_id")
        if p_cid not in protected_cids:
            reranked.insert(0, p_item)
            protected_cids.add(p_cid)

    logs.append("Synthesizer: Generating grounded response with catalog-aware synthesis...")
    final_response = synthesize_answer(resolved_query, reranked, doc_catalog=doc_catalog)
    
    retrieval_status = "success"
    ans_lower = final_response.lower()
    if "insufficient_context" in ans_lower or any(phrase in ans_lower for phrase in ["not present in the retrieved context", "not specified in report", "cannot find the answer", "unavailable in the provided document"]):
        retrieval_status = "candidates_insufficient"
        if "insufficient_context" in ans_lower:
            final_response = "This assistant only answers questions about the uploaded audit/tax documents. I don't have relevant information to answer this."

    logs.append("Synthesizer: Answer generated successfully.")

    return {"retrieved_chunks": reranked, "response": final_response, "logs": logs, "retrieval_status": retrieval_status, "reranker_kind": active_reranker_kind}

# 3. Build the Graph
workflow = StateGraph(AgentState)
workflow.add_node("supervisor", supervisor_node)
workflow.add_node("planner_node", planner_node)
workflow.add_node("rag_agent", rag_agent_node)

workflow.set_entry_point("supervisor")

workflow.add_edge("supervisor", "planner_node")
workflow.add_edge("planner_node", "rag_agent")
workflow.add_edge("rag_agent", END)

app = workflow.compile()

