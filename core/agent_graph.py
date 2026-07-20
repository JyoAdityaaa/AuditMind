import os
import uuid
import logging
import time
import json
from typing import TypedDict, List, Dict, Any
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END

# Import our retrieval and reranking logic
from core.search import hybrid_search
from core.rerank import rerank_candidates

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
    document_id: str

# Dynamic Retrieval Constants
DEFAULT_RETRIEVAL_LIMIT = 15
DEFAULT_RERANK_TOP_K = 5

MULTI_HOP_RETRIEVAL_LIMIT = 20
MULTI_HOP_RERANK_TOP_K = 5

SUMMARY_RETRIEVAL_LIMIT = 20
SUMMARY_RERANK_TOP_K = 7

def get_retrieval_limits(query: str):
    """
    Dynamically determines retrieval limits based on query heuristics.
    """
    query_lower = query.lower()
    
    summary_keywords = ["summarize", "executive summary", "overview", "throughout"]
    multi_hop_keywords = ["trace", "compare", "across", "explain", "calculate", "percentage", "rank", "proportion"]
    
    if any(kw in query_lower for kw in summary_keywords):
        return SUMMARY_RETRIEVAL_LIMIT, SUMMARY_RERANK_TOP_K
    elif any(kw in query_lower for kw in multi_hop_keywords):
        return MULTI_HOP_RETRIEVAL_LIMIT, MULTI_HOP_RERANK_TOP_K
    else:
        return DEFAULT_RETRIEVAL_LIMIT, DEFAULT_RERANK_TOP_K

# 2. Define the Nodes

def supervisor_node(state: AgentState) -> Dict[str, Any]:
    """
    Acts as a pass-through node for now. All queries go directly to the RAG agent.
    """
    logs = state.get("logs", [])
    logs.append("Supervisor: Routing directly to [rag_agent].")
    return {"next_node": "rag_agent", "logs": logs}

def rag_agent_node(state: AgentState) -> Dict[str, Any]:
    """
    The RAG Agent handles internal document questions.
    """
    question = state["question"]
    history = state.get("chat_history", [])
    logs = state.get("logs", [])
    
    logs.append(f"RAG Agent: Starting document retrieval...")
    
    context_query = question
    if history:
        last_msg = history[-1].get('content', '')
        # Only append history if the current question looks like a follow-up 
        # (short or contains pronouns referencing the past)
        follow_up_pronouns = {"it", "this", "they", "them", "these", "those", "he", "she"}
        words = question.lower().split()
        is_follow_up = len(words) <= 6 or any(p in words for p in follow_up_pronouns)
        
        if is_follow_up:
            context_query = f"{last_msg} {question}"
            logs.append("RAG Agent: Follow-up detected, appending previous context to search query.")
    
    search_limit, rerank_limit = get_retrieval_limits(question)
    logs.append(f"RAG Agent: Dynamic limits set to search={search_limit}, rerank={rerank_limit}.")
    
    document_id = state.get("document_id")
    dense_results = hybrid_search(context_query, limit=search_limit, document_filter=document_id)
    logs.append(f"RAG Agent: Retrieved {len(dense_results)} chunks via Hybrid Search.")
    
    if not dense_results:
        logs.append("RAG Agent: Found 0 documents in Qdrant.")
        return {"retrieved_chunks": [], "response": "I cannot find any relevant information in your uploaded documents. (Did you upload any?)", "logs": logs}
        
    reranked_chunks = rerank_candidates(context_query, dense_results, top_n=rerank_limit)
    logs.append(f"RAG Agent: Reranked down to top {len(reranked_chunks)} most relevant chunks.")
    
    # Synthesize the answer using Gemini
    logs.append("Synthesizer: Generating final answer with citations...")
    
    # Pass history to synthesizer prompt
    history_str = "\n".join([f"{msg['role']}: {msg['content']}" for msg in history[-3:]])
    
    final_prompt = f"Chat History:\n{history_str}\n\nQuestion:\n{question}"
    
    final_response = synthesize_answer(final_prompt, reranked_chunks)
    logs.append("Synthesizer: Answer generated successfully.")
    
    return {"retrieved_chunks": reranked_chunks, "response": final_response, "logs": logs}

# 3. Build the Graph
workflow = StateGraph(AgentState)
workflow.add_node("supervisor", supervisor_node)
workflow.add_node("rag_agent", rag_agent_node)

workflow.set_entry_point("supervisor")

workflow.add_edge("supervisor", "rag_agent")
workflow.add_edge("rag_agent", END)

app = workflow.compile()
