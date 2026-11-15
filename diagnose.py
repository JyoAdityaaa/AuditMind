import os
import json
from unittest.mock import patch
from tenacity import retry, wait_exponential, stop_after_attempt
import time
from collections import Counter
import logging

logging.getLogger("httpx").setLevel(logging.WARNING)

from core.agent_graph import supervisor_node, planner_node
from core.search import hybrid_search, get_embedding_model, client, collection_name
from core.rerank import get_reranker_model
from core.synthesizer import synthesize_answer

def run_diagnose():
    queries = ["what is the company name", "who are the CAs"]
    
    for q in queries:
        print(f"\n========================================================")
        print(f"STEP 2: PIPELINE TRACE FOR QUERY: {q}")
        print(f"a) RAW QUERY: {q}")
        state = {"question": q, "chat_history": [], "logs": []}
        
        state.update(supervisor_node(state))
        resolved_query = state.get("resolved_query", q)
        print(f"   REWRITTEN QUERY: {resolved_query}")
        
        state.update(planner_node(state))
        plan = state.get("execution_plan", {})
        print(f"\nb) ROUTER/CLASSIFIER DECISION:")
        print(f"   Target Docs: {state.get('target_doc_ids')}")
        print(f"   Execution Plan: {json.dumps(plan, indent=2)}")
        
        sub_task = plan["sub_tasks"][0]
        sub_query = sub_task["sub_query"]
        target_docs = sub_task["target_doc_ids"]
        
        # Adding a try/except retry block for Qdrant and LLM calls implicitly
        try:
            candidates = hybrid_search(sub_query, limit=30, document_filter=target_docs)
        except Exception as e:
            print(f"Retrieval error: {e}")
            candidates = []
        
        model = get_reranker_model()
        flat_pairs = []
        for c in candidates:
            point = c[0]
            text = point.payload.get("embed_text") or point.payload["text"]
            flat_pairs.append([sub_query, text[:1800]])
            
        scores = model.predict(flat_pairs) if flat_pairs else []
        
        print(f"\nc) TOP-K RETRIEVED CHUNKS BEFORE THRESHOLD/FILTER:")
        for i, c in enumerate(candidates):
            point = c[0]
            hybrid_score = c[1]
            rerank_score = scores[i] if i < len(scores) else -999.0
            page = point.payload.get("page", "N/A")
            text = point.payload.get("text", "")[:200].replace("\n", " ").strip()
            print(f"   [{i}] Page {page} | Score (Rerank): {rerank_score:.4f} | Hybrid: {hybrid_score:.4f}")
            print(f"       Text: {text}")
            
        print(f"\nd) CHUNKS REMAINING AFTER THRESHOLD (>= -2.0):")
        passed = []
        for i, c in enumerate(candidates):
            if i < len(scores) and scores[i] >= -2.0:
                passed.append((c[0], float(scores[i])))
        passed.sort(key=lambda x: x[1], reverse=True)
        
        for i, c in enumerate(passed):
            point = c[0]
            page = point.payload.get("page", "N/A")
            print(f"   [{i}] Page {page} | Rerank: {c[1]:.4f}")
            
        if not passed:
            print("\n   NO CHUNKS PASSED THRESHOLD.")
            final_prompt = "N/A"
            final_response = "This assistant only answers questions about the uploaded audit/tax documents. I don't have relevant information to answer this."
        else:
            from core.synthesizer import client as synth_client
            original_generate = synth_client.models.generate_content
            
            captured_prompt = []
            def mock_generate(model, contents, **kwargs):
                captured_prompt.append(contents)
                # Call original with retries in synthesize_answer
                return original_generate(model=model, contents=contents, **kwargs)
                
            with patch.object(synth_client.models, 'generate_content', side_effect=mock_generate):
                final_response = synthesize_answer(resolved_query, passed, doc_catalog=state.get("doc_catalog", []))
                
            final_prompt = captured_prompt[0] if captured_prompt else "N/A"
            
        print(f"\ne) FINAL PROMPT SENT TO LLM:\n{final_prompt}")
        print(f"\nf) RAW LLM RESPONSE:\n{final_response}")
        time.sleep(2)

def check_index():
    print("\n\n========================================================")
    print("STEP 3: CHECK THE INDEX")
    
    results = []
    offset = None
    while True:
        try:
            scroll_res, offset = client.scroll(
                collection_name=collection_name,
                limit=1000,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )
            results.extend(scroll_res)
            if offset is None:
                break
        except Exception as e:
            print(f"Error scrolling: {e}")
            break
            
    print(f"Total chunks in index: {len(results)}")
    
    page_counts = Counter()
    lengths = []
    
    for r in results:
        payload = r.payload or {}
        page = payload.get("page", "Unknown")
        if isinstance(page, int):
            page_counts[page] += 1
        elif isinstance(page, str) and page.isdigit():
            page_counts[int(page)] += 1
        else:
            page_counts[page] += 1
            
        text = payload.get("text", "")
        lengths.append(len(text))
        
    print(f"Chunk count per page: {dict(sorted(page_counts.items(), key=lambda x: str(x[0])))}")
    
    if lengths:
        print(f"Min chunk length: {min(lengths)}, Max: {max(lengths)}, Avg: {sum(lengths)/len(lengths):.1f}")
        
    strings_to_check = ["Indian Oil Corporation Limited", "Khandelwal Jain", "K G Somani", "M K P S", "Komandoor"]
    for s in strings_to_check:
        found = False
        for r in results:
            if s.lower() in r.payload.get("text", "").lower():
                found = True
                break
        print(f"String '{s}' exists in index: {found}")
        
    print("\nRaw extracted text of page 314:")
    page_314_chunks = [r.payload.get("text", "") for r in results if str(r.payload.get("page", "")) == "314"]
    if not page_314_chunks:
        print("No chunks found for page 314.")
    else:
        for i, text in enumerate(page_314_chunks):
            print(f"\n--- Chunk {i+1} ---")
            print(text)

if __name__ == '__main__':
    run_diagnose()
    check_index()
