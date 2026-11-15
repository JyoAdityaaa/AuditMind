import os
import sys
import logging
from dotenv import load_dotenv

load_dotenv()

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.agent_graph import AgentState, rag_agent_node, planner_node

logging.getLogger("httpx").setLevel(logging.WARNING)

def verify_queries():
    test_cases = {
        "what is the company name": "Indian Oil Corporation Limited",
        "who are the CAs": "four",  # Will just check if it finds the CAs
        "who signed for K G Somani": "Amber Jaiswal",
        "what is the report date": "30 April 2025",
        "what is the capital of France": "This assistant only answers questions about the uploaded audit/tax documents",
        
        # New Trap Questions
        "who is the CFO": "This assistant only answers questions about the uploaded audit/tax documents",
        "what was the net profit": "This assistant only answers questions about the uploaded audit/tax documents",
        "what is the total revenue": "This assistant only answers questions about the uploaded audit/tax documents",
        "who is the chairman": "This assistant only answers questions about the uploaded audit/tax documents",
        
        # New Positive Questions
        "which firms are in Kolkata": "M K P S",  # We'll check for M K P S and Komandoor
        "what is the UDIN of Khandelwal Jain": "25511596BMIVZO8707",
        
        # Registration number checks
        "what is the registration number for KHANDELWAL JAIN & CO": "105049W",
        "what is the registration number for K G SOMANI & CO LLP": "006591N/N500377"
    }

    print("\n--- VERIFICATION TESTS ---")
    for q, expected in test_cases.items():
        state = AgentState(
            question=q,
            query=q,
            chat_history=[],
            resolved_query=q,
            document_catalog=[],
            sub_tasks=[],
            retrieved_chunks=[],
            logs=[],
            response="",
            retrieval_status=""
        )
        
        # 1. Run planner
        planner_state = planner_node(state)
        state.update(planner_state)
        
        # 2. Run RAG agent
        final_state = rag_agent_node(state)
        
        ans = final_state.get('response', '')
        
        # Safely encode and decode to avoid charmap UnicodeEncodeErrors in Windows console
        safe_ans = ans.encode('utf-8', 'replace').decode('utf-8')
        
        passed = False
        if "kolkata" in q.lower():
            passed = "m k p s" in ans.lower() and "komandoor" in ans.lower()
        elif "who are the cas" in q.lower():
            passed = "four" in ans.lower() or "komandoor" in ans.lower()
        elif "udin" in q.lower():
            passed = "25511596bmivzo8707" in ans.lower()
        else:
            passed = expected.lower() in ans.lower()
            
        if passed:
            print(f"QUERY: {q} -> PASS")
        else:
            print(f"QUERY: {q} -> FAIL")
            try:
                print(f"  Got: {safe_ans}")
                print(f"  Expected: {expected}")
            except UnicodeEncodeError:
                print("  Got: [Unicode string that could not be printed]")
            
if __name__ == "__main__":
    verify_queries()
