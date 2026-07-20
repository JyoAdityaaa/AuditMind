import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from qdrant_client import QdrantClient
# We reuse our search and reranking pipeline from Phase 2
from core.search import hybrid_search
from core.rerank import rerank_candidates

# 1. Load environment variables
load_dotenv()

# Verify Gemini API key is configured
gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    print("Warning: GEMINI_API_KEY is not set in your .env file!")

# Initialize the Gemini GenAI Client
# It automatically picks up GEMINI_API_KEY from the environment
client = genai.Client()

def synthesize_answer(query: str, retrieved_chunks: list) -> str:
    """
    Takes the user query and a list of retrieved chunk points,
    formats them into a strict prompt, and calls Gemini to write the cited response.
    """
    if not retrieved_chunks:
        return "No relevant source documents were retrieved to answer this question."
    
    # 2. Format the source context block
    context_block = ""
    for idx, (chunk_obj, score) in enumerate(retrieved_chunks):
        # We extract the text and source file from the payload of the Qdrant Point
        text = chunk_obj.payload["text"]
        source = chunk_obj.payload["source_file"]
        page = chunk_obj.payload.get("page", "N/A")
        chunk_id = chunk_obj.payload.get("chunk_id", "unknown")
        context_block += f"\n--- SOURCE {idx+1} (File: {source}, Page: {page}, Chunk ID: {chunk_id}) ---\n{text}\n"
        
    # 3. Create the prompt forcing grounding and citation
    prompt = f"""You are a professional audit and tax assistant. Answer the user's question using ONLY the provided Source text chunks. 

Rules:
1. Concise & Direct: Lead with the direct factual answer first. Do NOT use conversational preambles or introductory phrases (e.g., do NOT start with "The provided audit documents state that...", "Based on Note 28...", "According to the sources..."). Match the terseness of a typical direct fact sheet or ground-truth answer. 
2. Citations: For every fact or claim you write, you MUST attach the source citation at the very end of the sentence or final answer using the exact Chunk ID in brackets like this: [uuid-1234] — where uuid-1234 is the Chunk ID from that Source's metadata. Do NOT place citation tags inline mid-sentence. Do NOT use filename or page number for citations, ONLY use the Chunk ID.
3. Grounding: Rely ONLY on the facts mentioned in the Sources. Ensure every conclusion or derived number is mathematically and logically supported by retrieved evidence.
4. Cross-Section Synthesis: Merge related evidence across retrieved chunks into one coherent answer instead of listing isolated facts. Recognize when multiple chunks discuss the same entity, event, litigation, risk, or financial item.
5. Table Column Accuracy: When extracting information from a markdown table with multiple columns, carefully match each value to its correct column header before including it in your answer. Do not assume adjacent columns share the same value or infer a column's content from a similarly-formatted neighboring column. If a row has columns like Name, CIN, Relationship/Type, and Clause, verify each extracted fact against its exact column header in that row before stating it. When uncertain which column a value came from, state only the information you are certain about rather than guessing.
6. Analytical & Numerical Reasoning: Perform simple numerical reasoning directly from retrieved values (e.g., percentage calculations, comparisons, ranking, totals, differences, ratios). Produce derived answers whenever they can be computed from retrieved evidence.
7. Multi-Hop Tracking: When tracing an issue across multiple sections (e.g., Risk Factors to Auditor's Report), synthesize a complete timeline or summary from the provided chunks.
8. No Hallucination: If the Sources do not contain the answer and it cannot be derived, reply: "I cannot find the answer in the provided audit documents." Do not invent information.
9. Keep the tone professional, objective, and clear.
10. Do NOT repeat yourself. Write your complete response exactly once. Do not duplicate paragraphs, sentences, or concepts.

--- SOURCES ---
{context_block}

--- USER QUESTION ---
{query}

Answer:"""

    print("Calling Gemini 2.5 Flash for grounded generation...")
    
    import time
    for attempt in range(5):
        try:
            # 4. Generate content using Gemini 2.5 Flash
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.2,
                )
            )
            return response.text
        except Exception as e:
            if attempt < 4 and ("503" in str(e) or "429" in str(e)):
                wait_time = 15 * (attempt + 1)
                print(f"Gemini API busy (attempt {attempt+1}/5). Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
            else:
                raise e

if __name__ == "__main__":
    test_query = "What is the physical count discrepancy for inventory at Pune?"
    print(f"Query: '{test_query}'\n")

    # 1. Run Search & Reranking
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    qdrant_client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)

    print("Retrieving document candidates...")
    candidates = hybrid_search(test_query, limit=3)
    reranked = rerank_candidates(test_query, candidates, top_n=2)

    # Bug fix: synthesize_answer expects List[(point_obj, score)] tuples — do NOT
    # unpack to a plain list of points. Pass reranked directly, matching how
    # rag_agent_node calls this function in the main application pipeline.
    # (The old code did `[point for point, _ in reranked]` which stripped the
    # score and caused a "too many values to unpack" ValueError inside synthesize_answer.)

    # 2. Run the Synthesizer
    answer = synthesize_answer(test_query, reranked)

    print("\n--- GEMINI GROUNDED ANSWER ---")
    print(answer)
    print("------------------------------")
