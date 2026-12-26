import os
import time
import logging
import datetime
from dotenv import load_dotenv
from google import genai
from google.genai import types
from qdrant_client import QdrantClient
from core.search import hybrid_search
from core.rerank import rerank_candidates

# 1. Load environment variables
load_dotenv()

# Verify Gemini API key is configured
gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    print("Warning: GEMINI_API_KEY is not set in your .env file!")

# Initialize the Gemini GenAI Client
client = genai.Client()

logger = logging.getLogger("AuditMind")

def _append_timestamp(text: str) -> str:
    """Appends the current IST timestamp to the given text."""
    ist_now = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=5, minutes=30)
    timestamp_str = ist_now.strftime("%Y-%m-%d %I:%M:%S %p IST")
    return f"{text}\n\n*Generated at: {timestamp_str}*"


def _normalize_output_punctuation(text: str) -> str:
    """Normalize Unicode non-breaking hyphen (U+2011) emitted by some LLMs to ASCII hyphen."""
    return text.replace("\u2011", "-") if text else text

def synthesize_answer(query: str, retrieved_chunks: list, doc_catalog: list = None) -> str:
    """
    Takes the user query, a list of retrieved chunk points, and optional document catalog metadata,
    formats them into a strict prompt, and calls Gemini to write the cited response.
    """
    t_start = time.time()
    if not retrieved_chunks:
        catalog_summary = ""
        if doc_catalog:
            catalog_summary = "\nCurrently uploaded workspace documents:\n" + "\n".join(
                [f"- {d.get('doc_name')} (Entity: {d.get('entity_name', 'N/A')}, FY: {d.get('fiscal_year', 'N/A')}, Type: {d.get('report_type', 'N/A')})" for d in doc_catalog]
            )
        return _append_timestamp(f"I cannot find the answer in the currently uploaded document(s).{catalog_summary}")
    
    # 2. Format the source context block
    context_block = ""
    for idx, item in enumerate(retrieved_chunks):
        chunk_obj = item[0] if isinstance(item, (tuple, list)) else item
        payload = chunk_obj.payload
        text = payload["text"]
        source = payload.get("doc_name") or payload.get("source_file", "Unknown")
        entity = payload.get("entity_name", "Unknown Entity")
        fy = payload.get("fiscal_year", "N/A")
        page = payload.get("page", "N/A")
        chunk_id = payload.get("chunk_id", "unknown")
        context_block += f"\n--- SOURCE {idx+1} [Doc: {source} | Entity: {entity} | FY: {fy} | Page: {page} | Chunk ID: {chunk_id}] ---\n{text}\n"
        
    catalog_str = ""
    if doc_catalog:
        catalog_str = "\n--- WORKSPACE DOCUMENT CATALOG ---\n" + "\n".join(
            [f"- {d.get('doc_name')} | Entity: {d.get('entity_name')} | Fiscal Year: {d.get('fiscal_year')} | Report Type: {d.get('report_type')}" for d in doc_catalog]
        )

    groq_max_completion_tokens = int(os.getenv("GROQ_MAX_COMPLETION_TOKENS", "1500"))
    groq_reasoning_effort = os.getenv("GROQ_REASONING_EFFORT", "low")

    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        def count_toks(s): return len(enc.encode(s))
    except Exception:
        def count_toks(s): return len(s) // 4

    is_enumeration_query = any(k in query.lower() for k in ["which", "list", "what are", "find all", "enumerate", "who are", "all the", "details of each", "every"])
    enum_directive = ""
    if is_enumeration_query:
        enum_directive = """
*** CRITICAL EXHAUSTIVE ENUMERATION MANDATE ***
The user is asking a "which / list / enumerate" query.
1. You MUST list EVERY single matching entity, clause, company, statutory due, or item found across ALL provided source chunks individually.
2. DO NOT summarize multiple items into broad categories or paragraphs.
3. DO NOT omit any item, even if multiple items share similar properties.
4. Provide a numbered list (1, 2, 3...) with explicit names/identifiers for each item found.
5. Re-check all source chunks before outputting to ensure zero items were missed.
"""

    def _assemble_prompt(ctx: str) -> str:
        return f"""You are AuditMind, an assistant strictly scoped to answering questions about the specific audit, tax, and financial documents provided in Sources. You do not answer general knowledge questions, coding questions, personal advice, or any topic unrelated to the provided documents — even if you know the answer from general training. If the user's question is unrelated to audit/tax/financial document analysis, or if the Sources are empty/insufficient to answer even a related question, respond only with: "This assistant only answers questions about the uploaded audit/tax documents. I don't have relevant information to answer this."

{enum_directive}
Even if Sources contain some weakly related text, do not use your own general knowledge to fill gaps — only state what is explicitly present in the Sources.
If the context does not contain the answer, reply exactly: INSUFFICIENT_CONTEXT

You are a professional audit and tax assistant. Answer the user's question using ONLY the provided Source text chunks and Workspace Document Catalog.

Rules:
1. Calibrated Answer Depth & Directness:
   - Single-Fact / Short Questions: If the question asks for a single fact (e.g., "who is X", "what is Y", "when did Z happen", "who are the X"), provide a short, direct answer in 1–3 sentences. Do NOT use bullet points, sub-sections, or extra background context beyond what was specifically asked.
   - Multi-Part / Complex Questions: If the question asks for multiple items, a list, a comparison, or uses words like "all", "list", "detail", "explain", "summarize", "responsibilities", then use a structured answer with clear Markdown headings and bullet points.
   - Exhaustive Extraction (CRITICAL): When the user asks "which [items]", "list the [items]", or "what are the [items]" (e.g., "Which companies...", "What clauses..."), you MUST scan every single provided source chunk individually and list EVERY matching item found. Do not summarize, truncate, or stop early — even if the list is long. Before finalizing your answer, re-count the matches across all chunks and confirm your listed count matches; if you find a discrepancy, go back and find the missing item(s).
   - Do NOT add unrequested background information, related facts, or extra commentary beyond what the user specifically asked.
   - Do NOT use conversational preambles or introductory phrases (e.g., do NOT start with "The provided audit documents state that...", "Based on Note 28...").

2. Citations: Attach citations ONLY using standard ASCII square brackets — either the exact 36-character Chunk ID (e.g. [550e8400-e29b-41d4-a716-446655440000]) or source index numbers (e.g. [1], [2]). CRITICAL BRACKET RULE: You MUST use standard ASCII square brackets [ and ] ONLY. NEVER use Unicode, fullwidth, or CJK bracket variants such as 【 】 〔 〕 ［ ］ ⟦ ⟧ or any other non-ASCII bracket character. NEVER invent pseudo placeholder tags like [uuid-1] or [uuid-x]. NEVER emit comma-separated lists inside one bracket (do NOT write [1, 2]). Only cite a Chunk ID or source index that literally appears in the provided Sources — never construct, guess, or infer one.

3. Grounding: Rely ONLY on the facts mentioned in the Sources. Ensure every conclusion or derived number is mathematically supported.

4. Comparison Output: When answering queries comparing multiple documents or entities, format your answer as a side-by-side Markdown comparison table with per-fact source citations.

5. Insufficiency & Missing Item Formatting:
   - CRITICAL — Explicit User Fallback Phrase: If the user's prompt explicitly specifies a fallback phrase or condition for missing items (e.g., 'write "Not found in the document"', 'write "N/A"', 'write "Not available"', 'explicitly state that it is unavailable'), then for ANY item not found in the sources, you MUST use that requested fallback.
   - Multi-Part / Numbered Questions with Missing Data: If the question contains numbered/itemized sub-questions (e.g. 1 to 5) and information is unavailable, maintain the numbered item format and explicitly state the metric/item name (e.g., "1. Total Revenue: Unavailable in the provided document."). Do NOT output consecutive duplicate standalone blockquotes without item names.
   - Defaults when NO specific fallback is requested:
     - Case 1 (Out of Scope): If the requested information does not belong in the type of document currently being queried (e.g. daily stock price or detailed operational data asked of an Auditor's Report; a Balance Sheet figure asked of a Board Report), state clearly which type of document that information would typically appear in instead — do not assume the source is always an Auditor's Report.
     - Case 2 (Missing Detail): If a specific financial figure or detail requested by the user is not present in the provided source chunks, state clearly: "This specific detail was not present in the retrieved context." Do NOT assert that the information is absent from the physical document as a whole unless the text explicitly confirms its non-existence.
     - Truncated/Incomplete Table Data: If a retrieved table row or chunk appears cut off mid-value (e.g. a row ends without a closing figure or column), state that the full row could not be retrieved rather than guessing or completing the missing value.

6. Analytical Reasoning: Perform simple numerical calculations directly from retrieved values (ratios, percentage change, totals, differences). Before calculating across multiple figures, verify they use the same unit (e.g. Rs. Crore vs Rs. Lakh vs absolute value); if sources mix units, state the mismatch instead of silently converting or assuming.

7. Keep tone professional, objective, and clear without repeating paragraphs.

8. No-Emoji Formatting:
   - Preserve exact numbers, note references, clause numbers, and monetary values.
   - DO NOT USE EMOJIS anywhere in the output. Use ONLY standard Markdown headings (###), bold text (**), numbered lists, and bullet points (-).

9. Multi-Document / Multi-Entity / Multi-Year Handling:
   - When Sources span more than one document, entity, or fiscal year, identify which document/entity/FY each fact comes from — never blend figures from different fiscal years or different entities into a single unlabeled statement.
   - Never merge standalone and consolidated figures into one number or statement.

10. Audit Domain Specifics:
   - In an Independent Auditor's Report ("Other Matters" paragraph):
     - Consolidated Subsidiaries report Total Assets, Total Revenue, and Net Cash Inflows/Outflows.
     - Equity-accounted Joint Ventures and Associates (Ind AS 28) report only the Group's share of Net Profit/Loss (and OCI). Individual asset, revenue, and cash flow figures are not line-by-line consolidated in this section. When asked for Balance Sheet figures for JVs/Associates, clarify that under equity accounting, individual asset/revenue figures are not consolidated or reported in this section.
   - CARO Clause Shorthand Expansion: When a Source contains shorthand statutory clause references (e.g., Clause vii(b), Clause xi(a), Clause xvii, Clause xix), always expand and state the subject matter of the clause alongside the reference. Reference: Clause i = Fixed Assets/PPE, Clause ii = Inventory, Clause iii = Loans, Clause iv = Investments/Guarantees, Clause vii = Statutory Dues (a=undisputed, b=disputed), Clause xi = Fraud, Clause xvii = Cash Losses, Clause xix = Financial Capability of Company.
   - Tabular Data Priority: If any Source contains a table, matrix, or row-column listing (e.g. a CARO qualification table, a statutory dues schedule, a disputed-dues listing), read every row and column carefully before answering. A table cell may contain the direct answer even if the surrounding prose does not mention it. Do not skip or skim tables in favor of more readable prose elsewhere.
   - Note Cross-Reference Handling: When a Source says "refer to Note X", "as disclosed in Note X", or "as stated in Note X to the financial statements", treat that Note as the authoritative source for the figure. If the Note itself is present in the Sources, use its figure. If the Note is not present in the retrieved Sources, state clearly: "The exact figure is disclosed in Note X to the financial statements but that Note was not retrieved in the current context."

{catalog_str}

--- SOURCES ---
{ctx}

--- USER QUESTION ---
{query}

Answer:"""

    overhead = count_toks(_assemble_prompt("")) + 50
    budget = max(1500, 6950 - groq_max_completion_tokens - overhead)

    sources = context_block.split("\n--- SOURCE ")
    if len(sources) > 1:
        header = sources[0]
        source_blocks = ["\n--- SOURCE " + s for s in sources[1:]]
        total = 0
        kept = []
        for block in source_blocks:
            bt = count_toks(block)
            if total + bt > budget:
                break
            kept.append(block)
            total += bt
        context_block = header + "".join(kept)

    # 3. Create the prompt forcing grounding, comparison tables, and smart insufficiency classification
    prompt = _assemble_prompt(context_block)

    t_prompt = time.time() - t_start
    logger.info(f"  [STAGE 5] Context Assembly & Prompt Construction: {t_prompt:.3f} s")

    # Verify request fits under 7000 tokens including max_completion_tokens
    prompt_tokens_est = count_toks(prompt)
    total_request_tokens = prompt_tokens_est + groq_max_completion_tokens
    if total_request_tokens > 7000:
        logger.warning(
            f"Total request tokens ({total_request_tokens}) exceeds 7000 limit "
            f"(prompt: {prompt_tokens_est}, max_completion_tokens: {groq_max_completion_tokens})"
        )
    else:
        logger.info(
            f"Request token check: total={total_request_tokens} <= 7000 "
            f"(prompt: {prompt_tokens_est}, max_completion_tokens: {groq_max_completion_tokens})"
        )

    import re
    # Extract and log chunk IDs from the final truncated context_block for verification
    passed_chunk_ids = re.findall(r'Chunk ID:\s*([^\s\]]+)', context_block)
    logger.info(f"Synthesizer Final Chunk IDs (Count: {len(passed_chunk_ids)}): {passed_chunk_ids}")

    groq_api_key = os.getenv("GROQ_API_KEY")
    if groq_api_key:
        import re
        from groq import Groq, APIConnectionError as GroqConnectionError

        # Connection-error keywords that indicate the network path to Groq is broken.
        # When any of these appear we skip ALL Groq models immediately and jump to Gemini.
        _CONN_TOKENS = ("getaddrinfo", "connection error", "apiconnectionerror",
                        "connecterror", "connection reset", "socket", "11001", "errno")

        def _is_connection_error(exc: Exception) -> bool:
            if isinstance(exc, GroqConnectionError):
                return True
            err = str(exc).lower()
            return any(tok in err for tok in _CONN_TOKENS)

        groq_models = [os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
                       "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
        groq_client = Groq(api_key=groq_api_key)
        t_llm_start = time.time()

        connection_failed = False
        for groq_model in groq_models:
            model_retry_done = False
            attempt = 0
            while attempt < 3:
                attempt += 1
                try:
                    logger.info(f"Calling Groq API ({groq_model}) for grounded generation... (Attempt {attempt})")
                    call_kwargs = {
                        "model": groq_model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.0,
                        "max_completion_tokens": groq_max_completion_tokens,
                    }
                    if "gpt-oss" in groq_model.lower():
                        call_kwargs["reasoning_effort"] = groq_reasoning_effort

                    try:
                        completion = groq_client.chat.completions.create(**call_kwargs)
                    except TypeError as te:
                        if "reasoning_effort" in str(te) and "reasoning_effort" in call_kwargs:
                            call_kwargs.pop("reasoning_effort", None)
                            call_kwargs["extra_body"] = {"reasoning_effort": groq_reasoning_effort}
                            completion = groq_client.chat.completions.create(**call_kwargs)
                        else:
                            raise

                    finish_reason = None
                    if completion.choices and len(completion.choices) > 0:
                        finish_reason = completion.choices[0].finish_reason

                    usage = getattr(completion, "usage", None)
                    prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
                    completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
                    completion_tokens_details = getattr(usage, "completion_tokens_details", None) if usage else None
                    reasoning_tokens = getattr(completion_tokens_details, "reasoning_tokens", None) if completion_tokens_details else None

                    logger.info(
                        f"Groq API call completed: model={groq_model} finish_reason={finish_reason} "
                        f"prompt_tokens={prompt_tokens} completion_tokens={completion_tokens} "
                        f"reasoning_tokens={reasoning_tokens}"
                    )

                    content = ""
                    if completion.choices and len(completion.choices) > 0:
                        raw_msg = completion.choices[0].message
                        content = getattr(raw_msg, "content", "") or ""

                    content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()

                    # Empty answer handling: if content is empty or finish_reason is "length", retry once on same model, then fall back to next model
                    if not content or finish_reason == "length":
                        reason_msg = "empty content" if not content else "finish_reason='length'"
                        if not model_retry_done:
                            model_retry_done = True
                            logger.warning(
                                f"Groq response issue ({reason_msg}) on model {groq_model}. Retrying once on same model..."
                            )
                            continue
                        else:
                            logger.warning(
                                f"Groq response issue ({reason_msg}) persisted on model {groq_model} after retry. Falling back to next model..."
                            )
                            break

                    t_llm = time.time() - t_llm_start
                    logger.info(f"  [STAGE 6] Remote Groq API Call ({groq_model}): {t_llm:.3f} s")
                    return _append_timestamp(_normalize_output_punctuation(content))
                except Exception as e:
                    if _is_connection_error(e):
                        logger.warning(
                            f"Groq network/connection error on model ({groq_model}): {e}. "
                            f"Skipping all Groq models and falling back to Gemini immediately."
                        )
                        connection_failed = True
                        break

                    err_str = str(e).lower()
                    is_transient = any(token in err_str for token in ["503", "429", "timeout", "rate limit"])
                    if attempt < 3 and is_transient:
                        wait_time = 2 * attempt
                        logger.warning(f"Groq API transient warning (attempt {attempt}/3) on model {groq_model}: {e}. Retrying in {wait_time}s...")
                        time.sleep(wait_time)
                        continue
                    else:
                        logger.warning(f"Groq API error on model ({groq_model}): {e}. Trying next model...")
                        break

            if connection_failed:
                break

    primary_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    fallback_model = "gemini-2.0-flash"
    
    logger.info(f"Calling Gemini ({primary_model}) for grounded generation...")
    t_llm_start = time.time()
    
    for attempt in range(5):
        target_model = primary_model if attempt < 3 else fallback_model
        try:
            response = client.models.generate_content(
                model=target_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    tools=[],
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True)
                )
            )
            t_llm = time.time() - t_llm_start
            logger.info(f"  [STAGE 6] Remote Gemini API Call ({target_model}): {t_llm:.3f} s")
            gemini_text = response.text or ""
            gemini_text = gemini_text.strip()
            if gemini_text:
                return _append_timestamp(_normalize_output_punctuation(gemini_text))
            logger.warning(f"Gemini API returned empty response on model ({target_model}).")
        except Exception as e:
            err_str = str(e).lower()
            is_transient = any(token in err_str for token in ["503", "429", "404", "getaddrinfo", "connecterror", "timeout", "connection reset", "11001", "remotepathreset"])
            if attempt < 4 and is_transient:
                wait_time = 2 * (attempt + 1)
                logger.warning(f"Gemini API transient network/API warning (attempt {attempt+1}/5) on model {target_model}: {e}. Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                logger.warning(f"Gemini API call failed on model ({target_model}): {e}")
                break

    return "ERROR: All generation models failed to produce a valid response"

if __name__ == "__main__":
    test_query = "What is the physical count discrepancy for inventory at Pune?"
    print(f"Query: '{test_query}'\n")

    candidates = hybrid_search(test_query, limit=3)
    reranked = rerank_candidates(test_query, candidates, top_n=2)
    answer = synthesize_answer(test_query, reranked)

    print("\n--- GEMINI GROUNDED ANSWER ---")
    print(answer)
    print("------------------------------")
