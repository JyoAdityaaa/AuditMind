# AuditMind Project Interview Guide

## 1. Problem and Purpose
AuditMind solves the problem of retrieving exact financial data and statutory disclosures from complex, multi-page audit reports. It is built for auditors, tax professionals, and financial analysts who need accurate answers backed by evidence. Plain retrieval augmented generation fails on these documents because standard chunking breaks tables apart, loses section hierarchy, and dense embeddings alone struggle to match exact keyword acronyms and numbers. 

## 2. Architecture

```text
[ Document Upload ] 
        |
        v
[ Layout Aware Chunker ]  -> Extracts text, tables, and coordinates
        |
        v
[ Embedder and Indexer ]  -> BGE small model to Qdrant Cloud
        |
        v
[ Query Input ]
        |
        v
[ Semantic Cache Check ]  -> Returns instant answer if similar query found
        |
        v
[ LangGraph Planner ]     -> Rewrites query and splits into sub tasks
        |
        v
[ Hybrid Retrieval ]      -> Dense vectors plus lexical keywords
        |
        v
[ Cross Encoder Rerank ]  -> ONNX model scores top candidates
        |
        v
[ Answer Synthesis ]      -> LLM generates cited answer
```

* **Ingestion and Indexing:** The system reads PDF files, detects layout structures like tables, splits the text into chunks, generates embeddings, and saves them to a vector database.
* **Query Planning:** A graph based agent interprets the user question, rewrites it for clarity, and breaks complex questions into smaller search tasks.
* **Retrieval and Reranking:** The system searches the database using both meaning and exact keywords, merges the results, and strictly scores them against the query to find the best evidence.
* **Synthesis:** A large language model reads the best evidence and generates a final answer, strictly adding citations to the exact source paragraphs.

## 3. Ingestion
The system parses PDFs using two libraries, PyMuPDF and pdfplumber. 

For prose text, it chunks paragraphs using a recursive character splitter. To handle enumerated lists like "Para 1" and "Para 2", the system uses labeled proposition splitting. It prefixes every sub clause chunk with its explicit section label to avoid losing context.

For tables, the system runs both parsing libraries and scores them based on row count and column consistency, keeping the best result. It chunks tables in two ways: it creates one full markdown table chunk for broad questions, and it serializes each row into a natural language sentence for specific questions. If a table is pivoted (entities as columns), it detects this by counting proper nouns in the header and creates sentences grouped by column instead. Multi page tables are not implemented; the system treats tables crossing pages as separate tables. 

Each chunk stores metadata including the document ID, file name, entity name, fiscal year, report type, page count, bounding box coordinates, and upload timestamp.

## 4. Retrieval
The system uses the `BAAI/bge-small-en-v1.5` model to create dense vector embeddings. It uses asymmetric encoding by prepending the query with the exact prefix: "Represent this sentence for searching relevant passages: ". 

For keyword search, the system tokenizes the query, removes common stop words, and uses an in memory term frequency inverse document frequency scoring system. It grants a score bonus if capitalized entities like "Rule 11" are found. 

The vector and keyword results are merged using Reciprocal Rank Fusion. The system doubles the requested limit before fusion to gather a wide candidate pool. The limits are dynamic: summary or multi hop questions request up to 50 chunks, while default questions request 30 chunks. 

## 5. Reranking
The system uses the `BAAI/bge-reranker-base` model. To speed up processing on regular computer processors, it uses an Int8 quantized ONNX version of the model. 

The reranker has a maximum input length of 512 tokens. If a chunk exceeds 1800 characters, the system splits it using a sliding window of 1800 characters with a 1600 character stride. The highest score from these windows becomes the chunk score. 

Ties between chunks with identical scores are broken deterministically by sorting them alphabetically by their unique point ID strings.

## 6. Agent Layer
The agent layer uses LangGraph with three main nodes: supervisor, planner, and rag agent.

The supervisor node fetches the document catalog. If the user question contains pronouns referencing past turns, it calls a language model to rewrite the query into a standalone question. It also auto detects the target document scope.

The planner node decides how to search. If a question is multi part, it splits it into parallel sub tasks. It detects explicit numbered subparts, compound questions separated by question marks, or questions covering multiple distinct topics. 

The rag agent node executes all sub tasks in parallel, retrieves and reranks the evidence for each, merges the results, and calls the synthesizer.

## 7. Generation
The system uses a strict synthesis prompt. The prompt dictates the answer depth: single facts get a short sentence, while multi part questions get markdown bulleted lists. It forces exhaustive extraction for queries asking to "list all" items. 

Citations are heavily controlled. The model is commanded to use only standard ASCII square brackets containing either the chunk ID or a numeric source index. 

The `retrieval_status` variable tracks confidence. It is "success" normally, "no_candidates" if the search finds nothing, or "candidates_insufficient" if the language model states the information is not present in the retrieved text.

## 8. Semantic Cache
The caching logic lives in `core/semantic_cache.py` inside the `check_cache` and `save_to_cache` functions. 

The system compares incoming queries using cosine similarity with a strict threshold of 0.92. Cache entries are stored in a dedicated Qdrant collection named `search_cache`. The cache key includes the document ID to prevent returning an answer from the wrong document. 

A cache write is skipped under four conditions: the response is empty, the response contains fallback phrases like "cannot find", the top retrieval score is below negative 4.0, or if more than 35 percent of table cells contain user specified fallback words. 

There is no time based expiry logic. Cache entries are only removed manually or when a document is reindexed.

## 9. Latency
The primary optimization is the ONNX Int8 quantization of the reranker, which reduces reranking latency by approximately 70 percent on a standard processor. The system also fetches sub task candidates in parallel and pre warms the embedding and reranking models asynchronously on server startup to avoid cold start delays. 

According to the documentation, these optimizations reduced the end to end query latency from between 77 and 138 seconds down to a typical 10 to 25 seconds.

## 10. Bugs Found and Fixed
* **Symptom:** The language model confused adjacent paragraphs, like Para 2 and Para 3, because the chunks lacked context.
* **Root Cause:** Standard chunking split the text without retaining the numbered headers.
* **Fix:** The `split_labeled_propositions` function in `core/chunker.py` was added to prefix every sub clause with its explicit section label.
* **Verification:** The chunk text now explicitly repeats the section label in the vector database.

* **Symptom:** Structured financial tables were never retrieved by the search engine.
* **Root Cause:** Raw markdown table rows produce very similar, low variance vector embeddings that fail to match specific keyword intent.
* **Fix:** The `serialize_table_rows` function in `core/chunker.py` was added to convert every table row into a rich natural language sentence.
* **Verification:** Keyword and vector searches now successfully match the serialized sentences.

## 11. Known Limitations
* Optical character recognition for fully scanned raster PDFs is not implemented. 
* The automated RAGAS evaluation framework is deferred and not running in production.
* Table extraction does not handle tables that cross multiple pages gracefully.
* Complex multi hop reasoning across many distinct documents is weak if the planner fails to split the query correctly.
* The Groq language model exhibits non determinism, sometimes producing minor formatting variations across identical runs despite the temperature being set to zero.

## 12. Design Decisions
* **Qdrant Vector Database:** Chosen because it supports both dense vector search and strict keyword payload filtering in a single query.
* **Hybrid Search:** Chosen over pure vector search because financial documents require exact keyword matches for specific clause numbers and monetary values.
* **BGE Small Embedding Model:** Chosen for its fast inference speed on standard processors without needing an expensive graphics card.
* **Cross Encoder Reranker:** Chosen over a bi encoder because evaluating the query and passage together yields much higher accuracy for complex financial text.
* **Groq Cloud API:** Chosen over local models because it provides ultra fast inference for massive 120 billion parameter models.
* **Gemini Fallback:** Chosen to ensure high availability if the primary Groq API fails or hits rate limits.
* **FastAPI:** Chosen for its native asynchronous support and server sent events streaming capabilities.
* **LangGraph:** Chosen over standard chains to handle loops, complex state, and dynamic parallel sub task generation.

## 13. Free Tier Constraints and Failure Handling
The system is built to survive strict free tier limits, particularly on cloud platforms like Render where memory is limited (often 512 megabytes). This strict memory limit forces the use of external APIs for large language models and highly quantized ONNX models for local processing. 

To handle API rate limits, the system wraps Qdrant calls in an exponential backoff retry loop for transient network errors. The language model calls also implement retries. If the Groq API fails repeatedly, the system automatically falls back to `gemini-2.5-flash`, and if that fails, it falls back again to `gemini-2.0-flash`.

## 14. Interview Question Bank

**Standard Questions:**
1. What specific problem does AuditMind solve that standard search tools cannot? 
*Answer:* It solves the retrieval of structured financial data and tables that get destroyed by standard text chunking, and it provides strict visual citations.

2. How do you detect if a document is a scanned image?
*Answer:* The chunker counts the extractable characters per page using PyMuPDF. If it falls below a threshold, it flags the page.

3. Why did you use two different libraries for table extraction?
*Answer:* Table structures vary wildly. We run both PyMuPDF and pdfplumber, score their outputs based on column consistency, and keep the best result.

4. Explain how you chunk a table to make it searchable.
*Answer:* We generate one full markdown chunk for broad questions, and we serialize each individual row into a natural language sentence for highly specific questions.

5. What is a pivoted table and how do you handle it?
*Answer:* A pivoted table has entities as columns instead of rows. We detect this by counting proper nouns in the headers, then we group the sentences by column.

6. Why use both vector search and keyword search?
*Answer:* Vector search finds semantic meaning, but it struggles with exact IDs, acronyms, or specific financial numbers. Keyword search guarantees we find those exact terms.

7. What is Reciprocal Rank Fusion?
*Answer:* It is a mathematical formula that merges two ranked lists by taking the inverse of their ranks, ensuring that a chunk scoring highly in both vector and keyword search rises to the top.

8. Why does the search system double the requested limit before fusion?
*Answer:* To ensure a wide enough candidate pool from both methods before they are merged and trimmed down.

9. What is asymmetric encoding in embeddings?
*Answer:* It means using a specific instruction prefix for the query, but not for the document chunks, so the model knows it is evaluating a search query rather than comparing two documents.

10. What is a cross encoder and why is it slower than a bi encoder?
*Answer:* A cross encoder passes the query and the chunk through the neural network together, allowing deep word by word comparison. It is slower because it cannot precompute the chunk scores.

11. How did you optimize the cross encoder for speed?
*Answer:* By using an Int8 quantized ONNX model, which reduces the mathematical precision slightly to run 70 percent faster on a standard processor.

12. How does the system handle chunks longer than the reranker's token limit?
*Answer:* It uses a sliding window approach, breaking the chunk into overlapping segments, scoring each, and keeping the maximum score.

13. Why use LangGraph instead of a standard sequential script?
*Answer:* LangGraph allows us to build state machines, meaning the system can loop back, dynamically split tasks, and execute them in parallel based on the query complexity.

14. How does the planner node handle multi part questions?
*Answer:* It uses regular expressions to detect numbered lists or multiple question marks, splits them into separate sub queries, and executes them in parallel.

15. What is auto scoping in the supervisor node?
*Answer:* It compares the user query against the metadata of all uploaded documents to automatically filter the search down to the relevant company or fiscal year.

16. How do you prevent the language model from hallucinating numbers?
*Answer:* The prompt explicitly commands the model to use only the provided context block, sets the temperature to zero, and forces citations for every claim.

17. How does the semantic cache work?
*Answer:* It embeds the user query and searches a dedicated Qdrant collection for past queries with a cosine similarity above 0.92.

18. Why would you skip writing a successful answer to the cache?
*Answer:* If the answer contains fallback phrases indicating failure, or if the retrieval score was too low, caching it would serve bad answers to future users.

19. How do you handle transient network errors to external APIs?
*Answer:* We use exponential backoff, which means the system waits and retries the connection, doubling the wait time after every failure.

20. What happens if the Groq API goes down completely?
*Answer:* The system catches the connection error and immediately falls back to the Google Gemini API to ensure the user gets an answer.

21. Why did you use FastAPI?
*Answer:* It supports asynchronous programming natively, which is crucial for parallel processing and streaming responses back to the user interface.

22. How are citations linked to the user interface?
*Answer:* The language model outputs a chunk ID. The backend maps this ID to bounding box coordinates, which the frontend uses to draw a highlight over the exact paragraph in the PDF.

23. How do you ensure search results are deterministic?
*Answer:* We break ties between identical scores by sorting alphabetically by the unique chunk ID, ensuring the same query always yields the same order.

24. How do you protect critical audit sections from being filtered out?
*Answer:* The agent forcefully retains chunks containing key phrases like "Key Audit Matter" or "UDIN" if the query relates to them, bypassing the strict reranker cutoff.

25. What metadata do you extract during the initial document upload?
*Answer:* We use regular expressions to extract the company name, fiscal year, and report type from the first few pages of the document.

**Hard Follow Up Questions:**
1. You mentioned layout aware chunking, but how exactly does the system behave when a table crosses a page boundary?
*Answer:* Currently, it treats them as two separate tables. The chunker does not hold state across page boundaries to merge them, which is a known limitation.

2. If the reranker evaluates overlapping windows of 1800 characters, how do you prevent it from favoring chunks that just happen to contain the keyword repeatedly without context?
*Answer:* The cross encoder evaluates semantic relevance, not just keyword frequency. However, if a window lacks context, it might score poorly, which is why we overlap windows by 200 characters to preserve sentence boundaries.

3. You use a 0.92 threshold for the semantic cache. How did you choose this, and what happens if two opposite questions map to the same space?
*Answer:* 0.92 is an empirical threshold for BGE small. Highly specific negative questions (like "what did they NOT do") can sometimes falsely trigger a cache hit if the embedding model fails to capture the negation strongly enough.

4. If you hit memory limits on a free tier host like Render, what specific component of your pipeline would crash first?
*Answer:* The ONNX reranker model loading into memory would crash first, as loading neural networks requires significant contiguous RAM overhead.

5. You enforce a strict prompt for citations, but language models often ignore formatting rules. How do you guarantee the citations render correctly in the user interface?
*Answer:* The backend runs a regular expression cleanup after generation. It normalizes all strange unicode brackets into standard ASCII brackets and strips out any fabricated IDs that do not match our actual chunk dictionary.

## 15. Spoken Explanations

**Two Minute Explanation:**
"I built AuditMind to solve a major problem in financial analysis: getting exact, verifiable answers from massive audit reports. Standard AI tools fail here because they chop up financial tables randomly and lose track of which page a number came from. My system takes a PDF, carefully extracts the tables and text, and converts every row into a readable sentence. I then store these chunks in a vector database. When a user asks a question, my LangGraph agent plans the search. It uses a hybrid approach, combining meaning based vector search with exact keyword search to guarantee we don't miss specific numbers. I then use an optimized cross encoder model to rigorously score the best evidence. Finally, I pass this evidence to a language model to generate the answer. The best part is the citations: every fact the AI states includes a clickable link that opens the original PDF and highlights the exact paragraph it read. It's fast, accurate, and completely grounded."

**Five Minute Explanation:**
"AuditMind is an agentic retrieval augmented generation system designed specifically for the complexities of statutory audit reports. The core problem I wanted to solve was data destruction. When you feed a financial statement into a standard AI, the chunking process breaks tables apart and separates numbers from their column headers. 

To fix this, the ingestion pipeline in AuditMind uses a layout aware chunker. When it finds a table, it doesn't just split the text. It serializes every single row into a natural language sentence, binding the column headers to the values. If it detects a pivoted table where the entities are columns, it adapts dynamically. For prose, it detects numbered lists and explicitly tags each paragraph so the context is never lost. 

Once the data is clean, it is embedded using the BGE small model and stored in Qdrant Cloud. 

The query phase is where the agentic architecture shines. I used LangGraph to build a supervisor and a planner. If a user asks a complex, multi part question, the planner uses regular expressions to break it down into parallel sub tasks. For each sub task, the system performs a hybrid search. It runs a vector search for semantic meaning and a term frequency keyword search to catch exact financial figures. It merges these results using Reciprocal Rank Fusion.

Because standard vector search can be imprecise, I implemented a reranking layer using a cross encoder. To make this run fast on a free tier CPU, I utilized an Int8 quantized ONNX version of the model, cutting latency by 70 percent. The reranker strictly scores the candidate chunks, and ties are broken deterministically so the results are always stable.

The final synthesis uses the Groq API for speed, with automatic fallbacks to Google Gemini to handle rate limits and network errors gracefully. The prompt strictly enforces that the language model must only use the provided evidence. Crucially, the model is commanded to output citations containing the exact chunk IDs. My backend parses these IDs and passes them to the frontend, which uses PDF.js to draw a visual bounding box directly over the source text. 

I also built a semantic cache to bypass the entire pipeline for repeat questions, checking incoming queries against past answers with a strict 0.92 similarity threshold. Overall, I optimized the end to end latency down to around 15 seconds, creating a highly reliable tool for financial professionals."

## 16. Discrepancies Between Intentions and Codebase
* You described the system as "layout aware" regarding tables, but the code in `chunker.py` and `table_extractor.py` processes tables on a strictly per page basis. Multi page table merging is not actually implemented. 
* The codebase uses an in memory dictionary to calculate term frequency for the keyword search locally. It does not use the native BM25 full text search capabilities of the Qdrant database engine, even though Qdrant supports it. 
* The supervisor node claims to check for pronouns to trigger a query rewrite, but the list of trigger words includes terms like "latest", "previous", and "above", which are adjectives, not just pronouns. 
* The RAGAS evaluation framework is mentioned as a known limitation, but there is zero code or scaffolding for RAGAS anywhere in the provided files.
