# RAG Interview Prep — 50 Questions & Answers

## Section 1: Fundamentals (Questions 1-10)

### Q1: What is RAG and why do we need it?
**Answer:**
RAG (Retrieval-Augmented Generation) combines information retrieval with LLM generation. We need it because LLMs have three fundamental limitations: (1) knowledge cutoff — they can't know about events after training, (2) no access to private data — company docs, proprietary databases, (3) hallucination — they make up plausible but wrong answers. RAG solves all three by fetching relevant documents at query time and grounding the LLM's response in actual evidence.

### Q2: Walk me through the RAG pipeline end-to-end.
**Answer:**
**Offline (Indexing):** Documents → chunk into 500-1500 char pieces with overlap → embed each chunk into a vector (e.g., 384 dimensions) → store vectors in a vector database.

**Online (Query):** User question → embed the question → similarity search in vector DB → retrieve top-K chunks → build prompt: system instructions + retrieved context + question → send to LLM → LLM generates answer grounded in context → return answer with source citations.

### Q3: RAG vs. fine-tuning — when would you use each?
**Answer:**
- **RAG** changes WHAT the model knows. It's cheap, instant to update, and provides source citations. Use for: knowledge-heavy tasks, frequently changing data, multi-source systems.
- **Fine-tuning** changes HOW the model responds. It's expensive, requires training, but embeds knowledge deeply. Use for: style/tone adaptation, specialized reasoning patterns, domain-specific language.
- **Both together** is common in production: fine-tune for domain style, RAG for factual grounding.

### Q4: What are embeddings and how do they work?
**Answer:**
Embeddings are fixed-size vectors (lists of floats) that encode the semantic meaning of text. They're produced by transformer models trained on billions of text pairs to place semantically similar texts near each other in vector space. "Heart attack" and "myocardial infarction" get similar vectors despite sharing no words. We measure similarity using cosine similarity (dot product of normalized vectors), where 1.0 = identical meaning and 0.0 = unrelated.

### Q5: Why do we chunk documents instead of embedding them whole?
**Answer:**
Three reasons: (1) Embedding models have input limits (typically 512 tokens), (2) smaller chunks give more precise retrieval — if you embed a 50-page document as one vector, you can't find specific paragraphs, (3) LLMs have context limits, so we need to select only the most relevant pieces. Chunk sizes of 500-1500 characters with 10-20% overlap are standard.

### Q6: What is cosine similarity and why use it?
**Answer:**
Cosine similarity measures the angle between two vectors, ignoring their magnitude. Formula: cos(θ) = (A·B) / (|A|×|B|). We use it because: (1) embedding models normalize vectors to unit length, so cosine similarity = dot product (fast!), (2) it works well in high dimensions, (3) it's scale-invariant — a short query and long document can still match.

### Q7: What is a vector database and how is it different from a regular database?
**Answer:**
A regular database does exact matching (WHERE age = 25). A vector database does approximate nearest neighbor (ANN) search — finding the K vectors most similar to a query vector. It uses specialized data structures like HNSW (Hierarchical Navigable Small World) graphs that allow O(log n) search instead of O(n) brute force. Examples: ChromaDB, Pinecone, Weaviate, FAISS, Qdrant.

### Q8: Explain the recursive character text splitter.
**Answer:**
It splits text using a hierarchy of separators, from most to least preferred: paragraphs (\\n\\n) → lines (\\n) → sentences (. ) → words ( ) → characters. It tries the first separator; if resulting pieces are small enough, done. If not, it recursively tries the next separator on oversized pieces. This preserves semantic boundaries — paragraphs stay intact when possible, and sentences are only broken as a last resort.

### Q9: What is chunk overlap and why is it important?
**Answer:**
Overlap means adjacent chunks share some text at their boundaries. Typically 10-20% of chunk size. Without overlap, if a relevant answer spans two chunks, the information at the boundary is split and neither chunk alone is sufficient. With overlap, the boundary text appears in both chunks, so at least one chunk will contain the complete answer.

### Q10: What metadata should you attach to chunks and why?
**Answer:**
Essential metadata: source filename, page number, section heading, timestamp. This enables: (1) source citation — "According to ADA guidelines..." with a link, (2) metadata filtering — search only within specific documents, (3) freshness ranking — prefer recent sources, (4) access control — restrict results by user permissions.

---

## Section 2: Retrieval (Questions 11-20)

### Q11: Explain Maximum Marginal Relevance (MMR).
**Answer:**
MMR balances relevance with diversity. Standard similarity search might return 5 chunks that all say the same thing. MMR's formula: score = λ × relevance_to_query - (1-λ) × max_similarity_to_already_selected. It greedily selects chunks that are both relevant to the query AND different from what's already been selected. λ=0.5 is a good default.

### Q12: Dense vs. sparse retrieval — explain the tradeoffs.
**Answer:**
**Dense (embeddings):** Understands semantics — "heart attack" matches "myocardial infarction". But may miss exact terms. Good for natural language queries.
**Sparse (BM25/TF-IDF):** Matches exact keywords — "Metformin" matches "Metformin". But doesn't understand synonyms. Good for specific terms, codes, names.
**Hybrid** combines both using Reciprocal Rank Fusion and is the production standard.

### Q13: What is Reciprocal Rank Fusion (RRF)?
**Answer:**
RRF merges ranked lists from different search methods. Formula: RRF_score(doc) = Σ weight/(k + rank), where k=60 is a constant that prevents top ranks from dominating. A document ranked #1 in one list and #10 in another gets a combined score. It's simple, parameter-free, and works surprisingly well for hybrid search.

### Q14: What is cross-encoder reranking?
**Answer:**
A two-stage retrieval pattern: (1) Bi-encoder (fast, approximate) retrieves top-20 candidates by embedding similarity, (2) Cross-encoder (slow, accurate) reranks them. The cross-encoder processes [query, document] together in one pass, capturing fine-grained interactions that bi-encoders miss. Production models: ms-marco-MiniLM, Cohere Rerank.

### Q15: Explain HyDE (Hypothetical Document Embeddings).
**Answer:**
The problem: short queries ("A1C targets?") have very different embeddings than long, detailed answers. HyDE's trick: (1) Ask the LLM to generate a hypothetical answer without retrieval, (2) embed that hypothetical answer, (3) use that embedding for search. The hypothetical answer's embedding lives closer to real relevant documents in vector space, even if the hypothetical answer itself is wrong.

### Q16: What is query expansion and when would you use it?
**Answer:**
Query expansion generates multiple variations of the user's question: "A1C targets?" → also search for "recommended A1C levels", "glycated hemoglobin goals", "diabetes blood sugar management". This improves recall (finding all relevant chunks). Use LangChain's MultiQueryRetriever or LLM-powered expansion in production. Most useful when queries are short or ambiguous.

### Q17: How do you handle the "lost in the middle" problem?
**Answer:**
LLMs pay less attention to information in the middle of long contexts. Solutions: (1) Put the most relevant chunk first, (2) limit to 3-5 chunks instead of 10+, (3) use smaller, more focused chunks, (4) use map-reduce chains that process chunks independently, (5) use Claude 3 or GPT-4 which have better long-context handling.

### Q18: How would you implement metadata filtering?
**Answer:**
Add filters to the vector search: "find similar vectors WHERE source='diabetes_guidelines.txt' AND date > '2024-01-01'". Most vector DBs support this natively. Use cases: search only within a specific document, filter by date range, restrict by department/team access, filter by language or document type.

### Q19: Sentence window vs. parent-child chunking — when to use which?
**Answer:**
**Sentence window**: Index individual sentences, retrieve with surrounding context. Best when: answers are concentrated in 1-3 sentences, documents have clear sentence boundaries. Simple to implement.
**Parent-child**: Index small child chunks, return large parent chunks to LLM. Best when: answers span multiple paragraphs, documents have hierarchical structure (sections/subsections). More complex but more flexible.

### Q20: Your retriever returns irrelevant chunks. Debug steps?
**Answer:**
1. Check embedding model — is it appropriate for your domain?
2. Check chunk size — too large = imprecise, too small = missing context
3. Check overlap — too little = boundary information lost
4. Try hybrid search (add BM25 for exact term matching)
5. Add reranking with a cross-encoder
6. Check query quality — are users asking clear questions?
7. Set a minimum similarity threshold to filter weak matches
8. Check if the answer even exists in your knowledge base

---

## Section 3: Generation & Prompting (Questions 21-30)

### Q21: What makes a good RAG system prompt?
**Answer:**
Five critical elements: (1) Role — "You are a healthcare assistant", (2) Grounding — "ONLY use the provided context", (3) Citation — "Always cite sources", (4) Uncertainty — "Say 'I don't know' if context doesn't help", (5) Safety — domain-specific disclaimers. The "only use provided context" instruction is the single most important line — it prevents hallucination.

### Q22: Explain the "stuff" chain type vs. "map-reduce".
**Answer:**
**Stuff**: Concatenate all retrieved chunks into one prompt. Simple, works when total context fits the window. Most common in practice.
**Map-reduce**: Process each chunk independently (map), then combine results (reduce). Handles many/large chunks but requires multiple LLM calls. Good for summarization tasks.
**Refine**: Process chunks sequentially, each refining the previous answer. Best quality but slowest (sequential LLM calls).

### Q23: How do you prevent hallucination in RAG?
**Answer:**
1. Prompt engineering: "ONLY use the provided context"
2. Low temperature (0.0-0.3) for factual responses
3. Faithfulness evaluation (RAGAS) to detect hallucination
4. Require source citations — forces the model to ground claims
5. Confidence scoring — flag low-confidence answers
6. Context quality — better retrieval = less hallucination
7. Use models with better instruction following (GPT-4, Claude)

### Q24: How does temperature affect RAG responses?
**Answer:**
Temperature controls randomness in token selection. 0.0 = always pick the most probable token (deterministic, factual). 1.0 = sample from the full distribution (creative, varied). For medical/legal/financial RAG, use 0.0-0.3. For creative assistants, 0.7-1.0. Setting temperature too high in factual RAG can cause the model to "creatively" deviate from the provided context.

### Q25: How do you implement conversation memory in RAG?
**Answer:**
Memory stores previous Q&A turns and includes them in the prompt. Types: **Buffer** (store all turns), **Window** (last N turns), **Summary** (LLM summarizes history), **Token Buffer** (keep turns until token limit). Tradeoffs: more memory = better context continuity but uses more tokens = more cost and may exceed context window.

### Q26: How would you add streaming to a RAG system?
**Answer:**
Use Server-Sent Events (SSE) in FastAPI. The LLM API returns tokens one at a time. Each token is sent to the client immediately, so the user sees the answer being typed in real-time. This dramatically improves perceived latency — the user starts reading while generation continues. Implementation: `response = client.chat.completions.create(..., stream=True)` then yield each chunk.

### Q27: How do you handle multi-language RAG?
**Answer:**
Options: (1) Multilingual embedding models (e.g., multilingual-e5-large) that encode text in any language into the same vector space, (2) Translate query to source language before retrieval, (3) Separate indexes per language with language detection routing, (4) Cross-lingual reranking. Option 1 is simplest and works surprisingly well.

### Q28: How do you handle structured data (tables) in RAG?
**Answer:**
Tables are challenging because chunking breaks their structure. Approaches: (1) Serialize tables as text with clear formatting, (2) Use specialized table extraction (Unstructured.io), (3) Convert tables to natural language descriptions, (4) Use text-to-SQL for database tables, (5) Store table cells as separate chunks with row/column metadata.

### Q29: How do you handle ambiguous queries?
**Answer:**
(1) Query classification — detect if the query is ambiguous, (2) Clarification — ask the user to be more specific, (3) Multi-query retrieval — search for multiple interpretations, (4) Broader retrieval (increase K) then let the LLM sort it out, (5) Show multiple possible answers with confidence scores.

### Q30: How do you handle queries the knowledge base can't answer?
**Answer:**
(1) Set a minimum similarity threshold — if no chunk scores above 0.3, don't generate, (2) Instruct the LLM to say "I don't know" when context is insufficient, (3) Detect low-confidence responses and flag them, (4) Implement a fallback to general knowledge (with a disclaimer), (5) Log unanswerable queries for knowledge base expansion.

---

## Section 4: Evaluation (Questions 31-40)

### Q31: What is the RAGAS framework?
**Answer:**
RAGAS (Retrieval-Augmented Generation Assessment) is the standard framework for evaluating RAG pipelines. It measures four key metrics: Faithfulness (no hallucination), Answer Relevancy (addressing the question), Context Precision (retrieval quality), Context Recall (retrieval completeness). Each is scored 0-1. It uses LLM-as-judge for some metrics.

### Q32: Explain Faithfulness scoring.
**Answer:**
Faithfulness measures what fraction of claims in the answer can be traced back to the retrieved context. Steps: (1) Extract individual claims from the answer, (2) For each claim, check if it's supported by the context, (3) Score = supported_claims / total_claims. A score below 0.8 indicates hallucination. This is the single most important RAG metric.

### Q33: What is Context Precision vs. Context Recall?
**Answer:**
**Context Precision**: What fraction of retrieved chunks are actually relevant? High precision = retriever returns mostly useful chunks. Low precision = too much noise.
**Context Recall**: Did the retriever find ALL relevant information? High recall = nothing important was missed. Low recall = relevant chunks weren't retrieved.
You need both — precision without recall means you miss information; recall without precision means you overwhelm the LLM with noise.

### Q34: How do you build a good evaluation dataset?
**Answer:**
(1) Sample real user questions from logs, (2) Have domain experts write Q&A pairs, (3) Include edge cases — ambiguous queries, out-of-scope questions, (4) Include questions where the answer spans multiple chunks, (5) Include adversarial queries (trying to get the system to hallucinate), (6) Aim for 50-200 examples covering all topics. Stratify by difficulty and topic.

### Q35: How do you A/B test RAG configurations?
**Answer:**
(1) Define metrics (faithfulness, relevancy, latency, cost), (2) Create a held-out eval set, (3) Run both configurations on the same queries, (4) Compare metrics statistically (paired t-test), (5) Track online metrics (user satisfaction, follow-up rate). Common A/B tests: chunk size, embedding model, retrieval strategy, prompt template, number of chunks.

### Q36: What's the difference between offline and online evaluation?
**Answer:**
**Offline**: Run on a pre-built eval dataset before deployment. Measure RAGAS scores, latency, cost. Good for comparing configurations.
**Online**: Measure in production with real users. Track: click-through rate, thumbs up/down, follow-up rate, session length. Catches issues offline eval misses (e.g., real queries are different from test queries).

### Q37: How do you measure retrieval quality independently?
**Answer:**
Separate retrieval from generation. Metrics: (1) Hit Rate — is the correct answer in the top-K chunks? (2) MRR (Mean Reciprocal Rank) — how high is the correct chunk ranked? (3) nDCG (normalized Discounted Cumulative Gain) — quality-weighted ranking metric. This helps isolate whether poor answers are due to bad retrieval or bad generation.

### Q38: How do you handle evaluation without ground truth?
**Answer:**
(1) LLM-as-judge — use GPT-4 to score response quality, (2) Pairwise comparison — show two answers, ask which is better, (3) Faithfulness check — verify claims against retrieved context (doesn't need ground truth), (4) Human evaluation — have experts rate a sample, (5) Proxy metrics — latency, chunk relevance scores, citation coverage.

### Q39: What are common failure modes in RAG systems?
**Answer:**
1. **Retrieval failure**: Relevant chunks not found (fix: better embedding, hybrid search)
2. **Wrong chunks**: Irrelevant chunks retrieved (fix: reranking, confidence threshold)
3. **Hallucination**: LLM ignores context, makes things up (fix: better prompt, lower temperature)
4. **Lost in middle**: LLM ignores middle chunks (fix: fewer chunks, map-reduce)
5. **Stale data**: Knowledge base not updated (fix: incremental indexing)
6. **Chunk boundary**: Answer split across chunks (fix: overlap, parent-child chunking)

### Q40: How often should you re-evaluate your RAG system?
**Answer:**
(1) After every config change (new model, new chunking, new prompt), (2) Weekly automated eval on latest queries, (3) Monthly human evaluation on a sample, (4) After every knowledge base update, (5) Immediately if online metrics (user satisfaction) drop. Set up alerting on key metrics (faithfulness < 0.8, latency > 3s, error rate > 1%).

---

## Section 5: Production & System Design (Questions 41-50)

### Q41: Design a production RAG architecture.
**Answer:**
Components: Load Balancer → FastAPI service (multiple instances) → Redis cache → Vector DB (Pinecone/Weaviate) → LLM API (OpenAI/Anthropic). Background: Document ingestion pipeline (S3 → processing → embedding → indexing). Monitoring: Prometheus + Grafana for latency/throughput, LangSmith for trace analysis. Security: JWT auth, RBAC for document access, PII detection.

### Q42: How do you handle latency in RAG?
**Answer:**
Target: < 3 seconds. Budget: Embedding query ~50ms, Vector search ~100ms, Reranking ~200ms, LLM generation ~1-2s. Optimizations: (1) Cache frequent query embeddings, (2) Cache frequent responses (Redis), (3) Use streaming for perceived speed, (4) Async processing, (5) Smaller/faster models for simple queries, (6) Batch embedding with connection pooling.

### Q43: How do you scale a RAG system?
**Answer:**
**Read scaling**: Multiple API instances behind a load balancer, read replicas of vector DB. **Write scaling**: Background ingestion pipeline, batch embedding jobs. **Cost scaling**: Tiered models (simple queries → GPT-3.5, complex → GPT-4), caching, semantic cache (similar queries get cached responses). **Data scaling**: Sharded vector DB, metadata-based routing to specific indexes.

### Q44: How do you handle document updates in production?
**Answer:**
(1) Incremental indexing — delete old chunks for the updated document, re-chunk, re-embed, re-index. Don't rebuild the entire index. (2) Version tracking — metadata includes document version and timestamp. (3) Background processing — document updates trigger an async pipeline. (4) Cache invalidation — clear cached responses that used the old document.

### Q45: How do you implement access control in RAG?
**Answer:**
(1) Document-level ACL — each chunk inherits its source document's access permissions. (2) Metadata filtering at query time — only search chunks the user has access to. (3) Pre-retrieval filtering — filter before vector search (most efficient). (4) Post-retrieval filtering — filter after search (more flexible). (5) User context in prompt — tell the LLM the user's role/permissions.

### Q46: How do you monitor a RAG system in production?
**Answer:**
**Infrastructure**: Latency (p50, p95, p99), throughput (QPS), error rate, vector DB size. **Quality**: Faithfulness score (sampled), relevance score distribution, "I don't know" rate, citation coverage. **Business**: User satisfaction (thumbs up/down), session length, return rate. **Tools**: LangSmith for traces, Prometheus/Grafana for metrics, PagerDuty for alerts.

### Q47: How do you handle cost optimization?
**Answer:**
(1) Semantic caching — if a new query is very similar to a cached query, return the cached response. (2) Tiered models — route simple queries to cheaper models. (3) Reduce chunk count — retrieve 3 instead of 10 chunks. (4) Compress context — extract only relevant sentences from chunks. (5) Batch embedding — process in batches, not one-at-a-time. (6) Use open-source models for embeddings (free vs. API cost).

### Q48: What is GraphRAG and when would you use it?
**Answer:**
GraphRAG builds a knowledge graph from documents — entities become nodes, relationships become edges. Instead of (or in addition to) vector search, you can traverse the graph to find connected information. Use when: (1) relationships between entities matter, (2) multi-hop reasoning is needed, (3) data is naturally structured (medical ontologies, org charts).

### Q49: What is Multimodal RAG?
**Answer:**
RAG that handles not just text but also images, tables, audio, and video. Approaches: (1) Convert everything to text (OCR, speech-to-text, image captioning) then standard RAG, (2) Use multimodal embedding models (CLIP, GPT-4V) that embed text and images in the same space, (3) Separate indexes per modality with cross-modal retrieval.

### Q50: If you were building a RAG system from scratch today, what would your tech stack be?
**Answer:**
**Embedding**: OpenAI text-embedding-3-small (best quality/cost ratio) or all-MiniLM-L6-v2 (free, local)
**Vector DB**: Qdrant or Weaviate (hybrid search built-in)
**LLM**: Claude 3.5 Sonnet or GPT-4 Turbo (quality) or GPT-3.5 (cost)
**Orchestration**: LangChain or LlamaIndex
**API**: FastAPI with async
**Monitoring**: LangSmith
**Evaluation**: RAGAS
**Cache**: Redis
**Deployment**: Docker on AWS/GCP with auto-scaling
