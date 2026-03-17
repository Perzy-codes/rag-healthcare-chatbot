# RAG Concepts Deep Dive — Interview Prep Guide

## 1. What Problem Does RAG Solve?

Large Language Models (LLMs) like GPT-4 are trained on a fixed dataset up to a cutoff date.
This means they:
- **Can't access your company's private data** (internal docs, databases)
- **Don't know about recent events** after their training cutoff
- **Hallucinate** — they generate plausible-sounding but wrong answers
- **Can't cite sources** — you don't know where their answer came from

**RAG fixes all of this** by giving the LLM relevant documents to read before answering.
Think of it like an open-book exam vs. a closed-book exam.

### Interview Question: "Why RAG instead of fine-tuning?"

| Approach | Cost | Update Speed | Accuracy | Best For |
|----------|------|-------------|----------|----------|
| Fine-tuning | High ($$$) | Slow (hours/days) | Good for style | Teaching the model a new "personality" or format |
| RAG | Low ($) | Instant (add docs) | Great for facts | Grounding answers in specific documents |
| Both | Highest | Medium | Best | Production systems needing both |

**Key insight**: Fine-tuning changes HOW the model responds. RAG changes WHAT information it has access to.

---

## 2. Embeddings — The Core of Similarity Search

### What is an embedding?
An embedding is a list of numbers (a vector) that captures the **meaning** of text.
Similar texts have similar vectors.

```
"diabetes treatment"  → [0.23, -0.15, 0.87, 0.44, ...]  (384 numbers)
"managing blood sugar" → [0.21, -0.12, 0.85, 0.46, ...]  (very similar!)
"pizza recipe"         → [-0.45, 0.72, -0.11, 0.33, ...] (very different)
```

### How similarity works
We measure distance between vectors using **cosine similarity**:
- 1.0 = identical meaning
- 0.0 = unrelated
- -1.0 = opposite meaning

### Interview Question: "What embedding model would you choose?"

| Model | Dimensions | Speed | Quality | Cost |
|-------|-----------|-------|---------|------|
| all-MiniLM-L6-v2 | 384 | Fast | Good | Free (local) |
| all-mpnet-base-v2 | 768 | Medium | Better | Free (local) |
| text-embedding-ada-002 | 1536 | Fast | Great | $0.0001/1K tokens |
| text-embedding-3-small | 1536 | Fast | Great | $0.00002/1K tokens |

**Tradeoff**: Larger dimensions = more nuance but more storage and slower search.

---

## 3. Text Chunking — Why and How

### Why chunk?
- LLMs have a **context window limit** (e.g., 128K tokens for GPT-4 Turbo)
- Embedding models work best on **focused, coherent** text (not entire books)
- Retrieval is more precise with **smaller, targeted** chunks

### Chunking strategies

**Fixed-size chunking**: Split every N characters.
- Simple but may cut mid-sentence.

**Recursive character splitting** (what we use): Try splitting by paragraphs first,
then sentences, then words, then characters.
- Preserves semantic boundaries.

**Semantic chunking**: Use embeddings to detect topic shifts, then split there.
- Best quality but most complex.

### The overlap parameter
Chunks overlap by ~10-20% so context isn't lost at boundaries.

```
Document: "A B C D E F G H I J"
Chunk 1: "A B C D E F"
Chunk 2:         "E F G H I J"    ← overlaps on "E F"
```

Without overlap, a question about the relationship between D and G might miss
the answer because they'd be in different chunks with no shared context.

### Interview Question: "How do you choose chunk size?"

| Chunk Size | Pros | Cons | Best For |
|-----------|------|------|----------|
| Small (200-500) | Precise retrieval | May lose context | FAQ, short answers |
| Medium (500-1000) | Good balance | Standard choice | Most use cases |
| Large (1000-2000) | Rich context | Less precise retrieval | Complex reasoning |

---

## 4. Vector Databases

### What makes them different from regular databases?

Regular DB: "Find all rows where age = 25" (exact match)
Vector DB: "Find the 5 most similar vectors to this query vector" (approximate nearest neighbor)

### How vector search works (simplified)

1. Your query becomes a vector
2. The DB uses algorithms like **HNSW** (Hierarchical Navigable Small World) to
   efficiently find nearby vectors without comparing against every single one
3. Returns the top-K most similar chunks

### Interview Question: "Compare vector database options"

| Database | Type | Best For | Scalability |
|----------|------|----------|-------------|
| ChromaDB | Embedded | Prototyping, small datasets | Single machine |
| FAISS | Library | Research, benchmarking | Single machine (very fast) |
| Pinecone | Managed cloud | Production SaaS | Fully managed, auto-scaling |
| Weaviate | Self-hosted/cloud | Complex filtering + search | Good horizontal scaling |
| Qdrant | Self-hosted/cloud | High performance | Good horizontal scaling |

---

## 5. Retrieval Strategies

### Basic: k-NN (k Nearest Neighbors)
Find the k vectors most similar to the query. Simple but may return redundant results.

### MMR (Maximum Marginal Relevance)
Balances **relevance** (how similar to query) with **diversity** (how different from
each other). Prevents getting 5 chunks that all say the same thing.

```
MMR Score = λ × similarity(chunk, query) - (1-λ) × max_similarity(chunk, already_selected)
```

- λ close to 1.0 = prioritize relevance
- λ close to 0.0 = prioritize diversity

### Hybrid Search
Combines **dense retrieval** (embeddings) with **sparse retrieval** (keyword matching like BM25).
Dense search understands meaning; sparse search catches exact terms (drug names, codes).

### Reranking
After initial retrieval, use a **cross-encoder** model to re-score each chunk.
Cross-encoders are more accurate than embedding similarity but too slow to
run against the entire database — so we use them only on the top-K results.

### Interview Question: "Walk me through the full retrieval flow"

1. User query → embed with same model used for indexing
2. Vector DB returns top 20 candidates (fast, approximate)
3. Reranker scores each candidate (slower, more accurate)
4. Take top 5 after reranking
5. Optional: compress/extract only relevant sentences from each chunk
6. Feed to LLM as context

---

## 6. Prompt Engineering for RAG

### The RAG prompt structure

```
SYSTEM: You are a healthcare assistant. Use ONLY the provided context.
        Cite sources. Say "I don't know" if the context doesn't help.

CONTEXT: [Retrieved chunk 1]
         [Retrieved chunk 2]
         [Retrieved chunk 3]

USER: [Original question]
```

### Why "say I don't know" matters
Without this instruction, the LLM will hallucinate an answer using its training data,
which defeats the purpose of RAG. This is called **grounding** — forcing the model
to only use the provided evidence.

### Temperature setting
- **0.0-0.3**: Factual, deterministic (use for medical/legal/financial)
- **0.7-1.0**: Creative, varied (use for brainstorming, creative writing)

---

## 7. Evaluation Metrics

### RAGAS Framework

**Faithfulness**: Does the answer only contain information from the context?
- Low faithfulness = hallucination

**Answer Relevancy**: Does the answer actually address the question?
- Low relevancy = off-topic response

**Context Precision**: Are the retrieved chunks actually relevant?
- Low precision = retriever returning junk

**Context Recall**: Did the retriever find ALL relevant information?
- Low recall = missing important context

### Interview Question: "How do you know if your RAG system is working?"

1. **Automated metrics** (RAGAS scores above)
2. **Human evaluation** (domain experts review a sample of answers)
3. **A/B testing** (compare different configurations with real users)
4. **Error analysis** (categorize failures: retrieval miss, wrong chunk, hallucination)

---

## 8. Production Considerations

### Latency budget (target: under 3 seconds)
- Embedding query: ~50ms
- Vector search: ~100ms
- Reranking: ~200ms
- LLM generation: ~1-2 seconds
- Total: ~1.5-2.5 seconds

### Scaling strategies
- **Caching**: Cache frequent query embeddings and responses
- **Async processing**: Use async/await for non-blocking I/O
- **Batch indexing**: Index new documents in background jobs
- **Horizontal scaling**: Multiple API instances behind a load balancer

### Security for healthcare
- HIPAA compliance: encrypt data at rest and in transit
- Access control: authenticate users, authorize per-document access
- Audit logging: track every query and response
- PII detection: scan responses before returning to users

---

## 9. Common Interview Questions

**Q: What happens if the retriever returns irrelevant chunks?**
A: The LLM may hallucinate or give a wrong answer. Solutions: better chunking,
reranking, confidence thresholds, instructing the LLM to say "I don't know."

**Q: How do you handle documents that change frequently?**
A: Incremental indexing — delete old chunks, re-embed and index updated documents.
Use metadata (timestamps) to prioritize recent information.

**Q: Dense vs. sparse retrieval — when would you use each?**
A: Dense (embeddings) captures semantic meaning ("heart attack" matches "myocardial infarction").
Sparse (BM25) catches exact terms ("ICD-10 code I21.9"). Hybrid search combines both.

**Q: How do you prevent hallucination in RAG?**
A: (1) Prompt engineering ("only use provided context"), (2) Low temperature,
(3) Faithfulness evaluation, (4) Confidence scoring, (5) Source citation requirement.

**Q: What's the difference between stuff, map-reduce, and refine chain types?**
A: Stuff = concatenate all chunks into one prompt (simple, works if everything fits).
Map-reduce = process each chunk separately, then combine (handles many chunks).
Refine = process chunks one at a time, refining the answer iteratively (best quality, slowest).
