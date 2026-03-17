# 🏥 Healthcare RAG Chatbot

A **Retrieval-Augmented Generation (RAG)** pipeline for healthcare advisory applications, built from scratch with Python. Features a custom vector store with MMR search, BM25 hybrid retrieval, multiple chunking strategies, and three interfaces (CLI, REST API, Web UI).

## What is RAG?

RAG solves a fundamental problem with LLMs — they can't access private or up-to-date information and tend to hallucinate. RAG fixes this by:

1. **Indexing** — Breaking documents into chunks, converting them to vector embeddings, and storing them
2. **Retrieval** — Finding the most relevant chunks for a user's question via similarity search
3. **Generation** — Feeding those chunks as context to an LLM, producing a grounded, cited answer

```
User Query → Query Embedding → Vector Similarity Search → Top-K Chunks
    ↓                                                          ↓
    └──────────────── Prompt Template (Query + Context) ───────┘
                              ↓
                         LLM Generation
                              ↓
                    Response + Source Citations
```

## Demo

### CLI Chatbot
Interactive terminal chat with source citations and retrieval scores:

![CLI Chatbot](docs/screenshots/cli_chatbot.png)

### FastAPI REST API
Production-ready API with Swagger documentation at `localhost:8000/docs`:

![FastAPI Swagger UI](docs/screenshots/fastapi_swagger.png)

JSON response with answer, sources, latency, and chunk count:

![FastAPI Response](docs/screenshots/fastapi_response.png)

### Streamlit Web UI
Full chat interface with adjustable retrieval settings and retrieval detail panels:

![Streamlit Chat](docs/screenshots/streamlit_chat.png)

Expandable retrieval details showing chunk scores and source documents:

![Streamlit Retrieval Details](docs/screenshots/streamlit_retrieval.png)

### Evaluation Results
Automated pipeline evaluation measuring faithfulness, answer relevancy, and context precision:

![Evaluation Results](docs/screenshots/evaluation_results.png)

**Aggregate scores across 5 test questions:**

| Metric | Score |
|--------|-------|
| Answer Relevancy | 0.6372 |
| Faithfulness | 0.6770 |
| Context Precision | 0.8000 |
| Average Latency | 1.329s |

## Project Structure

```
rag-healthcare-chatbot/
├── src/
│   ├── config.py              # Centralized configuration
│   ├── document_loader.py     # Step 1: Load documents with metadata
│   ├── text_splitter.py       # Step 2: Recursive character chunking
│   ├── embeddings.py          # Step 3: Sentence-Transformers embeddings
│   ├── vector_store.py        # Step 4: Custom vector store with MMR
│   ├── retriever.py           # Step 5: Advanced retrieval + query expansion
│   ├── llm.py                 # Step 6: LLM integration + prompt engineering
│   ├── rag_chain.py           # Step 7: Full pipeline + conversation memory
│   ├── evaluation.py          # Step 8: RAGAS-style evaluation metrics
│   ├── api.py                 # Step 9: FastAPI REST service
│   ├── streamlit_app.py       # Step 10: Streamlit web UI
│   ├── monitoring.py          # Structured logging & performance metrics
│   ├── advanced/
│   │   ├── hybrid_search.py        # BM25, Hybrid Search, Reranking, HyDE
│   │   ├── chunking_strategies.py  # Sentence Window, Parent-Child chunking
│   │   └── semantic_cache.py       # Semantic similarity caching
│   └── langchain_version/
│       └── rag_langchain.py   # Same pipeline using LangChain (for comparison)
├── notebooks/
│   └── 01_rag_walkthrough.ipynb  # Interactive step-by-step tutorial
├── data/
│   └── medical_docs/          # Sample medical documents (3 files)
├── tests/
│   └── test_pipeline.py       # 22 unit tests
├── docs/
│   ├── CONCEPTS.md            # Deep-dive explanations of all RAG concepts
│   ├── INTERVIEW_PREP.md      # 50 Q&A on RAG systems
│   └── screenshots/           # Demo screenshots
├── .github/workflows/ci.yml   # GitHub Actions CI/CD pipeline
├── Dockerfile                 # Multi-stage Docker build
├── docker-compose.yml         # Multi-service deployment
├── requirements.txt
├── .env.example
├── Makefile
└── README.md
```

## Quick Start

### 1. Clone and Setup
```bash
git clone https://github.com/perzy-codes/rag-healthcare-chatbot.git
cd rag-healthcare-chatbot
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment
```bash
cp .env.example .env
# Edit .env with your OpenAI API key (or use local models)
```

### 3. Index Documents
```bash
python -m src.document_loader    # Load and preview documents
python -m src.text_splitter      # Chunk documents
python -m src.vector_store       # Build vector index
```

### 4. Run the Chatbot
```bash
# Interactive CLI mode
python -m src.rag_chain

# FastAPI server (http://localhost:8000/docs for Swagger UI)
python -m src.api

# Streamlit web UI (http://localhost:8501)
streamlit run src/streamlit_app.py
```

### 5. Evaluate Performance
```bash
python -m src.evaluation
```

### 6. Docker Deployment
```bash
# Build and run with Docker
docker build -t rag-chatbot .
docker run -p 8000:8000 -e OPENAI_API_KEY=your-key rag-chatbot

# Or use Docker Compose for full stack
docker-compose up --build
# API:       http://localhost:8000/docs
# Streamlit: http://localhost:8501
```

## How It Works

### Pipeline Steps

| Step | Component | What It Does |
|------|-----------|-------------|
| 1 | `document_loader.py` | Loads `.txt` files with metadata (source, word count, title) for citation tracking |
| 2 | `text_splitter.py` | Recursive character splitting with configurable chunk size (1000) and overlap (200) |
| 3 | `embeddings.py` | Generates 384-dim vectors using `all-MiniLM-L6-v2` from Sentence-Transformers |
| 4 | `vector_store.py` | Custom vector store with both cosine similarity search and MMR (diversity-aware) search |
| 5 | `retriever.py` | Query expansion, confidence filtering, metadata filtering, context formatting |
| 6 | `llm.py` | Prompt engineering with grounding instructions, citation requirements, and safety disclaimers |
| 7 | `rag_chain.py` | Assembles all components with conversation memory for multi-turn dialogue |
| 8 | `evaluation.py` | Measures faithfulness, answer relevancy, context precision, and latency |

### Advanced Techniques

| Technique | File | Description |
|-----------|------|-------------|
| BM25 Sparse Search | `advanced/hybrid_search.py` | Keyword matching for exact terms (drug names, codes) |
| Hybrid Search | `advanced/hybrid_search.py` | Combines dense + sparse retrieval via Reciprocal Rank Fusion |
| Cross-Encoder Reranking | `advanced/hybrid_search.py` | Two-stage retrieval for higher precision |
| HyDE | `advanced/hybrid_search.py` | Hypothetical Document Embeddings for better query vectors |
| Sentence Window | `advanced/chunking_strategies.py` | Index sentences, expand to surrounding context at retrieval |
| Parent-Child Chunks | `advanced/chunking_strategies.py` | Small chunks for retrieval, large chunks for LLM context |
| Semantic Cache | `advanced/semantic_cache.py` | Cache responses for semantically similar queries to reduce LLM costs |

## Technologies

- **Python 3.10+** — Core language
- **Sentence-Transformers** — Embedding model (`all-MiniLM-L6-v2`, 384 dimensions)
- **FastAPI** — REST API with automatic Swagger docs
- **Streamlit** — Interactive web UI
- **Pydantic** — Request/response validation
- **Docker** — Containerized deployment
- **GitHub Actions** — CI/CD pipeline

Optional (for production):
- **OpenAI API** — GPT-4 / GPT-3.5 for LLM generation
- **LangChain** — RAG orchestration (comparison implementation included)
- **ChromaDB / Pinecone** — Production vector databases

## Sample Output

**Query:** *"What is type 2 diabetes?"*

**API Response (200 OK):**
```json
{
  "answer": "Based on the available medical literature: Type 2 diabetes mellitus is a chronic metabolic disorder characterized by insulin resistance and relative insulin deficiency. It accounts for approximately 90-95% of all diabetes cases and affects over 37 million Americans. Metformin remains the preferred initial pharmacological agent for type 2 diabetes when not contraindicated...",
  "sources": [
    "hypertension_guidelines.txt",
    "preventive_care.txt",
    "diabetes_management.txt"
  ],
  "chunks_used": 5,
  "latency_seconds": 6.021,
  "model": "mock-model",
  "session_id": "default"
}
```

## License

MIT
