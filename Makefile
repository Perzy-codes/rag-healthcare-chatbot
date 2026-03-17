# ── Healthcare RAG Chatbot — Makefile ─────────────────────────────
# Usage: make <command>

.PHONY: setup index chat api ui evaluate test clean help docker

help:  ## Show this help message
	@echo "Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

setup:  ## Install dependencies and create virtual environment
	python -m venv venv
	. venv/bin/activate && pip install -r requirements.txt
	cp -n .env.example .env 2>/dev/null || true
	@echo "\n✓ Setup complete! Activate with: source venv/bin/activate"

index:  ## Build the vector index from documents
	python -m src.vector_store

chat:  ## Start interactive chat in terminal
	python -m src.rag_chain

api:  ## Start the FastAPI server (http://localhost:8000/docs)
	python -m src.api

ui:  ## Start the Streamlit web UI (http://localhost:8501)
	streamlit run src/streamlit_app.py

evaluate:  ## Run evaluation metrics on the pipeline
	python -m src.evaluation

test:  ## Run all tests
	python -m pytest tests/ -v

clean:  ## Remove generated files (vector DB, cache)
	rm -rf chroma_db/ __pycache__/ src/__pycache__/ tests/__pycache__/
	rm -rf .pytest_cache/ src/advanced/__pycache__/
	@echo "✓ Cleaned generated files"

docker:  ## Build and run with Docker Compose
	docker-compose up --build

docker-build:  ## Build Docker image only
	docker build -t rag-chatbot .

demo:  ## Run each pipeline step in sequence
	@echo "=== Step 1: Loading Documents ==="
	python -m src.document_loader
	@echo "\n=== Step 2: Text Splitting ==="
	python -m src.text_splitter
	@echo "\n=== Step 3: Embeddings ==="
	python -m src.embeddings
	@echo "\n=== Step 4: Vector Store ==="
	python -m src.vector_store
	@echo "\n=== Step 5: Retriever ==="
	python -m src.retriever
	@echo "\n=== Step 6: LLM Integration ==="
	python -m src.llm
	@echo "\n=== Advanced: Hybrid Search ==="
	python -m src.advanced.hybrid_search
	@echo "\n=== Advanced: Chunking Strategies ==="
	python -m src.advanced.chunking_strategies
	@echo "\n✓ Pipeline demo complete!"
