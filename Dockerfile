# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Dockerfile — Healthcare RAG Chatbot
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# WHAT THIS DOES:
#   Packages the entire RAG pipeline into a Docker container that
#   can be deployed anywhere — AWS, GCP, Azure, or any server.
#
# WHY DOCKER? (Interview)
#   1. Reproducibility — same environment everywhere
#   2. Isolation — dependencies don't conflict with host system
#   3. Scalability — spin up multiple containers behind a load balancer
#   4. CI/CD — automated testing and deployment
#
# USAGE:
#   # Build the image
#   docker build -t rag-chatbot .
#
#   # Run the API server
#   docker run -p 8000:8000 -e OPENAI_API_KEY=your-key rag-chatbot
#
#   # Run the Streamlit UI
#   docker run -p 8501:8501 -e OPENAI_API_KEY=your-key rag-chatbot streamlit
#
#   # Run with local documents mounted
#   docker run -p 8000:8000 -v ./my_docs:/app/data/medical_docs rag-chatbot
#
# MULTI-STAGE BUILD:
#   Stage 1 (builder): Install all dependencies
#   Stage 2 (runtime): Copy only what's needed → smaller image
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# ── Stage 1: Builder ──────────────────────────────────────────────────
FROM python:3.11-slim as builder

WORKDIR /build

# Install system dependencies needed for building Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ── Stage 2: Runtime ──────────────────────────────────────────────────
FROM python:3.11-slim as runtime

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application code
COPY src/ ./src/
COPY data/ ./data/
COPY tests/ ./tests/

# Create non-root user (security best practice)
RUN useradd --create-home appuser && \
    chown -R appuser:appuser /app
USER appuser

# Environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000

# Health check — Kubernetes/ECS will use this to monitor the container
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:${PORT}/health')" || exit 1

# Expose ports
EXPOSE 8000 8501

# Entrypoint script — supports both API and Streamlit modes
COPY docker-entrypoint.sh /app/
USER root
RUN chmod +x /app/docker-entrypoint.sh
USER appuser

ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["api"]
