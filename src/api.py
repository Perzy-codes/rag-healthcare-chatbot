"""
FastAPI Service Module — Step 9 of the RAG Pipeline.

WHAT THIS DOES:
    Exposes the RAG pipeline as a REST API that any frontend or service
    can call over HTTP. Includes automatic documentation, validation,
    error handling, and CORS support.

WHY THIS MATTERS (Interview):
    - ML models are useless without an API to serve them
    - FastAPI is the standard for Python ML services (fast, async, typed)
    - Shows you can build production-grade services, not just notebooks
    - Swagger docs auto-generated = easy for frontend teams to integrate

CONCEPTS COVERED:
    - FastAPI application structure
    - Pydantic models for request/response validation
    - Async endpoints for concurrent requests
    - Error handling and HTTP status codes
    - CORS (Cross-Origin Resource Sharing)
    - Health checks for monitoring
    - Automatic OpenAPI documentation

INTERVIEW QUESTION:
    "How would you deploy this RAG service in production?"
    → Docker container, behind a load balancer (Nginx/ALB), with
      health checks, logging, monitoring (Prometheus/Grafana),
      rate limiting, authentication, and auto-scaling.
"""

import time
from datetime import datetime
from typing import Optional

# ── Pydantic models for request/response ──────────────────────────────
# These define the SHAPE of data going in and out of the API.
# FastAPI uses these for automatic validation and documentation.
#
# CONCEPT — Why Pydantic?
#   - Automatic type validation (reject bad requests with clear errors)
#   - Auto-generated API docs
#   - Serialization/deserialization
#   - IDE autocomplete for request/response fields


class ChatRequest:
    """
    What the client sends to the /chat endpoint.
    
    Example JSON:
    {
        "question": "What are A1C targets?",
        "session_id": "user_123",
        "k": 5
    }
    """
    def __init__(self, question: str, session_id: str = "default", k: int = 5):
        self.question = question
        self.session_id = session_id
        self.k = k


class ChatResponse:
    """
    What the /chat endpoint returns.
    
    Example JSON:
    {
        "answer": "The ADA recommends an A1C target of less than 7%...",
        "sources": ["diabetes_management.txt"],
        "chunks_used": 5,
        "latency_seconds": 1.23,
        "model": "gpt-3.5-turbo",
        "session_id": "user_123"
    }
    """
    def __init__(self, answer, sources, chunks_used, latency_seconds, model, session_id):
        self.answer = answer
        self.sources = sources
        self.chunks_used = chunks_used
        self.latency_seconds = latency_seconds
        self.model = model
        self.session_id = session_id
    
    def to_dict(self):
        return vars(self)


def create_app():
    """
    Create and configure the FastAPI application.
    
    This is a FACTORY PATTERN — we create the app in a function so we can:
    1. Configure it differently for testing vs. production
    2. Delay heavy initialization (model loading) until needed
    3. Easily create multiple instances
    
    Returns:
        Configured FastAPI application
    """
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.middleware.cors import CORSMiddleware
        from pydantic import BaseModel, Field
    except ImportError:
        print("FastAPI not installed. Install with: pip install fastapi uvicorn")
        print("You can still use the RAG pipeline directly via src.rag_chain")
        return None
    
    # ── Pydantic models (FastAPI style) ────────────────────────────────
    class ChatRequestModel(BaseModel):
        question: str = Field(..., description="The health question to answer", min_length=1)
        session_id: str = Field(default="default", description="Session ID for conversation memory")
        k: int = Field(default=5, ge=1, le=20, description="Number of chunks to retrieve")
    
    class ChatResponseModel(BaseModel):
        answer: str
        sources: list[str]
        chunks_used: int
        latency_seconds: float
        model: str
        session_id: str
    
    class HealthResponse(BaseModel):
        status: str
        timestamp: str
        index_size: int
        uptime_seconds: float
    
    # ── Create app ─────────────────────────────────────────────────────
    app = FastAPI(
        title="Healthcare RAG Chatbot API",
        description=(
            "A production-ready RAG pipeline for healthcare advisory. "
            "Ask health questions and get source-cited answers."
        ),
        version="1.0.0",
    )
    
    # ── CORS middleware ─────────────────────────────────────────────────
    # CONCEPT — CORS:
    #   When a web frontend (e.g., React app at localhost:3000) calls
    #   this API (at localhost:8000), the browser blocks it by default.
    #   CORS middleware tells the browser "it's OK, allow this request."
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # In production, list specific origins
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # ── State ──────────────────────────────────────────────────────────
    app_state = {"chain": None, "start_time": time.time(), "sessions": {}}
    
    @app.on_event("startup")
    async def startup():
        """Initialize the RAG chain when the server starts."""
        from src.rag_chain import RAGChain
        
        print("Initializing RAG pipeline...")
        chain = RAGChain()
        
        if chain.vector_store is None:
            print("Building index...")
            chain.build_index()
        
        app_state["chain"] = chain
        print("✓ RAG pipeline ready!")
    
    # ── Endpoints ──────────────────────────────────────────────────────
    
    @app.get("/health", response_model=HealthResponse)
    async def health_check():
        """
        Health check endpoint.
        
        CONCEPT — Why health checks?
            Load balancers, Kubernetes, and monitoring systems call this
            endpoint periodically to verify the service is running.
            If it fails, traffic is routed to healthy instances.
        """
        chain = app_state["chain"]
        return HealthResponse(
            status="healthy" if chain else "initializing",
            timestamp=datetime.now().isoformat(),
            index_size=len(chain.vector_store) if chain and chain.vector_store else 0,
            uptime_seconds=round(time.time() - app_state["start_time"], 1),
        )
    
    @app.post("/chat", response_model=ChatResponseModel)
    async def chat(request: ChatRequestModel):
        """
        Main chat endpoint — ask a health question.
        
        FLOW:
            1. Validate request (Pydantic does this automatically)
            2. Retrieve relevant chunks
            3. Generate LLM response
            4. Return answer with sources and metadata
        
        PRODUCTION ENHANCEMENTS (not implemented, but good to mention):
            - Streaming responses (SSE) for real-time token delivery
            - Rate limiting per session/IP
            - Authentication (JWT tokens)
            - Request logging for analytics
            - Caching frequent questions
        """
        chain = app_state["chain"]
        
        if chain is None:
            raise HTTPException(
                status_code=503,
                detail="Service is still initializing. Please try again shortly.",
            )
        
        try:
            start_time = time.time()
            result = chain.query(request.question, k=request.k)
            latency = time.time() - start_time
            
            return ChatResponseModel(
                answer=result["answer"],
                sources=result["sources"],
                chunks_used=len(result.get("retrieved_chunks", [])),
                latency_seconds=round(latency, 3),
                model=result["model"],
                session_id=request.session_id,
            )
        
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Error processing query: {str(e)}",
            )
    
    @app.post("/index/rebuild")
    async def rebuild_index():
        """Rebuild the vector index from documents."""
        chain = app_state["chain"]
        if chain is None:
            raise HTTPException(status_code=503, detail="Service not ready")
        
        try:
            chain.build_index()
            return {
                "status": "success",
                "message": f"Index rebuilt with {len(chain.vector_store)} chunks",
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.get("/")
    async def root():
        """Root endpoint with API info."""
        return {
            "name": "Healthcare RAG Chatbot API",
            "version": "1.0.0",
            "docs": "/docs",
            "health": "/health",
        }
    
    return app


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Run this file to start the API server:
#   python -m src.api
# Then open http://localhost:8000/docs for the Swagger UI
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    app = create_app()
    
    if app is None:
        print("\nFastAPI not available. Using CLI mode instead...")
        from src.rag_chain import interactive_chat
        interactive_chat()
    else:
        import uvicorn
        print("\n" + "=" * 60)
        print("Starting Healthcare RAG API Server")
        print("=" * 60)
        print("Open http://localhost:8000/docs for interactive API docs")
        print("Press Ctrl+C to stop\n")
        
        uvicorn.run(app, host="0.0.0.0", port=8000)
