"""
Logging & Monitoring Module — Production observability.

WHAT THIS DOES:
    Structured logging for every RAG pipeline event — queries, retrieval,
    generation, errors, and performance metrics. Essential for debugging
    and monitoring in production.

WHY THIS MATTERS (Interview):
    "How would you debug a RAG system in production?"
    → Structured logs! Every query generates a trace with:
      - What the user asked
      - Which chunks were retrieved (and their scores)
      - What prompt was sent to the LLM
      - What response came back
      - How long each step took
      - Whether the response was faithful to the context

CONCEPTS COVERED:
    - Structured logging (JSON format for log aggregation)
    - Request tracing (trace_id links all steps of a single query)
    - Performance monitoring (latency per step)
    - Error tracking with context
    - Log levels (DEBUG, INFO, WARNING, ERROR)

PRODUCTION TOOLS:
    - ELK Stack (Elasticsearch, Logstash, Kibana) for log aggregation
    - Prometheus + Grafana for metrics dashboards
    - LangSmith for LLM-specific tracing
    - Sentry for error tracking
"""

import json
import time
import uuid
import logging
from datetime import datetime
from typing import Optional, Any
from functools import wraps


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Structured Logger
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class RAGLogger:
    """
    Structured logger for the RAG pipeline.
    
    Every log entry is a JSON object with consistent fields:
    {
        "timestamp": "2024-03-15T10:30:00Z",
        "level": "INFO",
        "trace_id": "abc-123",     ← Links all steps of one query
        "component": "retriever",   ← Which pipeline step
        "event": "search_complete", ← What happened
        "data": { ... }             ← Event-specific details
    }
    
    WHY JSON LOGS?
        - Easily parsed by log aggregation tools (ELK, Datadog, CloudWatch)
        - Searchable and filterable
        - Can be piped to monitoring dashboards
        - Standardized format across all services
    
    Usage:
        logger = RAGLogger()
        
        trace_id = logger.start_trace("What are A1C targets?")
        logger.log_retrieval(trace_id, query, results, latency)
        logger.log_generation(trace_id, prompt, response, latency)
        logger.end_trace(trace_id)
    """
    
    def __init__(self, name: str = "rag_pipeline", log_file: Optional[str] = None):
        self.name = name
        self.log_file = log_file
        self.traces: dict[str, dict] = {}
        
        # Set up Python logger
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.DEBUG)
        
        # Console handler with JSON formatting
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter('%(message)s'))
        if not self.logger.handlers:
            self.logger.addHandler(handler)
        
        # File handler (optional)
        if log_file:
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(logging.Formatter('%(message)s'))
            self.logger.addHandler(file_handler)
    
    def _emit(self, level: str, component: str, event: str, 
              trace_id: Optional[str] = None, **data):
        """Emit a structured log entry."""
        entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": level,
            "component": component,
            "event": event,
        }
        if trace_id:
            entry["trace_id"] = trace_id
        if data:
            entry["data"] = data
        
        log_line = json.dumps(entry, default=str)
        
        level_map = {
            "DEBUG": self.logger.debug,
            "INFO": self.logger.info,
            "WARNING": self.logger.warning,
            "ERROR": self.logger.error,
        }
        level_map.get(level, self.logger.info)(log_line)
    
    # ── Trace Management ───────────────────────────────────────────
    
    def start_trace(self, query: str, session_id: str = "default") -> str:
        """
        Start a new trace for a query.
        
        CONCEPT — Distributed Tracing:
            A single user query triggers multiple operations (embed, search,
            generate). A trace_id links them all together so you can see
            the complete journey of a request.
        
        Returns:
            trace_id: Unique identifier for this trace
        """
        trace_id = str(uuid.uuid4())[:8]
        
        self.traces[trace_id] = {
            "start_time": time.time(),
            "query": query,
            "session_id": session_id,
            "steps": [],
        }
        
        self._emit("INFO", "pipeline", "trace_started",
                    trace_id=trace_id, query=query, session_id=session_id)
        
        return trace_id
    
    def end_trace(self, trace_id: str, success: bool = True):
        """End a trace and log the complete summary."""
        trace = self.traces.get(trace_id, {})
        total_latency = time.time() - trace.get("start_time", time.time())
        
        self._emit("INFO", "pipeline", "trace_completed",
                    trace_id=trace_id,
                    success=success,
                    total_latency_ms=round(total_latency * 1000),
                    steps=len(trace.get("steps", [])))
        
        # Clean up
        self.traces.pop(trace_id, None)
    
    # ── Component-Specific Logging ─────────────────────────────────
    
    def log_retrieval(self, trace_id: str, query: str,
                      num_results: int, top_score: float,
                      latency_ms: float, search_type: str = "mmr"):
        """Log a retrieval operation."""
        self._emit("INFO", "retriever", "search_complete",
                    trace_id=trace_id,
                    query=query[:100],
                    num_results=num_results,
                    top_score=round(top_score, 4),
                    latency_ms=round(latency_ms),
                    search_type=search_type)
        
        if trace_id in self.traces:
            self.traces[trace_id]["steps"].append({
                "component": "retriever",
                "latency_ms": round(latency_ms),
            })
    
    def log_generation(self, trace_id: str, model: str,
                       prompt_tokens: int, completion_tokens: int,
                       latency_ms: float):
        """Log an LLM generation operation."""
        self._emit("INFO", "llm", "generation_complete",
                    trace_id=trace_id,
                    model=model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                    latency_ms=round(latency_ms))
        
        if trace_id in self.traces:
            self.traces[trace_id]["steps"].append({
                "component": "llm",
                "latency_ms": round(latency_ms),
            })
    
    def log_error(self, trace_id: str, component: str,
                  error: Exception, context: Optional[dict] = None):
        """Log an error with full context."""
        self._emit("ERROR", component, "error_occurred",
                    trace_id=trace_id,
                    error_type=type(error).__name__,
                    error_message=str(error),
                    context=context or {})
    
    def log_cache_hit(self, trace_id: str, query: str):
        """Log a cache hit (response served from cache)."""
        self._emit("INFO", "cache", "cache_hit",
                    trace_id=trace_id, query=query[:100])
    
    def log_feedback(self, trace_id: str, rating: str, comment: str = ""):
        """Log user feedback (thumbs up/down)."""
        self._emit("INFO", "feedback", "user_feedback",
                    trace_id=trace_id, rating=rating, comment=comment)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Performance Metrics Collector
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class MetricsCollector:
    """
    Collects and computes performance metrics.
    
    METRICS TRACKED:
        - Query latency (p50, p95, p99)
        - Retrieval latency
        - Generation latency
        - Cache hit rate
        - Error rate
        - Queries per minute
    
    In production, these would be exported to Prometheus/Grafana.
    Here we keep them in memory for demonstration.
    
    INTERVIEW INSIGHT:
        "What metrics would you monitor for a RAG system?"
        → Latency (p50, p95, p99), throughput (QPS), error rate,
          cache hit rate, retrieval relevance distribution,
          faithfulness score (sampled), user satisfaction.
    """
    
    def __init__(self):
        self.latencies: list[float] = []
        self.retrieval_latencies: list[float] = []
        self.generation_latencies: list[float] = []
        self.errors: int = 0
        self.total_queries: int = 0
        self.cache_hits: int = 0
    
    def record_query(self, total_latency_ms: float,
                     retrieval_ms: float = 0, generation_ms: float = 0):
        """Record metrics for a completed query."""
        self.total_queries += 1
        self.latencies.append(total_latency_ms)
        if retrieval_ms:
            self.retrieval_latencies.append(retrieval_ms)
        if generation_ms:
            self.generation_latencies.append(generation_ms)
    
    def record_error(self):
        """Record an error."""
        self.errors += 1
        self.total_queries += 1
    
    def record_cache_hit(self):
        """Record a cache hit."""
        self.cache_hits += 1
        self.total_queries += 1
    
    def get_summary(self) -> dict:
        """
        Get a summary of all collected metrics.
        
        Returns percentile latencies, error rates, and throughput.
        """
        def percentile(data: list[float], p: float) -> float:
            if not data:
                return 0.0
            sorted_data = sorted(data)
            idx = int(len(sorted_data) * p / 100)
            return sorted_data[min(idx, len(sorted_data) - 1)]
        
        return {
            "total_queries": self.total_queries,
            "error_rate": self.errors / max(self.total_queries, 1),
            "cache_hit_rate": self.cache_hits / max(self.total_queries, 1),
            "latency_ms": {
                "p50": round(percentile(self.latencies, 50), 1),
                "p95": round(percentile(self.latencies, 95), 1),
                "p99": round(percentile(self.latencies, 99), 1),
                "avg": round(sum(self.latencies) / max(len(self.latencies), 1), 1),
            },
            "retrieval_latency_ms": {
                "avg": round(sum(self.retrieval_latencies) / max(len(self.retrieval_latencies), 1), 1),
            },
            "generation_latency_ms": {
                "avg": round(sum(self.generation_latencies) / max(len(self.generation_latencies), 1), 1),
            },
        }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Timer Decorator
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def timed(func):
    """
    Decorator that measures function execution time.
    
    Usage:
        @timed
        def my_function():
            ...
        
        result, latency_ms = my_function()  # Returns (result, time_in_ms)
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        latency_ms = (time.time() - start) * 1000
        return result, latency_ms
    return wrapper


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Demo
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    print("=" * 60)
    print("Logging & Monitoring Demo")
    print("=" * 60)
    
    logger = RAGLogger()
    metrics = MetricsCollector()
    
    # Simulate a query trace
    trace_id = logger.start_trace("What are A1C targets?", session_id="user_42")
    
    logger.log_retrieval(trace_id, "What are A1C targets?",
                         num_results=5, top_score=0.87,
                         latency_ms=120, search_type="mmr")
    
    logger.log_generation(trace_id, model="gpt-3.5-turbo",
                          prompt_tokens=800, completion_tokens=200,
                          latency_ms=1500)
    
    logger.end_trace(trace_id, success=True)
    
    # Record metrics
    metrics.record_query(total_latency_ms=1620, retrieval_ms=120, generation_ms=1500)
    metrics.record_query(total_latency_ms=1800, retrieval_ms=150, generation_ms=1650)
    metrics.record_query(total_latency_ms=900, retrieval_ms=100, generation_ms=800)
    metrics.record_cache_hit()
    
    print(f"\nMetrics Summary:")
    summary = metrics.get_summary()
    print(json.dumps(summary, indent=2))
