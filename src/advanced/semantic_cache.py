"""
Semantic Cache — Cache responses for semantically similar queries.

WHAT THIS DOES:
    If a user asks "What are A1C targets for diabetes?" and we've already
    answered "recommended A1C levels for diabetic patients", we return
    the cached response instead of running the full pipeline again.

WHY THIS MATTERS (Interview):
    1. COST: Each LLM call costs money. Caching avoids redundant calls.
    2. LATENCY: Cached responses are returned in <10ms vs. ~2s for full pipeline.
    3. CONSISTENCY: Same question always gets the same answer.
    
    "How would you reduce costs in a production RAG system?"
    → Semantic caching is the #1 answer. It can reduce LLM API calls by 30-60%.

CONCEPTS COVERED:
    - Semantic similarity for cache lookup (not exact match)
    - TTL (Time To Live) for cache expiration
    - Cache invalidation strategies
    - In-memory vs. distributed cache (Redis)

HOW IT WORKS:
    1. User asks a question
    2. Embed the question
    3. Compare to all cached question embeddings
    4. If similarity > threshold (e.g., 0.95): return cached response
    5. If no match: run full pipeline, cache the result

TRADEOFF:
    High threshold (0.98): Very few cache hits, but never wrong
    Low threshold (0.85): Many cache hits, but might return wrong cached answer
    Sweet spot: 0.92-0.95
"""

import time
from typing import Optional

from src.embeddings import EmbeddingModel


class SemanticCache:
    """
    Cache RAG responses and serve them for semantically similar queries.
    
    Usage:
        cache = SemanticCache(similarity_threshold=0.95)
        
        # Check cache before running pipeline
        cached = cache.get("What are A1C targets?")
        if cached:
            return cached  # Cache hit — instant response!
        
        # Cache miss — run pipeline and store result
        result = pipeline.query("What are A1C targets?")
        cache.put("What are A1C targets?", result)
    """
    
    def __init__(
        self,
        similarity_threshold: float = 0.95,
        ttl_seconds: int = 3600,  # 1 hour default
        max_entries: int = 1000,
        embedding_model: Optional[EmbeddingModel] = None,
    ):
        """
        Args:
            similarity_threshold: Min similarity to consider a cache hit (0-1).
                0.95 = very strict (nearly identical questions)
                0.90 = moderate (similar questions)
                0.85 = loose (somewhat related questions)
            ttl_seconds: Time-to-live for cache entries.
                Entries older than this are automatically expired.
            max_entries: Maximum cache size. Oldest entries evicted first.
            embedding_model: Model for embedding queries.
        """
        self.threshold = similarity_threshold
        self.ttl = ttl_seconds
        self.max_entries = max_entries
        self.embedding_model = embedding_model or EmbeddingModel()
        
        # Cache storage: list of (query_embedding, query_text, response, timestamp)
        self.entries: list[dict] = []
        
        # Statistics
        self.hits = 0
        self.misses = 0
    
    def get(self, query: str) -> Optional[dict]:
        """
        Look up a cached response for a semantically similar query.
        
        Args:
            query: The user's question
        
        Returns:
            Cached response dict if found, None if cache miss
        """
        # Remove expired entries first
        self._evict_expired()
        
        if not self.entries:
            self.misses += 1
            return None
        
        # Embed the query
        query_embedding = self.embedding_model.embed_query(query)
        
        # Find the most similar cached query
        best_similarity = 0.0
        best_entry = None
        
        for entry in self.entries:
            similarity = EmbeddingModel.cosine_similarity(
                query_embedding, entry["embedding"]
            )
            if similarity > best_similarity:
                best_similarity = similarity
                best_entry = entry
        
        # Check if similarity exceeds threshold
        if best_similarity >= self.threshold and best_entry:
            self.hits += 1
            # Update access time (LRU-like behavior)
            best_entry["last_accessed"] = time.time()
            return {
                **best_entry["response"],
                "cache_hit": True,
                "cache_similarity": round(best_similarity, 4),
                "cached_query": best_entry["query"],
            }
        
        self.misses += 1
        return None
    
    def put(self, query: str, response: dict) -> None:
        """
        Store a query-response pair in the cache.
        
        Args:
            query: The original query
            response: The full response dict from the RAG chain
        """
        # Evict if at capacity
        while len(self.entries) >= self.max_entries:
            # Remove oldest entry (FIFO eviction)
            self.entries.pop(0)
        
        query_embedding = self.embedding_model.embed_query(query)
        
        self.entries.append({
            "query": query,
            "embedding": query_embedding,
            "response": response,
            "created_at": time.time(),
            "last_accessed": time.time(),
        })
    
    def _evict_expired(self) -> int:
        """Remove entries older than TTL. Returns count removed."""
        now = time.time()
        before = len(self.entries)
        self.entries = [
            e for e in self.entries
            if (now - e["created_at"]) < self.ttl
        ]
        return before - len(self.entries)
    
    def invalidate(self, query: Optional[str] = None) -> int:
        """
        Invalidate cache entries.
        
        CONCEPT — Cache Invalidation:
            "There are only two hard things in computer science:
             cache invalidation and naming things." — Phil Karlton
        
        When to invalidate:
            1. Knowledge base is updated → invalidate all
            2. Specific document changes → invalidate related queries
            3. LLM model changes → invalidate all
            4. User reports wrong answer → invalidate that query
        
        Args:
            query: If provided, invalidate entries similar to this query.
                  If None, clear the entire cache.
        
        Returns:
            Number of entries removed
        """
        if query is None:
            count = len(self.entries)
            self.entries = []
            return count
        
        # Invalidate entries similar to the given query
        query_embedding = self.embedding_model.embed_query(query)
        before = len(self.entries)
        
        self.entries = [
            e for e in self.entries
            if EmbeddingModel.cosine_similarity(
                query_embedding, e["embedding"]
            ) < self.threshold
        ]
        
        return before - len(self.entries)
    
    def get_stats(self) -> dict:
        """Get cache performance statistics."""
        total = self.hits + self.misses
        return {
            "total_lookups": total,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / max(total, 1), 4),
            "entries": len(self.entries),
            "max_entries": self.max_entries,
            "ttl_seconds": self.ttl,
            "threshold": self.threshold,
        }
    
    def __len__(self) -> int:
        return len(self.entries)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Demo
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    print("=" * 60)
    print("Semantic Cache Demo")
    print("=" * 60)
    
    cache = SemanticCache(similarity_threshold=0.90)
    
    # Simulate caching a response
    cache.put(
        "What are A1C targets for diabetes?",
        {"answer": "The ADA recommends less than 7%...", "sources": ["diabetes.txt"]}
    )
    
    # Try similar queries
    test_queries = [
        "What are A1C targets for diabetes?",     # Exact match
        "recommended A1C levels for diabetics",    # Semantic match
        "How to treat hypertension?",              # Different topic
    ]
    
    for query in test_queries:
        result = cache.get(query)
        if result:
            sim = result.get("cache_similarity", "N/A")
            print(f"\n  ✓ CACHE HIT: '{query}'")
            print(f"    Similarity: {sim}")
            print(f"    Cached query: '{result.get('cached_query', 'N/A')}'")
        else:
            print(f"\n  ✗ CACHE MISS: '{query}'")
    
    print(f"\nCache stats: {cache.get_stats()}")
