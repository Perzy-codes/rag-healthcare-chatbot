"""
Embeddings Module — Step 3 of the RAG Pipeline.

WHAT THIS DOES:
    Converts text strings into numerical vectors (lists of floats) that
    capture semantic meaning. Similar texts produce similar vectors.

WHY THIS MATTERS (Interview):
    - Embeddings are the FOUNDATION of semantic search
    - Without embeddings, search is limited to keyword matching
    - "heart attack" and "myocardial infarction" have similar embeddings
      even though they share no words
    - This is what makes RAG "understand" questions instead of just matching keywords

CONCEPTS COVERED:
    - What embeddings are and how they encode meaning
    - Sentence-Transformers library
    - Cosine similarity for comparing vectors
    - Normalization and its importance
    - Batch processing for efficiency

INTERVIEW QUESTION:
    "Explain how embeddings capture semantic similarity."
    → Embedding models are trained on billions of text pairs. They learn to
      map semantically similar texts to nearby points in vector space.
      The model learns that "dog" is closer to "puppy" than to "car"
      by seeing millions of contexts where dog/puppy appear similarly.
"""

import math
from typing import Optional
from src.config import config


class EmbeddingModel:
    """
    Generates vector embeddings from text using Sentence-Transformers.
    
    HOW EMBEDDINGS WORK (simplified):
    
    1. Text is tokenized: "heart disease" → ["heart", "disease"]
    2. Tokens pass through a neural network (transformer)
    3. The network outputs a vector for each token
    4. Token vectors are pooled (averaged) into one document vector
    5. The vector is normalized to unit length
    
    The result: a fixed-size vector (e.g., 384 floats) that represents
    the MEANING of the text, regardless of its length.
    
    INTERVIEW DEEP DIVE — Why normalize?
        Normalization (making each vector length = 1.0) means that:
        - Cosine similarity becomes a simple dot product (faster!)
        - All vectors live on the surface of a unit sphere
        - Distance only depends on angle, not magnitude
    
    Usage:
        model = EmbeddingModel()
        vector = model.embed_query("What is diabetes?")
        vectors = model.embed_documents(["text1", "text2", "text3"])
    """
    
    def __init__(self, model_name: Optional[str] = None):
        """
        Initialize the embedding model.
        
        We use a LAZY LOADING pattern — the heavy model is only loaded
        when first needed, not at import time. This speeds up startup.
        """
        self.model_name = model_name or config.EMBEDDING_MODEL
        self._model = None  # Lazy-loaded
        
        # For fallback when sentence-transformers isn't installed
        self._use_simple = False
    
    @property
    def model(self):
        """Lazy-load the model on first use."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                print(f"Loading embedding model: {self.model_name}...")
                self._model = SentenceTransformer(self.model_name)
                print(f"  ✓ Model loaded (dim={self._model.get_sentence_embedding_dimension()})")
            except ImportError:
                if not self._use_simple:
                    print("⚠ sentence-transformers not installed.")
                    print("  Using simple TF-IDF fallback for demonstration.")
                    print("  Install with: pip install sentence-transformers")
                self._use_simple = True
        return self._model
    
    def embed_query(self, text: str) -> list[float]:
        """
        Embed a single query string.
        
        WHY SEPARATE from embed_documents?
        Some models use different strategies for queries vs. documents:
        - Documents: encode for storage (longer, more context)
        - Queries: encode for search (shorter, question-like)
        
        In practice, most open-source models treat them the same,
        but this separation follows best practices.
        """
        _ = self.model  # Trigger lazy load (may set _use_simple=True)
        
        if self._use_simple:
            return self._simple_embed(text)
        
        vector = self._model.encode(
            text,
            normalize_embeddings=True,  # L2 normalize for cosine similarity
            show_progress_bar=False,
        )
        return vector.tolist()
    
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """
        Embed multiple documents in a batch.
        
        INTERVIEW CONCEPT — Batching:
            Processing multiple texts at once is MUCH faster than one at a time
            because it utilizes GPU parallelism. Even on CPU, batching reduces
            Python overhead per item.
        
        Args:
            texts: List of text strings to embed
        
        Returns:
            List of embedding vectors (each is a list of floats)
        """
        if not texts:
            return []
        
        _ = self.model  # Trigger lazy load (may set _use_simple=True)
        
        if self._use_simple:
            return [self._simple_embed(t) for t in texts]
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True,
            batch_size=32,  # Process 32 texts at a time
        )
        return vectors.tolist()
    
    def _simple_embed(self, text: str) -> list[float]:
        """
        Simple hash-based embedding fallback (for demo without ML libraries).
        
        THIS IS NOT A REAL EMBEDDING MODEL. It's a placeholder that produces
        deterministic vectors so the pipeline works end-to-end without
        installing heavy ML dependencies.
        
        In production, ALWAYS use a real embedding model.
        """
        # Create a simple 384-dim vector using character hashing
        dim = config.EMBEDDING_DIMENSIONS
        vector = [0.0] * dim
        
        words = text.lower().split()
        for i, word in enumerate(words):
            for j, char in enumerate(word):
                idx = (ord(char) * (i + 1) + j) % dim
                vector[idx] += 1.0
        
        # Normalize to unit length
        magnitude = math.sqrt(sum(x * x for x in vector))
        if magnitude > 0:
            vector = [x / magnitude for x in vector]
        
        return vector
    
    @staticmethod
    def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
        """
        Compute cosine similarity between two vectors.
        
        MATH EXPLANATION:
            cosine_similarity = (A · B) / (|A| × |B|)
            
            Where:
            - A · B = sum of element-wise products (dot product)
            - |A|   = square root of sum of squared elements (magnitude)
        
            If vectors are already normalized (magnitude = 1), then:
            cosine_similarity = A · B  (just the dot product!)
        
        Returns:
            Float between -1 (opposite) and 1 (identical)
        
        Example:
            "diabetes treatment" vs "managing blood sugar" → ~0.85 (similar!)
            "diabetes treatment" vs "pizza recipe"         → ~0.12 (unrelated)
        """
        if len(vec_a) != len(vec_b):
            raise ValueError(f"Vector dimensions don't match: {len(vec_a)} vs {len(vec_b)}")
        
        dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
        magnitude_a = math.sqrt(sum(a * a for a in vec_a))
        magnitude_b = math.sqrt(sum(b * b for b in vec_b))
        
        if magnitude_a == 0 or magnitude_b == 0:
            return 0.0
        
        return dot_product / (magnitude_a * magnitude_b)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Run this file directly to test embeddings:
#   python -m src.embeddings
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    print("=" * 60)
    print("Step 3: Embedding Generation")
    print("=" * 60)
    
    model = EmbeddingModel()
    
    # ── Demo: Semantic similarity ──────────────────────────────────────
    test_pairs = [
        ("What are A1C targets for diabetes?", "recommended A1C levels for diabetic patients"),
        ("What are A1C targets for diabetes?", "How to bake chocolate cake"),
        ("heart attack symptoms", "myocardial infarction signs"),
        ("heart attack symptoms", "stock market trends"),
    ]
    
    print("\nSemantic Similarity Demo:")
    print("-" * 60)
    
    for text_a, text_b in test_pairs:
        vec_a = model.embed_query(text_a)
        vec_b = model.embed_query(text_b)
        similarity = EmbeddingModel.cosine_similarity(vec_a, vec_b)
        
        print(f"\n  '{text_a}'")
        print(f"  '{text_b}'")
        print(f"  Similarity: {similarity:.4f} {'✓ Similar' if similarity > 0.5 else '✗ Different'}")
    
    print(f"\n\nEmbedding dimensions: {len(model.embed_query('test'))}")
