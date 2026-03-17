"""
Vector Store Module — Step 4 of the RAG Pipeline.

WHAT THIS DOES:
    Stores document embeddings in a searchable database and retrieves
    the most relevant chunks for a given query using similarity search.

WHY THIS MATTERS (Interview):
    - Regular databases do exact matching (WHERE name = 'John')
    - Vector databases do APPROXIMATE nearest neighbor search
    - This enables "fuzzy" semantic search — finding relevant content
      even when the exact words don't match
    - Vector DBs use specialized data structures (HNSW, IVF) that make
      searching millions of vectors fast (milliseconds, not minutes)

CONCEPTS COVERED:
    - Vector storage and indexing
    - Similarity search algorithms
    - Maximum Marginal Relevance (MMR)
    - Persistence (save/load from disk)
    - Metadata filtering

INTERVIEW QUESTION:
    "How does a vector database search so fast?"
    → It uses approximate nearest neighbor algorithms like HNSW
      (Hierarchical Navigable Small World). Instead of comparing the query
      to ALL vectors (brute force), it builds a graph structure that lets
      it navigate to the nearest neighbors in O(log n) time.
"""

import json
import os
import math
from pathlib import Path
from typing import Optional

from src.document_loader import Document
from src.embeddings import EmbeddingModel
from src.config import config


class SimpleVectorStore:
    """
    A simple in-memory vector store built from scratch.
    
    WHY BUILD FROM SCRATCH?
        1. Understanding: You'll truly understand what ChromaDB/FAISS do
        2. Interview: Showing you can implement the core concept is impressive
        3. No dependencies: Works without any vector DB library
    
    In production, replace this with ChromaDB, FAISS, Pinecone, etc.
    
    HOW IT WORKS:
        1. Store: Save each chunk's text, embedding, and metadata
        2. Search: Compare query embedding to all stored embeddings
        3. Return: Top-K most similar chunks
    
    DATA STRUCTURE:
        entries = [
            {
                "id": "diabetes_management.txt_0",
                "text": "The ADA recommends...",
                "embedding": [0.23, -0.15, ...],   # 384 floats
                "metadata": {"source": "diabetes_management.txt", ...}
            },
            ...
        ]
    
    Usage:
        store = SimpleVectorStore()
        store.add_documents(chunks)     # Index chunks
        results = store.search("What is A1C?", k=5)  # Search
        store.save("./chroma_db")       # Persist to disk
        store = SimpleVectorStore.load("./chroma_db")  # Reload
    """
    
    def __init__(self, embedding_model: Optional[EmbeddingModel] = None):
        self.embedding_model = embedding_model or EmbeddingModel()
        self.entries: list[dict] = []
    
    def add_documents(self, documents: list[Document]) -> None:
        """
        Embed and store a list of documents.
        
        PROCESS:
            1. Extract text from each document
            2. Batch-embed all texts (efficient!)
            3. Store text + embedding + metadata together
        
        INTERVIEW CONCEPT — Batch vs. Individual embedding:
            Embedding 100 texts one at a time: ~10 seconds
            Embedding 100 texts in one batch:  ~1 second
            Batching leverages parallelism in the neural network.
        """
        if not documents:
            print("No documents to add.")
            return
        
        print(f"Embedding {len(documents)} chunks...")
        texts = [doc.page_content for doc in documents]
        embeddings = self.embedding_model.embed_documents(texts)
        
        for doc, embedding in zip(documents, embeddings):
            entry = {
                "id": doc.metadata.get("chunk_id", f"doc_{len(self.entries)}"),
                "text": doc.page_content,
                "embedding": embedding,
                "metadata": doc.metadata,
            }
            self.entries.append(entry)
        
        print(f"  ✓ Stored {len(documents)} chunks ({len(self.entries)} total)")
    
    def search(
        self,
        query: str,
        k: int = config.RETRIEVAL_K,
        search_type: str = config.SEARCH_TYPE,
    ) -> list[Document]:
        """
        Find the k most relevant chunks for a query.
        
        ALGORITHM (Brute Force — for learning):
            1. Embed the query
            2. Compute cosine similarity with EVERY stored embedding
            3. Sort by similarity (highest first)
            4. Return top-k results
        
        In production vector DBs, step 2 is replaced by ANN algorithms
        (HNSW, IVF) that are orders of magnitude faster.
        
        Args:
            query: The user's question
            k: Number of results to return
            search_type: "similarity" (basic) or "mmr" (diversity-aware)
        
        Returns:
            List of Document objects, most relevant first
        """
        if not self.entries:
            print("⚠ Vector store is empty. Add documents first.")
            return []
        
        # Step 1: Embed the query using the SAME model used for documents
        # CRITICAL: Using a different model would produce incompatible vectors!
        query_embedding = self.embedding_model.embed_query(query)
        
        if search_type == "mmr":
            return self._mmr_search(query_embedding, k)
        else:
            return self._similarity_search(query_embedding, k)
    
    def _similarity_search(
        self,
        query_embedding: list[float],
        k: int,
    ) -> list[Document]:
        """
        Basic similarity search — return the k most similar chunks.
        
        PROS: Simple, returns most relevant results
        CONS: May return redundant/overlapping chunks
        """
        # Compute similarity for every entry
        scored = []
        for entry in self.entries:
            sim = EmbeddingModel.cosine_similarity(
                query_embedding, entry["embedding"]
            )
            scored.append((sim, entry))
        
        # Sort by similarity (highest first) and take top-k
        scored.sort(key=lambda x: x[0], reverse=True)
        
        results = []
        for score, entry in scored[:k]:
            doc = Document(
                page_content=entry["text"],
                metadata={**entry["metadata"], "relevance_score": round(score, 4)},
            )
            results.append(doc)
        
        return results
    
    def _mmr_search(
        self,
        query_embedding: list[float],
        k: int,
        fetch_k: int = config.RETRIEVAL_FETCH_K,
        lambda_mult: float = config.MMR_LAMBDA,
    ) -> list[Document]:
        """
        Maximum Marginal Relevance (MMR) search.
        
        WHY MMR? (Interview favorite!)
            Basic similarity search might return 5 chunks that all say
            the same thing (e.g., 5 paragraphs about A1C targets).
            
            MMR balances RELEVANCE with DIVERSITY:
            - Each selected chunk should be similar to the query
            - But also DIFFERENT from chunks already selected
        
        ALGORITHM:
            1. Get top fetch_k candidates by similarity (cast a wide net)
            2. Greedily select k chunks:
               a. Score = λ × relevance_to_query - (1-λ) × max_similarity_to_selected
               b. Pick the chunk with the highest MMR score
               c. Add it to selected set
               d. Repeat
        
        PARAMETERS:
            lambda_mult close to 1.0 → prioritize relevance (like basic search)
            lambda_mult close to 0.0 → prioritize diversity (spread topics)
            0.5 is a good default balance
        """
        # Step 1: Get top fetch_k candidates by raw similarity
        scored = []
        for i, entry in enumerate(self.entries):
            sim = EmbeddingModel.cosine_similarity(
                query_embedding, entry["embedding"]
            )
            scored.append((sim, i, entry))
        
        scored.sort(key=lambda x: x[0], reverse=True)
        candidates = scored[:fetch_k]
        
        if not candidates:
            return []
        
        # Step 2: Greedily select k using MMR criterion
        selected_indices: list[int] = []
        selected_embeddings: list[list[float]] = []
        
        for _ in range(min(k, len(candidates))):
            best_score = -float("inf")
            best_idx = -1
            
            for sim_to_query, entry_idx, entry in candidates:
                if entry_idx in selected_indices:
                    continue  # Already selected
                
                # Relevance component: how similar to the query
                relevance = sim_to_query
                
                # Diversity component: how different from already-selected chunks
                if selected_embeddings:
                    max_sim_to_selected = max(
                        EmbeddingModel.cosine_similarity(
                            entry["embedding"], sel_emb
                        )
                        for sel_emb in selected_embeddings
                    )
                else:
                    max_sim_to_selected = 0.0
                
                # MMR formula: balance relevance and diversity
                mmr_score = (
                    lambda_mult * relevance
                    - (1 - lambda_mult) * max_sim_to_selected
                )
                
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = entry_idx
            
            if best_idx >= 0:
                selected_indices.append(best_idx)
                selected_embeddings.append(self.entries[best_idx]["embedding"])
        
        # Build result Documents
        results = []
        for idx in selected_indices:
            entry = self.entries[idx]
            sim = EmbeddingModel.cosine_similarity(
                query_embedding, entry["embedding"]
            )
            doc = Document(
                page_content=entry["text"],
                metadata={**entry["metadata"], "relevance_score": round(sim, 4)},
            )
            results.append(doc)
        
        return results
    
    def save(self, directory: Optional[str] = None) -> None:
        """
        Persist the vector store to disk.
        
        CONCEPT — Why persist?
            Embedding documents is expensive (especially with large models).
            Saving the store means you only embed once, then load instantly.
        """
        dir_path = Path(directory or config.CHROMA_DIR)
        dir_path.mkdir(parents=True, exist_ok=True)
        
        save_path = dir_path / "vector_store.json"
        
        # Save entries (embeddings are lists of floats, JSON-serializable)
        with open(save_path, "w") as f:
            json.dump(self.entries, f)
        
        print(f"  ✓ Saved {len(self.entries)} entries to {save_path}")
    
    @classmethod
    def load(
        cls,
        directory: Optional[str] = None,
        embedding_model: Optional[EmbeddingModel] = None,
    ) -> "SimpleVectorStore":
        """Load a persisted vector store from disk."""
        dir_path = Path(directory or config.CHROMA_DIR)
        save_path = dir_path / "vector_store.json"
        
        if not save_path.exists():
            raise FileNotFoundError(
                f"No saved vector store at {save_path}. "
                f"Run indexing first: python -m src.vector_store"
            )
        
        store = cls(embedding_model=embedding_model)
        with open(save_path) as f:
            store.entries = json.load(f)
        
        print(f"  ✓ Loaded {len(store.entries)} entries from {save_path}")
        return store
    
    def __len__(self) -> int:
        return len(self.entries)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Run this file directly to build the vector store:
#   python -m src.vector_store
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    from src.document_loader import DocumentLoader
    from src.text_splitter import RecursiveTextSplitter
    
    print("=" * 60)
    print("Step 4: Vector Store — Build Index")
    print("=" * 60)
    
    # Load → Chunk → Embed → Store
    loader = DocumentLoader()
    documents = loader.load()
    
    splitter = RecursiveTextSplitter()
    chunks = splitter.split_documents(documents)
    
    store = SimpleVectorStore()
    store.add_documents(chunks)
    store.save()
    
    # Test search
    print("\n" + "=" * 60)
    print("Testing Search")
    print("=" * 60)
    
    test_queries = [
        "What are recommended A1C levels?",
        "How should hypertension be treated?",
        "When should I get screened for cancer?",
    ]
    
    for query in test_queries:
        print(f"\nQuery: '{query}'")
        results = store.search(query, k=3)
        for i, doc in enumerate(results):
            score = doc.metadata.get("relevance_score", "N/A")
            source = doc.metadata.get("source", "unknown")
            print(f"  [{i+1}] Score={score} | Source={source}")
            print(f"      {doc.page_content[:100]}...")
