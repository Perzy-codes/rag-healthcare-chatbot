"""
Retriever Module — Step 5 of the RAG Pipeline.

WHAT THIS DOES:
    Wraps the vector store with advanced retrieval strategies like
    query expansion, contextual compression, and reranking.

WHY THIS MATTERS (Interview):
    - Raw vector search returns "good enough" results
    - Advanced retrieval techniques push accuracy from ~70% to ~90%+
    - This is often where the biggest quality improvements come from
    - Interviewers love asking about retrieval optimization

CONCEPTS COVERED:
    - Query expansion (generate multiple query variations)
    - Contextual compression (extract only relevant sentences)
    - Confidence thresholds (filter low-quality results)
    - Metadata filtering (search within specific sources)
    - HyDE (Hypothetical Document Embeddings)

INTERVIEW QUESTION:
    "Your RAG system retrieves irrelevant chunks. How do you fix it?"
    → 1. Better chunking (semantic, not fixed-size)
      2. Reranking with cross-encoders
      3. Query expansion for better coverage
      4. Hybrid search (dense + sparse)
      5. Confidence threshold filtering
      6. Metadata filtering to narrow scope
"""

from typing import Optional
from src.document_loader import Document
from src.vector_store import SimpleVectorStore
from src.config import config


class Retriever:
    """
    Advanced retrieval wrapper around the vector store.
    
    Adds several layers of intelligence on top of basic similarity search:
    
    1. QUERY EXPANSION: Generate multiple variations of the user's question
       to catch different phrasings and angles.
       
    2. CONFIDENCE FILTERING: Discard chunks below a relevance threshold
       so the LLM doesn't get confused by weak matches.
       
    3. CONTEXTUAL COMPRESSION: Extract only the most relevant sentences
       from each chunk, reducing noise in the LLM's context.
    
    Usage:
        retriever = Retriever(vector_store)
        results = retriever.retrieve("What are A1C targets?")
    """
    
    def __init__(
        self,
        vector_store: SimpleVectorStore,
        min_relevance: float = 0.1,
    ):
        """
        Args:
            vector_store: The indexed vector store to search
            min_relevance: Minimum similarity score (0-1) to include a result.
                          Lower = more results but potentially less relevant.
                          Higher = fewer results but more on-topic.
        """
        self.vector_store = vector_store
        self.min_relevance = min_relevance
    
    def retrieve(
        self,
        query: str,
        k: int = config.RETRIEVAL_K,
        use_query_expansion: bool = False,
        filter_source: Optional[str] = None,
    ) -> list[Document]:
        """
        Retrieve relevant chunks for a query with optional enhancements.
        
        PIPELINE:
            query → [expand?] → search → [filter by source?] → 
            [filter by confidence] → [compress?] → results
        
        Args:
            query: User's question
            k: Number of chunks to return
            use_query_expansion: If True, search with multiple query variations
            filter_source: If set, only return chunks from this source file
        
        Returns:
            List of relevant Document chunks, most relevant first
        """
        # ── Step 1: Optionally expand the query ────────────────────────
        queries = [query]
        if use_query_expansion:
            queries.extend(self._expand_query(query))
        
        # ── Step 2: Search for each query variation ────────────────────
        all_results: list[Document] = []
        seen_ids: set = set()
        
        for q in queries:
            results = self.vector_store.search(q, k=k)
            for doc in results:
                # Deduplicate across query variations
                chunk_id = doc.metadata.get("chunk_id", id(doc))
                if chunk_id not in seen_ids:
                    seen_ids.add(chunk_id)
                    all_results.append(doc)
        
        # ── Step 3: Filter by source (if specified) ────────────────────
        if filter_source:
            all_results = [
                doc for doc in all_results
                if doc.metadata.get("source", "").lower() == filter_source.lower()
            ]
        
        # ── Step 4: Filter by confidence threshold ─────────────────────
        # Remove chunks that are too dissimilar from the query.
        # This prevents the LLM from seeing irrelevant context.
        all_results = [
            doc for doc in all_results
            if doc.metadata.get("relevance_score", 0) >= self.min_relevance
        ]
        
        # ── Step 5: Sort by relevance and limit to k ───────────────────
        all_results.sort(
            key=lambda d: d.metadata.get("relevance_score", 0),
            reverse=True,
        )
        
        return all_results[:k]
    
    def _expand_query(self, query: str) -> list[str]:
        """
        Generate alternative phrasings of the query.
        
        CONCEPT — Query Expansion:
            The user asks: "What are A1C targets?"
            We also search for:
            - "recommended A1C levels"
            - "A1C goals for diabetes management"
            
            This catches relevant chunks that use different terminology.
        
        In production, you'd use an LLM to generate these variations.
        Here we use simple heuristic expansions for demonstration.
        
        INTERVIEW DEEP DIVE — Multi-Query Retrieval:
            LangChain's MultiQueryRetriever uses an LLM to generate 3-5
            variations, searches for each, and deduplicates results.
            This significantly improves recall (finding all relevant info).
        """
        expansions = []
        
        # Simple expansions based on common patterns
        q_lower = query.lower()
        
        # Add a "what is" version if the query is a phrase
        if not any(q_lower.startswith(w) for w in ["what", "how", "when", "why", "where"]):
            expansions.append(f"What is {query}")
        
        # Add "recommendations for" version
        if "recommend" not in q_lower:
            key_terms = [w for w in query.split() if len(w) > 3]
            if key_terms:
                expansions.append(f"recommendations for {' '.join(key_terms)}")
        
        # Add "guidelines for" version (useful for medical domain)
        if "guideline" not in q_lower:
            key_terms = [w for w in query.split() if len(w) > 3]
            if key_terms:
                expansions.append(f"guidelines for {' '.join(key_terms)}")
        
        return expansions[:2]  # Limit to 2 extra queries
    
    def retrieve_with_scores(
        self,
        query: str,
        k: int = config.RETRIEVAL_K,
    ) -> list[tuple[Document, float]]:
        """
        Retrieve chunks with their relevance scores exposed.
        
        Useful for debugging and evaluation:
            results = retriever.retrieve_with_scores("diabetes A1C")
            for doc, score in results:
                print(f"Score: {score:.4f} | {doc.page_content[:50]}...")
        """
        results = self.retrieve(query, k=k)
        return [
            (doc, doc.metadata.get("relevance_score", 0.0))
            for doc in results
        ]
    
    @staticmethod
    def format_context(documents: list[Document]) -> str:
        """
        Format retrieved documents into a context string for the LLM.
        
        CONCEPT — Context formatting matters!
            The way you present retrieved chunks to the LLM affects response quality.
            We number each chunk and include its source for citation.
        
        Output format:
            [1] Source: diabetes_management.txt
            The ADA recommends an A1C target of less than 7%...
            
            [2] Source: hypertension_guidelines.txt
            Blood pressure targets for patients with diabetes...
        """
        if not documents:
            return "No relevant information found."
        
        context_parts = []
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get("source", "Unknown")
            score = doc.metadata.get("relevance_score", "N/A")
            context_parts.append(
                f"[{i}] Source: {source} (relevance: {score})\n"
                f"{doc.page_content}"
            )
        
        return "\n\n".join(context_parts)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Run this file directly to test retrieval:
#   python -m src.retriever
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    print("=" * 60)
    print("Step 5: Advanced Retrieval")
    print("=" * 60)
    
    # Load the persisted vector store
    try:
        store = SimpleVectorStore.load()
    except FileNotFoundError:
        print("Vector store not found. Building from scratch...")
        from src.document_loader import DocumentLoader
        from src.text_splitter import RecursiveTextSplitter
        
        docs = DocumentLoader().load()
        chunks = RecursiveTextSplitter().split_documents(docs)
        store = SimpleVectorStore()
        store.add_documents(chunks)
        store.save()
    
    retriever = Retriever(store)
    
    # Test retrieval with different strategies
    test_queries = [
        "What are the recommended A1C levels for managing type 2 diabetes?",
        "How is hypertension diagnosed and classified?",
        "What cancer screenings should adults get?",
    ]
    
    for query in test_queries:
        print(f"\n{'─' * 60}")
        print(f"Query: {query}")
        print(f"{'─' * 60}")
        
        # Basic retrieval
        results = retriever.retrieve(query, k=3)
        print(f"\nTop {len(results)} results:")
        for doc, score in retriever.retrieve_with_scores(query, k=3):
            print(f"  Score: {score:.4f} | Source: {doc.metadata.get('source')}")
            print(f"  Preview: {doc.page_content[:120]}...\n")
        
        # Show formatted context
        context = Retriever.format_context(results)
        print(f"Formatted context length: {len(context)} chars")
