"""
Advanced Chunking Strategies — Beyond basic text splitting.

Chunking is often the MOST impactful optimization in a RAG pipeline.
This module implements several advanced approaches that interviewers
love asking about.

STRATEGIES:
    1. Semantic Chunking — split based on meaning shifts, not character count
    2. Sentence Window — retrieve a sentence but expand to surrounding context
    3. Parent-Child — retrieve small chunks but pass parent context to LLM
    4. Metadata-Enriched — add summaries and keywords to each chunk

INTERVIEW QUESTION:
    "Your RAG system gives partial answers because the relevant info is
     split across two chunks. How do you fix it?"
    → Use sentence window or parent-child chunking, increase overlap,
      or use larger chunks with multi-query retrieval.
"""

from src.document_loader import Document
from src.text_splitter import RecursiveTextSplitter


class SentenceWindowChunker:
    """
    Sentence Window Chunking — Retrieve a sentence, return surrounding context.
    
    THE PROBLEM:
        Small chunks (good for precise retrieval) lose context.
        Large chunks (good for context) reduce retrieval precision.
    
    THE SOLUTION:
        1. Index individual SENTENCES (very precise retrieval)
        2. When a sentence matches, return it + N surrounding sentences
        3. Best of both worlds: precise match + rich context
    
    EXAMPLE:
        Document: "Sentence 1. Sentence 2. Sentence 3. Sentence 4. Sentence 5."
        
        Index: Each sentence individually
        
        Query matches Sentence 3
        
        With window_size=1:
            Return: "Sentence 2. Sentence 3. Sentence 4."
            (1 sentence before + match + 1 sentence after)
    
    INTERVIEW INSIGHT:
        LlamaIndex uses this pattern extensively. It's one of the most
        effective ways to improve RAG quality without changing models.
    """
    
    def __init__(self, window_size: int = 2):
        """
        Args:
            window_size: Number of sentences to include before/after the match
        """
        self.window_size = window_size
    
    def chunk_document(self, document: Document) -> list[Document]:
        """
        Split document into sentence-level chunks with window metadata.
        
        Each chunk stores:
            - page_content: The individual sentence (for precise embedding)
            - metadata.window: The surrounding sentences (for LLM context)
            - metadata.sentence_index: Position in the original document
        """
        sentences = self._split_into_sentences(document.page_content)
        chunks = []
        
        for i, sentence in enumerate(sentences):
            if len(sentence.strip()) < 20:  # Skip very short sentences
                continue
            
            # Build the window (surrounding context)
            start = max(0, i - self.window_size)
            end = min(len(sentences), i + self.window_size + 1)
            window = " ".join(sentences[start:end])
            
            chunk = Document(
                page_content=sentence.strip(),  # Index THIS for retrieval
                metadata={
                    **document.metadata,
                    "window": window,           # Expand to THIS for the LLM
                    "sentence_index": i,
                    "total_sentences": len(sentences),
                    "window_start": start,
                    "window_end": end,
                    "chunk_id": f"{document.metadata.get('source', 'unknown')}_sent_{i}",
                },
            )
            chunks.append(chunk)
        
        return chunks
    
    @staticmethod
    def _split_into_sentences(text: str) -> list[str]:
        """Split text into sentences (simple approach)."""
        import re
        # Split on sentence-ending punctuation followed by space
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    @staticmethod
    def expand_to_window(documents: list[Document]) -> list[Document]:
        """
        Replace each chunk's content with its window for LLM context.
        
        Call this AFTER retrieval but BEFORE passing to the LLM:
            retrieved = retriever.search(query)
            expanded = SentenceWindowChunker.expand_to_window(retrieved)
            context = format_context(expanded)
        """
        expanded = []
        for doc in documents:
            window_text = doc.metadata.get("window", doc.page_content)
            expanded.append(Document(
                page_content=window_text,
                metadata=doc.metadata,
            ))
        return expanded


class ParentChildChunker:
    """
    Parent-Child Chunking — Small chunks for retrieval, large chunks for context.
    
    THE PATTERN:
        ┌─────────────────────────────────────────┐
        │          PARENT CHUNK (1500 chars)       │ ← Sent to LLM
        │  ┌─────────┐ ┌─────────┐ ┌─────────┐   │
        │  │ Child 1  │ │ Child 2  │ │ Child 3  │  │ ← Used for retrieval
        │  │ 500 chars│ │ 500 chars│ │ 500 chars│  │
        │  └─────────┘ └─────────┘ └─────────┘   │
        └─────────────────────────────────────────┘
    
    HOW IT WORKS:
        1. Split document into large PARENT chunks (1500 chars)
        2. Split each parent into small CHILD chunks (500 chars)
        3. Index the CHILD chunks (precise retrieval)
        4. When a child matches, retrieve the PARENT chunk (rich context)
    
    WHY:
        - Child chunks are small → precise embedding, accurate retrieval
        - Parent chunks are large → complete context for the LLM
        - You get both precision AND completeness
    
    INTERVIEW INSIGHT:
        This is used by LlamaIndex's AutoMergingRetriever and LangChain's
        ParentDocumentRetriever. It's a production-proven pattern.
    """
    
    def __init__(self, parent_chunk_size: int = 1500, child_chunk_size: int = 500):
        self.parent_splitter = RecursiveTextSplitter(
            chunk_size=parent_chunk_size,
            chunk_overlap=100,
        )
        self.child_splitter = RecursiveTextSplitter(
            chunk_size=child_chunk_size,
            chunk_overlap=50,
        )
    
    def chunk_documents(
        self, documents: list[Document]
    ) -> tuple[list[Document], dict[str, Document]]:
        """
        Create parent-child chunk hierarchy.
        
        Returns:
            child_chunks: Small chunks for indexing/retrieval
            parent_map: Mapping from child_id → parent Document
        """
        all_children: list[Document] = []
        parent_map: dict[str, Document] = {}
        
        for doc in documents:
            # Create parent chunks
            parents = self.parent_splitter.split_documents([doc])
            
            for p_idx, parent in enumerate(parents):
                parent_id = f"{doc.metadata.get('source', 'unknown')}_parent_{p_idx}"
                parent.metadata["parent_id"] = parent_id
                
                # Create child chunks from this parent
                children = self.child_splitter.split_documents([parent])
                
                for c_idx, child in enumerate(children):
                    child_id = f"{parent_id}_child_{c_idx}"
                    child.metadata["child_id"] = child_id
                    child.metadata["parent_id"] = parent_id
                    child.metadata["chunk_id"] = child_id
                    
                    all_children.append(child)
                    parent_map[child_id] = parent
        
        return all_children, parent_map
    
    @staticmethod
    def expand_to_parents(
        child_results: list[Document],
        parent_map: dict[str, Document],
    ) -> list[Document]:
        """
        Replace child chunks with their parent chunks for LLM context.
        
        Deduplicates parents (multiple children may share one parent).
        """
        seen_parents: set = set()
        expanded: list[Document] = []
        
        for child in child_results:
            child_id = child.metadata.get("child_id", "")
            parent = parent_map.get(child_id)
            
            if parent:
                parent_id = parent.metadata.get("parent_id", "")
                if parent_id not in seen_parents:
                    seen_parents.add(parent_id)
                    # Carry over the child's relevance score
                    parent.metadata["relevance_score"] = child.metadata.get(
                        "relevance_score", 0
                    )
                    expanded.append(parent)
            else:
                expanded.append(child)
        
        return expanded


class MetadataEnrichedChunker:
    """
    Metadata-Enriched Chunking — Add summaries and keywords to each chunk.
    
    THE IDEA:
        Instead of embedding just the raw text, enrich each chunk with:
        1. A short summary
        2. Key topics/keywords
        3. Questions this chunk can answer
        
        Then embed the enriched text for better retrieval.
    
    WHY IT WORKS:
        Raw chunks often start mid-thought: "Additionally, patients should..."
        
        Enriched chunks include context: "This section discusses A1C targets
        for diabetic patients. Keywords: diabetes, A1C, blood sugar, management.
        Additionally, patients should..."
        
        The enriched embedding captures the topic better.
    
    IN PRODUCTION:
        Use an LLM to generate summaries and questions for each chunk.
        This is called "contextual retrieval" (Anthropic's approach).
    """
    
    @staticmethod
    def enrich_chunks(chunks: list[Document]) -> list[Document]:
        """
        Add keyword metadata to each chunk.
        
        In production, you'd use an LLM to generate:
        - chunk_summary: 1-2 sentence summary
        - chunk_questions: Questions this chunk can answer
        - chunk_keywords: Key terms
        
        Here we use simple keyword extraction as a demonstration.
        """
        import re
        from collections import Counter
        
        # Simple stop words
        stop_words = {
            'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
            'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
            'would', 'could', 'should', 'may', 'might', 'can', 'shall',
            'of', 'in', 'to', 'for', 'with', 'on', 'at', 'by', 'from',
            'as', 'into', 'through', 'during', 'before', 'after', 'and',
            'but', 'or', 'nor', 'not', 'so', 'yet', 'both', 'either',
            'that', 'this', 'these', 'those', 'it', 'its', 'such',
            'than', 'more', 'most', 'less', 'also', 'other', 'who',
            'which', 'their', 'them', 'they', 'about', 'between',
        }
        
        enriched = []
        for chunk in chunks:
            words = re.findall(r'\b[a-z]{3,}\b', chunk.page_content.lower())
            meaningful = [w for w in words if w not in stop_words]
            top_keywords = [word for word, _ in Counter(meaningful).most_common(5)]
            
            chunk.metadata["keywords"] = top_keywords
            chunk.metadata["keyword_string"] = ", ".join(top_keywords)
            enriched.append(chunk)
        
        return enriched


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    from src.document_loader import DocumentLoader
    
    print("=" * 60)
    print("Advanced Chunking Strategies Demo")
    print("=" * 60)
    
    docs = DocumentLoader().load()
    
    # ── Sentence Window ────────────────────────────────────────────
    print(f"\n{'─' * 60}")
    print("Sentence Window Chunking (window_size=2):")
    sw = SentenceWindowChunker(window_size=2)
    sw_chunks = sw.chunk_document(docs[0])
    print(f"  Created {len(sw_chunks)} sentence chunks")
    if sw_chunks:
        sample = sw_chunks[2]
        print(f"  Sentence: {sample.page_content[:80]}...")
        print(f"  Window: {sample.metadata['window'][:120]}...")
    
    # ── Parent-Child ───────────────────────────────────────────────
    print(f"\n{'─' * 60}")
    print("Parent-Child Chunking:")
    pc = ParentChildChunker(parent_chunk_size=1500, child_chunk_size=500)
    children, parent_map = pc.chunk_documents(docs)
    print(f"  Created {len(children)} child chunks")
    print(f"  Linked to {len(set(c.metadata.get('parent_id') for c in children))} parent chunks")
    
    # ── Metadata Enrichment ────────────────────────────────────────
    print(f"\n{'─' * 60}")
    print("Metadata-Enriched Chunking:")
    basic_splitter = RecursiveTextSplitter()
    basic_chunks = basic_splitter.split_documents(docs)
    enriched = MetadataEnrichedChunker.enrich_chunks(basic_chunks)
    for chunk in enriched[:3]:
        print(f"  Keywords: {chunk.metadata.get('keyword_string', 'N/A')}")
        print(f"  Source: {chunk.metadata.get('source', 'N/A')}")
        print()
