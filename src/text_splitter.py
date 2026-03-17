"""
Text Splitting Module — Step 2 of the RAG Pipeline.

WHAT THIS DOES:
    Takes full documents and splits them into smaller, overlapping chunks
    that are suitable for embedding and retrieval.

WHY THIS MATTERS (Interview):
    - Embedding models have input limits (typically 256-512 tokens)
    - Smaller chunks → more precise retrieval (find exact relevant passage)
    - Overlap prevents information loss at chunk boundaries
    - The chunking strategy DIRECTLY impacts retrieval quality

CONCEPTS COVERED:
    - Recursive character text splitting
    - Chunk size vs. overlap tradeoffs
    - Semantic separators (paragraphs > sentences > words)
    - Metadata propagation from parent documents to child chunks

INTERVIEW QUESTION:
    "Why not just split every N characters?"
    → Fixed splits cut through sentences and paragraphs, breaking context.
      Recursive splitting tries natural boundaries first (paragraph breaks,
      then sentence breaks, then word breaks), preserving meaning.
"""

from typing import Optional
from src.document_loader import Document
from src.config import config


class RecursiveTextSplitter:
    """
    Splits text into chunks using a hierarchy of separators.
    
    HOW IT WORKS (step by step):
    
    1. Try to split on double newlines (paragraph breaks)
    2. If any resulting piece is still too large, split on single newlines
    3. If still too large, split on sentences (periods)
    4. If still too large, split on spaces (words)
    5. Last resort: split on individual characters
    
    This preserves the most semantic meaning possible at each level.
    
    VISUAL EXAMPLE:
    
    Document (3000 chars):
    ┌──────────────────────────────────────────┐
    │ Paragraph 1 (800 chars)                  │
    │                                          │
    │ Paragraph 2 (600 chars)                  │
    │                                          │
    │ Paragraph 3 (900 chars)                  │
    │                                          │
    │ Paragraph 4 (700 chars)                  │
    └──────────────────────────────────────────┘
    
    With chunk_size=1000, chunk_overlap=200:
    
    Chunk 1: [Paragraph 1 + start of Paragraph 2] (~1000 chars)
    Chunk 2: [end of P1 + Paragraph 2 + start of P3] (~1000 chars, overlaps with chunk 1)
    Chunk 3: [end of P2 + Paragraph 3] (~1000 chars, overlaps with chunk 2)
    Chunk 4: [end of P3 + Paragraph 4] (~900 chars, overlaps with chunk 3)
    
    Usage:
        splitter = RecursiveTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(documents)
    """
    
    def __init__(
        self,
        chunk_size: int = config.CHUNK_SIZE,
        chunk_overlap: int = config.CHUNK_OVERLAP,
        separators: Optional[list[str]] = None,
    ):
        """
        Args:
            chunk_size: Maximum characters per chunk
            chunk_overlap: Number of overlapping characters between adjacent chunks
            separators: Hierarchy of split points, from most preferred to least.
                       Default: [paragraph, newline, sentence, space, character]
        """
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be < chunk_size ({chunk_size}). "
                f"Overlap should be 10-20% of chunk_size."
            )
        
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # ── Separator hierarchy ────────────────────────────────────────
        # We try the first separator. If resulting pieces are small enough,
        # great! If not, we recurse with the next separator.
        #
        # WHY THIS ORDER:
        #   "\n\n" = paragraph breaks (strongest semantic boundary)
        #   "\n"   = line breaks (good boundary)
        #   ". "   = sentence ends (preserves sentence integrity)
        #   " "    = word breaks (last meaningful split)
        #   ""     = character-level (emergency fallback)
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]
    
    def split_text(self, text: str) -> list[str]:
        """
        Split a single text string into chunks.
        
        This is the CORE ALGORITHM of the splitter.
        
        ALGORITHM:
            1. Find the best separator that exists in the text
            2. Split the text on that separator
            3. Merge adjacent pieces until they approach chunk_size
            4. If any merged piece is still too large, recursively split
               it using the NEXT separator in the hierarchy
        
        Returns:
            List of text chunks, each approximately chunk_size characters
        """
        final_chunks: list[str] = []
        
        # ── Step 1: Find the best separator ────────────────────────────
        separator = self.separators[-1]  # Default to character-level
        for sep in self.separators:
            if sep == "" or sep in text:
                separator = sep
                break
        
        # ── Step 2: Split on that separator ────────────────────────────
        if separator:
            pieces = text.split(separator)
        else:
            pieces = list(text)  # Character-by-character
        
        # ── Step 3: Merge pieces into chunks ───────────────────────────
        # Greedily combine adjacent pieces until adding the next piece
        # would exceed chunk_size. Then start a new chunk.
        current_chunks: list[str] = []
        current_length = 0
        
        for piece in pieces:
            piece_length = len(piece) + (len(separator) if current_chunks else 0)
            
            if current_length + piece_length > self.chunk_size and current_chunks:
                # Current buffer is full → save it
                merged = separator.join(current_chunks).strip()
                if merged:
                    final_chunks.append(merged)
                
                # ── Overlap: keep some trailing pieces ─────────────────
                # This is how we create overlap between adjacent chunks.
                # We remove pieces from the front until we're under the
                # overlap budget.
                while current_length > self.chunk_overlap and current_chunks:
                    removed = current_chunks.pop(0)
                    current_length -= len(removed) + len(separator)
            
            current_chunks.append(piece)
            current_length += piece_length
        
        # Don't forget the last chunk!
        if current_chunks:
            merged = separator.join(current_chunks).strip()
            if merged:
                final_chunks.append(merged)
        
        # ── Step 4: Handle oversized chunks recursively ────────────────
        # If any chunk is STILL too large (e.g., a single paragraph that's
        # 3000 characters), recursively split it with the next separator.
        result = []
        remaining_separators = self.separators[self.separators.index(separator) + 1:]
        
        for chunk in final_chunks:
            if len(chunk) > self.chunk_size and remaining_separators:
                sub_splitter = RecursiveTextSplitter(
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                    separators=remaining_separators,
                )
                result.extend(sub_splitter.split_text(chunk))
            else:
                result.append(chunk)
        
        return result
    
    def split_documents(self, documents: list[Document]) -> list[Document]:
        """
        Split a list of Documents into smaller Document chunks.
        
        KEY CONCEPT: Each chunk inherits its parent's metadata AND gets
        additional chunk-specific metadata (chunk_id, chunk_index).
        This is how we trace a chunk back to its source for citations.
        
        Args:
            documents: List of full documents to split
        
        Returns:
            List of smaller Document chunks with metadata
        """
        all_chunks: list[Document] = []
        
        for doc in documents:
            text_chunks = self.split_text(doc.page_content)
            
            for i, chunk_text in enumerate(text_chunks):
                # ── Propagate parent metadata + add chunk info ─────────
                chunk_metadata = {
                    **doc.metadata,                    # Copy all parent metadata
                    "chunk_index": i,                  # Position in the sequence
                    "chunk_count": len(text_chunks),   # Total chunks from this doc
                    "chunk_size": len(chunk_text),     # Actual size of this chunk
                    "chunk_id": f"{doc.metadata.get('source', 'unknown')}_{i}",
                }
                
                all_chunks.append(Document(
                    page_content=chunk_text,
                    metadata=chunk_metadata,
                ))
        
        return all_chunks
    
    def get_chunk_stats(self, chunks: list[Document]) -> dict:
        """Compute statistics about the chunking results."""
        if not chunks:
            return {"count": 0}
        
        sizes = [len(c) for c in chunks]
        return {
            "total_chunks": len(chunks),
            "avg_chunk_size": sum(sizes) // len(sizes),
            "min_chunk_size": min(sizes),
            "max_chunk_size": max(sizes),
            "total_characters": sum(sizes),
            "chunks_per_source": {},
        }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Run this file directly to test text splitting:
#   python -m src.text_splitter
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    from src.document_loader import DocumentLoader
    
    print("=" * 60)
    print("Step 2: Text Splitting / Chunking")
    print("=" * 60)
    
    # Load documents first
    loader = DocumentLoader()
    documents = loader.load()
    
    if not documents:
        print("No documents found. Add .txt files to data/medical_docs/")
        exit(1)
    
    # Split into chunks
    splitter = RecursiveTextSplitter()
    chunks = splitter.split_documents(documents)
    
    stats = splitter.get_chunk_stats(chunks)
    print(f"\nChunking Results:")
    print(f"  Total chunks: {stats['total_chunks']}")
    print(f"  Avg chunk size: {stats['avg_chunk_size']} chars")
    print(f"  Min chunk size: {stats['min_chunk_size']} chars")
    print(f"  Max chunk size: {stats['max_chunk_size']} chars")
    
    print(f"\nSample chunks (first 3):")
    for i, chunk in enumerate(chunks[:3]):
        print(f"\n--- Chunk {i} (from {chunk.metadata.get('source')}) ---")
        print(f"  Size: {len(chunk)} chars")
        print(f"  Preview: {chunk.page_content[:150]}...")
