"""
Document Loading Module — Step 1 of the RAG Pipeline.

WHAT THIS DOES:
    Reads raw files (TXT, PDF, HTML, etc.) from disk and converts them into
    a standardized format (LangChain Document objects) for further processing.

WHY THIS MATTERS (Interview):
    - Real-world data comes in many formats (PDFs, Word docs, web pages, databases)
    - A good loader preserves METADATA (source file, page number, date) — this is
      critical for source citation later
    - This is the "garbage in, garbage out" step — poor loading = poor answers

CONCEPTS COVERED:
    - LangChain Document objects (text + metadata)
    - Directory loading with glob patterns
    - Metadata preservation for citations
    - Error handling for real-world files

INTERVIEW QUESTION:
    "How would you handle PDFs with tables and images?"
    → Use specialized loaders (PyPDF, Unstructured.io), OCR for images,
      table extraction libraries. Each format needs its own strategy.
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime

from src.config import config


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CONCEPT: What is a "Document" in LangChain?
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# A Document is simply:
#   - page_content: str   → the actual text
#   - metadata: dict      → info ABOUT the text (source, page, date, etc.)
#
# We define our own simple version here to avoid requiring langchain just
# for this data structure. When you use langchain, you'd use their Document.
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


@dataclass
class Document:
    """
    A piece of text with associated metadata.
    
    This is the fundamental data structure in any RAG pipeline.
    Every component passes Documents between each other.
    
    Attributes:
        page_content: The actual text content
        metadata: Dictionary of metadata (source, page number, etc.)
    
    Example:
        doc = Document(
            page_content="A1C target is less than 7%...",
            metadata={"source": "diabetes_guidelines.txt", "chunk_id": 3}
        )
    """
    page_content: str
    metadata: dict = field(default_factory=dict)
    
    def __repr__(self) -> str:
        preview = self.page_content[:80] + "..." if len(self.page_content) > 80 else self.page_content
        return f"Document(content='{preview}', metadata={self.metadata})"
    
    def __len__(self) -> int:
        return len(self.page_content)


class DocumentLoader:
    """
    Loads documents from a directory into Document objects.
    
    INTERVIEW DEEP DIVE — Why not just read files directly?
        1. Standardization: Every downstream component expects Document objects
        2. Metadata: We attach source info needed for citations later
        3. Abstraction: Swap in PDF/HTML loaders without changing downstream code
        4. Error handling: Gracefully handle encoding issues, missing files, etc.
    
    Usage:
        loader = DocumentLoader("./data/medical_docs")
        documents = loader.load()
        
        # With filtering
        documents = loader.load(glob_pattern="*.txt")
    """
    
    def __init__(self, docs_dir: Optional[str] = None):
        """
        Args:
            docs_dir: Path to directory containing documents.
                     Defaults to config.DOCS_DIR
        """
        self.docs_dir = Path(docs_dir or config.DOCS_DIR)
        
        if not self.docs_dir.exists():
            raise FileNotFoundError(
                f"Documents directory not found: {self.docs_dir}\n"
                f"Create it and add some .txt files to get started."
            )
    
    def load(self, glob_pattern: str = "**/*.txt") -> list[Document]:
        """
        Load all matching files from the documents directory.
        
        Args:
            glob_pattern: File pattern to match. 
                         "**/*.txt" = all .txt files in all subdirectories
                         "*.txt"    = only .txt files in the top directory
        
        Returns:
            List of Document objects with metadata
        
        CONCEPT — Glob patterns:
            *     = match any characters in a filename
            **    = match any number of directories
            *.txt = all text files in current directory
            **/*  = all files in all subdirectories
        """
        documents = []
        files = sorted(self.docs_dir.glob(glob_pattern))
        
        if not files:
            print(f"⚠ No files matching '{glob_pattern}' in {self.docs_dir}")
            return documents
        
        for file_path in files:
            try:
                doc = self._load_single_file(file_path)
                if doc:
                    documents.append(doc)
                    print(f"  ✓ Loaded: {file_path.name} ({len(doc)} chars)")
            except Exception as e:
                print(f"  ✗ Error loading {file_path.name}: {e}")
        
        print(f"\nLoaded {len(documents)} documents, "
              f"total {sum(len(d) for d in documents):,} characters")
        
        return documents
    
    def _load_single_file(self, file_path: Path) -> Optional[Document]:
        """
        Load a single file and create a Document with rich metadata.
        
        CONCEPT — Why metadata matters:
            When the chatbot says "According to ADA guidelines...",
            it needs to know which file that info came from.
            Metadata enables source citation!
        """
        # Try UTF-8 first, fall back to latin-1 for older files
        for encoding in ["utf-8", "latin-1", "cp1252"]:
            try:
                content = file_path.read_text(encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            print(f"  ✗ Could not decode {file_path.name} with any encoding")
            return None
        
        # Skip empty files
        content = content.strip()
        if not content:
            return None
        
        # ── Build rich metadata ────────────────────────────────────────
        # This metadata travels with the text through the entire pipeline
        # and is available when generating citations in the final response.
        metadata = {
            "source": file_path.name,
            "source_path": str(file_path),
            "file_type": file_path.suffix,
            "file_size_bytes": file_path.stat().st_size,
            "loaded_at": datetime.now().isoformat(),
            "char_count": len(content),
            "word_count": len(content.split()),
        }
        
        # Try to extract title from first line
        first_line = content.split("\n")[0].strip()
        if first_line.startswith("Title:"):
            metadata["title"] = first_line.replace("Title:", "").strip()
        
        return Document(page_content=content, metadata=metadata)
    
    def get_stats(self, documents: list[Document]) -> dict:
        """
        Compute statistics about loaded documents.
        Useful for understanding your data before chunking.
        """
        if not documents:
            return {"count": 0}
        
        char_counts = [len(d) for d in documents]
        word_counts = [d.metadata.get("word_count", 0) for d in documents]
        
        return {
            "count": len(documents),
            "total_characters": sum(char_counts),
            "total_words": sum(word_counts),
            "avg_doc_length": sum(char_counts) // len(documents),
            "min_doc_length": min(char_counts),
            "max_doc_length": max(char_counts),
            "sources": [d.metadata.get("source", "unknown") for d in documents],
        }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Run this file directly to test document loading:
#   python -m src.document_loader
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    print("=" * 60)
    print("Step 1: Document Loading")
    print("=" * 60)
    
    loader = DocumentLoader()
    documents = loader.load()
    
    if documents:
        stats = loader.get_stats(documents)
        print(f"\nDataset Statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
        
        print(f"\nPreview of first document:")
        print(f"  Source: {documents[0].metadata.get('source')}")
        print(f"  First 200 chars: {documents[0].page_content[:200]}...")
