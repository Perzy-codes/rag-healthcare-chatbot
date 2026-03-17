"""
Configuration Module — Single source of truth for all settings.

WHY THIS MATTERS (Interview):
    - Separating config from code is a software engineering best practice
    - Environment variables keep secrets out of source code
    - Pydantic validates config at startup, catching errors early
    - This pattern is used in every production ML system

CONCEPTS COVERED:
    - Environment variables and .env files
    - Pydantic Settings for type-safe configuration
    - The 12-Factor App methodology (config in environment)
"""

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    """
    Central configuration for the RAG pipeline.
    
    In production, these would come from environment variables or a config service.
    For learning, we use sensible defaults that work out of the box.
    
    KEY INTERVIEW CONCEPT — Why dataclass?
        - Immutable-ish (by convention) configuration
        - Type hints make the code self-documenting
        - Default values serve as documentation of expected ranges
    """
    
    # ── Paths ──────────────────────────────────────────────────────────
    # Where to find source documents and where to store the vector DB
    DOCS_DIR: str = "./data/medical_docs"
    CHROMA_DIR: str = "./chroma_db"
    COLLECTION_NAME: str = "medical_knowledge"
    
    # ── Chunking Parameters ────────────────────────────────────────────
    # These control how documents are split into pieces.
    #
    # chunk_size: How many characters per chunk.
    #   - Too small (100): loses context, retrieval finds fragments
    #   - Too large (5000): retrieval is imprecise, wastes LLM context
    #   - Sweet spot: 500-1500 for most use cases
    #
    # chunk_overlap: How many characters overlap between adjacent chunks.
    #   - Prevents information loss at chunk boundaries
    #   - Rule of thumb: 10-20% of chunk_size
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    
    # ── Embedding Model ────────────────────────────────────────────────
    # The model that converts text → vectors.
    #
    # all-MiniLM-L6-v2:
    #   - 384 dimensions (compact = fast search)
    #   - ~80MB model size
    #   - Good quality for English text
    #   - Runs on CPU (no GPU needed)
    #   - FREE and open-source (no API key needed!)
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIMENSIONS: int = 384
    
    # ── Retrieval Parameters ───────────────────────────────────────────
    # k: Number of chunks to return to the LLM
    #   - Too few (1-2): might miss relevant info
    #   - Too many (10+): dilutes signal with noise, costs more tokens
    #   - Sweet spot: 3-5 for most use cases
    #
    # fetch_k: Number of candidates before MMR reranking
    #   - Should be 3-5x larger than k
    #
    # lambda_mult: MMR diversity parameter (0=max diversity, 1=max relevance)
    RETRIEVAL_K: int = 5
    RETRIEVAL_FETCH_K: int = 20
    MMR_LAMBDA: float = 0.5
    SEARCH_TYPE: str = "mmr"  # Options: "similarity", "mmr"
    
    # ── LLM Configuration ──────────────────────────────────────────────
    # model_name: Which LLM to use for generation
    # temperature: Controls randomness (0=deterministic, 1=creative)
    #   - For medical/factual: use 0.0-0.3
    #   - For creative writing: use 0.7-1.0
    # max_tokens: Maximum response length
    OPENAI_API_KEY: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )
    LLM_MODEL: str = "gpt-3.5-turbo"  # Change to "gpt-4" for better quality
    LLM_TEMPERATURE: float = 0.2
    LLM_MAX_TOKENS: int = 500
    
    # ── API Configuration ──────────────────────────────────────────────
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    
    # ── Evaluation ─────────────────────────────────────────────────────
    EVAL_SAMPLE_SIZE: int = 10
    
    def validate(self) -> list[str]:
        """
        Check configuration for common issues.
        Returns a list of warning messages.
        """
        warnings = []
        
        docs_path = Path(self.DOCS_DIR)
        if not docs_path.exists():
            warnings.append(f"Documents directory not found: {self.DOCS_DIR}")
        elif not list(docs_path.glob("*.txt")):
            warnings.append(f"No .txt files found in {self.DOCS_DIR}")
        
        if self.CHUNK_OVERLAP >= self.CHUNK_SIZE:
            warnings.append(
                f"chunk_overlap ({self.CHUNK_OVERLAP}) must be < "
                f"chunk_size ({self.CHUNK_SIZE})"
            )
        
        if not self.OPENAI_API_KEY:
            warnings.append(
                "OPENAI_API_KEY not set. LLM features will use mock responses. "
                "Set it in your .env file or environment variables."
            )
        
        return warnings


# ── Global config instance ─────────────────────────────────────────────
# Import this wherever you need settings:
#   from src.config import config
config = Config()


if __name__ == "__main__":
    # Quick validation when run directly
    print("=" * 60)
    print("RAG Pipeline Configuration")
    print("=" * 60)
    
    for field_name, value in vars(config).items():
        if "KEY" in field_name and value:
            # Don't print secrets
            print(f"  {field_name}: {'*' * 8}...{value[-4:]}")
        else:
            print(f"  {field_name}: {value}")
    
    warnings = config.validate()
    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print(f"  ⚠ {w}")
    else:
        print("\n✓ Configuration looks good!")
