"""
Advanced RAG Techniques — Hybrid Search, Reranking, HyDE.

These techniques push RAG accuracy from ~70% to ~90%+ and are
frequently asked about in interviews. Each technique addresses
a specific weakness in basic RAG.

TECHNIQUES COVERED:
    1. BM25 (Sparse Search) — keyword matching that catches exact terms
    2. Hybrid Search — combining dense (embedding) + sparse (BM25)
    3. Cross-Encoder Reranking — more accurate relevance scoring
    4. HyDE — Hypothetical Document Embeddings
    5. Reciprocal Rank Fusion — merging results from multiple searches

INTERVIEW QUESTION:
    "Dense search finds 'myocardial infarction' for 'heart attack',
     but misses the exact drug name 'Metformin'. How do you fix this?"
    → Hybrid search! BM25 catches exact keyword matches that
      embedding search might miss.
"""

import math
import re
from collections import Counter
from typing import Optional

from src.document_loader import Document
from src.embeddings import EmbeddingModel
from src.vector_store import SimpleVectorStore


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TECHNIQUE 1: BM25 — Sparse Retrieval
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class BM25:
    """
    BM25 (Best Matching 25) — The gold standard of keyword search.
    
    WHAT IT DOES:
        Scores documents by how well they match the query's KEYWORDS.
        Unlike embedding search (which understands meaning), BM25 looks
        for exact word matches.
    
    WHEN IT SHINES:
        - Exact medical terms: "Metformin", "ICD-10 I21.9"
        - Product names, codes, identifiers
        - Rare technical vocabulary
    
    WHEN IT FAILS:
        - Synonyms: "heart attack" won't match "myocardial infarction"
        - Paraphrases: "managing blood sugar" won't match "glycemic control"
    
    THE FORMULA (simplified):
        score(query, document) = Σ IDF(term) × TF(term, doc) × (k1 + 1)
                                              ────────────────────────────
                                              TF(term, doc) + k1 × (1 - b + b × |doc|/avgdl)
    
    Where:
        - IDF = how rare the term is across all documents (rare = important)
        - TF  = how often the term appears in this document
        - k1  = term frequency saturation (default 1.5)
        - b   = length normalization (default 0.75)
    
    INTERVIEW INSIGHT:
        BM25 is what Google used before neural search. It's simple,
        fast, and surprisingly effective — especially for exact matches.
    """
    
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents: list[Document] = []
        self.doc_term_freqs: list[Counter] = []
        self.idf: dict[str, float] = {}
        self.avg_doc_length: float = 0.0
    
    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Simple whitespace + lowercase tokenization."""
        return re.findall(r'\w+', text.lower())
    
    def index(self, documents: list[Document]) -> None:
        """
        Build the BM25 index from documents.
        
        Steps:
            1. Tokenize each document
            2. Count term frequencies per document
            3. Compute IDF (Inverse Document Frequency) for each term
            4. Compute average document length
        """
        self.documents = documents
        self.doc_term_freqs = []
        
        # Count term frequencies per document
        total_length = 0
        doc_freq: Counter = Counter()  # How many docs contain each term
        
        for doc in documents:
            tokens = self._tokenize(doc.page_content)
            tf = Counter(tokens)
            self.doc_term_freqs.append(tf)
            total_length += len(tokens)
            
            # Count unique terms (for IDF)
            for term in set(tokens):
                doc_freq[term] += 1
        
        n = len(documents)
        self.avg_doc_length = total_length / max(n, 1)
        
        # Compute IDF for each term
        # IDF(t) = log((N - df(t) + 0.5) / (df(t) + 0.5) + 1)
        self.idf = {}
        for term, df in doc_freq.items():
            self.idf[term] = math.log((n - df + 0.5) / (df + 0.5) + 1)
    
    def search(self, query: str, k: int = 5) -> list[tuple[Document, float]]:
        """
        Search for the k most relevant documents.
        
        Returns:
            List of (Document, score) tuples, highest score first
        """
        query_tokens = self._tokenize(query)
        scores: list[tuple[Document, float]] = []
        
        for i, doc in enumerate(self.documents):
            score = 0.0
            tf = self.doc_term_freqs[i]
            doc_length = sum(tf.values())
            
            for term in query_tokens:
                if term not in self.idf:
                    continue
                
                term_freq = tf.get(term, 0)
                idf = self.idf[term]
                
                # BM25 scoring formula
                numerator = term_freq * (self.k1 + 1)
                denominator = term_freq + self.k1 * (
                    1 - self.b + self.b * doc_length / max(self.avg_doc_length, 1)
                )
                score += idf * (numerator / max(denominator, 0.001))
            
            scores.append((doc, score))
        
        # Sort by score descending
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TECHNIQUE 2: Hybrid Search
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class HybridSearcher:
    """
    Hybrid Search — Combines dense (embedding) and sparse (BM25) retrieval.
    
    WHY HYBRID?
        Dense search (embeddings):
            ✓ Understands meaning ("heart attack" ≈ "myocardial infarction")
            ✗ Misses exact terms ("Metformin" might not rank high)
        
        Sparse search (BM25):
            ✓ Catches exact keywords ("Metformin" → exact match)
            ✗ Doesn't understand synonyms ("heart attack" ≠ "MI")
        
        Hybrid = best of both worlds!
    
    HOW IT WORKS:
        1. Run dense search → get top-K results with scores
        2. Run sparse search → get top-K results with scores
        3. Combine using Reciprocal Rank Fusion (RRF)
        4. Return merged, deduplicated results
    
    INTERVIEW DEEP DIVE:
        "Most production RAG systems use hybrid search. Pinecone, Weaviate,
         and Qdrant all support it natively. The typical split is 70% dense
         + 30% sparse, but this varies by domain."
    
    Usage:
        searcher = HybridSearcher(vector_store, documents)
        results = searcher.search("Metformin dosage for diabetes", k=5)
    """
    
    def __init__(
        self,
        vector_store: SimpleVectorStore,
        documents: list[Document],
        dense_weight: float = 0.7,
    ):
        """
        Args:
            vector_store: For dense (embedding) search
            documents: For sparse (BM25) search indexing
            dense_weight: Weight for dense results (0-1).
                         0.7 = 70% embedding, 30% keyword
        """
        self.vector_store = vector_store
        self.dense_weight = dense_weight
        self.sparse_weight = 1.0 - dense_weight
        
        # Build BM25 index
        self.bm25 = BM25()
        self.bm25.index(documents)
    
    def search(self, query: str, k: int = 5, fetch_k: int = 20) -> list[Document]:
        """
        Perform hybrid search combining dense and sparse results.
        
        Uses Reciprocal Rank Fusion (RRF) to merge results.
        """
        # ── Dense search (embeddings) ──────────────────────────────
        dense_results = self.vector_store.search(query, k=fetch_k, search_type="similarity")
        
        # ── Sparse search (BM25) ──────────────────────────────────
        sparse_results = self.bm25.search(query, k=fetch_k)
        
        # ── Merge with Reciprocal Rank Fusion ──────────────────────
        return self._reciprocal_rank_fusion(
            dense_results,
            [doc for doc, _ in sparse_results],
            k=k,
        )
    
    def _reciprocal_rank_fusion(
        self,
        dense_results: list[Document],
        sparse_results: list[Document],
        k: int = 5,
        fusion_k: int = 60,
    ) -> list[Document]:
        """
        Reciprocal Rank Fusion (RRF) — merge two ranked lists.
        
        FORMULA:
            RRF_score(doc) = Σ  weight / (fusion_k + rank_in_list)
        
        WHERE:
            fusion_k = 60 (standard constant, prevents top ranks from
                          dominating too heavily)
            rank = position in the result list (1-indexed)
            weight = how much to trust each search method
        
        EXAMPLE:
            Doc "Metformin guidelines" is:
                - Rank 8 in dense search  → dense_rrf  = 0.7 / (60 + 8)  = 0.0103
                - Rank 1 in sparse search → sparse_rrf = 0.3 / (60 + 1)  = 0.0049
                - Total RRF = 0.0152
            
            Doc "Diabetes management" is:
                - Rank 1 in dense search  → dense_rrf  = 0.7 / (60 + 1)  = 0.0115
                - Rank 5 in sparse search → sparse_rrf = 0.3 / (60 + 5)  = 0.0046
                - Total RRF = 0.0161
            
            "Diabetes management" ranks higher overall.
        """
        rrf_scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}
        
        # Score dense results
        for rank, doc in enumerate(dense_results, 1):
            doc_id = doc.metadata.get("chunk_id", doc.page_content[:50])
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + self.dense_weight / (fusion_k + rank)
            doc_map[doc_id] = doc
        
        # Score sparse results
        for rank, doc in enumerate(sparse_results, 1):
            doc_id = doc.metadata.get("chunk_id", doc.page_content[:50])
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + self.sparse_weight / (fusion_k + rank)
            doc_map[doc_id] = doc
        
        # Sort by RRF score
        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        
        results = []
        for doc_id, score in ranked[:k]:
            doc = doc_map[doc_id]
            doc.metadata["rrf_score"] = round(score, 6)
            results.append(doc)
        
        return results


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TECHNIQUE 3: Cross-Encoder Reranking
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class SimpleReranker:
    """
    Cross-Encoder Reranking — More accurate relevance scoring.
    
    WHY RERANK?
        Bi-encoder (embedding) search is FAST but APPROXIMATE:
            query → vector ─┐
                             ├── cosine similarity (fast, but loses nuance)
            doc   → vector ─┘
        
        Cross-encoder is SLOW but ACCURATE:
            [query + doc] → single model → relevance score
            The model sees query AND document TOGETHER, capturing fine
            interactions between them.
    
    TWO-STAGE RETRIEVAL:
        Stage 1 (Fast): Bi-encoder retrieves top-20 candidates
        Stage 2 (Accurate): Cross-encoder reranks to find top-5
    
    PRODUCTION MODELS:
        - cross-encoder/ms-marco-MiniLM-L-6-v2 (fast, good)
        - cross-encoder/ms-marco-MiniLM-L-12-v2 (slower, better)
        - Cohere Rerank (API, excellent quality)
    
    This simplified version uses word overlap scoring as a demonstration.
    In production, replace with a real cross-encoder model.
    """
    
    def rerank(
        self,
        query: str,
        documents: list[Document],
        k: int = 5,
    ) -> list[Document]:
        """
        Rerank documents by relevance to the query.
        
        Args:
            query: The user's question
            documents: Candidate documents to rerank
            k: Number of top results to return
        
        Returns:
            Reranked list of Documents, most relevant first
        """
        scored = []
        
        for doc in documents:
            score = self._compute_relevance(query, doc.page_content)
            doc.metadata["rerank_score"] = round(score, 4)
            scored.append((score, doc))
        
        scored.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored[:k]]
    
    def _compute_relevance(self, query: str, document: str) -> float:
        """
        Simplified cross-encoder scoring using multiple signals.
        
        In production, this would be a neural cross-encoder model.
        Here we combine several heuristic signals:
            1. Keyword overlap (BM25-like)
            2. Phrase matching (consecutive word matches)
            3. Coverage (what fraction of query terms appear)
        """
        q_tokens = set(re.findall(r'\w+', query.lower()))
        d_tokens = set(re.findall(r'\w+', document.lower()))
        
        if not q_tokens:
            return 0.0
        
        # Signal 1: Term overlap ratio
        overlap = len(q_tokens & d_tokens)
        coverage = overlap / len(q_tokens)
        
        # Signal 2: Phrase matching (bigrams)
        q_words = re.findall(r'\w+', query.lower())
        d_text = document.lower()
        phrase_score = 0.0
        for i in range(len(q_words) - 1):
            bigram = f"{q_words[i]} {q_words[i+1]}"
            if bigram in d_text:
                phrase_score += 0.2
        
        # Signal 3: Document length penalty (prefer concise, focused chunks)
        length_penalty = 1.0 / (1.0 + len(document) / 2000)
        
        # Combined score
        return (coverage * 0.5 + phrase_score * 0.3 + length_penalty * 0.2)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TECHNIQUE 4: HyDE — Hypothetical Document Embeddings
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class HyDE:
    """
    Hypothetical Document Embeddings — A clever retrieval trick.
    
    THE PROBLEM:
        User queries are often SHORT and ABSTRACT:
            "What are A1C targets?"
        
        But documents are LONG and SPECIFIC:
            "The ADA recommends an A1C target of less than 7% for most
             non-pregnant adults with diabetes..."
        
        The embedding of a short query might not be close to the embedding
        of a long, detailed answer.
    
    THE TRICK:
        1. Ask the LLM to GENERATE a hypothetical answer (without retrieval)
        2. Embed the hypothetical answer (which is now long and specific)
        3. Search using THAT embedding instead of the query embedding
        4. The hypothetical answer's embedding is closer to real documents!
    
    WHY IT WORKS:
        The hypothetical answer looks like a real document, so its embedding
        lives in the same region of vector space as real relevant documents.
        Even if the hypothetical answer is wrong, its embedding is still
        a better search vector than the short query.
    
    INTERVIEW INSIGHT:
        HyDE is a great example of using LLM capabilities to improve
        retrieval, not just generation. It shows you understand that
        the search query itself can be optimized.
    """
    
    def __init__(self, llm_client=None, embedding_model=None):
        self.llm = llm_client
        self.embedding_model = embedding_model or EmbeddingModel()
    
    def generate_hypothetical_document(self, query: str) -> str:
        """
        Generate a hypothetical answer to use as a search query.
        
        In production, this calls the LLM. Here we use a template.
        """
        if self.llm:
            result = self.llm.generate(
                question=query,
                context="No context available. Generate a hypothetical answer.",
            )
            return result.get("answer", query)
        
        # Fallback: expand the query into a document-like form
        return (
            f"This document discusses {query}. "
            f"It covers the key aspects, recommendations, and guidelines "
            f"related to {query}. The information includes specific targets, "
            f"treatment approaches, and clinical evidence."
        )
    
    def get_search_embedding(self, query: str) -> list[float]:
        """
        Get the HyDE embedding for a query.
        
        Steps:
            1. Generate hypothetical document
            2. Embed the hypothetical document
            3. Return that embedding for search
        """
        hypothetical_doc = self.generate_hypothetical_document(query)
        return self.embedding_model.embed_query(hypothetical_doc)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Demo: Run all advanced techniques
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    from src.document_loader import DocumentLoader
    from src.text_splitter import RecursiveTextSplitter
    
    print("=" * 60)
    print("Advanced RAG Techniques Demo")
    print("=" * 60)
    
    # Build base data
    docs = DocumentLoader().load()
    chunks = RecursiveTextSplitter().split_documents(docs)
    
    store = SimpleVectorStore()
    store.add_documents(chunks)
    
    query = "What medications are recommended for type 2 diabetes?"
    
    # ── Technique 1: BM25 ──────────────────────────────────────────
    print(f"\n{'─' * 60}")
    print("BM25 (Sparse/Keyword Search):")
    bm25 = BM25()
    bm25.index(chunks)
    bm25_results = bm25.search(query, k=3)
    for doc, score in bm25_results:
        print(f"  Score: {score:.4f} | {doc.page_content[:80]}...")
    
    # ── Technique 2: Hybrid Search ─────────────────────────────────
    print(f"\n{'─' * 60}")
    print("Hybrid Search (Dense + Sparse):")
    hybrid = HybridSearcher(store, chunks, dense_weight=0.7)
    hybrid_results = hybrid.search(query, k=3)
    for doc in hybrid_results:
        rrf = doc.metadata.get("rrf_score", "N/A")
        print(f"  RRF: {rrf} | {doc.page_content[:80]}...")
    
    # ── Technique 3: Reranking ─────────────────────────────────────
    print(f"\n{'─' * 60}")
    print("Reranked Results:")
    candidates = store.search(query, k=10)
    reranker = SimpleReranker()
    reranked = reranker.rerank(query, candidates, k=3)
    for doc in reranked:
        score = doc.metadata.get("rerank_score", "N/A")
        print(f"  Rerank: {score} | {doc.page_content[:80]}...")
    
    # ── Technique 4: HyDE ──────────────────────────────────────────
    print(f"\n{'─' * 60}")
    print("HyDE (Hypothetical Document Embedding):")
    hyde = HyDE()
    hypo_doc = hyde.generate_hypothetical_document(query)
    print(f"  Hypothetical doc: {hypo_doc[:100]}...")
    
    print(f"\n{'=' * 60}")
    print("All advanced techniques demonstrated!")
