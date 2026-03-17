"""
Tests for the RAG Pipeline components.

Run with: python -m pytest tests/ -v
"""
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Test: Document Loading
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestDocumentLoader:
    
    def test_document_creation(self):
        from src.document_loader import Document
        doc = Document(
            page_content="Hello world",
            metadata={"source": "test.txt"}
        )
        assert doc.page_content == "Hello world"
        assert doc.metadata["source"] == "test.txt"
        assert len(doc) == 11
    
    def test_document_repr(self):
        from src.document_loader import Document
        doc = Document(page_content="A" * 100, metadata={})
        repr_str = repr(doc)
        assert "..." in repr_str  # Should truncate long content
    
    def test_loader_finds_files(self):
        from src.document_loader import DocumentLoader
        loader = DocumentLoader("./data/medical_docs")
        docs = loader.load()
        assert len(docs) >= 1, "Should find at least one document"
    
    def test_loader_preserves_metadata(self):
        from src.document_loader import DocumentLoader
        loader = DocumentLoader("./data/medical_docs")
        docs = loader.load()
        for doc in docs:
            assert "source" in doc.metadata
            assert "char_count" in doc.metadata
            assert "word_count" in doc.metadata


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Test: Text Splitting
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestTextSplitter:
    
    def test_basic_split(self):
        from src.text_splitter import RecursiveTextSplitter
        splitter = RecursiveTextSplitter(chunk_size=50, chunk_overlap=10)
        text = "A" * 30 + "\n\n" + "B" * 30 + "\n\n" + "C" * 30
        chunks = splitter.split_text(text)
        assert len(chunks) >= 2, "Should split into multiple chunks"
    
    def test_overlap_exists(self):
        from src.text_splitter import RecursiveTextSplitter
        splitter = RecursiveTextSplitter(chunk_size=100, chunk_overlap=20)
        text = " ".join(["word"] * 50)  # 250 chars
        chunks = splitter.split_text(text)
        if len(chunks) >= 2:
            # Check that adjacent chunks share some content
            set1 = set(chunks[0].split())
            set2 = set(chunks[1].split())
            assert set1 & set2, "Adjacent chunks should have overlap"
    
    def test_chunk_size_respected(self):
        from src.text_splitter import RecursiveTextSplitter
        splitter = RecursiveTextSplitter(chunk_size=200, chunk_overlap=20)
        text = "Hello world. " * 100
        chunks = splitter.split_text(text)
        # Most chunks should be near the target size (with some tolerance)
        for chunk in chunks:
            assert len(chunk) <= 300, f"Chunk too large: {len(chunk)} chars"
    
    def test_metadata_propagation(self):
        from src.text_splitter import RecursiveTextSplitter
        from src.document_loader import Document
        
        doc = Document(
            page_content="Paragraph one.\n\nParagraph two.\n\nParagraph three.",
            metadata={"source": "test.txt", "title": "Test Doc"}
        )
        splitter = RecursiveTextSplitter(chunk_size=30, chunk_overlap=5)
        chunks = splitter.split_documents([doc])
        
        for chunk in chunks:
            assert chunk.metadata["source"] == "test.txt"
            assert "chunk_index" in chunk.metadata
            assert "chunk_id" in chunk.metadata
    
    def test_invalid_overlap_raises(self):
        from src.text_splitter import RecursiveTextSplitter
        import pytest
        with pytest.raises(ValueError):
            RecursiveTextSplitter(chunk_size=100, chunk_overlap=200)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Test: Embeddings
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestEmbeddings:
    
    def test_embed_produces_vector(self):
        from src.embeddings import EmbeddingModel
        model = EmbeddingModel()
        vec = model.embed_query("test query")
        assert isinstance(vec, list)
        assert len(vec) > 0
        assert all(isinstance(x, float) for x in vec)
    
    def test_batch_embed(self):
        from src.embeddings import EmbeddingModel
        model = EmbeddingModel()
        vecs = model.embed_documents(["text one", "text two", "text three"])
        assert len(vecs) == 3
        assert all(len(v) == len(vecs[0]) for v in vecs)
    
    def test_cosine_similarity_range(self):
        from src.embeddings import EmbeddingModel
        model = EmbeddingModel()
        vec_a = model.embed_query("diabetes treatment")
        vec_b = model.embed_query("pizza recipe")
        
        sim = EmbeddingModel.cosine_similarity(vec_a, vec_b)
        assert -1.0 <= sim <= 1.0
    
    def test_similar_texts_have_high_similarity(self):
        from src.embeddings import EmbeddingModel
        model = EmbeddingModel()
        vec_a = model.embed_query("diabetes treatment options")
        vec_b = model.embed_query("diabetes treatment options")  # Same text
        
        sim = EmbeddingModel.cosine_similarity(vec_a, vec_b)
        assert sim > 0.9, "Same text should have very high similarity"
    
    def test_empty_batch(self):
        from src.embeddings import EmbeddingModel
        model = EmbeddingModel()
        vecs = model.embed_documents([])
        assert vecs == []


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Test: Vector Store & Retrieval
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestVectorStore:
    
    def _build_test_store(self):
        from src.vector_store import SimpleVectorStore
        from src.document_loader import Document
        
        store = SimpleVectorStore()
        docs = [
            Document("The A1C target is less than 7 percent", {"source": "diabetes.txt", "chunk_id": "d1"}),
            Document("Blood pressure should be below 130 over 80", {"source": "hypertension.txt", "chunk_id": "h1"}),
            Document("Colorectal screening starts at age 45", {"source": "screening.txt", "chunk_id": "s1"}),
        ]
        store.add_documents(docs)
        return store
    
    def test_add_and_search(self):
        store = self._build_test_store()
        results = store.search("What is the A1C target?", k=2)
        assert len(results) <= 2
        assert len(results) > 0
    
    def test_search_returns_documents(self):
        from src.document_loader import Document
        store = self._build_test_store()
        results = store.search("diabetes A1C", k=1)
        assert isinstance(results[0], Document)
        assert "relevance_score" in results[0].metadata
    
    def test_mmr_search(self):
        store = self._build_test_store()
        results = store.search("health recommendations", k=3, search_type="mmr")
        assert len(results) <= 3
    
    def test_empty_store_search(self):
        from src.vector_store import SimpleVectorStore
        store = SimpleVectorStore()
        results = store.search("anything", k=5)
        assert results == []
    
    def test_store_length(self):
        store = self._build_test_store()
        assert len(store) == 3


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Test: RAG Chain (Integration)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestRAGChain:
    
    def test_conversation_memory(self):
        from src.rag_chain import ConversationMemory
        memory = ConversationMemory(max_turns=3)
        
        memory.add_turn("Q1", "A1")
        memory.add_turn("Q2", "A2")
        assert len(memory) == 2
        
        history = memory.get_history_string()
        assert "Q1" in history
        assert "A1" in history
    
    def test_memory_truncation(self):
        from src.rag_chain import ConversationMemory
        memory = ConversationMemory(max_turns=2)
        
        memory.add_turn("Q1", "A1")
        memory.add_turn("Q2", "A2")
        memory.add_turn("Q3", "A3")
        
        assert len(memory) == 2
        history = memory.get_history_string()
        assert "Q1" not in history  # Oldest should be dropped
        assert "Q3" in history
    
    def test_memory_clear(self):
        from src.rag_chain import ConversationMemory
        memory = ConversationMemory()
        memory.add_turn("Q", "A")
        memory.clear()
        assert len(memory) == 0


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Test: Retriever
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestRetriever:
    
    def test_context_formatting(self):
        from src.retriever import Retriever
        from src.document_loader import Document
        
        docs = [
            Document("Chunk one", {"source": "a.txt", "relevance_score": 0.9}),
            Document("Chunk two", {"source": "b.txt", "relevance_score": 0.7}),
        ]
        context = Retriever.format_context(docs)
        assert "[1]" in context
        assert "[2]" in context
        assert "a.txt" in context
    
    def test_empty_context(self):
        from src.retriever import Retriever
        context = Retriever.format_context([])
        assert "No relevant information" in context
