"""
RAG Chain Module — Step 7 of the RAG Pipeline.

WHAT THIS DOES:
    Assembles ALL components (loader, splitter, embeddings, vector store,
    retriever, LLM) into a single, easy-to-use pipeline.

WHY THIS MATTERS (Interview):
    - This is the "orchestration layer" — the conductor of the orchestra
    - Manages conversation memory across turns
    - Handles the full query lifecycle: question → retrieval → generation → response
    - In production, this would be built with LangChain's RetrievalQA chain

CONCEPTS COVERED:
    - Chain pattern (composing multiple steps into a pipeline)
    - Conversation memory (maintaining context across turns)
    - Source document tracking for citations
    - End-to-end pipeline execution

INTERVIEW QUESTION:
    "Walk me through what happens when a user asks a question."
    → 1. User types "What are A1C targets?"
      2. Query is embedded into a 384-dim vector
      3. Vector store finds top-5 most similar chunks
      4. Chunks are formatted into a context string
      5. Context + question + chat history → prompt template
      6. Prompt is sent to LLM (GPT-4)
      7. LLM generates answer grounded in the context
      8. Response + source documents are returned to user
"""

from typing import Optional

from src.document_loader import DocumentLoader, Document
from src.text_splitter import RecursiveTextSplitter
from src.embeddings import EmbeddingModel
from src.vector_store import SimpleVectorStore
from src.retriever import Retriever
from src.llm import LLMClient
from src.config import config


class ConversationMemory:
    """
    Stores conversation history for multi-turn dialogues.
    
    WHY MEMORY MATTERS:
        Without memory, each question is independent:
            User: "What are A1C targets?"
            Bot: "Less than 7% for most adults..."
            User: "What about for elderly patients?"
            Bot: "I don't understand. What do you mean?" ← No context!
        
        With memory:
            User: "What about for elderly patients?"
            Bot: "For elderly patients, A1C targets may be less stringent..."
            ← Knows we're still talking about A1C!
    
    MEMORY TYPES (Interview knowledge):
        - Buffer Memory: Store full conversation (what we implement)
        - Window Memory: Store last N turns (bounded)
        - Summary Memory: Use LLM to summarize history (compressed)
        - Token Buffer: Store until token limit (practical)
    """
    
    def __init__(self, max_turns: int = 10):
        """
        Args:
            max_turns: Maximum conversation turns to remember.
                      Older turns are dropped to stay within token limits.
        """
        self.max_turns = max_turns
        self.history: list[dict] = []
    
    def add_turn(self, question: str, answer: str, sources: list[str] = None):
        """Add a question-answer pair to memory."""
        self.history.append({
            "question": question,
            "answer": answer,
            "sources": sources or [],
        })
        
        # Keep only the last max_turns
        if len(self.history) > self.max_turns:
            self.history = self.history[-self.max_turns:]
    
    def get_history_string(self) -> str:
        """
        Format conversation history as a string for the prompt.
        
        Output format:
            Patient: What are A1C targets?
            Assistant: The ADA recommends less than 7%...
            Patient: What about elderly patients?
            Assistant: For elderly patients...
        """
        if not self.history:
            return "No previous conversation."
        
        parts = []
        for turn in self.history:
            parts.append(f"Patient: {turn['question']}")
            # Truncate long answers in history to save tokens
            answer = turn["answer"]
            if len(answer) > 200:
                answer = answer[:200] + "..."
            parts.append(f"Assistant: {answer}")
        
        return "\n".join(parts)
    
    def clear(self):
        """Reset conversation history."""
        self.history = []
    
    def __len__(self) -> int:
        return len(self.history)


class RAGChain:
    """
    The complete RAG pipeline — from question to answer.
    
    This class ties everything together:
        DocumentLoader → TextSplitter → EmbeddingModel → VectorStore
                                                            ↓
        User Question → Retriever → Context → LLM → Response
    
    DESIGN PATTERN — Facade Pattern:
        RAGChain provides a simple interface (ask a question, get an answer)
        while hiding the complexity of 6+ components working together.
    
    Usage:
        # Build the index (one-time setup)
        chain = RAGChain()
        chain.build_index()
        
        # Ask questions
        result = chain.query("What are A1C targets?")
        print(result["answer"])
        print(result["sources"])
        
        # Multi-turn conversation
        result2 = chain.query("What about elderly patients?")
        # ^ This uses conversation memory from the first question
    """
    
    def __init__(
        self,
        docs_dir: Optional[str] = None,
        rebuild_index: bool = False,
    ):
        """
        Args:
            docs_dir: Path to document directory
            rebuild_index: If True, rebuild vector index even if one exists
        """
        # ── Initialize components ──────────────────────────────────────
        self.embedding_model = EmbeddingModel()
        self.llm = LLMClient()
        self.memory = ConversationMemory()
        self.vector_store: Optional[SimpleVectorStore] = None
        self.retriever: Optional[Retriever] = None
        self.docs_dir = docs_dir
        
        # ── Try to load existing index, or build new ──────────────────
        if not rebuild_index:
            try:
                self.vector_store = SimpleVectorStore.load(
                    embedding_model=self.embedding_model
                )
                self.retriever = Retriever(self.vector_store)
                print("  ✓ Loaded existing vector index")
            except FileNotFoundError:
                print("  No existing index found. Call build_index() to create one.")
    
    def build_index(self) -> None:
        """
        Build the vector index from documents.
        
        PIPELINE:
            1. Load documents from disk
            2. Split into chunks
            3. Generate embeddings
            4. Store in vector database
            5. Save to disk for future use
        
        This is the OFFLINE/INDEXING phase.
        Run this once when your documents change.
        """
        print("\n" + "=" * 60)
        print("Building Vector Index")
        print("=" * 60)
        
        # Step 1: Load
        loader = DocumentLoader(self.docs_dir)
        documents = loader.load()
        
        if not documents:
            raise ValueError(
                f"No documents found in {self.docs_dir or config.DOCS_DIR}. "
                f"Add .txt files and try again."
            )
        
        # Step 2: Chunk
        splitter = RecursiveTextSplitter()
        chunks = splitter.split_documents(documents)
        print(f"\n  Split into {len(chunks)} chunks")
        
        # Step 3 & 4: Embed and store
        self.vector_store = SimpleVectorStore(self.embedding_model)
        self.vector_store.add_documents(chunks)
        
        # Step 5: Persist
        self.vector_store.save()
        
        # Create retriever
        self.retriever = Retriever(self.vector_store)
        
        print(f"\n  ✓ Index built successfully! ({len(chunks)} chunks indexed)")
    
    def query(self, question: str, k: int = config.RETRIEVAL_K) -> dict:
        """
        Ask a question and get a grounded, cited answer.
        
        This is the ONLINE/QUERY phase.
        
        Args:
            question: The user's question
            k: Number of chunks to retrieve
        
        Returns:
            dict with keys:
                - answer: The generated response
                - sources: List of source documents used
                - retrieved_chunks: The raw chunks used for context
                - model: Which LLM was used
                - usage: Token usage statistics
        """
        if self.retriever is None:
            return {
                "answer": "⚠ Vector index not built yet. Call build_index() first.",
                "sources": [],
                "retrieved_chunks": [],
                "model": "none",
                "usage": {},
            }
        
        # ── Step 1: Retrieve relevant chunks ───────────────────────────
        retrieved_docs = self.retriever.retrieve(question, k=k)
        
        # ── Step 2: Format context ─────────────────────────────────────
        context = Retriever.format_context(retrieved_docs)
        
        # ── Step 3: Get conversation history ───────────────────────────
        chat_history = self.memory.get_history_string()
        
        # ── Step 4: Generate response with LLM ────────────────────────
        llm_result = self.llm.generate(
            question=question,
            context=context,
            chat_history=chat_history,
        )
        
        # ── Step 5: Extract sources for citation ───────────────────────
        sources = list(set(
            doc.metadata.get("source", "Unknown")
            for doc in retrieved_docs
        ))
        
        # ── Step 6: Update conversation memory ─────────────────────────
        self.memory.add_turn(
            question=question,
            answer=llm_result["answer"],
            sources=sources,
        )
        
        return {
            "answer": llm_result["answer"],
            "sources": sources,
            "retrieved_chunks": [
                {
                    "text": doc.page_content[:200] + "...",
                    "source": doc.metadata.get("source"),
                    "score": doc.metadata.get("relevance_score"),
                }
                for doc in retrieved_docs
            ],
            "model": llm_result["model"],
            "usage": llm_result["usage"],
        }
    
    def reset_memory(self):
        """Clear conversation history."""
        self.memory.clear()
        print("  ✓ Conversation memory cleared")


def interactive_chat():
    """
    Run an interactive chat session in the terminal.
    
    This is a simple CLI interface for testing the RAG pipeline.
    Type 'quit' to exit, 'clear' to reset memory.
    """
    print("\n" + "=" * 60)
    print("🏥 Healthcare RAG Chatbot — Interactive Mode")
    print("=" * 60)
    print("Ask health questions based on the knowledge base.")
    print("Commands: 'quit' to exit, 'clear' to reset memory\n")
    
    chain = RAGChain()
    
    # Build index if needed
    if chain.vector_store is None:
        print("Building index first...")
        chain.build_index()
    
    while True:
        try:
            question = input("\n🧑 You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        
        if not question:
            continue
        
        if question.lower() == "quit":
            print("Goodbye!")
            break
        
        if question.lower() == "clear":
            chain.reset_memory()
            continue
        
        print("\n🤖 Chatbot: Thinking...")
        result = chain.query(question)
        
        print(f"\n🤖 Chatbot:")
        print(result["answer"])
        
        if result["sources"]:
            print(f"\n📚 Sources: {', '.join(result['sources'])}")
        
        if result.get("retrieved_chunks"):
            print(f"\n🔍 Retrieved {len(result['retrieved_chunks'])} chunks "
                  f"(top score: {result['retrieved_chunks'][0].get('score', 'N/A')})")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Run this file for interactive chat:
#   python -m src.rag_chain
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    interactive_chat()
