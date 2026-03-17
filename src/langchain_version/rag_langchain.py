"""
LangChain Version — RAG Pipeline using the LangChain framework.

This file shows how to build the SAME pipeline using LangChain,
the most popular RAG orchestration library. Compare this with our
from-scratch implementation to understand what LangChain abstracts away.

WHAT LANGCHAIN PROVIDES:
    - Pre-built document loaders for 100+ formats (PDF, HTML, Notion, etc.)
    - Text splitters with battle-tested defaults
    - Vector store integrations (ChromaDB, Pinecone, FAISS, etc.)
    - Chain abstractions (RetrievalQA, ConversationalRetrievalChain)
    - Memory implementations (Buffer, Window, Summary, etc.)
    - LLM wrappers with retry logic and streaming

WHEN TO USE LANGCHAIN vs. FROM-SCRATCH:
    ┌─────────────────────┬──────────────────────────────────────────┐
    │ Use LangChain        │ Build from scratch                       │
    ├─────────────────────┼──────────────────────────────────────────┤
    │ Rapid prototyping    │ Need full control                        │
    │ Standard RAG setup   │ Custom retrieval logic                   │
    │ Many data sources    │ Minimize dependencies                    │
    │ Team familiarity     │ Learning / understanding internals       │
    │ Complex chains       │ Simple pipelines                         │
    └─────────────────────┴──────────────────────────────────────────┘

INTERVIEW TIP:
    Knowing BOTH approaches shows deep understanding. Interviewers love
    hearing "I built it from scratch to understand it, then I know when
    and why to use LangChain in production."

INSTALL:
    pip install langchain langchain-community langchain-openai chromadb

NOTE: This file requires LangChain to be installed. It won't run with
      just the base requirements. It's here as a reference/comparison.
"""


def build_langchain_rag():
    """
    Build a complete RAG pipeline using LangChain.
    
    This is functionally equivalent to our from-scratch pipeline
    but uses LangChain's abstractions throughout.
    """
    
    # ── Step 1: Document Loading ───────────────────────────────────
    # LangChain provides 100+ loaders out of the box:
    #   - DirectoryLoader: load all files from a folder
    #   - PyPDFLoader: load PDFs with page-level splitting
    #   - UnstructuredHTMLLoader: load web pages
    #   - NotionDirectoryLoader: load Notion exports
    #   - GitbookLoader, BSHTMLLoader, CSVLoader, etc.
    
    from langchain.document_loaders import DirectoryLoader, TextLoader
    
    loader = DirectoryLoader(
        './data/medical_docs/',
        glob='**/*.txt',
        loader_cls=TextLoader,
        show_progress=True,
    )
    documents = loader.load()
    print(f"Loaded {len(documents)} documents")
    
    # ── Step 2: Text Splitting ─────────────────────────────────────
    # LangChain's splitter is what we reimplemented from scratch.
    # Compare with our src/text_splitter.py!
    
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")
    
    # ── Step 3 & 4: Embeddings + Vector Store ──────────────────────
    # LangChain combines these steps — it embeds and stores in one call.
    # ChromaDB is an open-source vector database.
    
    from langchain.embeddings import HuggingFaceEmbeddings
    from langchain.vectorstores import Chroma
    
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True},
    )
    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory="./chroma_db",
        collection_name="medical_knowledge",
    )
    vectorstore.persist()
    print(f"Stored {len(chunks)} chunks in ChromaDB")
    
    # ── Step 5: Retriever Configuration ────────────────────────────
    # LangChain's retriever wraps the vector store with search options.
    
    retriever = vectorstore.as_retriever(
        search_type="mmr",  # Maximum Marginal Relevance
        search_kwargs={
            "k": 5,         # Return 5 chunks
            "fetch_k": 20,  # Consider 20 candidates for MMR
            "lambda_mult": 0.5,  # Balance relevance/diversity
        },
    )
    
    # ── Step 6: LLM Configuration ─────────────────────────────────
    
    from langchain.chat_models import ChatOpenAI
    from langchain.prompts import ChatPromptTemplate
    
    llm = ChatOpenAI(
        model_name="gpt-3.5-turbo",
        temperature=0.2,
        max_tokens=500,
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a healthcare advisory assistant. Use the following 
        context to answer questions accurately. Always cite your sources using 
        [Source: document_name]. If information is not in the context, say so.
        Always recommend consulting a healthcare professional."""),
        ("human", "Context: {context}\n\nQuestion: {question}\n\nAnswer:"),
    ])
    
    # ── Step 7: Chain Assembly ─────────────────────────────────────
    # This is where LangChain really shines — one line to connect everything.
    
    from langchain.chains import RetrievalQA
    from langchain.memory import ConversationBufferMemory
    
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
    )
    
    rag_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",  # Concatenate all chunks into one prompt
        retriever=retriever,
        return_source_documents=True,
        memory=memory,
        chain_type_kwargs={"prompt": prompt},
    )
    
    return rag_chain


def langchain_query_example():
    """Example of querying the LangChain RAG chain."""
    
    chain = build_langchain_rag()
    
    # Query the system
    response = chain({"query": "What are A1C recommendations for diabetes?"})
    
    print(f"Answer: {response['answer']}")
    print(f"\nSources:")
    for doc in response['source_documents']:
        print(f"  - {doc.metadata.get('source', 'unknown')}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# COMPARISON: From-Scratch vs. LangChain
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# LINES OF CODE:
#   From-scratch: ~800 lines across 8 files
#   LangChain:    ~60 lines in 1 file
#
# WHAT YOU GAIN WITH LANGCHAIN:
#   ✓ Pre-built loaders for 100+ formats
#   ✓ Production vector DB integrations
#   ✓ Streaming responses
#   ✓ Built-in retry logic
#   ✓ Multiple chain types (stuff, map-reduce, refine)
#   ✓ Large community and ecosystem
#
# WHAT YOU LOSE WITH LANGCHAIN:
#   ✗ Full control over retrieval logic
#   ✗ Understanding of internal workings
#   ✗ Ability to optimize specific bottlenecks
#   ✗ Extra dependency and abstraction layers
#   ✗ Version compatibility issues (LangChain updates frequently)
#
# INTERVIEW ANSWER:
#   "I understand how RAG works at a low level — I've implemented
#    embeddings, vector search, and MMR from scratch. In production,
#    I'd use LangChain for its ecosystem and battle-tested integrations,
#    but I know exactly what it's doing under the hood."
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


if __name__ == "__main__":
    print("=" * 60)
    print("LangChain RAG Pipeline")
    print("=" * 60)
    print("\nThis requires: pip install langchain langchain-community chromadb")
    print("Run: python -m src.langchain_version.rag_langchain\n")
    
    try:
        langchain_query_example()
    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("Install LangChain packages to use this version.")
        print("The from-scratch version (src/rag_chain.py) works without them!")
