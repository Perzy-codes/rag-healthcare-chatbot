"""
Streamlit Frontend — Interactive web UI for the RAG chatbot.

WHAT THIS DOES:
    Provides a polished chat interface where users can:
    - Ask health questions and get source-cited answers
    - See which chunks were retrieved and their relevance scores
    - View conversation history
    - Explore the knowledge base
    - Run evaluation metrics

WHY STREAMLIT?
    - Fastest way to build a data/ML app UI in Python
    - No frontend (HTML/CSS/JS) knowledge needed
    - Built-in chat components, tables, charts
    - Easy to deploy (Streamlit Cloud, Hugging Face Spaces)
    - Common in ML demos and interview portfolio projects

INSTALL:
    pip install streamlit

RUN:
    streamlit run src/streamlit_app.py
"""

import sys
import os
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import streamlit as st
except ImportError:
    print("Streamlit not installed. Install with: pip install streamlit")
    print("Then run: streamlit run src/streamlit_app.py")
    sys.exit(1)

from src.rag_chain import RAGChain
from src.retriever import Retriever


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Page Configuration
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

st.set_page_config(
    page_title="Healthcare RAG Chatbot",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Custom CSS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

st.markdown("""
<style>
    .stApp {
        max-width: 1200px;
        margin: 0 auto;
    }
    .source-badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 4px;
        background-color: #e8f4f8;
        color: #1a6b8a;
        font-size: 0.8em;
        margin: 2px;
    }
    .score-bar {
        height: 8px;
        border-radius: 4px;
        background: linear-gradient(90deg, #22c55e, #eab308, #ef4444);
    }
    .metric-card {
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #e0e0e0;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Initialize State
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@st.cache_resource
def load_chain():
    """Load the RAG chain once and cache it."""
    chain = RAGChain()
    if chain.vector_store is None:
        chain.build_index()
    return chain


# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []
if "debug_info" not in st.session_state:
    st.session_state.debug_info = []


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Sidebar
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

with st.sidebar:
    st.title("⚙️ Settings")
    
    num_chunks = st.slider(
        "Chunks to retrieve",
        min_value=1, max_value=10, value=5,
        help="More chunks = more context but potentially more noise"
    )
    
    show_debug = st.checkbox("Show retrieval details", value=True)
    
    st.divider()
    
    st.subheader("📚 Knowledge Base")
    chain = load_chain()
    if chain.vector_store:
        st.metric("Indexed Chunks", len(chain.vector_store))
    
    st.caption("Documents loaded:")
    doc_sources = set()
    if chain.vector_store:
        for entry in chain.vector_store.entries:
            doc_sources.add(entry.get("metadata", {}).get("source", "unknown"))
    for src in sorted(doc_sources):
        st.text(f"  📄 {src}")
    
    st.divider()
    
    st.subheader("💡 Sample Questions")
    sample_questions = [
        "What are A1C targets for diabetes?",
        "How is hypertension classified?",
        "When should adults get cancer screenings?",
        "What medications treat type 2 diabetes?",
        "What is the DASH diet?",
    ]
    for q in sample_questions:
        if st.button(q, key=f"sample_{q[:20]}", use_container_width=True):
            st.session_state.pending_question = q
    
    st.divider()
    
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.debug_info = []
        chain.reset_memory()
        st.rerun()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Main Chat Area
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

st.title("🏥 Healthcare RAG Chatbot")
st.caption("Ask health questions — answers are grounded in medical guidelines with source citations.")

# Display chat history
for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Show sources and debug info for assistant messages
        if message["role"] == "assistant" and i < len(st.session_state.debug_info):
            debug = st.session_state.debug_info[i // 2] if i // 2 < len(st.session_state.debug_info) else None
            
            if debug and show_debug:
                with st.expander(f"🔍 Retrieval Details — {debug.get('latency', 'N/A')}s latency"):
                    # Sources
                    sources = debug.get("sources", [])
                    if sources:
                        st.markdown("**Sources:** " + " ".join(
                            f'`{s}`' for s in sources
                        ))
                    
                    # Retrieved chunks
                    chunks = debug.get("chunks", [])
                    for j, chunk in enumerate(chunks):
                        score = chunk.get("score", 0)
                        score_pct = max(0, min(100, int(score * 100)))
                        st.markdown(
                            f"**Chunk {j+1}** — Score: {score:.4f} | Source: `{chunk.get('source', 'N/A')}`"
                        )
                        st.progress(score_pct / 100)
                        st.text(chunk.get("text", "")[:200] + "...")
                        st.markdown("---")

# Handle input
prompt = st.chat_input("Ask a health question...")

# Check for sample question clicks
if "pending_question" in st.session_state:
    prompt = st.session_state.pending_question
    del st.session_state.pending_question

if prompt:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base..."):
            start_time = time.time()
            result = chain.query(prompt, k=num_chunks)
            latency = round(time.time() - start_time, 2)
        
        answer = result["answer"]
        st.markdown(answer)
        
        # Store debug info
        debug_info = {
            "sources": result.get("sources", []),
            "chunks": result.get("retrieved_chunks", []),
            "model": result.get("model", "unknown"),
            "latency": latency,
        }
        st.session_state.debug_info.append(debug_info)
        
        # Show debug inline
        if show_debug:
            with st.expander(f"🔍 Retrieval Details — {latency}s latency"):
                sources = result.get("sources", [])
                if sources:
                    st.markdown("**Sources:** " + " ".join(f'`{s}`' for s in sources))
                
                chunks = result.get("retrieved_chunks", [])
                for j, chunk in enumerate(chunks):
                    score = chunk.get("score", 0) or 0
                    st.markdown(
                        f"**Chunk {j+1}** — Score: {score:.4f} | Source: `{chunk.get('source', 'N/A')}`"
                    )
                    st.progress(max(0, min(1.0, score)))
                    st.text(chunk.get("text", "")[:200] + "...")
                    if j < len(chunks) - 1:
                        st.markdown("---")
    
    # Add assistant message to history
    st.session_state.messages.append({"role": "assistant", "content": answer})


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Footer
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

st.divider()
st.caption(
    "⚠️ This is a demonstration system. Always consult a healthcare "
    "professional for medical advice. Responses are generated from a "
    "limited knowledge base of sample medical documents."
)
