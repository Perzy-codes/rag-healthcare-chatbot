#!/bin/bash
# Docker entrypoint — run either the API server or Streamlit UI

set -e

case "$1" in
    api)
        echo "Starting FastAPI server on port ${PORT:-8000}..."
        python -m src.api
        ;;
    streamlit)
        echo "Starting Streamlit UI on port 8501..."
        streamlit run src/streamlit_app.py \
            --server.port=8501 \
            --server.address=0.0.0.0 \
            --server.headless=true
        ;;
    test)
        echo "Running tests..."
        python -m pytest tests/ -v
        ;;
    index)
        echo "Building vector index..."
        python -m src.vector_store
        ;;
    evaluate)
        echo "Running evaluation..."
        python -m src.evaluation
        ;;
    shell)
        echo "Starting interactive shell..."
        /bin/bash
        ;;
    *)
        echo "Usage: docker run rag-chatbot [api|streamlit|test|index|evaluate|shell]"
        echo ""
        echo "Commands:"
        echo "  api        Start the FastAPI server (default)"
        echo "  streamlit  Start the Streamlit web UI"
        echo "  test       Run the test suite"
        echo "  index      Build the vector index"
        echo "  evaluate   Run evaluation metrics"
        echo "  shell      Start a bash shell"
        exit 1
        ;;
esac
