"""
Evaluation Module — Step 8 of the RAG Pipeline.

WHAT THIS DOES:
    Measures the quality of the RAG pipeline using automated metrics.
    Answers questions like: Are the responses accurate? Is the retriever
    finding relevant chunks? Is the LLM hallucinating?

WHY THIS MATTERS (Interview):
    - "How do you know your RAG system is working?" is a TOP interview question
    - Without evaluation, you're flying blind
    - Metrics help you decide between different configurations
    - Production systems need continuous monitoring

CONCEPTS COVERED:
    - RAGAS evaluation framework
    - Faithfulness (hallucination detection)
    - Answer relevancy
    - Context precision and recall
    - Building evaluation datasets
    - Comparing configurations with quantitative metrics

INTERVIEW QUESTION:
    "What metrics would you track for a RAG system?"
    → Faithfulness, Answer Relevancy, Context Precision, Context Recall,
      Latency, Cost per query, User satisfaction (thumbs up/down)
"""

import time
from typing import Optional

from src.rag_chain import RAGChain
from src.document_loader import Document
from src.embeddings import EmbeddingModel


class RAGEvaluator:
    """
    Evaluates RAG pipeline quality using automated metrics.
    
    METRICS EXPLAINED:
    
    1. FAITHFULNESS (Is the answer grounded in the context?)
       Score 0-1. Measures what fraction of claims in the answer
       can be traced back to the retrieved chunks.
       Low score → the LLM is hallucinating!
       
       Example:
         Context: "A1C target is less than 7%"
         Answer: "A1C target is less than 7%" → Faithful ✓
         Answer: "A1C target is less than 6%" → Not faithful ✗
    
    2. ANSWER RELEVANCY (Does the answer address the question?)
       Score 0-1. Measures whether the answer actually responds to
       what was asked, vs. going off-topic.
       
       Example:
         Question: "What are A1C targets?"
         Answer: "A1C should be less than 7%" → Relevant ✓
         Answer: "Diabetes was discovered in 1922" → Not relevant ✗
    
    3. CONTEXT PRECISION (Are the retrieved chunks relevant?)
       Score 0-1. Measures what fraction of retrieved chunks are
       actually useful for answering the question.
       Low score → retriever is returning junk!
    
    4. CONTEXT RECALL (Did we find ALL relevant info?)
       Score 0-1. Measures whether the retriever found all the
       information needed to answer the question.
       Low score → relevant chunks are being missed!
    
    Usage:
        evaluator = RAGEvaluator(chain)
        results = evaluator.evaluate(test_questions)
        evaluator.print_report(results)
    """
    
    def __init__(self, chain: RAGChain):
        self.chain = chain
        self.embedding_model = EmbeddingModel()
    
    def evaluate(
        self,
        test_data: Optional[list[dict]] = None,
    ) -> list[dict]:
        """
        Run evaluation on a test dataset.
        
        Args:
            test_data: List of dicts with 'question' and optionally
                      'expected_answer' and 'expected_sources'
        
        Returns:
            List of evaluation results per question
        """
        if test_data is None:
            test_data = self._get_default_test_data()
        
        results = []
        
        for i, test_case in enumerate(test_data, 1):
            question = test_case["question"]
            expected = test_case.get("expected_answer", "")
            expected_sources = test_case.get("expected_sources", [])
            
            print(f"\n[{i}/{len(test_data)}] Evaluating: {question[:60]}...")
            
            # Time the query
            start_time = time.time()
            response = self.chain.query(question)
            latency = time.time() - start_time
            
            # Compute metrics
            answer = response["answer"]
            sources = response["sources"]
            chunks = response.get("retrieved_chunks", [])
            
            # ── Metric 1: Answer Relevancy ─────────────────────────────
            relevancy = self._compute_answer_relevancy(question, answer)
            
            # ── Metric 2: Faithfulness (simplified) ────────────────────
            faithfulness = self._compute_faithfulness(answer, chunks)
            
            # ── Metric 3: Context Precision ────────────────────────────
            context_precision = self._compute_context_precision(
                question, chunks
            )
            
            # ── Metric 4: Source accuracy ──────────────────────────────
            source_accuracy = self._compute_source_accuracy(
                sources, expected_sources
            ) if expected_sources else None
            
            # ── Metric 5: Expected answer similarity ───────────────────
            answer_similarity = self._compute_answer_similarity(
                answer, expected
            ) if expected else None
            
            result = {
                "question": question,
                "answer": answer[:200] + "..." if len(answer) > 200 else answer,
                "sources": sources,
                "num_chunks": len(chunks),
                "latency_seconds": round(latency, 3),
                "metrics": {
                    "answer_relevancy": round(relevancy, 4),
                    "faithfulness": round(faithfulness, 4),
                    "context_precision": round(context_precision, 4),
                    "source_accuracy": round(source_accuracy, 4) if source_accuracy is not None else None,
                    "answer_similarity": round(answer_similarity, 4) if answer_similarity is not None else None,
                },
            }
            results.append(result)
        
        return results
    
    def _compute_answer_relevancy(self, question: str, answer: str) -> float:
        """
        Measure how relevant the answer is to the question.
        
        IMPLEMENTATION: Use cosine similarity between question and answer
        embeddings. A relevant answer should be semantically close to
        the question.
        
        In production RAGAS, this is done by generating hypothetical
        questions from the answer and comparing them to the original.
        """
        if not answer or "don't have sufficient information" in answer.lower():
            return 0.5  # Neutral — declining to answer isn't irrelevant
        
        q_embedding = self.embedding_model.embed_query(question)
        a_embedding = self.embedding_model.embed_query(answer)
        
        return max(0, EmbeddingModel.cosine_similarity(q_embedding, a_embedding))
    
    def _compute_faithfulness(self, answer: str, chunks: list[dict]) -> float:
        """
        Measure how faithful the answer is to the retrieved context.
        
        SIMPLIFIED VERSION:
        Check what fraction of answer sentences have supporting evidence
        in the retrieved chunks (using embedding similarity).
        
        In production RAGAS:
        - Extract individual claims from the answer
        - For each claim, check if it can be inferred from the context
        - Score = supported_claims / total_claims
        """
        if not chunks or not answer:
            return 0.0
        
        # Split answer into sentences
        sentences = [s.strip() for s in answer.replace("\n", " ").split(".") if len(s.strip()) > 20]
        
        if not sentences:
            return 0.5
        
        # For each sentence, check if it's supported by any chunk
        chunk_texts = " ".join(c.get("text", "") for c in chunks)
        
        supported = 0
        for sentence in sentences:
            # Simple overlap check (in production, use NLI model)
            s_words = set(sentence.lower().split())
            c_words = set(chunk_texts.lower().split())
            overlap = len(s_words & c_words) / max(len(s_words), 1)
            
            if overlap > 0.3:  # At least 30% word overlap
                supported += 1
        
        return supported / len(sentences)
    
    def _compute_context_precision(
        self, question: str, chunks: list[dict]
    ) -> float:
        """
        Measure what fraction of retrieved chunks are actually relevant.
        
        Uses the relevance scores from the retriever.
        High precision = most chunks are useful.
        Low precision = many chunks are noise.
        """
        if not chunks:
            return 0.0
        
        relevant = sum(1 for c in chunks if c.get("score", 0) > 0.3)
        return relevant / len(chunks)
    
    def _compute_source_accuracy(
        self, actual_sources: list[str], expected_sources: list[str]
    ) -> float:
        """Check if the correct source documents were retrieved."""
        if not expected_sources:
            return 1.0
        
        actual_set = set(s.lower() for s in actual_sources)
        expected_set = set(s.lower() for s in expected_sources)
        
        if not expected_set:
            return 1.0
        
        correct = len(actual_set & expected_set)
        return correct / len(expected_set)
    
    def _compute_answer_similarity(self, actual: str, expected: str) -> float:
        """Compute semantic similarity between actual and expected answers."""
        a_embedding = self.embedding_model.embed_query(actual)
        e_embedding = self.embedding_model.embed_query(expected)
        return max(0, EmbeddingModel.cosine_similarity(a_embedding, e_embedding))
    
    def _get_default_test_data(self) -> list[dict]:
        """
        Default evaluation dataset for the healthcare chatbot.
        
        CONCEPT — Building eval datasets:
            In production, you'd build this from:
            1. Real user questions (sampled from logs)
            2. Domain expert Q&A pairs
            3. Edge cases and adversarial examples
            4. Questions that previously caused failures
        """
        return [
            {
                "question": "What are the recommended A1C levels for managing type 2 diabetes?",
                "expected_answer": "The ADA recommends an A1C target of less than 7% for most non-pregnant adults with diabetes.",
                "expected_sources": ["diabetes_management.txt"],
            },
            {
                "question": "How is hypertension classified?",
                "expected_answer": "Normal blood pressure is less than 120/80 mmHg. Elevated is 120-129 systolic. Stage 1 is 130-139/80-89. Stage 2 is 140+/90+.",
                "expected_sources": ["hypertension_guidelines.txt"],
            },
            {
                "question": "When should adults get screened for colorectal cancer?",
                "expected_answer": "The USPSTF recommends screening for colorectal cancer starting at age 45 and continuing through age 75.",
                "expected_sources": ["preventive_care.txt"],
            },
            {
                "question": "What medications are recommended for type 2 diabetes?",
                "expected_answer": "Metformin remains the preferred initial pharmacological agent for type 2 diabetes.",
                "expected_sources": ["diabetes_management.txt"],
            },
            {
                "question": "What lifestyle changes help with hypertension?",
                "expected_answer": "DASH diet, regular exercise of 90-150 minutes per week, weight loss, and limiting alcohol.",
                "expected_sources": ["hypertension_guidelines.txt"],
            },
        ]
    
    @staticmethod
    def print_report(results: list[dict]) -> None:
        """Print a formatted evaluation report."""
        print("\n" + "=" * 70)
        print("RAG PIPELINE EVALUATION REPORT")
        print("=" * 70)
        
        for i, r in enumerate(results, 1):
            print(f"\n{'─' * 70}")
            print(f"Question {i}: {r['question'][:60]}...")
            print(f"  Latency: {r['latency_seconds']}s | Chunks: {r['num_chunks']} | Sources: {r['sources']}")
            
            metrics = r["metrics"]
            for name, value in metrics.items():
                if value is not None:
                    bar = "█" * int(value * 20) + "░" * (20 - int(value * 20))
                    print(f"  {name:25s} {bar} {value:.4f}")
        
        # ── Aggregate scores ──────────────────────────────────────
        print(f"\n{'=' * 70}")
        print("AGGREGATE SCORES")
        print(f"{'=' * 70}")
        
        metric_names = ["answer_relevancy", "faithfulness", "context_precision"]
        for name in metric_names:
            values = [r["metrics"][name] for r in results if r["metrics"][name] is not None]
            if values:
                avg = sum(values) / len(values)
                bar = "█" * int(avg * 20) + "░" * (20 - int(avg * 20))
                print(f"  {name:25s} {bar} {avg:.4f}")
        
        latencies = [r["latency_seconds"] for r in results]
        avg_latency = sum(latencies) / len(latencies) if latencies else 0
        print(f"\n  Average latency: {avg_latency:.3f}s")
        print(f"  Total questions: {len(results)}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Run this file to evaluate the pipeline:
#   python -m src.evaluation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    print("=" * 60)
    print("Step 8: RAG Pipeline Evaluation")
    print("=" * 60)
    
    # Initialize the chain
    chain = RAGChain()
    
    if chain.vector_store is None:
        print("Building index first...")
        chain.build_index()
    
    # Run evaluation
    evaluator = RAGEvaluator(chain)
    results = evaluator.evaluate()
    evaluator.print_report(results)
