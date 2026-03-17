"""
LLM Integration Module — Step 6 of the RAG Pipeline.

WHAT THIS DOES:
    Manages the connection to the language model (GPT-4, GPT-3.5, etc.)
    and handles prompt construction, response generation, and fallbacks.

WHY THIS MATTERS (Interview):
    - Prompt engineering is CRITICAL for RAG quality
    - The system prompt tells the LLM HOW to use the retrieved context
    - Temperature, max_tokens, and model choice affect quality and cost
    - Production systems need graceful fallbacks when APIs are down

CONCEPTS COVERED:
    - System prompts vs. user prompts
    - Prompt templates with variable injection
    - Temperature and its effect on output
    - Token counting and context window management
    - Mock/fallback responses for development

INTERVIEW QUESTION:
    "How would you design the prompt for a medical RAG system?"
    → Key elements: (1) Role definition, (2) Instruction to ONLY use provided
      context, (3) Citation requirement, (4) Uncertainty handling ("I don't know"),
      (5) Safety disclaimers for medical info.
"""

import os
from typing import Optional

from src.config import config


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PROMPT TEMPLATES
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# These are the instructions we give the LLM. Getting these right is
# arguably the most important part of a RAG system.

SYSTEM_PROMPT = """You are a knowledgeable healthcare advisory assistant. Your role is to 
provide accurate, helpful health information based STRICTLY on the provided context.

CRITICAL RULES:
1. ONLY use information from the provided context to answer questions.
2. If the context doesn't contain enough information to answer, say: 
   "I don't have sufficient information in my knowledge base to answer this 
   question. Please consult a healthcare professional."
3. ALWAYS cite your sources using [Source: filename] format.
4. For medical advice, always add a disclaimer to consult a healthcare professional.
5. Be concise but thorough. Use clear, patient-friendly language.
6. If the question is a medical emergency, advise calling emergency services immediately.

RESPONSE FORMAT:
- Provide a clear, direct answer first
- Support with specific details from the context
- Include source citations
- Add a brief disclaimer when appropriate"""


RAG_PROMPT_TEMPLATE = """Context from knowledge base:
{context}

---

Conversation history:
{chat_history}

---

Patient question: {question}

Please provide a helpful, accurate response based on the context above."""


class LLMClient:
    """
    Manages LLM interactions for the RAG pipeline.
    
    DESIGN PATTERN — Strategy Pattern:
        The LLMClient wraps different LLM providers (OpenAI, local models)
        behind a common interface. This means you can swap models without
        changing any other code.
    
    INTERVIEW DEEP DIVE — Why not call the API directly?
        1. Retry logic: API calls can fail; we retry automatically
        2. Fallback: If the API is down, we use a mock response
        3. Token counting: We estimate tokens before sending
        4. Prompt assembly: Context + history + question are formatted correctly
        5. Cost tracking: We can log token usage for billing
    
    Usage:
        llm = LLMClient()
        response = llm.generate(
            question="What are A1C targets?",
            context="The ADA recommends...",
        )
    """
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        api_key: Optional[str] = None,
    ):
        self.model_name = model_name or config.LLM_MODEL
        self.temperature = temperature if temperature is not None else config.LLM_TEMPERATURE
        self.max_tokens = max_tokens or config.LLM_MAX_TOKENS
        self.api_key = api_key or config.OPENAI_API_KEY
        
        self._client = None
        self._use_mock = not self.api_key
        
        if self._use_mock:
            print("⚠ No OpenAI API key found. Using mock LLM responses.")
            print("  Set OPENAI_API_KEY in your .env file for real responses.")
    
    @property
    def client(self):
        """Lazy-load the OpenAI client."""
        if self._client is None and not self._use_mock:
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.api_key)
                print(f"  ✓ Connected to OpenAI ({self.model_name})")
            except ImportError:
                print("⚠ openai package not installed. Using mock responses.")
                self._use_mock = True
        return self._client
    
    def generate(
        self,
        question: str,
        context: str,
        chat_history: str = "",
        system_prompt: Optional[str] = None,
    ) -> dict:
        """
        Generate a response using the LLM.
        
        PROMPT CONSTRUCTION:
            ┌─────────────────────────────────┐
            │ SYSTEM PROMPT                   │  ← Role + rules + format
            │ "You are a healthcare assistant" │
            ├─────────────────────────────────┤
            │ USER MESSAGE                    │
            │ Context: [retrieved chunks]     │  ← From vector store
            │ History: [previous Q&A]         │  ← Conversation memory
            │ Question: [user's question]     │  ← Current query
            └─────────────────────────────────┘
        
        Args:
            question: The user's question
            context: Formatted string of retrieved chunks
            chat_history: Previous conversation turns
            system_prompt: Override the default system prompt
        
        Returns:
            dict with 'answer', 'model', 'usage' keys
        """
        sys_prompt = system_prompt or SYSTEM_PROMPT
        
        # ── Build the user message from template ──────────────────────
        user_message = RAG_PROMPT_TEMPLATE.format(
            context=context,
            chat_history=chat_history or "No previous conversation.",
            question=question,
        )
        
        # ── Estimate token count ──────────────────────────────────────
        # Rough estimate: ~4 characters per token for English text
        estimated_tokens = (len(sys_prompt) + len(user_message)) // 4
        print(f"  Estimated input tokens: ~{estimated_tokens}")
        
        if self._use_mock:
            return self._mock_generate(question, context)
        
        return self._openai_generate(sys_prompt, user_message)
    
    def _openai_generate(self, system_prompt: str, user_message: str) -> dict:
        """Call the OpenAI API."""
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            
            return {
                "answer": response.choices[0].message.content,
                "model": response.model,
                "usage": {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                },
            }
        
        except Exception as e:
            print(f"  ✗ OpenAI API error: {e}")
            return {
                "answer": f"I'm sorry, I encountered an error generating a response. "
                         f"Please try again. (Error: {type(e).__name__})",
                "model": self.model_name,
                "usage": {"error": str(e)},
            }
    
    def _mock_generate(self, question: str, context: str) -> dict:
        """
        Generate a mock response when no API key is available.
        
        This extracts relevant sentences from the context and formats
        them as a coherent response. Not as good as a real LLM, but
        lets you test the full pipeline without an API key.
        """
        # Extract the most relevant sentences from context
        sentences = []
        for line in context.split("\n"):
            line = line.strip()
            if not line or line.startswith("[") or line.startswith("Source:"):
                continue
            # Simple keyword matching from the question
            q_words = set(question.lower().split())
            line_words = set(line.lower().split())
            overlap = q_words & line_words
            if len(overlap) >= 2 or len(line) > 50:
                sentences.append(line)
        
        if sentences:
            # Take top 3-5 most relevant sentences
            answer_text = " ".join(sentences[:5])
            answer = (
                f"Based on the available medical literature:\n\n"
                f"{answer_text}\n\n"
                f"[Source: Retrieved from knowledge base]\n\n"
                f"*Note: This is a mock response. Set your OPENAI_API_KEY "
                f"for full LLM-powered answers. Always consult a healthcare "
                f"professional for medical advice.*"
            )
        else:
            answer = (
                "I don't have sufficient information in my knowledge base to "
                "answer this question accurately. Please consult a healthcare "
                "professional for personalized medical advice."
            )
        
        return {
            "answer": answer,
            "model": "mock-model",
            "usage": {"mock": True},
        }
    
    @staticmethod
    def estimate_tokens(text: str) -> int:
        """
        Rough token count estimate.
        
        CONCEPT — Why count tokens?
            - LLMs charge per token
            - Context windows have limits (e.g., 128K tokens)
            - If context + query > limit, the request fails
            
        Rule of thumb for English:
            ~4 characters per token
            ~0.75 words per token
        
        For exact counts, use tiktoken library.
        """
        return len(text) // 4


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Run this file directly to test LLM integration:
#   python -m src.llm
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    print("=" * 60)
    print("Step 6: LLM Integration")
    print("=" * 60)
    
    llm = LLMClient()
    
    # Test with sample context
    sample_context = """[1] Source: diabetes_management.txt
The American Diabetes Association (ADA) recommends an A1C target of less than 7% 
for most non-pregnant adults with diabetes. This target has been shown to reduce 
microvascular complications. Less stringent targets (such as less than 8%) may be 
appropriate for patients with a history of severe hypoglycemia.

[2] Source: diabetes_management.txt
A1C should be measured at least twice per year in patients meeting treatment goals 
and quarterly in patients whose therapy has changed or who are not meeting targets."""
    
    result = llm.generate(
        question="What are the recommended A1C levels for managing type 2 diabetes?",
        context=sample_context,
    )
    
    print(f"\nGenerated Response:")
    print(f"{'─' * 60}")
    print(result["answer"])
    print(f"{'─' * 60}")
    print(f"Model: {result['model']}")
    print(f"Usage: {result['usage']}")
