import re
import math
import asyncio
from typing import List, Dict, Tuple, Any
from backend.agents.base_agent import BaseAgent
from backend.llm_provider import call_llm_stream

# =====================================================================
# THE RAG (RETRIEVAL-AUGMENTED GENERATION) AGENT PATTERN
# =====================================================================
# RAG links LLMs with proprietary knowledge bases.
# While libraries like LangChain or LlamaIndex hide the internals,
# this agent implements a complete, transparent, zero-dependency RAG engine:
# 1. Document Corpus: A local database of text chunks.
# 2. Text Preprocessing: Cleans queries and document blocks.
# 3. Count Vectorizer & Cosine Similarity: A mathematical vector similarity
#    search written in pure Python (no numpy, no PyTorch, no ChromaDB).
# 4. Context Stuffing: Injecting retrieved text chunks into the prompt.
# 5. Citation Generation: Instructing the LLM to prove its claims.

# Educational Knowledge Base: Simulated company handbook documents
KNOWLEDGE_BASE = [
    {
        "source": "leave_policy.md",
        "content": "All full-time employees are entitled to 20 days of paid annual leave per calendar year. Paid leave accumulates monthly at a rate of 1.66 days. Unused leave can carry over to the next year up to a maximum of 5 days."
    },
    {
        "source": "leave_policy.md",
        "content": "Sick leave requests exceeding 3 consecutive days require a signed medical certificate from a registered physician to be submitted to HR. Employees receive up to 10 days of fully paid sick leave annually."
    },
    {
        "source": "travel_policy.md",
        "content": "Business travel expenses must be pre-approved by the department manager. Meals are reimbursable up to a daily limit of $75. Receipts are mandatory for all transactions exceeding $25."
    },
    {
        "source": "travel_policy.md",
        "content": "Flights for domestic business travel must be booked in economy class at least 14 days in advance. International travel exceeding 6 hours is eligible for premium economy booking upon manager authorization."
    },
    {
        "source": "security_policy.md",
        "content": "Passwords for company accounts must contain at least 12 characters, including numbers, symbols, uppercase, and lowercase letters. Multi-factor authentication (MFA) is mandatory for accessing the internal intranet."
    }
]

RAG_SYSTEM_PROMPT = """You are a helpful knowledge base assistant. Answer the user's question using ONLY the provided document snippets inside the Context block.
If the context does not contain the answer, say "I cannot find the answer in the provided documents."
You MUST cite the source document name for every fact you mention. Example: "Paid leave is 20 days per year [leave_policy.md]."
Keep your response professional and directly aligned with the context."""

class RAGAgent(BaseAgent):
    """
    Implements document chunk retrieval via cosine similarity and context-augmented answering.
    """
    def __init__(self, event_queue: asyncio.Queue):
        super().__init__(event_queue)

    async def run(self, prompt: str) -> str:
        """
        Executes RAG flow: Retrieval -> Prompt Stuffing -> Answer Generation
        """
        await self.log_step(f"Initializing RAG Agent. Question: '{prompt}'", "rag_init") # [rag_init]

        # -------------------------------------------------------------
        # STEP 1: RETRIEVAL VIA PURE PYTHON COSINE SIMILARITY
        # -------------------------------------------------------------
        await self.log_step("Preprocessing query and search corpus...", "rag_preprocess") # [rag_preprocess]
        
        # Tokenize query into words (lowercase, alphanumeric)
        query_words = self._tokenize(prompt) # [rag_preprocess]
        
        matches = []
        # Calculate similarity between query and each text block in our knowledge base
        for index, doc in enumerate(KNOWLEDGE_BASE):
            doc_words = self._tokenize(doc["content"]) # [rag_preprocess]
            similarity = self._cosine_similarity(query_words, doc_words) # [rag_preprocess]
            matches.append((similarity, doc["source"], doc["content"])) # [rag_preprocess]
            
        # Sort matches in descending order of similarity
        matches.sort(key=lambda x: x[0], reverse=True)
        
        # Select the top 2 matching document snippets
        top_matches = [m for m in matches if m[0] > 0.05][:2]
        
        if not top_matches:
            await self.log_step("No relevant document matches found (similarity score below threshold).", "rag_retrieve") # [rag_retrieve]
            context_block = "No relevant context found."
        else:
            await self.log_step(f"Successfully retrieved {len(top_matches)} relevant snippet(s).", "rag_retrieve") # [rag_retrieve]
            # Log each retrieved snippet to the console
            for sim, src, content in top_matches:
                await self.log_step(f"Match [{src}] (Score: {sim:.3f}): '{content[:60]}...'", "rag_retrieve") # [rag_retrieve]
                
            # Build the context string to inject into the LLM prompt
            context_block = "\n\n".join([f"Source: {src}\nContent: {content}" for _, src, content in top_matches]) # [rag_retrieve]

        # -------------------------------------------------------------
        # STEP 2: CONTEXT STUFFING & PROMPT CONSTRUCTION
        # -------------------------------------------------------------
        # We wrap the user's question with the retrieved documents.
        rag_prompt = (
            f"Context Snippets:\n"
            f"-----------------\n"
            f"{context_block}\n"
            f"-----------------\n\n"
            f"Question: {prompt}\n"
            f"Answer:"
        )
        
        await self.log_step("Injecting context into prompt. Querying LLM...", "rag_call_llm") # [rag_call_llm]
        await asyncio.sleep(1.0) # Visual pause

        # -------------------------------------------------------------
        # STEP 3: GENERATING RESPONSE WITH CITATIONS
        # -------------------------------------------------------------
        generation_buffer = []
        async def token_handler(token: str):
            generation_buffer.append(token)
            # Stream response to UI
            await self.send_token(token, "rag_call_llm") # [rag_call_llm]

        answer = await call_llm_stream(
            prompt=rag_prompt,
            system_prompt=RAG_SYSTEM_PROMPT,
            stream_callback=token_handler
        ) # [rag_call_llm]
        
        await self.log_step("RAG response generated.", "rag_finished") # [rag_finished]
        
        # Combine retrieved details and final answer to show the workflow in the terminal
        sources_used = ", ".join(list(set([src for _, src, _ in top_matches]))) if top_matches else "None"
        transcript = (
            f"### [Retrieved Sources]\n{sources_used}\n\n"
            f"### [Context Block Supplied]\n{context_block}\n\n"
            f"### [Generated Answer]\n{answer}"
        )
        return transcript

    # =====================================================================
    # MATHEMATICAL VECTOR MATCHING (COSINE SIMILARITY IN PURE PYTHON)
    # =====================================================================
    # A vector space model represents texts as count vectors of words:
    # A = [word1_count, word2_count, ...]
    # Cosine Similarity = (A . B) / (||A|| * ||B||)

    def _tokenize(self, text: str) -> List[str]:
        """Converts text to lowercase and splits into alphabetic word tokens."""
        return re.findall(r"\b[a-z0-9]+\b", text.lower())

    def _cosine_similarity(self, words1: List[str], words2: List[str]) -> float:
        """
        Calculates cosine similarity between two lists of word tokens.
        """
        # 1. Build term frequency (TF) dictionaries
        tf1: Dict[str, int] = {}
        tf2: Dict[str, int] = {}
        
        for w in words1: tf1[w] = tf1.get(w, 0) + 1
        for w in words2: tf2[w] = tf2.get(w, 0) + 1
        
        # Get the set of all unique words across both documents
        unique_words = set(tf1.keys()).union(set(tf2.keys()))
        
        # 2. Compute the Dot Product (numerator)
        # Dot Product = Sum(count1 * count2) for each word
        dot_product = 0.0
        for w in unique_words:
            dot_product += tf1.get(w, 0) * tf2.get(w, 0)
            
        # 3. Compute Vector Magnitudes (denominator)
        # Magnitude = SquareRoot(Sum(count^2))
        sum_sq1 = sum([count**2 for count in tf1.values()])
        sum_sq2 = sum([count**2 for count in tf2.values()])
        
        magnitude1 = math.sqrt(sum_sq1)
        magnitude2 = math.sqrt(sum_sq2)
        
        # Handle zero division for empty inputs
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0
            
        # Cosine Similarity formula
        return dot_product / (magnitude1 * magnitude2)
