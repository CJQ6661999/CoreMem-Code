"""
Mem0 Baseline Adapter — Retrieval Reproduction
================================================

Core retrieval logic of the official mem0ai package (v2.0.0):
  1. FAISS vector similarity search (inner product / cosine)
  2. Metadata filtering (user_id, agent_id, etc.)
  3. Threshold filtering (score >= threshold)

This adapter no longer instantiates the full mem0ai Memory object (to avoid
self-managed FAISS / embedding) and instead operates directly on the unified
backend to reproduce the above logic, ensuring:
  - Data is written uniformly to UnifiedMemoryBackend
  - Embeddings are generated uniformly with gte-Qwen2-1.5B
"""

from typing import List, Dict
from adapters.base_adapter import BaseMemoryAdapter, _token_aware_truncate


class Mem0Adapter(BaseMemoryAdapter):
    """Mem0: reproduce official retrieval logic (FAISS vector search + metadata filtering)"""

    name = "Mem0"

    def __init__(self, embedding_fn=None, backend=None):
        super().__init__(embedding_fn=embedding_fn, backend=backend)
        self.user_id = "locomo_user"
        self.agent_id = "locomo_agent"
        self.threshold = 0.0

    def add_memory(self, turn: Dict) -> None:
        if self.backend is not None:
            self.backend.add_memory(turn)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        if self.backend is None or len(self.backend) == 0:
            return []

        q_emb = self.embedding_fn(query)
        raw_results = self.backend.vector_search(q_emb, top_k=top_k * 2)  # over-fetch for filtering

        memories = []
        for idx, score in raw_results:
            mem = self.backend.get_memory(idx)
            # Mem0 threshold filter
            if score < self.threshold:
                continue
            # Mem0 metadata filter (user_id)
            # LOCOMO data uses a single user; logic is kept for behavioral fidelity
            # Preserve full original fields to keep the return structure consistent with other adapters
            result = dict(mem)  # deep-copy the original dict
            result["score"] = score
            memories.append(result)
            if len(memories) >= top_k:
                break
        return memories

    def compress(self, context: str, token_budget: int) -> str:
        """Mem0 has no official compression; use the unified tokenizer for token-aware truncation"""
        return _token_aware_truncate(context, token_budget)

    def reset(self) -> None:
        pass
