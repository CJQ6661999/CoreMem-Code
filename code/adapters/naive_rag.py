"""
Naive RAG Baseline
==================

Retrieval: pure cosine similarity (via the unified backend's FAISS IndexFlatIP)
Compression: sliding-window hard truncation (truncate to token_budget directly)

Position in experiment design: "establishing the lower bound"
"""

import numpy as np
from typing import List, Dict
from adapters.base_adapter import BaseMemoryAdapter, _token_aware_truncate


class NaiveRAG(BaseMemoryAdapter):
    """Naive RAG: cosine similarity + sliding-window hard truncation"""

    name = "NaiveRAG"

    def __init__(self, embedding_fn=None, backend=None):
        super().__init__(embedding_fn=embedding_fn, backend=backend)
        # Backward compatibility: fall back to a local list when no backend is provided
        self._local_memories: List[Dict] = [] if backend is None else None

    def add_memory(self, turn: Dict) -> None:
        if self.backend is not None:
            self.backend.add_memory(turn)
        else:
            self._local_memories.append(turn)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        # Prefer the unified backend
        if self.backend is not None:
            if len(self.backend) == 0:
                return []
            q_emb = self.embedding_fn(query)
            results = self.backend.vector_search(q_emb, top_k)
            return [self.backend.get_memory(i) for i, _ in results]

        # Fallback: local list + numpy cosine similarity
        if not self._local_memories:
            return []
        if self.embedding_fn is None:
            return [m for m in self._local_memories if query.lower() in m.get("text", "").lower()][:top_k]

        q_emb = self.embedding_fn(query)
        q_norm = q_emb / (np.linalg.norm(q_emb) + 1e-8)

        scores = []
        for m in self._local_memories:
            m_emb = m.get("embedding")
            if m_emb is None:
                scores.append(0.0)
                continue
            m_norm = m_emb / (np.linalg.norm(m_emb) + 1e-8)
            scores.append(float(np.dot(m_norm, q_norm)))

        top_idx = np.argsort(scores)[-top_k:][::-1]
        return [self._local_memories[i] for i in top_idx]

    def compress(self, context: str, token_budget: int) -> str:
        """Sliding-window hard truncation: keep exactly the first token_budget tokens using the same tokenizer as count_tokens"""
        return _token_aware_truncate(context, token_budget)

    def reset(self) -> None:
        if self.backend is None and self._local_memories is not None:
            self._local_memories.clear()
