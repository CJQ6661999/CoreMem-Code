"""
MemoryOS Baseline Adapter — Retrieval Reproduction
===================================================

Core retrieval logic of the official memoryos-pypi package:
  1. Short-term: directly take the most recent N entries (in this dataset, usually already overflowed to mid-term)
  2. Mid-term:
     a. Session-level: compute a summary_embedding (mean of page embeddings) for each session,
        take the dot product with the query, and filter by segment_similarity_threshold
     b. Page-level: within the passed sessions, take the dot product of the query with each page embedding,
        and filter by page_similarity_threshold
     c. Cross-session top-k pages (global heap sort)
  3. Long-term: knowledge FAISS (LOCOMO is dialogue-centric so the knowledge base has limited impact; simplified and omitted)

This adapter forgoes the full MemoryOS object (to avoid self-managed storage and LLM calls)
and operates directly on the unified backend to reproduce the mid-term retrieval logic above, ensuring:
  - Data is written uniformly to UnifiedMemoryBackend
  - Embeddings are generated uniformly with gte-Qwen2-1.5B
"""

import numpy as np
from typing import List, Dict
from adapters.base_adapter import BaseMemoryAdapter, _token_aware_truncate


class MemoryOSAdapter(BaseMemoryAdapter):
    """MemoryOS: reproduce official mid-term retrieval logic (session summary -> page -> cross-session ranking)"""

    name = "MemoryOS"

    def __init__(self, embedding_fn=None, backend=None):
        super().__init__(embedding_fn=embedding_fn, backend=backend)
        self.segment_similarity_threshold = 0.1
        self.page_similarity_threshold = 0.1
        self.top_k_sessions = 5

    def add_memory(self, turn: Dict) -> None:
        if self.backend is not None:
            self.backend.add_memory(turn)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        if self.backend is None or len(self.backend) == 0:
            return []

        q_emb = self.embedding_fn(query)
        q_norm = q_emb / (np.linalg.norm(q_emb) + 1e-8)

        # Group by session_id
        sessions: Dict[str, List[int]] = {}
        for idx, mem in enumerate(self.backend.memories):
            sid = mem.get("session_id", "default")
            sessions.setdefault(sid, []).append(idx)

        if not sessions:
            return []

        # ---- Session-level search ----
        session_scores = []
        embs_matrix = self.backend.embeddings_matrix
        for sid, idxs in sessions.items():
            session_embs = embs_matrix[idxs]
            summary_emb = session_embs.mean(axis=0)
            summary_norm = summary_emb / (np.linalg.norm(summary_emb) + 1e-8)
            score = float(np.dot(summary_norm, q_norm))
            if score >= self.segment_similarity_threshold:
                session_scores.append((sid, score))

        if not session_scores:
            return []

        # Dynamically adjust the number of sessions so there is enough material for top_k
        dynamic_top_sessions = max(self.top_k_sessions, top_k // 2)
        session_scores.sort(key=lambda x: x[1], reverse=True)
        selected_sessions = session_scores[:dynamic_top_sessions]

        # ---- Page-level search ----
        all_pages = []  # List[(idx, page_score)]
        for sid, _ in selected_sessions:
            for idx in sessions[sid]:
                page_emb = embs_matrix[idx]
                page_norm = page_emb / (np.linalg.norm(page_emb) + 1e-8)
                score = float(np.dot(page_norm, q_norm))
                if score >= self.page_similarity_threshold:
                    all_pages.append((idx, score))

        if not all_pages:
            return []

        # Global top-k pages (cross-session heap sort)
        all_pages.sort(key=lambda x: x[1], reverse=True)
        top_pages = all_pages[:top_k]

        results = []
        for idx, score in top_pages:
            mem = self.backend.get_memory(idx)
            # Preserve full original fields to keep the return structure consistent with other adapters
            result = dict(mem)
            result["score"] = score
            results.append(result)
        return results

    def compress(self, context: str, token_budget: int) -> str:
        """MemoryOS has no official compression; use the unified tokenizer for token-aware truncation"""
        return _token_aware_truncate(context, token_budget)

    def reset(self) -> None:
        pass
