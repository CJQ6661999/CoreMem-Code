"""
LLMLingua-2 Baseline Adapter
============================

Retrieval: reuse the unified backend's FAISS cosine similarity (same as NaiveRAG)
Compression: invoke microsoft/llmlingua-2 for compression

Key modifications:
  - Do not load the LLMLingua-2 model at construction time (avoid loading during unrelated experiment steps)
  - Lazily load via ModelCache on the first compress() call
  - ModelCache guarantees LLMLingua-2 is loaded only once per process
"""

from typing import List, Dict
from adapters.base_adapter import BaseMemoryAdapter, _token_aware_truncate


class LLMLingua2Adapter(BaseMemoryAdapter):
    """LLMLingua-2: compression based on large-model black-box heuristics"""

    name = "LLMLingua2"

    def __init__(self, embedding_fn=None, backend=None):
        super().__init__(embedding_fn=embedding_fn, backend=backend)
        self._compressor = None  # lazy load; do not touch the model at construction time

    def _ensure_compressor(self):
        """Lazily load LLMLingua-2 on demand."""
        if self._compressor is None:
            try:
                from evaluator.model_cache import ModelCache
                from src.config import settings
                import os
                model_path = settings['models']['llmlingua_path']
                # Convert relative path to absolute path w.r.t. the project root
                if model_path.startswith('./') or model_path.startswith('.\\'):
                    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                    model_path = os.path.join(project_root, model_path[2:])
                self._compressor = ModelCache.get_llmlingua_compressor(model_path)
                print("[LLMLingua2Adapter] LLMLingua-2 ready (from ModelCache)")
            except Exception as e:
                print(f"[LLMLingua2Adapter] LLMLingua-2 not available ({e}), using fallback truncation")
                self._compressor = None

    def add_memory(self, turn: Dict) -> None:
        if self.backend is not None:
            self.backend.add_memory(turn)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        """Reuse the unified backend's FAISS retrieval logic."""
        if self.backend is None or len(self.backend) == 0:
            return []
        if self.embedding_fn is None:
            return self.backend.memories[:top_k]

        q_emb = self.embedding_fn(query)
        results = self.backend.vector_search(q_emb, top_k)
        return [self.backend.get_memory(i) for i, _ in results]

    def compress(self, context: str, token_budget: int) -> str:
        """Invoke LLMLingua-2 compression; fall back to truncation on failure."""
        if not context.strip():
            return ""

        self._ensure_compressor()
        estimated_tokens = max(1, len(context) // 4)

        if self._compressor is not None:
            try:
                ratio = min(1.0, token_budget / max(estimated_tokens, 1))
                result = self._compressor.compress_prompt(
                    context,
                    rate=ratio,
                    force_tokens=["\n", ":"],
                )
                compressed = result["compressed_prompt"]
                # Re-truncate to ensure it does not exceed the budget (use the unified tokenizer to prevent word-based cheating)
                return _token_aware_truncate(compressed, token_budget)
            except Exception as e:
                print(f"[LLMLingua2Adapter] Compression failed ({e}), fallback to truncation")

        # Fallback: use the unified tokenizer for token-aware truncation
        return _token_aware_truncate(context, token_budget)

    def reset(self) -> None:
        pass
