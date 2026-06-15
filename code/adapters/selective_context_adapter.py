"""
Selective-Context Adapter
=========================

Wraps the token-level Selective-Context compressor behind the same interface as LLMLingua2Adapter.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from adapters.base_adapter import BaseMemoryAdapter, _token_aware_truncate


class SelectiveContextAdapter(BaseMemoryAdapter):
    """Selective-Context compression adapter.

    The underlying model is lazily loaded via model_cache (defaults to the distiller_path in config).
    """

    name = "SelectiveContext"

    def __init__(self, embedding_fn=None, backend=None, model_path: str = None):
        super().__init__(embedding_fn=embedding_fn, backend=backend)
        self._model_path = model_path
        self._compressor = None

    def _ensure_compressor(self):
        if self._compressor is not None:
            return
        try:
            from evaluator.model_cache import ModelCache
            if self._model_path:
                self._compressor = ModelCache.get_selective_context_compressor(self._model_path)
            else:
                from src.config import settings
                model_path = settings["models"]["distiller_path"]
                self._compressor = ModelCache.get_selective_context_compressor(model_path)
            print(f"[SelectiveContext] Token-level compressor ready")
        except Exception as e:
            print(f"[SelectiveContext] Load failed ({e}), fallback to truncation")
            self._compressor = None

    def add_memory(self, memory: dict):
        if self.backend is not None:
            self.backend.add_memory(memory)

    def retrieve(self, query: str, top_k: int = 10):
        if self.backend is not None:
            if len(self.backend) == 0:
                return []
            q_emb = self.embedding_fn(query)
            results = self.backend.vector_search(q_emb, top_k)
            return [self.backend.get_memory(i) for i, _ in results]
        return []

    def compress(self, context: str, token_budget: int) -> str:
        """Invoke Selective-Context compression; fall back to truncation on failure."""
        if not context.strip():
            return ""
        self._ensure_compressor()
        if self._compressor is not None:
            try:
                result = self._compressor.compress(context, token_budget=token_budget)
                return result["compressed_text"]
            except Exception as e:
                print(f"[SelectiveContext] Compression failed ({e}), fallback to truncation")
        return _token_aware_truncate(context, token_budget)

    def reset(self):
        pass
