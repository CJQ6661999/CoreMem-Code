"""
CoreMem Adapter — Main integration layer for the CoreMem memory system.
=======================================================================

This module wraps the core algorithms from src/ into a unified adapter:
- Retrieval: src.local_memory_engine.riemannian_retriever_v3.RiemannianRetrieverV3
- Compression: src.distillation_service.fd_distiller_api_v3.FisherCompressorV3

Design highlights:
  - All memory data is persisted via UnifiedMemoryBackend.
  - At retrieval time, embeddings_matrix is read from the backend to build
    the Riemannian index on-the-fly.
  - Uses V3 (adaptive + hybrid) retrieval mode.
  - Supports session-wise compression for very long contexts.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from typing import List, Dict, Optional, Callable

from adapters.base_adapter import BaseMemoryAdapter, _token_aware_truncate


class CoreMem(BaseMemoryAdapter):
    """
    CoreMem: Riemannian-manifold retrieval + Fisher-curvature compression.

    This is the primary adapter used in end-to-end experiments. It combines
    an information-geometric retriever with a theoretically grounded token
    distillation compressor.
    """

    name = "CoreMem"

    def __init__(
        self,
        embedding_fn: Optional[Callable] = None,
        backend=None,
        riemannian_rank: int = 8,
        fisher_retain_ratio: float = 0.5,
        device: str = "cuda",
        alpha: float = 0.5,
        max_rank: int = 64,
        var_threshold: float = 0.95,
        norm_method: str = "minmax",
        fisher_version: str = "v3",
        distiller_path: str = None,
        protection_config: dict = None,
    ):
        super().__init__(embedding_fn=embedding_fn, backend=backend)
        self.riemannian_rank = riemannian_rank
        self.fisher_retain_ratio = fisher_retain_ratio
        self.device = device
        self.alpha = alpha
        self.max_rank = max_rank
        self.var_threshold = var_threshold
        self.norm_method = norm_method
        self.fisher_version = fisher_version
        self.distiller_path = distiller_path
        self.protection_config = protection_config

        # Lazy initialization — heavy models are loaded only on first use
        self._retriever = None
        self._compressor = None

    def _ensure_retriever(self):
        """Lazy-load the Riemannian retriever (V3 adaptive)."""
        if self._retriever is None:
            from src.local_memory_engine.riemannian_retriever_v3 import RiemannianRetrieverV3
            self._retriever = RiemannianRetrieverV3(
                max_rank=self.max_rank,
                var_threshold=self.var_threshold,
                eps=None,  # V3 uses adaptive epsilon estimation
                alpha=self.alpha,
                norm_method=self.norm_method,
                device=self.device,
            )

    def _ensure_compressor(self):
        """Lazy-load the Fisher-guided compressor (V1/V2/V3)."""
        if self._compressor is None:
            try:
                if self.distiller_path:
                    model_path = self.distiller_path
                else:
                    from src.config import settings
                    model_path = settings['models']['distiller_path']

                if self.fisher_version == "v3":
                    from evaluator.model_cache import ModelCache
                    self._compressor = ModelCache.get_fisher_compressor_v3(
                        model_path, protection_config=self.protection_config
                    )
                    print(f"[CoreMem] FisherCompressor V3 ready (model={model_path}, protection={self.protection_config})")
                else:
                    from evaluator.model_cache import ModelCache
                    self._compressor = ModelCache.get_fisher_compressor_v2(model_path)
                    print(f"[CoreMem] FisherCompressor V2 ready (model={model_path})")
            except Exception as e:
                print(f"[CoreMem] FisherCompressor load failed ({e}), using fallback truncation")
                self._compressor = None

    def add_memory(self, turn: Dict) -> None:
        """Add a dialogue turn to the backend and invalidate the retriever index."""
        if self.backend is not None:
            self.backend.add_memory(turn)
        # Invalidate cached retriever because the memory set changed
        self._retriever = None

    def _build_index(self):
        """Build (or rebuild) the Riemannian index from the current backend state."""
        self._ensure_retriever()
        if self.backend is None or len(self.backend) == 0:
            return
        embs = self.backend.embeddings_matrix
        if embs is None or len(embs) == 0:
            return
        memories = self.backend.get_all_memories()
        # V3 automatically selects dynamic rank based on cumulative variance
        self._retriever.build_index(memories, embeddings=embs)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Retrieve top-k relevant memories for a query.

        Args:
            query: User query string.
            top_k: Number of memories to retrieve.

        Returns:
            List of memory dictionaries enriched with retrieval score and mode.
        """
        if self.backend is None or len(self.backend) == 0:
            return []
        if self.embedding_fn is None:
            return self.backend.memories[:top_k]

        self._build_index()
        q_emb = self.embedding_fn(query)
        return self._retriever.retrieve(q_emb, top_k=top_k)

    def compress(self, context: str, token_budget: int) -> str:
        """
        Compress a context string to a given token budget.

        Falls back to token-aware truncation if the compressor is unavailable.
        """
        if not context.strip():
            return ""
        self._ensure_compressor()
        if self._compressor is None:
            return _token_aware_truncate(context, token_budget)
        # Pass exact token_budget to fix length-alignment bugs in earlier versions
        result = self._compressor.compress(context, token_budget=token_budget)
        return result["compressed_text"]

    def compress_sessions(
        self,
        session_texts: List[str],
        total_budget: int = None,
        retain_ratio: float = None,
    ) -> str:
        """
        Session-level compression: compress each session independently, then concatenate.

        Key insight: for very long contexts (e.g. 1617 tokens), splitting by session
        reduces computational complexity from O(N^2) to sum_i O(n_i^2), yielding
        significant speed-ups. Sessions are natural semantic boundaries, so this
        preserves intra-session structure.

        Args:
            session_texts: List of session texts in chronological order.
            total_budget: Total token budget (mutually exclusive with retain_ratio).
            retain_ratio: Per-session retention ratio [0, 1] (mutually exclusive
                with total_budget). Defaults to self.fisher_retain_ratio if both
                are None.
        """
        if not session_texts:
            return ""
        self._ensure_compressor()
        if self._compressor is None:
            # Fallback: simple concatenation followed by truncation
            combined = "\n\n".join(session_texts)
            if total_budget is not None:
                return _token_aware_truncate(combined, total_budget)
            return combined

        tokenizer = self._compressor.tokenizer

        # Count tokens per session
        session_token_counts = []
        for text in session_texts:
            n = len(tokenizer.encode(text, add_special_tokens=False))
            session_token_counts.append(n)
        total_tokens = sum(session_token_counts)

        if total_tokens == 0:
            return ""

        # Determine retention ratio
        if retain_ratio is not None:
            rr = max(0.0, min(1.0, retain_ratio))
        elif total_budget is not None:
            rr = min(1.0, total_budget / total_tokens)
        else:
            rr = self.fisher_retain_ratio

        # Compress each session individually
        results = []
        for text, n_tokens in zip(session_texts, session_token_counts):
            if not text.strip():
                continue
            session_budget = max(3, int(n_tokens * rr))
            if n_tokens <= session_budget:
                # Short sessions need no compression
                results.append(text)
            else:
                result = self._compressor.compress(text, token_budget=session_budget)
                results.append(result["compressed_text"])

        return "\n\n".join(results)

    def reset(self) -> None:
        """Reset retriever and release compressor GPU memory."""
        self._retriever = None
        if self._compressor is not None:
            try:
                if self.fisher_version == "v3":
                    from evaluator.model_cache import ModelCache
                    model_path = self.distiller_path
                    if not model_path:
                        from src.config import settings
                        model_path = settings['models']['distiller_path']
                    ModelCache.clear_fisher_v3(model_path)
                elif self.fisher_version == "v2":
                    from evaluator.model_cache import ModelCache
                    model_path = self.distiller_path
                    if not model_path:
                        from src.config import settings
                        model_path = settings['models']['distiller_path']
                    if model_path in ModelCache._fisher_compressor_v2:
                        compressor = ModelCache._fisher_compressor_v2[model_path]
                        if hasattr(compressor, 'model') and compressor.model is not None:
                            compressor.model.cpu()
                        del ModelCache._fisher_compressor_v2[model_path]
                        import gc, torch
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                            torch.cuda.empty_cache()
            except Exception as e:
                print(f"[CoreMem] Warning: failed to release compressor: {e}")
            self._compressor = None

    def get_stats(self) -> Dict:
        stats = {}
        if self._retriever is not None:
            stats.update(self._retriever.get_stats())
        return stats


class CoreMemRetrieveOnly(CoreMem):
    """
    CoreMem retrieval-only variant: uses Riemannian retrieval but no Fisher compression.

    This adapter passes context through unchanged, allowing isolation of the
    retrieval contribution in end-to-end ablation studies.
    """

    name = "CoreMem-Retrieve-Only"

    def compress(self, context: str, token_budget: int) -> str:
        return context  # No compression — pass original text through
