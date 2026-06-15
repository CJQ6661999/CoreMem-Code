"""
Base Memory Adapter — Interface that all baselines and Ours must implement
==========================================================================

Experiment design requirements:
    - add_memory: persist a dialogue turn to memory (write uniformly to UnifiedMemoryBackend)
    - retrieve: return top-k relevant memories for a query (each method implements its own strategy)
    - compress: compress long context to within token_budget tokens
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Optional

# ---------------------------------------------------------------------------
# Shared utility: token-aware truncation (ensures all baselines use the same length standard)
# ---------------------------------------------------------------------------
_tokenizer_instance = None


def _get_shared_tokenizer():
    """Lazily load the gte-qwen2 tokenizer for reuse by all baselines."""
    global _tokenizer_instance
    if _tokenizer_instance is not None:
        return _tokenizer_instance
    try:
        from transformers import AutoTokenizer
        from src.config import settings
        model_path = settings['models']['embedding_path']
        _tokenizer_instance = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=True
        )
    except Exception:
        _tokenizer_instance = False
    return _tokenizer_instance


def _token_aware_truncate(context: str, token_budget: int) -> str:
    """
    Truncate text to exactly token_budget tokens.
    Prefer the shared tokenizer (gte-qwen2) for precise counting;
    fall back to character estimation (1 token ~ 4 chars) on failure.
    Eliminates the "baseline word-count cheating" issue caused by old word-split truncation.
    """
    if not context or not context.strip():
        return ""
    tokenizer = _get_shared_tokenizer()
    if tokenizer is not False:
        tokens = tokenizer.encode(context, add_special_tokens=False)
        if len(tokens) <= token_budget:
            return context
        truncated = tokenizer.decode(tokens[:token_budget], skip_special_tokens=True)
        return truncated
    # Fallback: character-based estimation
    max_chars = token_budget * 4
    if len(context) <= max_chars:
        return context
    truncated = context[:max_chars]
    last_space = truncated.rfind(' ')
    if last_space > 0:
        truncated = truncated[:last_space]
    return truncated


class BaseMemoryAdapter(ABC):
    """Abstract base class for memory-system adapters."""

    name: str = "base"

    def __init__(self, embedding_fn=None, backend=None):
        """
        Args:
            embedding_fn: callable(text) -> np.ndarray, unified embedding generator
            backend: UnifiedMemoryBackend instance, shared storage layer for all methods
        """
        self.embedding_fn = embedding_fn
        self.backend = backend

    @abstractmethod
    def add_memory(self, turn: Dict) -> None:
        """
        Add a dialogue turn to memory.
        If backend is not None, write to backend first to ensure data consistency.
        """
        pass

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Retrieve relevant memories for a query.
        Each subclass implements its own retrieval strategy (traditional or ours).

        Args:
            query: user question
            top_k: number of results to return

        Returns:
            List[Dict]: memory list, each item must contain at least "id" and "text"
        """
        pass

    @abstractmethod
    def compress(self, context: str, token_budget: int) -> str:
        """
        Compress context to within token_budget tokens.

        Args:
            context: original long text
            token_budget: target token count

        Returns:
            str: compressed text
        """
        pass

    def reset(self) -> None:
        """Reset memory (for cleanup between experimental runs). If a backend reference is held, it is usually reset externally."""
        pass

    def get_stats(self) -> Dict:
        """Return system statistics."""
        return {}
