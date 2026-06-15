"""
Riemannian Retriever V3 — Adaptive eps, Query-Aware Centering, Dynamic Rank, Hybrid Metric
===========================================================================================

This is the V3 Riemannian retriever with adaptive eps, query-aware centering,
dynamic rank selection, and a hybrid cosine+Riemannian metric.

Mathematical foundations:
    1. Fisher-Rao metric: Measures distance on a statistical manifold using
       the inverse of the empirical variance diagonal as the local metric tensor.
    2. Woodbury acceleration: Low-rank correction of the full precision matrix
       via SVD, reducing O(d^3) inversion to O(d * r^2) where r << d.
    3. SVD-based low-rank correction: The covariance is approximated by
       centered embeddings projected onto the top singular vectors; the
       Woodbury identity then gives the exact inverse of (D + U V U^T).

Key improvements over V2:
    1. Adaptive eps: Automatically estimates the optimal smoothing constant
       from the empirical variance distribution.
    2. Query-aware centering: Query and memory embeddings are jointly centered
       and L2-normalized on the hypersphere before scoring.
    3. Dynamic rank: Truncates SVD according to cumulative variance explained
       (default 95%), capped at max_rank.
    4. Hybrid metric: score = alpha * cosine + (1-alpha) * rie, supporting
       pure cosine, pure Riemannian, or any blended mode.
"""

import time
from typing import List, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F


class RiemannianRetrieverV3:
    """
    Riemannian manifold retriever V3 — Adaptive eps, Query-Aware centering,
    Dynamic rank selection, and Hybrid cosine+Riemannian scoring.

    The retriever builds a Fisher-Rao metric over normalized memory embeddings.
    At query time it scores each memory by a convex combination of standard
    cosine similarity and a Riemannian inner product computed with Woodbury
    low-rank correction.

    Args:
        max_rank: Maximum rank for the SVD low-rank correction (default 100).
        var_threshold: Cumulative variance-explained threshold for dynamic
            rank truncation (default 0.95).
        eps: Smoothing constant lambda; if None it is estimated automatically
            from the empirical variances.
        alpha: Cosine blending weight in [0, 1]; 0 = pure Riemannian,
            1 = pure cosine, 0.5 = equal mixture.
        norm_method: Score normalization method before blending — "minmax"
            or "zscore".
        device: PyTorch compute device; defaults to CUDA if available.
    """

    def __init__(
        self,
        max_rank: int = 100,
        var_threshold: float = 0.95,
        eps: Optional[float] = None,
        alpha: float = 0.5,
        norm_method: str = "minmax",
        device: Optional[str] = None,
    ):
        self.max_rank = max_rank
        self.var_threshold = var_threshold
        self.eps = eps
        self.alpha = alpha
        self.norm_method = norm_method
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

        # Precomputed matrices for the Woodbury low-rank correction
        self.d_inv: Optional[torch.Tensor] = None
        self.u: Optional[torch.Tensor] = None
        self.u_m_inv: Optional[torch.Tensor] = None
        self.mem_mean: Optional[torch.Tensor] = None

        # Cached data
        self._candidate_memories: Optional[List[Dict]] = None
        self._embeddings: Optional[torch.Tensor] = None
        self._embeddings_norm: Optional[torch.Tensor] = None

        self.diagnostics: Dict = {}
        self.stats = {"build_time_ms": 0.0, "retrieval_count": 0, "total_time_ms": 0.0}

    @staticmethod
    def estimate_eps(variances: torch.Tensor) -> float:
        """
        Adaptively estimate eps from the empirical variance distribution.

        Strategy: eps = mean(variances) * 10
        Rationale: Full LOCMO experiments show that when eps ~ mean(v)*10,
        the d_inv max/min ratio is approximately 2x, yielding performance
        closest to the cosine baseline while retaining mild anisotropy.

        Args:
            variances: Per-dimension empirical variances of normalized embeddings.

        Returns:
            The estimated scalar smoothing constant.
        """
        return float(variances.mean()) * 10.0

    def build_index(
        self,
        candidate_memories: List[Dict],
        embeddings: Optional[np.ndarray] = None,
    ) -> Dict[str, any]:
        """
        Build the Riemannian retrieval index V3.

        Steps:
            1. Extract and normalize the memory embedding matrix.
            2. Compute per-dimension empirical variances on the hypersphere.
            3. Estimate eps if not provided; build diagonal inverse metric D^{-1}.
            4. Record the global mean for query-aware centering.
            5. Perform SVD on centered embeddings.
            6. Dynamically truncate rank by cumulative variance explained.
            7. Precompute the Woodbury M^{-1} term for fast scoring.

        Args:
            candidate_memories: List of memory dicts, each containing an
                "embedding" numpy array.
            embeddings: Optional pre-stacked embedding matrix of shape [N, d].
                If None, embeddings are extracted from candidate_memories.

        Returns:
            A diagnostics dictionary with index statistics.
        """
        t0 = time.time()
        self._candidate_memories = candidate_memories

        # 1. Extract embedding matrix [N, d]
        if embeddings is None:
            embeddings = np.stack([m["embedding"] for m in candidate_memories])
        memory_embs = torch.from_numpy(embeddings).float().to(self.device)
        self._embeddings = memory_embs
        n, d = memory_embs.shape

        # 2. L2 normalize and compute empirical variances (statistics on the hypersphere)
        mem_norm = F.normalize(memory_embs, p=2, dim=1)
        self._embeddings_norm = mem_norm
        variances = torch.var(mem_norm, dim=0, unbiased=False)

        # 3. Adaptive eps
        if self.eps is None:
            self.eps = self.estimate_eps(variances)
        d_diag = variances + self.eps
        self.d_inv = 1.0 / d_diag

        # 4. Record global mean (used for query centering)
        self.mem_mean = mem_norm.mean(dim=0)

        # 5. SVD decomposition (q = max_rank)
        centered = mem_norm - self.mem_mean.unsqueeze(0)
        q = min(self.max_rank, max(1, n - 1))
        old_rng = torch.get_rng_state()
        try:
            torch.manual_seed(42)
            _, s, v = torch.pca_lowrank(centered, q=q, center=False, niter=2)
        finally:
            torch.set_rng_state(old_rng)

        # 6. Dynamic rank selection: truncate by cumulative variance explained
        s_sq = s ** 2
        cumvar = s_sq.cumsum(0)
        total_var = cumvar[-1]
        ratios = cumvar / total_var
        effective_rank = (ratios >= self.var_threshold).nonzero()[0].item() + 1
        effective_rank = min(effective_rank, self.max_rank)
        effective_rank = max(1, effective_rank)

        # Truncate
        self.u = v[:, :effective_rank]
        s_eff = s[:effective_rank]

        # 7. Woodbury precomputation
        v_mat = torch.diag((s_eff ** 2 / max(1, n)) + self.eps)
        v_inv = torch.linalg.inv(v_mat)
        ut_d_inv_u = self.u.T @ (self.d_inv.unsqueeze(1) * self.u)
        m_inv = torch.linalg.inv(v_inv + ut_d_inv_u)
        self.u_m_inv = self.u @ m_inv

        build_time = (time.time() - t0) * 1000
        self.stats["build_time_ms"] = build_time

        self.diagnostics = {
            "n_memories": n,
            "dim": d,
            "max_rank": self.max_rank,
            "effective_rank": effective_rank,
            "variance_explained": ratios[effective_rank - 1].item(),
            "eps": self.eps,
            "alpha": self.alpha,
            "build_time_ms": build_time,
            "d_inv_ratio": (self.d_inv.max() / self.d_inv.min()).item(),
            "variances_mean": variances.mean().item(),
            "variances_max": variances.max().item(),
        }
        return self.diagnostics

    def retrieve(
        self,
        query_emb: np.ndarray,
        top_k: int = 5,
    ) -> List[Dict]:
        """
        V3 retrieval with hybrid metric scoring.

        The operating mode is controlled by alpha:
            alpha = 1.0: pure cosine similarity
            alpha = 0.0: pure Riemannian inner product
            0 < alpha < 1: hybrid metric (residual fusion)

        Args:
            query_emb: Query embedding vector as a numpy array.
            top_k: Number of top memories to return.

        Returns:
            List of memory dicts augmented with "score" and "mode" fields.
        """
        if self._embeddings is None:
            raise RuntimeError("Index not built. Call build_index() first.")

        t0 = time.time()
        query = torch.from_numpy(query_emb).float().to(self.device)

        # L2 normalization
        query_norm = F.normalize(query, p=2, dim=0)
        mem_norm = self._embeddings_norm  # precomputed

        # --- Pure Cosine mode (alpha = 1) ---
        if self.alpha >= 0.999:
            scores = mem_norm @ query_norm
            topk_vals, topk_idx = torch.topk(scores, min(top_k, len(scores)), largest=True)
            results = []
            for idx, score in zip(topk_idx.cpu().tolist(), topk_vals.cpu().tolist()):
                mem = dict(self._candidate_memories[idx])
                mem["score"] = float(score)
                mem["mode"] = "cosine"
                results.append(mem)
            self._update_stats(t0)
            return results

        # --- Query centering ---
        query_c = query_norm - self.mem_mean
        mems_c = mem_norm - self.mem_mean.unsqueeze(0)

        # --- Compute cosine scores ---
        cosine_scores = mem_norm @ query_norm

        # --- Compute Riemannian inner-product scores (Woodbury) ---
        q_d_inv = query_c * self.d_inv
        m_d_inv = mems_c * self.d_inv.unsqueeze(0)
        term1 = q_d_inv @ m_d_inv.T
        q_temp = q_d_inv @ self.u_m_inv
        m_temp = m_d_inv @ self.u_m_inv
        term2 = q_temp @ m_temp.T
        rie_scores = term1 - term2

        # --- Hybrid metric (residual fusion) ---
        if self.alpha <= 0.001:
            scores = rie_scores
            mode = "riemannian"
        else:
            # Normalize to the same scale before blending
            if self.norm_method == "zscore":
                def _zscore_norm(x):
                    return (x - x.mean()) / (x.std() + 1e-8)
                cosine_norm = _zscore_norm(cosine_scores)
                rie_norm = _zscore_norm(rie_scores)
            else:
                def _minmax_norm(x):
                    x_min = x.min()
                    x_max = x.max()
                    return (x - x_min) / (x_max - x_min + 1e-8)
                cosine_norm = _minmax_norm(cosine_scores)
                rie_norm = _minmax_norm(rie_scores)

            scores = self.alpha * cosine_norm + (1.0 - self.alpha) * rie_norm
            mode = f"hybrid_{self.norm_method}_a{self.alpha}"

        topk_vals, topk_idx = torch.topk(scores, min(top_k, len(scores)), largest=True)

        results = []
        for idx, score in zip(topk_idx.cpu().tolist(), topk_vals.cpu().tolist()):
            mem = dict(self._candidate_memories[idx])
            mem["score"] = float(score)
            mem["mode"] = mode
            results.append(mem)

        self._update_stats(t0)
        return results

    def _update_stats(self, t0: float):
        """Update internal timing and retrieval-count statistics."""
        elapsed = (time.time() - t0) * 1000
        self.stats["retrieval_count"] += 1
        self.stats["total_time_ms"] += elapsed

    def get_stats(self) -> Dict:
        """Return aggregated retrieval statistics."""
        avg_time = self.stats["total_time_ms"] / max(self.stats["retrieval_count"], 1)
        return {
            "build_time_ms": self.stats["build_time_ms"],
            "retrieval_count": self.stats["retrieval_count"],
            "avg_retrieval_time_ms": avg_time,
            "max_rank": self.max_rank,
            "effective_rank": self.diagnostics.get("effective_rank", self.max_rank),
            "eps": self.eps,
            "alpha": self.alpha,
            "device": str(self.device),
        }

    def get_diagnostics(self) -> Dict:
        """Return the last index-build diagnostics dictionary."""
        return self.diagnostics
