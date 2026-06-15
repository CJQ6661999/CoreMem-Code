"""
SIGMA FDTD Distillation Service V2 — Fisher Curvature-Aware Compression (Refactored)
===================================================================================

Improvements over V1:
1. Introduced 1D Avg Pooling Smoothing (kernel_size=5)
2. Introduced position decay weights (Position Decay)
3. Differential punctuation penalty (Differential Penalty)
4. Mixed-precision autocast FP16
5. Removed redundant empty_cache()
6. Record intermediate diagnostic data
"""

import json
import time
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


class FisherCompressorV2:
    """
    Fisher curvature-aware compressor V2.

    Args:
        model: HuggingFace CausalLM model (all parameters should be frozen)
        tokenizer: corresponding tokenizer
    """

    CHUNK_SIZE = 256

    def __init__(self, model=None, tokenizer=None, model_path=None):
        if model is not None and tokenizer is not None:
            self.model = model
            self.tokenizer = tokenizer
        elif model_path is not None:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path, local_files_only=True, trust_remote_code=True
            )
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                local_files_only=True,
                trust_remote_code=True,
                torch_dtype=dtype,
            )
            if torch.cuda.is_available():
                self.model = self.model.to("cuda")
            for param in self.model.parameters():
                param.requires_grad = False
            self.model.eval()
        else:
            raise ValueError("Must provide either (model, tokenizer) or model_path")

        self.device = next(self.model.parameters()).device

        # === Differential Punctuation Penalty (Differential Penalty) ===
        # Heavy penalty: comma, space, enumeration comma (retain 0.01)
        _heavy_punct = [",", "，", "、", " "]
        # Light penalty: period, question mark, exclamation mark, colon, semicolon, newline (retain 0.5)
        _light_punct = [".", "!", "?", ":", ";", "。", "！", "？", "\n"]

        self._heavy_punct_ids = set()
        self._light_punct_ids = set()
        for p in _heavy_punct:
            ids = self.tokenizer.encode(p, add_special_tokens=False)
            for tid in ids:
                if tid != 0:
                    self._heavy_punct_ids.add(tid)
        for p in _light_punct:
            ids = self.tokenizer.encode(p, add_special_tokens=False)
            for tid in ids:
                if tid != 0:
                    self._light_punct_ids.add(tid)

        print(f"[FisherCompressorV2] Heavy penalty: {len(self._heavy_punct_ids)} tokens, Light penalty: {len(self._light_punct_ids)} tokens")

        # Diagnostic data
        self.diagnostics: Dict = {}

    # ------------------------------------------------------------------
    # Core compression
    # ------------------------------------------------------------------

    def _compress_chunk(self, text: str, token_budget: int, base_position: int = 0) -> Dict:
        """Single-chunk Fisher compression V2"""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.CHUNK_SIZE,
        ).to(self.device)
        input_ids = inputs["input_ids"]
        seq_len = input_ids.shape[1]

        token_budget = min(max(3, token_budget), seq_len)
        if seq_len <= token_budget:
            return {
                "original_tokens": seq_len,
                "compressed_tokens": seq_len,
                "compressed_text": text,
                "info_retention_ratio": 1.0,
                "algorithm": "Fisher-V2-NoOp",
            }

        # Extract input embeddings (mixed precision)
        with torch.amp.autocast(device_type='cuda', enabled=torch.cuda.is_available()):
            embeddings = self.model.get_input_embeddings()(input_ids)
        embeddings = embeddings.detach().clone().requires_grad_(True)

        # Forward + backward (set_to_none=True avoids GPU memory write ops)
        self.model.zero_grad(set_to_none=True)
        position_ids = torch.arange(
            base_position, base_position + seq_len,
            dtype=torch.long, device=self.device
        ).unsqueeze(0)
        
        with torch.amp.autocast(device_type='cuda', enabled=torch.cuda.is_available()):
            outputs = self.model(inputs_embeds=embeddings, labels=input_ids, position_ids=position_ids)
            loss = outputs.loss
        loss.backward()

        # Compute geometric sensitivity
        grads = embeddings.grad
        base_scores = torch.norm(grads * embeddings, p=2, dim=-1).squeeze()

        # === 1D Avg Pooling Smoothing (kernel_size=5) ===
        # Treat scores as 1D signal, sliding-window smooth
        scores_padded = F.pad(base_scores.unsqueeze(0).unsqueeze(0), (2, 2), mode='reflect')
        smoothed = F.avg_pool1d(scores_padded, kernel_size=5, stride=1).squeeze()
        # =================================================

        # === Position Decay Weights (Position Decay) ===
        # Exponentially decay from 1.0 to 0.1
        position_weights = torch.exp(-0.8 * torch.arange(seq_len, device=self.device, dtype=torch.float32) / seq_len)
        position_weights = position_weights * 0.9 + 0.1  # range [0.1, 1.0]
        smoothed = smoothed * position_weights
        # =====================================

        # === Differential Punctuation Penalty (Differential Penalty) ===
        penalty_mask = torch.ones_like(smoothed)
        for i, token_id in enumerate(input_ids[0].tolist()):
            if token_id in self._heavy_punct_ids:
                penalty_mask[i] = 0.01
            elif token_id in self._light_punct_ids:
                penalty_mask[i] = 0.5
        sensitivity_scores = smoothed * penalty_mask
        # =============================================

        # Take Top-K then reorder chronologically
        _, top_indices = torch.topk(sensitivity_scores, token_budget)
        sorted_indices = torch.sort(top_indices).values

        compressed_ids = input_ids[0][sorted_indices]
        compressed_text = self.tokenizer.decode(compressed_ids, skip_special_tokens=True)

        total_score = sensitivity_scores.sum().item()
        retained_score = sensitivity_scores[sorted_indices].sum().item()
        info_retention = retained_score / total_score if total_score > 0 else 0.0

        # Record diagnostic data (do not clear VRAM, keep for external analysis)
        chunk_diag = {
            "seq_len": seq_len,
            "token_budget": token_budget,
            "base_position": base_position,
            "base_scores_mean": base_scores.mean().item(),
            "base_scores_std": base_scores.std().item(),
            "smoothed_scores_mean": smoothed.mean().item(),
            "smoothed_scores_std": smoothed.std().item(),
            "position_weights_mean": position_weights.mean().item(),
            "position_weights_range": [position_weights.min().item(), position_weights.max().item()],
            "heavy_punct_count": sum(1 for tid in input_ids[0].tolist() if tid in self._heavy_punct_ids),
            "light_punct_count": sum(1 for tid in input_ids[0].tolist() if tid in self._light_punct_ids),
            "retained_indices": sorted_indices.cpu().tolist(),
            "info_retention_ratio": info_retention,
        }

        del outputs, loss, grads, embeddings
        # Remove empty_cache() to reduce GPU synchronization overhead
        # if torch.cuda.is_available():
        #     torch.cuda.empty_cache()

        return {
            "original_tokens": seq_len,
            "compressed_tokens": token_budget,
            "compressed_text": compressed_text,
            "info_retention_ratio": round(info_retention, 4),
            "algorithm": "Fisher-V2-SmoothDecay",
            "diagnostics": chunk_diag,
        }

    def compress(self, text: str, token_budget: int = 100) -> Dict:
        """Compress input text V2"""
        if not text or not text.strip():
            return {
                "original_tokens": 0,
                "compressed_tokens": 0,
                "compressed_text": "",
                "info_retention_ratio": 0.0,
                "algorithm": "Fisher-V2-Empty",
            }

        all_tokens = self.tokenizer.encode(text, add_special_tokens=False)
        total_tokens = len(all_tokens)

        if total_tokens <= token_budget:
            return {
                "original_tokens": total_tokens,
                "compressed_tokens": total_tokens,
                "compressed_text": text,
                "info_retention_ratio": 1.0,
                "algorithm": "Fisher-V2-NoOp",
            }

        # Single-chunk direct processing
        if total_tokens <= self.CHUNK_SIZE:
            return self._compress_chunk(text, token_budget)

        # Chunked processing
        chunks = []
        for i in range(0, total_tokens, self.CHUNK_SIZE):
            chunk_tokens = all_tokens[i:i + self.CHUNK_SIZE]
            chunk_text = self.tokenizer.decode(chunk_tokens, skip_special_tokens=True)
            chunks.append(chunk_text)

        chunk_budgets = []
        for i in range(0, total_tokens, self.CHUNK_SIZE):
            chunk_len = min(self.CHUNK_SIZE, total_tokens - i)
            chunk_budget = max(3, int(token_budget * chunk_len / total_tokens))
            chunk_budgets.append(chunk_budget)

        budget_diff = token_budget - sum(chunk_budgets)
        if budget_diff != 0:
            chunk_budgets[-1] = max(3, chunk_budgets[-1] + budget_diff)

        compressed_parts = []
        all_diagnostics = []
        total_original = 0
        total_compressed = 0
        base_pos = 0
        for chunk_text, chunk_budget in zip(chunks, chunk_budgets):
            result = self._compress_chunk(chunk_text, chunk_budget, base_position=base_pos)
            compressed_parts.append(result["compressed_text"])
            total_original += result["original_tokens"]
            total_compressed += result["compressed_tokens"]
            base_pos += result["original_tokens"]  # Accumulate based on actual token count to ensure position_ids are strictly contiguous
            if "diagnostics" in result:
                all_diagnostics.append(result["diagnostics"])

        compressed_text = "\n".join(compressed_parts)
        
        self.diagnostics = {
            "n_chunks": len(chunks),
            "total_original_tokens": total_original,
            "total_compressed_tokens": total_compressed,
            "chunk_diagnostics": all_diagnostics,
        }

        return {
            "original_tokens": total_original,
            "compressed_tokens": total_compressed,
            "compressed_text": compressed_text,
            "info_retention_ratio": total_compressed / max(total_original, 1),
            "algorithm": "Fisher-V2-Chunked",
            "diagnostics": self.diagnostics,
        }

    def get_diagnostics(self) -> Dict:
        """Return compression diagnostic data"""
        return self.diagnostics
