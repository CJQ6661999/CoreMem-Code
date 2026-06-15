"""
Fisher-Guided Discrete Token Distillation (FDTD) Compressor V3
===============================================================

This is the V3 Fisher-guided discrete token distillation (FDTD) compressor.
It performs sentence-level compression with structural protection:
punctuation, keywords, content words, turn decay, and gap filling.

Key improvements over V2:
    1. Sentence-level compression: Splits text by sentence / turn, keeping
       high-scoring complete sentences intact.
    2. Punctuation and dialogue structure protection: Boosts retention weights
       for colons, newlines, periods, etc.
    3. Inference-function word protection: Preserves connectives and negators
       such as but / and / not / before / after.
    4. Turn-level decay: Applies uniform linear decay per dialogue turn
       rather than per-token exponential decay.
    5. Local gap filling: After Top-K selection, automatically fills adjacent
       token gaps of length <= 3 to maintain syntactic coherence.

Use cases: Temporal QA, Multi-hop QA, and any task requiring intact
reasoning chains.
"""

import torch
import torch.nn.functional as F
from typing import Dict, List, Optional


class FisherCompressorV3:
    """
    Fisher curvature-aware compressor V3.

    Computes per-token sensitivity via the Fisher information trace
    (gradient-embedding product norm) and compresses text using sentence-level
    selection with structural protection rules.

    Args:
        model: HuggingFace CausalLM model (all parameters should be frozen).
        tokenizer: Corresponding tokenizer.
        protection_config: Dictionary of structural-protection toggles;
            defaults enable all protections.
    """

    CHUNK_SIZE = 256

    DEFAULT_PROTECTION = {
        "sentence_level": True,
        "keyword_boost": True,
        "punctuation_boost": True,
        "turn_decay": True,
        "content_word_boost": True,
        "local_gap_fill": True,
    }

    # === Inference-function word whitelist ===
    _INFERENCE_KEYWORDS = [
        "but", "and", "or", "not", "no", "then", "before", "after", "during",
        "because", "so", "if", "when", "while", "although", "however", "never",
        "always", "yes", "nor", "unless", "since", "until", "once", "though",
        "yet", "whereas", "therefore", "thus", "hence", "consequently",
        "otherwise", "meanwhile", "afterwards", "previously", "lately",
        "finally", "eventually", "initially", "originally", "subsequently",
    ]

    # === Punctuation protection lists ===
    _STRUCTURAL_PUNCT = [":", "\n", "-", "—", "(", ")", "[", "]", "{", "}"]
    _SYNTAX_PUNCT = [",", ".", "!", "?", ";", "，", "。", "！", "？", "；", "...", "…"]

    def __init__(self, model=None, tokenizer=None, model_path=None, protection_config=None):
        self.protection = {**self.DEFAULT_PROTECTION, **(protection_config or {})}

        if model is not None and tokenizer is not None:
            self.model = model
            self.tokenizer = tokenizer
        elif model_path is not None:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path, local_files_only=True, trust_remote_code=True
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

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

        # Pre-encode punctuation and keyword token IDs
        self._structural_punct_ids = self._encode_tokens(self._STRUCTURAL_PUNCT)
        self._syntax_punct_ids = self._encode_tokens(self._SYNTAX_PUNCT)
        self._inference_ids = self._encode_tokens(self._INFERENCE_KEYWORDS)
        self._newline_ids = self._encode_tokens(["\n"])
        self._colon_ids = self._encode_tokens([":"])

        print(f"[FisherCompressorV3] Structural punct: {len(self._structural_punct_ids)} tokens, "
              f"Syntax punct: {len(self._syntax_punct_ids)} tokens, "
              f"Inference words: {len(self._inference_ids)} tokens, "
              f"Protection: {self.protection}")

        self.diagnostics: Dict = {}

    def _encode_tokens(self, tokens: List[str]) -> set:
        """Encode a list of string tokens to a set of token IDs (excluding ID 0)."""
        ids = set()
        for t in tokens:
            t_ids = self.tokenizer.encode(t, add_special_tokens=False)
            for tid in t_ids:
                if tid != 0:
                    ids.add(tid)
        return ids

    def _compute_content_boost_mask(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Content-word boost: raise weights for entities, numbers, and other
        key-information tokens, and propagate boosts to neighboring tokens
        (mitigates subword fragmentation).

        Args:
            token_ids: 1-D tensor of token IDs.

        Returns:
            1-D tensor of boost multipliers with the same length as token_ids.
        """
        seq_len = len(token_ids)
        device = token_ids.device
        raw_boosts = torch.ones(seq_len, device=device)

        COMMON_START_WORDS = {
            "the", "a", "an", "and", "but", "or", "so", "if", "in", "on", "at", "to", "for",
            "of", "with", "by", "from", "as", "is", "was", "are", "were", "be", "been",
            "have", "has", "had", "do", "does", "did", "can", "could", "would", "should",
            "will", "shall", "may", "might", "must", "this", "that", "these", "those",
            "i", "you", "he", "she", "it", "we", "they", "my", "your", "his", "her",
            "its", "our", "their", "what", "how", "when", "where", "why", "who", "which",
            "there", "here", "then", "now", "yes", "no", "not", "dont", "doesnt", "wasnt",
            "werent", "cant", "couldnt", "wouldnt", "shouldnt", "im", "ive", "youre",
        }

        for i, tid in enumerate(token_ids.tolist()):
            text = self.tokenizer.decode([tid], skip_special_tokens=True).strip()
            if not text:
                continue

            # Numbers
            if any(c.isdigit() for c in text):
                raw_boosts[i] = 1.4
                continue

            # Capitalized words (rough proper-noun detection)
            if text[0].isupper() and len(text) >= 2:
                lower = text.lower()
                # Check whether this is a sentence start (preceded by punctuation or beginning)
                is_sent_start = False
                if i == 0:
                    is_sent_start = True
                else:
                    prev_text = self.tokenizer.decode([token_ids[i - 1].item()], skip_special_tokens=True).strip()
                    if prev_text and prev_text[-1] in '.!?;\n:':
                        is_sent_start = True

                if not is_sent_start or lower not in COMMON_START_WORDS:
                    if len(text) >= 3:
                        raw_boosts[i] = 1.4
                    elif not is_sent_start:
                        raw_boosts[i] = 1.3

        # Propagate boost to left and right neighbors (handles subword tokenization:
        # e.g. "John" -> ["Jo", "hn"])
        left = torch.cat([raw_boosts[1:], torch.ones(1, device=device)])
        right = torch.cat([torch.ones(1, device=device), raw_boosts[:-1]])
        boosted = torch.stack([left, raw_boosts, right]).max(dim=0)[0]
        return boosted

    def _compute_sensitivity(self, input_ids: torch.Tensor, base_position: int = 0):
        """
        Compute token-level sensitivity scores using the Fisher information trace.

        Returns the per-token sensitivity scores and the sequence length.
        Sensitivity is defined as the L2 norm of (gradients * embeddings),
        smoothed with a 1-D average pool and modulated by structural masks.
        """
        seq_len = input_ids.shape[1]

        with torch.amp.autocast(device_type='cuda', enabled=torch.cuda.is_available()):
            embeddings = self.model.get_input_embeddings()(input_ids)
        embeddings = embeddings.detach().clone().requires_grad_(True)

        self.model.zero_grad(set_to_none=True)
        position_ids = torch.arange(
            base_position, base_position + seq_len,
            dtype=torch.long, device=self.device
        ).unsqueeze(0)

        with torch.amp.autocast(device_type='cuda', enabled=torch.cuda.is_available()):
            outputs = self.model(inputs_embeds=embeddings, labels=input_ids, position_ids=position_ids)
            loss = outputs.loss
        loss.backward()

        grads = embeddings.grad
        base_scores = torch.norm(grads * embeddings, p=2, dim=-1).squeeze()

        # 1D average-pooling smoothing
        scores_padded = F.pad(base_scores.unsqueeze(0).unsqueeze(0), (2, 2), mode='reflect')
        smoothed = F.avg_pool1d(scores_padded, kernel_size=5, stride=1).squeeze()

        # === Turn-level positional decay (per dialogue turn) ===
        if self.protection["turn_decay"]:
            position_weights = self._compute_turn_decay(input_ids[0], seq_len)
            smoothed = smoothed * position_weights

        # === Punctuation and inference-word protection ===
        penalty_mask = torch.ones_like(smoothed)
        for i, token_id in enumerate(input_ids[0].tolist()):
            if self.protection["punctuation_boost"]:
                if token_id in self._structural_punct_ids:
                    penalty_mask[i] = 1.5
                elif token_id in self._syntax_punct_ids:
                    penalty_mask[i] = 1.3
            if self.protection["keyword_boost"] and token_id in self._inference_ids:
                penalty_mask[i] = 1.2

        # === Content-word boost (numbers, proper nouns, etc.) ===
        if self.protection["content_word_boost"]:
            content_boost = self._compute_content_boost_mask(input_ids[0])
        else:
            content_boost = torch.ones_like(smoothed)

        # Combined mask: use max to avoid over-stacking multipliers
        combined_mask = torch.maximum(penalty_mask, content_boost)
        sensitivity_scores = smoothed * combined_mask

        del outputs, loss, grads, embeddings
        return sensitivity_scores, seq_len

    def _compute_turn_decay(self, token_ids: torch.Tensor, seq_len: int) -> torch.Tensor:
        """
        Compute uniform linear-decay weights per dialogue turn.

        Turns are delimited by newline tokens. The first turn keeps weight 1.0;
        the last turn decays to 0.6.
        """
        if not self.protection["turn_decay"]:
            return torch.ones(seq_len, device=self.device, dtype=torch.float32)
        # Find newline positions as turn boundaries
        turn_boundaries = [0]
        for i, tid in enumerate(token_ids.tolist()):
            if tid in self._newline_ids:
                turn_boundaries.append(i)
        if turn_boundaries[-1] != seq_len:
            turn_boundaries.append(seq_len)

        n_turns = len(turn_boundaries) - 1
        weights = torch.ones(seq_len, device=self.device, dtype=torch.float32)

        for t_idx in range(n_turns):
            start = turn_boundaries[t_idx]
            end = turn_boundaries[t_idx + 1]
            # Linear decay: first turn 1.0, last turn 0.6
            weight = 1.0 - 0.4 * (t_idx / max(n_turns - 1, 1))
            weights[start:end] = weight

        return weights

    def _local_fill(self, keep_indices: List[int], seq_len: int, max_gap: int = 3) -> List[int]:
        """
        Local gap filling: automatically fill token gaps between adjacent
        kept tokens when the gap length is <= max_gap.

        This preserves short syntactic phrases that might otherwise be fragmented.
        """
        if not self.protection["local_gap_fill"]:
            return keep_indices
        if not keep_indices:
            return keep_indices
        filled = set(keep_indices)
        sorted_idx = sorted(keep_indices)
        for i in range(len(sorted_idx) - 1):
            gap = sorted_idx[i + 1] - sorted_idx[i]
            if 1 < gap <= max_gap:
                for j in range(sorted_idx[i] + 1, sorted_idx[i + 1]):
                    filled.add(j)
        return sorted(filled)

    def _token_level_compress(self, input_ids: torch.Tensor, token_budget: int,
                               base_position: int = 0) -> Dict:
        """
        Token-level compression with local gap filling.

        Selects the top-k most sensitive tokens, fills small gaps, and
        enforces the token budget.
        """
        seq_len = input_ids.shape[1]
        token_budget = min(max(3, token_budget), seq_len)
        if seq_len <= token_budget:
            text = self.tokenizer.decode(input_ids[0], skip_special_tokens=True)
            return {
                "original_tokens": seq_len,
                "compressed_tokens": seq_len,
                "compressed_text": text,
                "info_retention_ratio": 1.0,
                "algorithm": "Fisher-V3-NoOp",
            }

        sensitivity_scores, seq_len = self._compute_sensitivity(input_ids, base_position)

        # Top-K + local gap filling
        _, top_indices = torch.topk(sensitivity_scores, token_budget)
        keep_indices = self._local_fill(top_indices.cpu().tolist(), seq_len, max_gap=3)

        # Ensure we do not exceed the budget
        if len(keep_indices) > token_budget:
            # Re-rank kept tokens by sensitivity and keep only the top token_budget
            keep_scores = sensitivity_scores[keep_indices]
            _, keep_top = torch.topk(keep_scores, token_budget)
            keep_indices = [keep_indices[i] for i in keep_top.cpu().tolist()]
            keep_indices = sorted(keep_indices)

        compressed_ids = input_ids[0][keep_indices]
        compressed_text = self.tokenizer.decode(compressed_ids, skip_special_tokens=True)

        total_score = sensitivity_scores.sum().item()
        retained_score = sensitivity_scores[keep_indices].sum().item()
        info_retention = retained_score / total_score if total_score > 0 else 0.0

        return {
            "original_tokens": seq_len,
            "compressed_tokens": len(keep_indices),
            "compressed_text": compressed_text,
            "info_retention_ratio": round(info_retention, 4),
            "algorithm": "Fisher-V3-TokenLevel",
        }

    def _sentence_level_compress(self, text: str, token_budget: int) -> Dict:
        """
        Sentence-level compression: first apply light intra-sentence pruning
        (drop lowest-scoring tokens), then greedily select the highest-scoring
        compressed sentences while respecting the token budget.

        Sentences are grouped by dialogue turn; turns are separated by newlines
        in the final output.
        """
        import re

        all_tokens = self.tokenizer.encode(text, add_special_tokens=False)
        total_tokens = len(all_tokens)

        if total_tokens <= token_budget:
            return {
                "original_tokens": total_tokens,
                "compressed_tokens": total_tokens,
                "compressed_text": text,
                "info_retention_ratio": 1.0,
                "algorithm": "Fisher-V3-Sentence-NoOp",
            }

        # Split into turns and sentences, recording turn index for each sentence
        turns = text.split('\n')
        sentences = []   # (turn_idx, sentence_text)
        for t_idx, turn in enumerate(turns):
            turn = turn.strip()
            if not turn:
                continue
            parts = re.split(r'([.!?。！？])', turn)
            buf = ""
            for part in parts:
                buf += part
                if part in ".!?。！？":
                    if buf.strip():
                        sentences.append((t_idx, buf.strip()))
                    buf = ""
            if buf.strip():
                sentences.append((t_idx, buf.strip()))

        if not sentences:
            sentences = [(0, text)]

        # For each sentence: compute Fisher score + light intra-sentence pruning
        compressed_sentences = []
        for t_idx, sent in sentences:
            enc = self.tokenizer(sent, return_tensors="pt", truncation=False, add_special_tokens=False)
            input_ids = enc["input_ids"].to(self.device)
            seq_len = input_ids.shape[1]

            if seq_len <= 4:
                # Very short sentences are not compressed
                compressed_sentences.append((0.0, t_idx, sent, seq_len, sent, seq_len))
                continue

            try:
                sensitivity_scores, _ = self._compute_sensitivity(input_ids, base_position=0)
                avg_score = sensitivity_scores.mean().item()
            except Exception:
                avg_score = 0.0
                compressed_sentences.append((0.0, t_idx, sent, seq_len, sent, seq_len))
                continue

            # === Intra-sentence pruning: short sentences untouched, long ones drop
            # the N lowest-scoring middle tokens ===
            if seq_len <= 8:
                # Short sentences: every word is important; dropping any may break grammar
                compressed_sentences.append((avg_score, t_idx, sent, seq_len, sent, seq_len))
                continue

            # Long sentences: drop at most 3 tokens or 20%, whichever is smaller
            n_drop = min(3, max(1, int(seq_len * 0.2)))
            intra_budget = seq_len - n_drop

            # Protect the first 3 and last 3 tokens (preserve subject-verb-object skeleton)
            protected = set(range(min(3, seq_len))) | set(range(max(0, seq_len - 3), seq_len))

            # Only consider dropping tokens outside the protected regions
            candidates = [i for i in range(seq_len) if i not in protected]
            if len(candidates) >= n_drop:
                candidate_scores = sensitivity_scores[candidates]
                _, drop_local = torch.topk(candidate_scores, n_drop, largest=False)
                drop_set = {candidates[i] for i in drop_local.cpu().tolist()}
            else:
                # Protected region is too large -> no compression for this sentence
                compressed_sentences.append((avg_score, t_idx, sent, seq_len, sent, seq_len))
                continue

            keep_indices = [i for i in range(seq_len) if i not in drop_set]

            compressed_ids = input_ids[0][keep_indices]
            compressed_sent = self.tokenizer.decode(compressed_ids, skip_special_tokens=True)
            compressed_len = len(keep_indices)

            compressed_sentences.append((avg_score, t_idx, sent, seq_len, compressed_sent, compressed_len))

        # Greedy selection: pick compressed sentences in descending score order
        indexed = [(i, score, t_idx, orig_sent, orig_len, comp_sent, comp_len)
                   for i, (score, t_idx, orig_sent, orig_len, comp_sent, comp_len) in enumerate(compressed_sentences)]
        indexed.sort(key=lambda x: x[1], reverse=True)

        selected = []
        remaining = token_budget
        for idx, score, t_idx, orig_sent, orig_len, comp_sent, comp_len in indexed:
            if remaining >= comp_len:
                selected.append((idx, t_idx, comp_sent, comp_len))
                remaining -= comp_len

        # Reassemble in original order; merge sentences within the same turn
        selected.sort(key=lambda x: x[0])

        turn_sents = {}
        for idx, t_idx, comp_sent, comp_len in selected:
            turn_sents.setdefault(t_idx, []).append((idx, comp_sent))

        parts = []
        for t_idx in sorted(turn_sents.keys()):
            sents = [s for _, s in sorted(turn_sents[t_idx])]
            parts.append(" ".join(sents))

        compressed_text = "\n".join(parts)

        compressed_tokens = sum(comp_len for _, _, _, comp_len in selected)

        return {
            "original_tokens": total_tokens,
            "compressed_tokens": compressed_tokens,
            "compressed_text": compressed_text,
            "info_retention_ratio": round(compressed_tokens / max(total_tokens, 1), 4),
            "algorithm": "Fisher-V3-SentenceLevel",
        }

    def _compress_chunk(self, text: str, token_budget: int, base_position: int = 0) -> Dict:
        """
        Single-chunk Fisher compression V3: prefer sentence-level compression,
        falling back to token-level refinement only when necessary.
        """
        all_tokens = self.tokenizer.encode(text, add_special_tokens=False)
        total_tokens = len(all_tokens)

        token_budget = min(max(3, token_budget), total_tokens)
        if total_tokens <= token_budget:
            return {
                "original_tokens": total_tokens,
                "compressed_tokens": total_tokens,
                "compressed_text": text,
                "info_retention_ratio": 1.0,
                "algorithm": "Fisher-V3-NoOp",
            }

        # Always prefer sentence-level (with light intra-sentence pruning) to
        # avoid token-level fragmentation
        return self._sentence_level_compress(text, token_budget)

    def compress(self, text: str, token_budget: int = 100) -> Dict:
        """
        Compress input text using Fisher V3.

        Handles empty input, single-chunk text, and long multi-chunk text.
        For multi-chunk text the budget is proportionally allocated per chunk.
        """
        if not text or not text.strip():
            return {
                "original_tokens": 0,
                "compressed_tokens": 0,
                "compressed_text": "",
                "info_retention_ratio": 0.0,
                "algorithm": "Fisher-V3-Empty",
            }

        all_tokens = self.tokenizer.encode(text, add_special_tokens=False)
        total_tokens = len(all_tokens)

        if total_tokens <= token_budget:
            return {
                "original_tokens": total_tokens,
                "compressed_tokens": total_tokens,
                "compressed_text": text,
                "info_retention_ratio": 1.0,
                "algorithm": "Fisher-V3-NoOp",
            }

        # Single chunk: process directly
        if total_tokens <= self.CHUNK_SIZE:
            return self._compress_chunk(text, token_budget)

        # Multi-chunk processing (sentence-level preferred per chunk)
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
        total_original = 0
        total_compressed = 0
        base_pos = 0
        for chunk_text, chunk_budget in zip(chunks, chunk_budgets):
            result = self._compress_chunk(chunk_text, chunk_budget, base_position=base_pos)
            compressed_parts.append(result["compressed_text"])
            total_original += result["original_tokens"]
            total_compressed += result["compressed_tokens"]
            base_pos += result["original_tokens"]

        compressed_text = "\n".join(compressed_parts)

        self.diagnostics = {
            "n_chunks": len(chunks),
            "total_original_tokens": total_original,
            "total_compressed_tokens": total_compressed,
        }

        return {
            "original_tokens": total_original,
            "compressed_tokens": total_compressed,
            "compressed_text": compressed_text,
            "info_retention_ratio": total_compressed / max(total_original, 1),
            "algorithm": "Fisher-V3-Chunked",
            "diagnostics": self.diagnostics,
        }

    def get_diagnostics(self) -> Dict:
        """Return the last compression diagnostics dictionary."""
        return self.diagnostics
