"""
Selective-Context Compressor (Sentence-level)
============================================

Context compression based on self-information.
Core idea: use causal LM to compute average self-information per sentence,
retain complete sentences with high self-information, discard predictable low-information sentences.

V2 improvement: changed from token-level to sentence-level compression, preserving syntactic integrity.
"""

import re
from typing import List
import numpy as np
import torch


class SelectiveContextCompressor:
    """Sentence-level selective context compression.

    Args:
        model: causal language model (AutoModelForCausalLM)
        tokenizer: corresponding tokenizer
        device: compute device
    """

    def __init__(self, model, tokenizer, device="cuda"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model.eval()

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences/utterances, preserving newlines"""
        # First split by newlines
        raw_segments = re.split(r'(\n)', text)
        sentences = []
        for seg in raw_segments:
            if seg == "\n":
                sentences.append("\n")
                continue
            if not seg.strip():
                continue
            # Split by period/question mark/exclamation mark, preserve punctuation
            parts = re.split(r'([.!?。！？])', seg)
            buf = ""
            for part in parts:
                buf += part
                if part in ".!?。！？":
                    if buf.strip():
                        sentences.append(buf.strip())
                    buf = ""
            if buf.strip():
                sentences.append(buf.strip())
        return [s for s in sentences if s.strip() or s == "\n"]

    def compress(self, text: str, token_budget: int) -> dict:
        """Compress text to specified token budget (sentence-level).

        Returns:
            {"compressed_text": str, "compressed_tokens": int}
        """
        if not text.strip():
            return {"compressed_text": "", "compressed_tokens": 0}

        enc = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=False,
            add_special_tokens=False,
        )
        input_ids = enc["input_ids"][0].to(self.device)
        original_len = len(input_ids)

        if original_len <= token_budget:
            return {"compressed_text": text, "compressed_tokens": original_len}

        # Compute token-level self-information
        with torch.no_grad():
            outputs = self.model(input_ids.unsqueeze(0))
            logits = outputs.logits[0]
            shift_logits = logits[:-1, :]
            shift_ids = input_ids[1:]
            log_probs = torch.log_softmax(shift_logits, dim=-1)
            token_log_probs = log_probs[range(len(shift_ids)), shift_ids]
            self_info = -token_log_probs.cpu().numpy().astype(np.float64)

        first_si = float(np.median(self_info))
        self_info = np.concatenate([[first_si], self_info])

        # Split sentences
        sentences = self._split_sentences(text)

        # Compute token range and average self-information per sentence
        sentence_scores = []
        cursor = 0
        for sent in sentences:
            if sent == "\n":
                sentence_scores.append((0.0, sent, 1))
                cursor += 1
                continue

            sent_tokens = self.tokenizer.encode(sent, add_special_tokens=False)
            sent_len = len(sent_tokens)
            if sent_len == 0:
                sentence_scores.append((0.0, sent, 0))
                continue

            start_idx = cursor
            end_idx = cursor + sent_len
            if end_idx > len(self_info):
                end_idx = len(self_info)
            if start_idx < end_idx:
                avg_si = float(self_info[start_idx:end_idx].mean())
            else:
                avg_si = 0.0

            sentence_scores.append((avg_si, sent, sent_len))
            cursor += sent_len

        # Greedy selection of high-score sentences (preserve original order)
        indexed_scores = [
            (i, score, sent, length)
            for i, (score, sent, length) in enumerate(sentence_scores)
        ]
        # Sort by score descending
        indexed_scores.sort(key=lambda x: x[1], reverse=True)

        selected = []
        remaining_budget = token_budget
        for idx, score, sent, length in indexed_scores:
            if sent == "\n":
                if remaining_budget >= 1:
                    selected.append((idx, sent, 1))
                    remaining_budget -= 1
            elif remaining_budget >= length:
                selected.append((idx, sent, length))
                remaining_budget -= length

        # Reassemble in original order
        selected.sort(key=lambda x: x[0])
        compressed_text = " ".join(s for _, s, _ in selected)
        compressed_text = re.sub(r' +', ' ', compressed_text)
        compressed_text = re.sub(r' \n ', '\n', compressed_text)
        compressed_text = re.sub(r'\n+', '\n', compressed_text)

        compressed_tokens = sum(length for _, _, length in selected)

        # Fallback truncation
        from adapters.base_adapter import _token_aware_truncate
        compressed_text = _token_aware_truncate(compressed_text, token_budget)

        return {
            "compressed_text": compressed_text,
            "compressed_tokens": compressed_tokens,
        }
