"""
CORE-Mem Main Evaluation Script
================================

Based on experiment design doc, outputs three CSV dashboards:
1. e2e_benchmark.csv      — End-to-End global showdown
2. synergy_matrix.csv     — 3x3 orthogonal ablation
3. compression_stress.csv — Extreme compression stress test

Usage:
    cd evaluator && python run_locomo_eval.py --max_qa 30
"""

import os
# Force HuggingFace / Transformers cache to project directory, avoid downloading to C: drive user folder
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", os.path.join(_PROJECT_ROOT, ".cache", "huggingface"))
os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(_PROJECT_ROOT, ".cache", "transformers"))
os.environ.setdefault("HF_HUB_CACHE", os.path.join(_PROJECT_ROOT, ".cache", "hub"))
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", os.path.join(_PROJECT_ROOT, ".cache", "sentence_transformers"))

import argparse
import csv
import datetime
import json
import os
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional


class Tee:
    """Simultaneously output to stdout and log file, auto-prefix each line with timestamp"""
    def __init__(self, file_path: Path):
        self.file = open(file_path, "a", encoding="utf-8")
        self.stdout = sys.stdout
        self._line_buffer = ""          # Buffer content without newline

    def write(self, data: str):
        self._line_buffer += data
        while "\n" in self._line_buffer:
            idx = self._line_buffer.index("\n")
            line = self._line_buffer[:idx]
            self._line_buffer = self._line_buffer[idx + 1:]
            if line.strip():
                ts = datetime.datetime.now().strftime("%H:%M:%S")
                self.file.write(f"[{ts}] {line}\n")
            else:
                self.file.write("\n")
            self.stdout.write(line + "\n")
        self.file.flush()
        self.stdout.flush()

    def flush(self):
        # Force flush remaining buffer content (with timestamp)
        if self._line_buffer:
            ts = datetime.datetime.now().strftime("%H:%M:%S")
            self.file.write(f"[{ts}] {self._line_buffer}\n")
            self.stdout.write(self._line_buffer)
            self._line_buffer = ""
        self.file.flush()
        self.stdout.flush()

    def isatty(self):
        return self.stdout.isatty()

    def fileno(self):
        return self.stdout.fileno()

    def close(self):
        self.flush()
        self.file.close()

import numpy as np
import torch
import requests
import yaml

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from adapters.base_adapter import BaseMemoryAdapter
from adapters.naive_rag import NaiveRAG
from adapters.mem0_adapter import Mem0Adapter
from adapters.memory_bank import MemoryBank
from adapters.llmlingua2_adapter import LLMLingua2Adapter
from adapters.memory_os import MemoryOSAdapter
from adapters.core_mem import CoreMem, CoreMemRetrieveOnly
from adapters.selective_context_adapter import SelectiveContextAdapter
from evaluator.unified_memory_backend import UnifiedMemoryBackend

# ---------------------------------------------------------------------------
# Category constants
# ---------------------------------------------------------------------------
CATEGORY_MAP = {
    1: "Single-hop",
    2: "Multi-hop",
    3: "Temporal",
    4: "Open-domain",
    5: "Adversarial",
}
DASHBOARD_CATEGORY_DEFAULT = {
    "synergy": 2,   # Multi-hop tests cross-session retrieval
    "stress": 3,    # Temporal tests compression under time span
}

# ---------------------------------------------------------------------------
# Global experiment name (set by main() via --exp-name parameter)
# ---------------------------------------------------------------------------
_EXP_NAME = "default"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

from src.config import settings as _cfg
config = _cfg
# All use judge relay (gpt-4o-mini)
API_KEY = config.get("judge", {}).get("api_key", config["cloud"]["api_key"])
BASE_URL = config.get("judge", {}).get("base_url", config["cloud"]["base_url"])
EVAL_MODEL = config.get("judge", {}).get("model", "gpt-4o-mini")

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)
JSON_DIR = RESULTS_DIR / "json"
JSON_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# Judge config (from config.yaml)
JUDGE_API_KEY = config.get("judge", {}).get("api_key", "")
JUDGE_BASE_URL = config.get("judge", {}).get("base_url", "")
JUDGE_MODEL = config.get("judge", {}).get("model", "gpt-4o-mini")

# Runtime top_k (driven by config.yaml hyperparameters.top_k_retrieve)
TOP_K_RETRIEVE = config.get("hyperparameters", {}).get("top_k_retrieve", 50)

# ---------------------------------------------------------------------------
# URL normalization (compatible with base_url that already contains or lacks /chat/completions)
# ---------------------------------------------------------------------------

def _normalize_url(url: str) -> str:
    if url and not url.rstrip("/").endswith("/chat/completions"):
        return url.rstrip("/") + "/chat/completions"
    return url

# ---------------------------------------------------------------------------
# Embedding generation (shared)
# ---------------------------------------------------------------------------

class SharedEmbedding:
    """Shared embedding generator (gte-Qwen2-1.5B)

    Load sentence-transformers via ModelCache lazy singleton, ensuring:
      1. Share the same model instance with MemoryBank's HuggingFaceEmbeddings
      2. gte-qwen2 is loaded only once throughout the process
      3. Strictly follow modules.json config (lasttoken pooling + normalize)
    """

    def __init__(self):
        self._failed = False

    def _ensure(self):
        if self._failed or hasattr(self, '_model'):
            return
        try:
            from evaluator.model_cache import ModelCache
            model_path = config["models"]["embedding_path"]
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model = ModelCache.get_sentence_transformer(model_path, device=device)
            print(f"[SharedEmbedding] SentenceTransformer loaded on {self._model.device}")
        except Exception as e:
            print(f"[SharedEmbedding] Model load failed ({e}), will use precomputed embeddings only")
            self._failed = True

    def __call__(self, text: str) -> np.ndarray:
        self._ensure()
        if self._failed:
            # Embedding model load failure is fatal, should not silently fall back to zero vectors
            # (Zero vectors cause all memories to have identical embeddings, rendering retrieval completely ineffective)
            raise RuntimeError(
                "SharedEmbedding failed to load. "
                "Please check that the embedding model exists at: "
                f"{config['models']['embedding_path']}"
            )
        emb = self._model.encode(text, normalize_embeddings=True)
        return emb.astype(np.float32)


_shared_embedding = SharedEmbedding()

# Token counter (reuse gte-qwen2 tokenizer, lightweight without reloading model weights)
_token_counter = None

def count_tokens(text: str) -> int:
    """Use gte-qwen2 tokenizer to accurately count tokens, fallback to char-based estimation on failure"""
    global _token_counter
    if _token_counter is None:
        try:
            from transformers import AutoTokenizer
            model_path = config["models"]["embedding_path"]
            _token_counter = AutoTokenizer.from_pretrained(
                model_path, local_files_only=True, trust_remote_code=True
            )
        except Exception as e:
            print(f"[count_tokens] Tokenizer load failed ({e}), using char-based fallback")
            _token_counter = False  # Mark as failed
    if _token_counter is False:
        # Fallback: mixed text approx 1 token / 3 chars (conservative estimate)
        return max(1, len(text) // 3)
    return len(_token_counter.encode(text, add_special_tokens=False))


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_locomo_data(category_filter: int = None):
    """Load LOCOMO data, return generator factory (supports multiple iterations, streams by conversation)

    Args:
        category_filter: if specified, only keep QA pairs of this category (e.g., 2=multi-hop tasks)
    """
    locomo_path = PROJECT_ROOT / "datasets" / "locomo" / "locomo-main" / "data" / "locomo10.json"
    data = json.load(open(locomo_path, encoding="utf-8"))

    # Precomputed embeddings loaded only once (lightweight index, ~36MB)
    emb_path = PROJECT_ROOT / "experiments" / "retrieval_comparison" / "data" / "memory_pool_with_embeddings.json"
    id_to_emb = {}
    if emb_path.exists():
        emb_memories = json.load(open(emb_path, encoding="utf-8"))
        for em in emb_memories:
            key = (em.get("conversation_id", ""), em.get("id", ""))
            id_to_emb[key] = em

    def _generator():
        for conv in data:
            conv_id = conv.get("sample_id", "")
            memories = []
            qa_pairs = []

            session = conv.get("conversation", {})

            # Load all session memories
            for key in session:
                if key.startswith("session_") and not key.endswith("_date_time"):
                    turns = session.get(key, [])
                    if not isinstance(turns, list):
                        continue
                    date_time = session.get(f"{key}_date_time", "")
                    for turn in turns:
                        speaker = turn.get("speaker", "")
                        text = turn.get("text", "")
                        mem = {
                            "id": turn.get("dia_id", ""),
                            "text": f"{speaker}: {text}",
                            "speaker": speaker,
                            "time": date_time,
                            "conversation_id": conv_id,
                            "session_id": key,
                        }
                        emb_key = (conv_id, mem["id"])
                        if emb_key in id_to_emb:
                            mem["embedding"] = np.array(id_to_emb[emb_key].get("embedding_gte", []), dtype=np.float32)
                        memories.append(mem)

            # QA
            for qa in conv.get("qa", []):
                ans = qa.get("answer", qa.get("ground_truth", ""))
                q = qa.get("question", "")
                if not ans or not q:
                    continue
                cat = qa.get("category", 0)
                if category_filter is not None and cat != category_filter:
                    continue
                qa_pairs.append({
                    "question": q,
                    "answer": ans,
                    "evidence": qa.get("evidence", []),
                    "category": cat,
                    "conversation_id": conv_id,
                })

            yield conv_id, memories, qa_pairs

    return _generator


# ---------------------------------------------------------------------------
# Evaluation functions
# ---------------------------------------------------------------------------

# Global session, reuse TCP connections to reduce SSL handshake overhead
_api_session = None

def _get_api_session():
    global _api_session
    if _api_session is None:
        _api_session = requests.Session()
    return _api_session


def call_llm(prompt: str, max_tokens: int = 256) -> tuple:
    """Call cloud LLM with retry mechanism. Returns (generated_text, prompt_tokens, completion_tokens, api_time_ms)"""
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": EVAL_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    session = _get_api_session()
    for attempt in range(3):
        try:
            t_api_start = time.time()
            resp = session.post(_normalize_url(BASE_URL), headers=headers, json=payload, timeout=180)
            api_time_ms = (time.time() - t_api_start) * 1000
            if resp.status_code == 200:
                data = resp.json()
                if "choices" in data:
                    usage = data.get("usage", {})
                    # Compatible with two usage formats: OpenAI style (prompt_tokens/completion_tokens) and some relay stations (input_tokens/output_tokens)
                    prompt_tokens = usage.get("prompt_tokens") or usage.get("input_tokens", 0)
                    completion_tokens = usage.get("completion_tokens") or usage.get("output_tokens", 0)
                    return data["choices"][0]["message"]["content"], prompt_tokens, completion_tokens, api_time_ms
                print(f"  [API Error] no choices: {data}")
            else:
                print(f"  [API Error] status={resp.status_code}, body={resp.text[:200]}")
            if attempt < 2:
                time.sleep(5 * (attempt + 1))  # Exponential backoff: 5s, 10s
        except Exception as e:
            print(f"  [API Exception] attempt {attempt+1}/3: {e}")
            if attempt < 2:
                time.sleep(5 * (attempt + 1))
    return "ERROR: API failed after 3 retries", 0, 0, 0.0


# Global ROUGE scorer (avoid repeated creation)
_rouge_scorer = None

def get_rouge_scorer():
    global _rouge_scorer
    if _rouge_scorer is None:
        from rouge_score import rouge_scorer
        _rouge_scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    return _rouge_scorer

def compute_rouge_l(prediction: str, reference) -> float:
    """Standard ROUGE-L: using rouge-score library"""
    reference = str(reference) if reference is not None else ""
    scorer = get_rouge_scorer()
    scores = scorer.score(reference, prediction)
    return scores['rougeL'].fmeasure


def evaluate_answer(question: str, ground_truth: str, context: str) -> Dict:
    """
    Use LLM to generate answer, compute ROUGE-L.
    Returns: {"answer": str, "rouge_l": float, "prompt_tokens": int, "completion_tokens": int, "api_time_ms": float}
    """
    prompt = (
        f"Based on the following conversation context, answer the question concisely.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        f"Answer:"
    )
    generated, prompt_tokens, completion_tokens, api_time_ms = call_llm(prompt, max_tokens=128)
    rouge = compute_rouge_l(generated, ground_truth)
    return {
        "answer": generated,
        "rouge_l": rouge,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "api_time_ms": api_time_ms,
    }


# ---------------------------------------------------------------------------
# System factory
# ---------------------------------------------------------------------------

# Global unified memory backend (same database, same embedding model)
_unified_backend = None

def get_unified_backend():
    global _unified_backend
    if _unified_backend is None:
        db_path = config.get("storage", {}).get("db_path")
        if db_path:
            db_path = str(Path(db_path).resolve())
        dim = config.get("models", {}).get("embedding_dim", 1536)
        _unified_backend = UnifiedMemoryBackend(embedding_fn=_shared_embedding, dim=dim, db_path=db_path)
    return _unified_backend


def build_system(name: str, backend=None, embedding_fn=None, protection_config: dict = None) -> BaseMemoryAdapter:
    """Build system instance by name, all instances share the same UnifiedMemoryBackend
    
    Args:
        embedding_fn: if provided, use custom embedding function (e.g., MiniLM)
    """
    emb = embedding_fn if embedding_fn is not None else _shared_embedding
    if backend is None:
        backend = get_unified_backend()
    if name == "NaiveRAG":
        return NaiveRAG(embedding_fn=emb, backend=backend)
    elif name == "Mem0":
        return Mem0Adapter(embedding_fn=emb, backend=backend)
    elif name == "MemoryBank":
        return MemoryBank(embedding_fn=emb, decay_lambda=0.05, backend=backend)
    elif name == "MemoryBank-Fixed":
        return MemoryBank(embedding_fn=emb, decay_lambda=0.05, backend=backend, fix_merge_bug=True)
    elif name == "LLMLingua2":
        return LLMLingua2Adapter(embedding_fn=emb, backend=backend)
    elif name == "MemoryOS":
        return MemoryOSAdapter(embedding_fn=emb, backend=backend)
    elif name == "CoreMem":
        return CoreMem(embedding_fn=emb, backend=backend, riemannian_rank=8, fisher_retain_ratio=0.5)
    elif name == "CoreMem-V3":
        return CoreMem(embedding_fn=emb, backend=backend, alpha=0.9, max_rank=64, var_threshold=0.95, norm_method="zscore", fisher_retain_ratio=0.5, protection_config=protection_config)
    elif name == "CoreMem-V3-Pure":
        return CoreMem(embedding_fn=emb, backend=backend, alpha=0.0, max_rank=64, var_threshold=0.95, norm_method="zscore", fisher_retain_ratio=0.5, protection_config=protection_config)
    elif name == "CoreMem-V3-Fusion":
        return CoreMem(embedding_fn=emb, backend=backend, alpha=0.5, max_rank=64, var_threshold=0.95, norm_method="zscore", fisher_retain_ratio=0.5, fisher_version="v3", protection_config=protection_config)
    elif name == "CoreMem-V3-V2":
        return CoreMem(embedding_fn=emb, backend=backend, alpha=0.5, max_rank=64, var_threshold=0.95, norm_method="zscore", fisher_retain_ratio=0.5, fisher_version="v2", protection_config=protection_config)
    elif name == "CoreMem-V3-V3":
        return CoreMem(embedding_fn=emb, backend=backend, alpha=0.5, max_rank=64, var_threshold=0.95, norm_method="zscore", fisher_retain_ratio=0.5, fisher_version="v3", protection_config=protection_config)
    elif name == "CoreMem-V3-V3-Llama":
        return CoreMem(embedding_fn=emb, backend=backend, alpha=0.5, max_rank=64, var_threshold=0.95, norm_method="zscore", fisher_retain_ratio=0.5, fisher_version="v3", distiller_path="models/Llama-3.2-1B", protection_config=protection_config)
    elif name == "CoreMem-V3-V3-SmolLM2":
        return CoreMem(embedding_fn=emb, backend=backend, alpha=0.5, max_rank=64, var_threshold=0.95, norm_method="zscore", fisher_retain_ratio=0.5, fisher_version="v3", distiller_path="models/SmolLM2-360M", protection_config=protection_config)
    elif name == "CoreMem-Retrieve-Only":
        return CoreMemRetrieveOnly(embedding_fn=emb, backend=backend, riemannian_rank=8)
    elif name == "SelectiveContext":
        return SelectiveContextAdapter(embedding_fn=emb, backend=backend)
    elif name == "SelectiveContext-Llama":
        return SelectiveContextAdapter(embedding_fn=emb, backend=backend, model_path="models/Llama-3.2-1B")
    else:
        raise ValueError(f"Unknown system: {name}")


def _save_json_result(system_name, dashboard, qa_results, aggregated, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now().isoformat()
    data = {
        "metadata": {
            "system": system_name,
            "dashboard": dashboard,
            "model": EVAL_MODEL,
            "eval_date": timestamp,
            "num_qa": len(qa_results),
            "exp_name": _EXP_NAME,
        },
        "per_qa": qa_results,
        "aggregated": aggregated,
    }
    path = output_dir / f"{dashboard}_{system_name}_{len(qa_results)}qa_{_EXP_NAME}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"  [JSON Saved] {path}")


def _save_checkpoint(name: str, dashboard: str, qa_results: list, partial_agg: dict,
                       completed: bool = False, completed_conversations: list = None):
    """Save checkpoint for resuming from breakpoints. Supports partial progress (conversation-level)."""
    path = CHECKPOINT_DIR / f"checkpoint_{dashboard}_{name}_{_EXP_NAME}.json"
    data = {
        "name": name,
        "dashboard": dashboard,
        "exp_name": _EXP_NAME,
        "qa_results": qa_results,
        "partial_aggregated": partial_agg,
        "completed": completed,
        "completed_conversations": completed_conversations or [],
        "saved_at": datetime.datetime.now().isoformat(),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _load_checkpoint(name: str, dashboard: str) -> Optional[dict]:
    """Load checkpoint, return None if not exists"""
    path = CHECKPOINT_DIR / f"checkpoint_{dashboard}_{name}_{_EXP_NAME}.json"
    if path.exists():
        ckpt = json.load(open(path, encoding="utf-8"))
        # If experiment name does not match, treat as invalid checkpoint
        if ckpt.get("exp_name") == _EXP_NAME:
            return ckpt
    return None


def _release_system(system):
    """Release system instance and its occupied VRAM"""
    del system
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    import gc
    gc.collect()


# ---------------------------------------------------------------------------
# Dashboard 1: End-to-End Global Showdown
# ---------------------------------------------------------------------------

def run_e2e_benchmark(conv_generator, max_qa: int = None):
    """Dashboard 1: End-to-End Global Showdown (conversation-isolated, streaming)"""
    print("\n" + "="*60)
    print("Dashboard 1: End-to-End Benchmark")
    print("="*60)

    # Generator can only be iterated once, materialize to list for reuse by multiple systems
    conv_list = list(conv_generator)
    backend = get_unified_backend()
    print(backend.describe())
    print(f"  [Storage] {backend.get_storage_stats()}")

    # E2E only compares retrieval: all systems use identity compress (no compression)
    # Compression effects are compared independently in Stress Dashboard
    # E2E only compares retrieval: all systems use identity compress (no compression)
    # CoreMem already includes full retrieval+compression; CoreMem-Retrieve-Only performs identically to CoreMem in E2E, so only CoreMem is kept
    systems = ["NaiveRAG", "Mem0", "MemoryBank", "MemoryOS", "CoreMem"]

    results = []
    for sys_name in systems:
        # Resume from checkpoint: check if already completed
        ckpt = _load_checkpoint(sys_name, "e2e")
        if ckpt and ckpt.get("completed"):
            print(f"\n[Skip {sys_name}] Already completed")
            agg = ckpt["partial_aggregated"]
            results.append({
                "System": sys_name,
                "ROUGE-L": agg["avg_rouge_l"],
                "Hit@1": agg["hit_at_1"],
                "Total_Runtime_ms": round(agg["total_compute_time_ms"] + agg["total_api_time_ms"], 1),
                "Peak_VRAM_MB": 0,
                "Prompt_Tokens": agg["total_prompt_tokens"],
                "Completion_Tokens": agg["total_completion_tokens"],
                "Total_Tokens": agg["total_prompt_tokens"] + agg["total_completion_tokens"],
                "Total_Compute_ms": agg["total_compute_time_ms"],
                "Total_API_ms": agg["total_api_time_ms"],
            })
            continue

        print(f"\n[Evaluating {sys_name}]...")
        system = None
        try:
            system = build_system(sys_name)
            # Restore state
            all_qa_results = []
            total_rouge = 0.0
            total_compute_time_ms = 0.0
            total_api_time_ms = 0.0
            peak_vram = 0.0
            hit_count = 0
            total_prompt_tokens = 0
            total_completion_tokens = 0
            total_qa = 0
            completed_convs = []

            if ckpt and not ckpt.get("completed"):
                print(f"  [Resume] From previous run ({len(ckpt.get('completed_conversations', []))} conversations done)")
                all_qa_results = ckpt.get("qa_results", [])
                agg = ckpt.get("partial_aggregated", {})
                total_rouge = agg.get("total_rouge", 0.0)
                total_compute_time_ms = agg.get("total_compute_time_ms", 0.0)
                total_api_time_ms = agg.get("total_api_time_ms", 0.0)
                hit_count = agg.get("hit_count", 0)
                total_prompt_tokens = agg.get("total_prompt_tokens", 0)
                total_completion_tokens = agg.get("total_completion_tokens", 0)
                total_qa = len(all_qa_results)
                completed_convs = ckpt.get("completed_conversations", [])

            remaining = max_qa
            if total_qa > 0 and max_qa is not None:
                remaining = max(0, max_qa - total_qa)

            n_convs = len(conv_list)
            for conv_idx, (conv_id, memories, qa_pairs) in enumerate(conv_list):
                if remaining is not None and remaining <= 0:
                    break
                if conv_id in completed_convs:
                    print(f"    [Skip] Conv {conv_idx+1}/{n_convs} ({conv_id}) — already done")
                    continue
                qa_to_run = qa_pairs[:remaining] if remaining is not None else qa_pairs
                if remaining is not None:
                    remaining -= len(qa_to_run)
                if not qa_to_run:
                    print(f"    [Skip] Conv {conv_idx+1}/{n_convs} ({conv_id}) — no QA to run")
                    continue

                print(f"    [Conv {conv_idx+1}/{n_convs}] {conv_id} | {len(memories)} memories | {len(qa_to_run)} QA")
                backend.reset()
                for mem in memories:
                    system.add_memory(mem)
                system.reset()

                for qa_idx, qa in enumerate(qa_to_run):
                    q = qa["question"]
                    gt = qa["answer"]
                    ev_ids = set(qa.get("evidence", []))
                    print(f"      [QA {qa_idx+1}/{len(qa_to_run)}] {q[:60]}...", end=" ", flush=True)

                    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
                    t0 = time.time()

                    retrieved = system.retrieve(q, top_k=TOP_K_RETRIEVE)
                    retrieved_text = "\n".join([r.get("text", "") for r in retrieved])

                    # Hit@1: strictly judge if retrieved[0] contains Ground Truth
                    # Compatible with MemoryBank list IDs and other baselines' string IDs
                    hit_at_1 = False
                    if retrieved:
                        top1_id = retrieved[0].get("id", "")
                        if isinstance(top1_id, list):
                            hit_at_1 = any(rid in ev_ids for rid in top1_id)
                        else:
                            hit_at_1 = top1_id in ev_ids
                    if hit_at_1:
                        hit_count += 1

                    # E2E only compares retrieval: all systems use identity (no compression)
                    # Compression effects are compared independently in Stress Dashboard
                    retrieved_tokens = count_tokens(retrieved_text)
                    compressed = retrieved_text
                    compressed_tokens = retrieved_tokens
                    compute_time_ms = (time.time() - t0) * 1000
                    total_compute_time_ms += compute_time_ms

                    eval_result = evaluate_answer(q, gt, compressed)
                    api_time_ms = eval_result["api_time_ms"]
                    total_api_time_ms += api_time_ms
                    total_rouge += eval_result["rouge_l"]
                    total_prompt_tokens += eval_result.get("prompt_tokens", 0)
                    total_completion_tokens += eval_result.get("completion_tokens", 0)

                    if torch.cuda.is_available():
                        vram = torch.cuda.max_memory_allocated() / 1024**2
                        peak_vram = max(peak_vram, vram)

                    print(f"ROUGE={eval_result['rouge_l']:.3f} | "
                          f"Retrieved={retrieved_tokens} → Compressed={compressed_tokens} | "
                          f"API={eval_result.get('prompt_tokens',0)+eval_result.get('completion_tokens',0)}tokens")

                    all_qa_results.append({
                        "qa_idx": total_qa,
                        "conversation_id": conv_id,
                        "question": q,
                        "ground_truth": gt,
                        "retrieved_ids": [r.get("id") for r in retrieved],
                        "retrieved_text": retrieved_text,
                        "compressed_text": compressed,
                        "retrieved_tokens": retrieved_tokens,
                        "compressed_tokens": compressed_tokens,
                        "answer": eval_result["answer"],
                        "rouge_l": eval_result["rouge_l"],
                        "hit_at_1": hit_at_1,
                        "prompt_tokens": eval_result["prompt_tokens"],
                        "completion_tokens": eval_result["completion_tokens"],
                        "compute_time_ms": round(compute_time_ms, 1),
                        "api_time_ms": round(api_time_ms, 1),
                        "category": qa.get("category", 0),
                    })
                    total_qa += 1

                system.reset()
                completed_convs.append(conv_id)

                # Conversation-level real-time checkpoint save
                partial_agg = {
                    "total_rouge": total_rouge,
                    "hit_count": hit_count,
                    "total_prompt_tokens": total_prompt_tokens,
                    "total_completion_tokens": total_completion_tokens,
                    "total_compute_time_ms": round(total_compute_time_ms, 1),
                    "total_api_time_ms": round(total_api_time_ms, 1),
                }
                _save_checkpoint(sys_name, "e2e", all_qa_results, partial_agg,
                                 completed=False, completed_conversations=completed_convs)

            n = total_qa
            aggregated = {
                "avg_rouge_l": round(total_rouge / n, 4) if n else 0,
                "hit_at_1": round(hit_count / n, 4) if n else 0,
                "total_prompt_tokens": total_prompt_tokens,
                "total_completion_tokens": total_completion_tokens,
                "total_compute_time_ms": round(total_compute_time_ms, 1),
                "total_api_time_ms": round(total_api_time_ms, 1),
            }
            results.append({
                "System": sys_name,
                "ROUGE-L": aggregated["avg_rouge_l"],
                "Hit@1": aggregated["hit_at_1"],
                "Total_Runtime_ms": round(total_compute_time_ms + total_api_time_ms, 1),
                "Peak_VRAM_MB": round(peak_vram, 1),
                "Prompt_Tokens": total_prompt_tokens,
                "Completion_Tokens": total_completion_tokens,
                "Total_Tokens": total_prompt_tokens + total_completion_tokens,
                "Total_Compute_ms": aggregated["total_compute_time_ms"],
                "Total_API_ms": aggregated["total_api_time_ms"],
            })
            print(f"  ROUGE-L={results[-1]['ROUGE-L']}, Hit@1={results[-1]['Hit@1']}, Time={results[-1]['Total_Runtime_ms']}ms, Tokens={results[-1]['Total_Tokens']}")

            _save_json_result(sys_name, "e2e", all_qa_results, aggregated, JSON_DIR)
            _save_checkpoint(sys_name, "e2e", all_qa_results, aggregated, completed=True, completed_conversations=completed_convs)
        except Exception as e:
            import traceback
            print(f"\n[ERROR] {sys_name} failed: {e}")
            traceback.print_exc()
        finally:
            if system is not None:
                _release_system(system)

    # Save overall CSV
    csv_path = RESULTS_DIR / f"e2e_benchmark_{_EXP_NAME}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["System", "ROUGE-L", "Hit@1", "Total_Runtime_ms", "Peak_VRAM_MB", "Prompt_Tokens", "Completion_Tokens", "Total_Tokens", "Total_Compute_ms", "Total_API_ms"])
        writer.writeheader()
        writer.writerows(results)
    print(f"\n[Saved] {csv_path}")

    # Category grouping statistics
    by_category_rows = []
    for sys_name in systems:
        sys_ckpt = _load_checkpoint(sys_name, "e2e")
        qa_list = sys_ckpt.get("qa_results", []) if sys_ckpt else []
        if not qa_list:
            continue
        # Group by category
        cat_groups = {}
        for qa in qa_list:
            cat = qa.get("category", 0)
            cat_groups.setdefault(cat, []).append(qa)
        for cat, items in cat_groups.items():
            n = len(items)
            rouge_avg = round(sum(r["rouge_l"] for r in items) / n, 4) if n else 0
            hit_avg = round(sum(1 for r in items if r.get("hit_at_1")) / n, 4) if n else 0
            by_category_rows.append({
                "System": sys_name,
                "Category": CATEGORY_MAP.get(cat, f"Unknown-{cat}"),
                "Category_ID": cat,
                "Count": n,
                "ROUGE-L": rouge_avg,
                "Hit@1": hit_avg,
            })

    if by_category_rows:
        cat_csv = RESULTS_DIR / f"e2e_benchmark_by_category_{_EXP_NAME}.csv"
        with open(cat_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["System", "Category", "Category_ID", "Count", "ROUGE-L", "Hit@1"])
            writer.writeheader()
            writer.writerows(by_category_rows)
        print(f"[Saved] {cat_csv}")

    return results


# ---------------------------------------------------------------------------
# Dashboard 2: 3x3 Orthogonal Ablation
# ---------------------------------------------------------------------------

def run_synergy_matrix(conv_generator, max_qa: int = None, category_filter: int = None):
    """Dashboard 2: 3x3 Orthogonal Ablation (conversation-isolated, streaming)

    Args:
        category_filter: default uses Multi-hop (category=2) to test retrieval depth
    """
    if category_filter is None:
        category_filter = DASHBOARD_CATEGORY_DEFAULT.get("synergy", 2)

    print("\n" + "="*60)
    print("Dashboard 2: Synergy Matrix (3x3)")
    if category_filter is not None:
        print(f"  [Filter] Using {CATEGORY_MAP.get(category_filter, category_filter)} QA only")
    print("="*60)

    # Generator can only be iterated once, materialize to list for reuse by multiple combos
    conv_list = list(conv_generator)
    backend = get_unified_backend()
    retrievers = {
        "Cosine": NaiveRAG(embedding_fn=_shared_embedding, backend=backend),
        "OS_Retrieval": MemoryOSAdapter(embedding_fn=_shared_embedding, backend=backend),
        "Riemannian": CoreMem(embedding_fn=_shared_embedding, backend=backend, riemannian_rank=8),
    }
    compressors = {
        "Truncation": NaiveRAG(embedding_fn=_shared_embedding, backend=backend),
        "LLMLingua2": LLMLingua2Adapter(embedding_fn=_shared_embedding, backend=backend),
        "Fisher_Curvature": CoreMem(embedding_fn=_shared_embedding, backend=backend, fisher_retain_ratio=0.5),
    }

    results = []
    for r_name, r_sys in retrievers.items():
        for c_name, c_sys in compressors.items():
            combo_name = f"{r_name}_{c_name}"

            # Resume from checkpoint
            ckpt = _load_checkpoint(combo_name, "synergy")
            if ckpt and ckpt.get("completed"):
                print(f"\n  [Skip {combo_name}] Already completed")
                agg = ckpt["aggregated"]
                total_tokens = agg["total_prompt_tokens"] + agg["total_completion_tokens"]
                results.append({
                    "Retrieval": r_name,
                    "Compression": c_name,
                    "ROUGE-L": agg["avg_rouge_l"],
                    "Prompt_Tokens": agg["total_prompt_tokens"],
                    "Completion_Tokens": agg["total_completion_tokens"],
                    "Total_Tokens": total_tokens,
                    "Total_Compute_ms": agg["total_compute_time_ms"],
                    "Total_API_ms": agg["total_api_time_ms"],
                })
                continue

            try:
                print(f"\n  [{r_name} + {c_name}]...")

                all_qa_results = []
                total_rouge = 0.0
                total_prompt_tokens = 0
                total_completion_tokens = 0
                total_compute_time_ms = 0.0
                total_api_time_ms = 0.0
                total_qa = 0
                completed_convs = []

                # Restore state (conversation-level resume)
                if ckpt and not ckpt.get("completed"):
                    print(f"  [Resume] From previous run ({len(ckpt.get('completed_conversations', []))} conversations done)")
                    all_qa_results = ckpt.get("qa_results", [])
                    agg = ckpt.get("partial_aggregated", {})
                    total_rouge = agg.get("total_rouge", 0.0)
                    total_compute_time_ms = agg.get("total_compute_time_ms", 0.0)
                    total_api_time_ms = agg.get("total_api_time_ms", 0.0)
                    total_prompt_tokens = agg.get("total_prompt_tokens", 0)
                    total_completion_tokens = agg.get("total_completion_tokens", 0)
                    total_qa = len(all_qa_results)
                    completed_convs = ckpt.get("completed_conversations", [])

                remaining = max_qa
                if total_qa > 0 and max_qa is not None:
                    remaining = max(0, max_qa - total_qa)

                n_convs = len(conv_list)
                for conv_idx, (conv_id, memories, qa_pairs) in enumerate(conv_list):
                    if remaining is not None and remaining <= 0:
                        break
                    if conv_id in completed_convs:
                        print(f"    [Skip] Conv {conv_idx+1}/{n_convs} ({conv_id}) — already done")
                        continue
                    if category_filter is not None:
                        qa_pairs = [qa for qa in qa_pairs if qa.get("category") == category_filter]
                    qa_to_run = qa_pairs[:remaining] if remaining is not None else qa_pairs
                    if remaining is not None:
                        remaining -= len(qa_to_run)
                    if not qa_to_run:
                        continue

                    print(f"    [Conv {conv_idx+1}/{n_convs}] {conv_id} | {len(memories)} memories | {len(qa_to_run)} QA")
                    backend.reset()
                    for mem in memories:
                        r_sys.add_memory(mem)
                    r_sys.reset()

                    for qa_idx, qa in enumerate(qa_to_run):
                        q = qa["question"]
                        gt = qa["answer"]
                        print(f"      [QA {qa_idx+1}/{len(qa_to_run)}] {q[:60]}...", end=" ", flush=True)

                        t0 = time.time()
                        retrieved = r_sys.retrieve(q, top_k=TOP_K_RETRIEVE)
                        retrieved_text = "\n".join([r.get("text", "") for r in retrieved])
                        compressed = c_sys.compress(retrieved_text, token_budget=300)
                        compute_time_ms = (time.time() - t0) * 1000
                        total_compute_time_ms += compute_time_ms

                        eval_result = evaluate_answer(q, gt, compressed)
                        api_time_ms = eval_result["api_time_ms"]
                        total_api_time_ms += api_time_ms
                        total_rouge += eval_result["rouge_l"]
                        total_prompt_tokens += eval_result.get("prompt_tokens", 0)
                        total_completion_tokens += eval_result.get("completion_tokens", 0)

                        print(f"ROUGE={eval_result['rouge_l']:.3f} | Tokens={eval_result.get('prompt_tokens',0)+eval_result.get('completion_tokens',0)}")

                        all_qa_results.append({
                            "qa_idx": total_qa,
                            "conversation_id": conv_id,
                            "question": q,
                            "ground_truth": gt,
                            "retrieved_text": retrieved_text,
                            "compressed_text": compressed,
                            "answer": eval_result["answer"],
                            "rouge_l": eval_result["rouge_l"],
                            "prompt_tokens": eval_result["prompt_tokens"],
                            "completion_tokens": eval_result["completion_tokens"],
                            "compute_time_ms": round(compute_time_ms, 1),
                            "api_time_ms": round(api_time_ms, 1),
                            "category": qa.get("category", 0),
                        })
                        total_qa += 1

                    completed_convs.append(conv_id)

                    # Conversation-level real-time checkpoint save
                    partial_agg = {
                        "total_rouge": total_rouge,
                        "total_prompt_tokens": total_prompt_tokens,
                        "total_completion_tokens": total_completion_tokens,
                        "total_compute_time_ms": round(total_compute_time_ms, 1),
                        "total_api_time_ms": round(total_api_time_ms, 1),
                    }
                    _save_checkpoint(combo_name, "synergy", all_qa_results, partial_agg, completed=False, completed_conversations=completed_convs)

                n = total_qa
                rouge_avg = round(total_rouge / n, 4) if n else 0
                total_tokens = total_prompt_tokens + total_completion_tokens
                aggregated = {
                    "avg_rouge_l": rouge_avg,
                    "total_prompt_tokens": total_prompt_tokens,
                    "total_completion_tokens": total_completion_tokens,
                    "total_compute_time_ms": round(total_compute_time_ms, 1),
                    "total_api_time_ms": round(total_api_time_ms, 1),
                }
                results.append({
                    "Retrieval": r_name,
                    "Compression": c_name,
                    "ROUGE-L": rouge_avg,
                    "Prompt_Tokens": total_prompt_tokens,
                    "Completion_Tokens": total_completion_tokens,
                    "Total_Tokens": total_tokens,
                    "Total_Compute_ms": aggregated["total_compute_time_ms"],
                    "Total_API_ms": aggregated["total_api_time_ms"],
                })
                print(f"    ROUGE-L={rouge_avg}, Tokens={total_tokens}")

                _save_json_result(combo_name, "synergy", all_qa_results, aggregated, JSON_DIR)
                _save_checkpoint(combo_name, "synergy", all_qa_results, aggregated, completed=True, completed_conversations=completed_convs)
                r_sys.reset()
            except Exception as e:
                import traceback
                print(f"\n[ERROR] Synergy combo {combo_name} failed: {e}")
                traceback.print_exc()

    # Save CSV
    csv_path = RESULTS_DIR / f"synergy_matrix_{_EXP_NAME}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Retrieval", "Compression", "ROUGE-L", "Prompt_Tokens", "Completion_Tokens", "Total_Tokens", "Total_Compute_ms", "Total_API_ms"])
        writer.writeheader()
        writer.writerows(results)
    print(f"\n[Saved] {csv_path}")
    return results


# ---------------------------------------------------------------------------
# Dashboard 3: Extreme Compression Stress Test
# ---------------------------------------------------------------------------

def run_compression_stress(conv_generator, max_qa: int = None, category_filter: int = None):
    """Dashboard 3: Extreme Compression Stress Test (conversation-isolated, streaming)

    Args:
        category_filter: default uses Temporal (category=3) to test temporal info compression
    """
    if category_filter is None:
        category_filter = DASHBOARD_CATEGORY_DEFAULT.get("stress", 3)

    print("\n" + "="*60)
    print("Dashboard 3: Compression Stress Test")
    if category_filter is not None:
        print(f"  [Filter] Using {CATEGORY_MAP.get(category_filter, category_filter)} QA only")
    print("="*60)

    # Generator can only be iterated once, materialize to list for reuse by multiple systems/budgets
    conv_list = list(conv_generator)
    backend = get_unified_backend()
    systems = {
        "MemoryBank": MemoryBank(embedding_fn=_shared_embedding, backend=backend),
        "LLMLingua2": LLMLingua2Adapter(embedding_fn=_shared_embedding, backend=backend),
        "CoreMem": CoreMem(embedding_fn=_shared_embedding, backend=backend, fisher_retain_ratio=0.5),
    }
    budgets = [1000, 800, 500, 300, 150]

    results = []
    for sys_name, system in systems.items():
        print(f"\n[Evaluating {sys_name}]...")

        for budget in budgets:
            combo_name = f"{sys_name}_budget{budget}"

            # Resume from checkpoint
            ckpt = _load_checkpoint(combo_name, "stress")
            if ckpt and ckpt.get("completed"):
                print(f"  [Skip {combo_name}] Already completed")
                agg = ckpt["aggregated"]
                total_tokens = agg["total_prompt_tokens"] + agg["total_completion_tokens"]
                results.append({
                    "System": sys_name,
                    "Token_Budget": budget,
                    "ROUGE-L": agg["avg_rouge_l"],
                    "Prompt_Tokens": agg["total_prompt_tokens"],
                    "Completion_Tokens": agg["total_completion_tokens"],
                    "Total_Tokens": total_tokens,
                    "Total_Compute_ms": agg["total_compute_time_ms"],
                    "Total_API_ms": agg["total_api_time_ms"],
                })
                continue

            try:
                print(f"  Budget={budget}...", end="")

                all_qa_results = []
                total_rouge = 0.0
                total_prompt_tokens = 0
                total_completion_tokens = 0
                total_compute_time_ms = 0.0
                total_api_time_ms = 0.0
                total_qa = 0
                completed_convs = []

                # Restore state (conversation-level resume)
                if ckpt and not ckpt.get("completed"):
                    print(f"\n  [Resume] From previous run ({len(ckpt.get('completed_conversations', []))} conversations done)")
                    all_qa_results = ckpt.get("qa_results", [])
                    agg = ckpt.get("partial_aggregated", {})
                    total_rouge = agg.get("total_rouge", 0.0)
                    total_compute_time_ms = agg.get("total_compute_time_ms", 0.0)
                    total_api_time_ms = agg.get("total_api_time_ms", 0.0)
                    total_prompt_tokens = agg.get("total_prompt_tokens", 0)
                    total_completion_tokens = agg.get("total_completion_tokens", 0)
                    total_qa = len(all_qa_results)
                    completed_convs = ckpt.get("completed_conversations", [])

                remaining = max_qa
                if total_qa > 0 and max_qa is not None:
                    remaining = max(0, max_qa - total_qa)

                n_convs = len(conv_list)
                for conv_idx, (conv_id, memories, qa_pairs) in enumerate(conv_list):
                    if remaining is not None and remaining <= 0:
                        break
                    if conv_id in completed_convs:
                        print(f"    [Skip] Conv {conv_idx+1}/{n_convs} ({conv_id}) — already done")
                        continue
                    if category_filter is not None:
                        qa_pairs = [qa for qa in qa_pairs if qa.get("category") == category_filter]
                    qa_to_run = qa_pairs[:remaining] if remaining is not None else qa_pairs
                    if remaining is not None:
                        remaining -= len(qa_to_run)
                    if not qa_to_run:
                        continue

                    print(f"    [Conv {conv_idx+1}/{n_convs}] {conv_id} | {len(memories)} memories | {len(qa_to_run)} QA")
                    backend.reset()
                    system.reset()
                    for mem in memories:
                        system.add_memory(mem)

                    for qa_idx, qa in enumerate(qa_to_run):
                        q = qa["question"]
                        gt = qa["answer"]
                        print(f"      [QA {qa_idx+1}/{len(qa_to_run)}] {q[:60]}...", end=" ", flush=True)

                        t0 = time.time()
                        retrieved = system.retrieve(q, top_k=TOP_K_RETRIEVE)
                        retrieved_text = "\n".join([r.get("text", "") for r in retrieved])

                        # CoreMem uses session-wise chunk compression (preserves full semantics + speeds up)
                        if sys_name == "CoreMem":
                            session_groups = OrderedDict()
                            for r in retrieved:
                                sid = r.get("session_id", "default")
                                if sid not in session_groups:
                                    session_groups[sid] = []
                                session_groups[sid].append(r.get("text", ""))
                            session_texts = ["\n".join(texts) for texts in session_groups.values()]
                            compressed = system.compress_sessions(session_texts, total_budget=budget)
                        else:
                            compressed = system.compress(retrieved_text, token_budget=budget)
                        compute_time_ms = (time.time() - t0) * 1000
                        total_compute_time_ms += compute_time_ms

                        eval_result = evaluate_answer(q, gt, compressed)
                        api_time_ms = eval_result["api_time_ms"]
                        total_api_time_ms += api_time_ms
                        total_rouge += eval_result["rouge_l"]
                        total_prompt_tokens += eval_result.get("prompt_tokens", 0)
                        total_completion_tokens += eval_result.get("completion_tokens", 0)

                        print(f"ROUGE={eval_result['rouge_l']:.3f} | Tokens={eval_result.get('prompt_tokens',0)+eval_result.get('completion_tokens',0)}")

                        all_qa_results.append({
                            "qa_idx": total_qa,
                            "conversation_id": conv_id,
                            "question": q,
                            "ground_truth": gt,
                            "retrieved_text": retrieved_text,
                            "compressed_text": compressed,
                            "answer": eval_result["answer"],
                            "rouge_l": eval_result["rouge_l"],
                            "prompt_tokens": eval_result["prompt_tokens"],
                            "completion_tokens": eval_result["completion_tokens"],
                            "compute_time_ms": round(compute_time_ms, 1),
                            "api_time_ms": round(api_time_ms, 1),
                            "category": qa.get("category", 0),
                        })
                        total_qa += 1

                    completed_convs.append(conv_id)

                    # Conversation-level real-time checkpoint save
                    partial_agg = {
                        "total_rouge": total_rouge,
                        "total_prompt_tokens": total_prompt_tokens,
                        "total_completion_tokens": total_completion_tokens,
                        "total_compute_time_ms": round(total_compute_time_ms, 1),
                        "total_api_time_ms": round(total_api_time_ms, 1),
                    }
                    _save_checkpoint(combo_name, "stress", all_qa_results, partial_agg, completed=False, completed_conversations=completed_convs)

                n = total_qa
                rouge_avg = round(total_rouge / n, 4) if n else 0
                total_tokens = total_prompt_tokens + total_completion_tokens
                aggregated = {
                    "avg_rouge_l": rouge_avg,
                    "total_prompt_tokens": total_prompt_tokens,
                    "total_completion_tokens": total_completion_tokens,
                    "total_compute_time_ms": round(total_compute_time_ms, 1),
                    "total_api_time_ms": round(total_api_time_ms, 1),
                }
                results.append({
                    "System": sys_name,
                    "Token_Budget": budget,
                    "ROUGE-L": rouge_avg,
                    "Prompt_Tokens": total_prompt_tokens,
                    "Completion_Tokens": total_completion_tokens,
                    "Total_Tokens": total_tokens,
                    "Total_Compute_ms": aggregated["total_compute_time_ms"],
                    "Total_API_ms": aggregated["total_api_time_ms"],
                })
                print(f" ROUGE-L={rouge_avg}, Tokens={total_tokens}")

                _save_json_result(combo_name, "stress", all_qa_results, aggregated, JSON_DIR)
                _save_checkpoint(combo_name, "stress", all_qa_results, aggregated, completed=True, completed_conversations=completed_convs)
            except Exception as e:
                import traceback
                print(f"\n[ERROR] Stress combo {combo_name} failed: {e}")
                traceback.print_exc()

        try:
            system.reset()
            _release_system(system)
        except Exception as e:
            print(f"[WARN] Failed to release {sys_name}: {e}")

    # Save CSV
    csv_path = RESULTS_DIR / f"compression_stress_{_EXP_NAME}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["System", "Token_Budget", "ROUGE-L", "Prompt_Tokens", "Completion_Tokens", "Total_Tokens", "Total_Compute_ms", "Total_API_ms"])
        writer.writeheader()
        writer.writerows(results)
    print(f"\n[Saved] {csv_path}")
    return results


def run_llm_judge(qa_list, results_dir):
    """Strict binary judgment (Yes/No), maximize cache hit triggering"""
    json_dir = results_dir / "json"
    # Only load e2e JSON for current experiment (_EXP_NAME), prevent cross-experiment contamination
    json_files = [f for f in json_dir.glob("e2e_*_*.json") if _EXP_NAME in f.name]
    if not json_files:
        print(f"[LLM Judge] No e2e JSON files found for exp='{_EXP_NAME}', skipping judge.")
        return

    system_answers = {}
    for jf in json_files:
        data = json.load(open(jf, encoding="utf-8"))
        sys_name = data["metadata"]["system"]
        answers = [qa["answer"] for qa in data["per_qa"]]
        system_answers[sys_name] = answers

    systems = list(system_answers.keys())
    # Filter systems with mismatched answer counts (possibly due to checkpoint or max_qa limits)
    valid_systems = []
    for name in systems:
        if len(system_answers[name]) == len(qa_list):
            valid_systems.append(name)
        else:
            print(f"  [Skip {name}] Answer count mismatch ({len(system_answers[name])} vs {len(qa_list)}), skipping judge.")
    systems = valid_systems
    if not systems:
        print("[LLM Judge] No valid systems to judge, skipping.")
        return

    judge_results = []

    print("\n" + "="*60)
    print("Running LLM-as-a-Judge (Binary Strict Mode)")
    print("="*60)

    for i, qa in enumerate(qa_list):
        q = qa["question"]
        gt = qa["answer"]

        # 1. Build common prefix (placed first, perfectly triggers cache)
        judge_prefix = (
            "I will give you a question, a correct answer, and a response from a model. "
            "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
            "If the response is equivalent to the correct answer or contains all the intermediate steps, "
            "answer yes.\n\n"
            f"Question: {q}\n"
            f"Correct Answer: {gt}\n\n"
        )

        scores = {}
        for name in systems:
            sys_ans = system_answers[name][i]
            # Dynamic variables placed last
            prompt = judge_prefix + f"Model Response: {sys_ans}\n\nIs the model response correct? Answer yes or no only."

            # 2. Force physical cutoff: max_tokens=2 eliminates extra output
            generated, _, _, _ = call_llm(prompt, max_tokens=2)

            # 3. Robustness cleaning
            ans_clean = generated.strip().lower()
            ans_clean = re.sub(r'[^\w\s]', '', ans_clean)  # Remove punctuation

            scores[name] = 1 if ans_clean.startswith("yes") else 0

        judge_results.append({
            "qa_idx": i,
            "question": q,
            "ground_truth": gt,
            "scores": scores,
            "category": qa.get("category", 0),
        })
        print(f"  [Judge] QA {i+1}/{len(qa_list)} done.")

    # Compute final Accuracy
    aggregated = {}
    for name in systems:
        acc_list = [r["scores"][name] for r in judge_results]
        aggregated[name] = {
            "Accuracy": round(sum(acc_list) / len(acc_list), 4)
        }

    # Group Judge Accuracy by Category
    category_accuracy = {}
    for name in systems:
        cat_groups = {}
        for r in judge_results:
            cat = r.get("category", 0)
            cat_groups.setdefault(cat, []).append(r["scores"][name])
        category_accuracy[name] = {}
        for cat, scores in cat_groups.items():
            n = len(scores)
            category_accuracy[name][CATEGORY_MAP.get(cat, f"Unknown-{cat}")] = {
                "Category_ID": cat,
                "Count": n,
                "Accuracy": round(sum(scores) / n, 4) if n else 0,
            }

    ranking = sorted(systems, key=lambda n: aggregated[n]["Accuracy"], reverse=True)

    # Overwrite JSON save logic
    judge_data = {
        "metadata": {"eval_date": datetime.datetime.now().isoformat(), "num_qa": len(qa_list)},
        "per_qa": judge_results,
        "aggregated": aggregated,
        "category_accuracy": category_accuracy,
        "ranking": ranking,
    }
    judge_path = json_dir / f"llm_judge_binary_e2e_{len(qa_list)}qa_{_EXP_NAME}.json"
    with open(judge_path, "w", encoding="utf-8") as f:
        json.dump(judge_data, f, ensure_ascii=False, indent=2)

    # Save Judge Accuracy CSV grouped by Category
    judge_csv_rows = []
    for name in systems:
        for cat_name, cat_data in category_accuracy.get(name, {}).items():
            judge_csv_rows.append({
                "System": name,
                "Category": cat_name,
                "Category_ID": cat_data["Category_ID"],
                "Count": cat_data["Count"],
                "Accuracy": cat_data["Accuracy"],
            })
    if judge_csv_rows:
        judge_csv_path = results_dir / f"llm_judge_by_category_{_EXP_NAME}.csv"
        with open(judge_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["System", "Category", "Category_ID", "Count", "Accuracy"])
            writer.writeheader()
            writer.writerows(judge_csv_rows)
        print(f"[Saved] {judge_csv_path}")

    print(f"\n[Judge Ranking]: {ranking}")
    return judge_data


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="CORE-Mem LOCOMO Evaluation")
    parser.add_argument("--max-qa", type=int, default=None, help="Maximum number of QA pairs to test (default: no limit)")
    parser.add_argument("--dashboard", type=str, default="all", choices=["all", "e2e", "synergy", "stress"])
    parser.add_argument("--category", type=int, default=None, help="Only evaluate QA of specified category (e.g., 2=multi-hop tasks)")
    parser.add_argument("--exp-name", type=str, default=None, help="Experiment name suffix (used to isolate result files; default: auto timestamp)")
    parser.add_argument("--resume", action="store_true", default=False, help="Enable resumption from checkpoints: only load checkpoints matching current --exp-name")
    args = parser.parse_args()

    # Set global experiment name
    global _EXP_NAME
    _EXP_NAME = args.exp_name if args.exp_name else datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    # Initialize log redirection (all prints also written to file)
    log_dir = RESULTS_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"run_{_EXP_NAME}.log"
    _original_stdout = sys.stdout
    tee = Tee(log_file)
    sys.stdout = tee
    try:
        print(f"[Log] All output is also saved to: {log_file}")
        print(f"[Exp] Experiment name: {_EXP_NAME}")

        print("="*60)
        print("CORE-Mem Experiment Framework")
        print("="*60)

        print("\n[Loading LOCOMO data]...")
        if args.category is not None:
            print(f"  [Filter] Only QA with category={args.category} will be evaluated")
        conv_gen_factory = load_locomo_data(category_filter=args.category)

        # Statistics (lightweight iteration, no data accumulation)
        total_conv = 0
        total_memories = 0
        total_qa = 0
        for conv_id, memories, qa_pairs in conv_gen_factory():
            total_conv += 1
            total_memories += len(memories)
            total_qa += len(qa_pairs)
        filter_info = f" (category={args.category})" if args.category is not None else ""
        print(f"  Conversations: {total_conv}, Total memories: {total_memories}, Total QA: {total_qa}{filter_info}")

        # Collect lightweight QA list (for Judge, contains only strings)
        all_qa = []
        for conv_id, memories, qa_pairs in conv_gen_factory():
            for qa in qa_pairs:
                all_qa.append({
                    "question": qa["question"],
                    "answer": qa["answer"],
                    "conversation_id": conv_id,
                    "category": qa.get("category", 0),
                })

        # Assign default category per dashboard; user can override via --category
        def _get_category_for(dashboard: str):
            if args.category is not None:
                return args.category
            return DASHBOARD_CATEGORY_DEFAULT.get(dashboard)

        if args.dashboard in ("all", "e2e"):
            run_e2e_benchmark(conv_gen_factory(), max_qa=args.max_qa)

        if args.dashboard in ("all", "synergy"):
            run_synergy_matrix(conv_gen_factory(), max_qa=args.max_qa, category_filter=_get_category_for("synergy"))

        if args.dashboard in ("all", "stress"):
            run_compression_stress(conv_gen_factory(), max_qa=args.max_qa, category_filter=_get_category_for("stress"))

        if args.dashboard in ("all", "e2e"):
            qa_for_judge = all_qa[:args.max_qa] if args.max_qa else all_qa
            run_llm_judge(qa_for_judge, RESULTS_DIR)

        print("\n" + "="*60)
        print("All evaluations completed!")
        print(f"Results saved to: {RESULTS_DIR}")
        print("="*60)
    finally:
        # Restore stdout and close Tee, ensure all buffered content is flushed to disk
        sys.stdout = _original_stdout
        tee.close()


if __name__ == "__main__":
    main()
