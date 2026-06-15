"""
Supplementary Plus — MiniLM Embedding + Pure Compression Ablation + LLM Judge
=============================================================================

Experiment 1 (E2E): Replace embedding with sentence-transformers/all-MiniLM-L6-v2 (384-dim),
                   and fully re-run 7-system end-to-end comparison.

Experiment 2 (Stress): Use unified NaiveRAG retrieval and isolate 5 compressors:
                  Truncation / LLMLingua2 / Selective-Context / Fisher-V2(Qwen3) / Fisher-V2(Llama)
                  Run separately on Cat 1(single-hop), Cat 2(multi-hop), Cat 3(temporal).

Usage:
    cd evaluator && python run_supp_minilm_ablation.py --dashboard all
    cd evaluator && python run_supp_minilm_ablation.py --dashboard e2e
    cd evaluator && python run_supp_minilm_ablation.py --dashboard stress --category 2
"""

import os
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", os.path.join(_PROJECT_ROOT, ".cache", "huggingface"))
os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(_PROJECT_ROOT, ".cache", "transformers"))

import argparse
import csv
import datetime
import json
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Reuse infrastructure from run_locomo_eval
# ---------------------------------------------------------------------------
from evaluator.run_locomo_eval import (
    Tee, _EXP_NAME, RESULTS_DIR, JSON_DIR, CHECKPOINT_DIR,
    CATEGORY_MAP, DASHBOARD_CATEGORY_DEFAULT,
    _save_json_result, _save_checkpoint, _load_checkpoint,
    _release_system, load_locomo_data, evaluate_answer, count_tokens,
    build_system, get_unified_backend, call_llm, TOP_K_RETRIEVE,
)
from adapters.core_mem import CoreMem

# ---------------------------------------------------------------------------
# Global experiment name (Plus suffix)
# ---------------------------------------------------------------------------
_PLUS_EXP_NAME = "supp_plus_default"


def _set_plus_exp_name(name: str):
    global _PLUS_EXP_NAME
    _PLUS_EXP_NAME = name
    import evaluator.run_locomo_eval as _main_mod
    _main_mod._EXP_NAME = name


# ---------------------------------------------------------------------------
# MiniLM-L6-v2 Embedding (isolated instance, does not pollute the global gte-qwen2)
# ---------------------------------------------------------------------------
class MiniLMEmbedding:
    """MiniLM-L6-v2 embedding generator (384-dim)"""

    def __init__(self):
        self._failed = False
        self._model = None

    def _ensure(self):
        if self._failed or self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
            model_dir = PROJECT_ROOT / "models" / "all-MiniLM-L6-v2"
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model = SentenceTransformer(
                str(model_dir), device=device, local_files_only=True
            )
            print(f"[MiniLM] Loaded on {self._model.device}, dim=384")
        except Exception as e:
            print(f"[MiniLM] Load failed: {e}")
            self._failed = True

    def __call__(self, text: str) -> np.ndarray:
        self._ensure()
        if self._failed:
            raise RuntimeError("MiniLM embedding failed to load")
        emb = self._model.encode(text, normalize_embeddings=True)
        return emb.astype(np.float32)


_mini_lm_embedding = MiniLMEmbedding()


def _get_minilm_backend():
    """Create an isolated UnifiedMemoryBackend (MiniLM 384-dim)"""
    from evaluator.unified_memory_backend import UnifiedMemoryBackend
    db_path = RESULTS_DIR / "unified_memory_minilm.db"
    backend = UnifiedMemoryBackend(embedding_fn=_mini_lm_embedding, dim=384, db_path=str(db_path))
    return backend


# ---------------------------------------------------------------------------
# Dashboard 1: E2E full comparison (MiniLM Embedding)
# ---------------------------------------------------------------------------
def run_e2e_minilm(conv_generator, max_qa: int = None):
    """E2E: full comparison of 7 systems, all using MiniLM embedding, no compression."""
    print("\n" + "="*60)
    print("Supp Plus Dashboard 1: End-to-End (MiniLM Embedding)")
    print("="*60)

    conv_list = list(conv_generator)
    backend = _get_minilm_backend()
    print(backend.describe())

    systems = [
        "NaiveRAG", "Mem0", "MemoryOS",
        "MemoryBank-Fixed",
        "CoreMem-V3", "CoreMem-V3-Pure", "CoreMem-V3-Fusion",
    ]

    results = []
    for sys_name in systems:
        ckpt = _load_checkpoint(sys_name, "e2e")
        if ckpt and ckpt.get("completed"):
            print(f"\n[Skip {sys_name}] Already completed")
            agg = ckpt.get("partial_aggregated", {})
            results.append({
                "System": sys_name,
                "ROUGE-L": agg.get("avg_rouge_l", 0),
                "Hit@1": agg.get("hit_at_1", 0),
                "Hit@5": agg.get("hit_at_5", 0),
                "Hit@10": agg.get("hit_at_10", 0),
                "Total_Runtime_ms": round(agg.get("total_compute_time_ms", 0) + agg.get("total_api_time_ms", 0), 1),
                "Peak_VRAM_MB": 0,
                "Prompt_Tokens": agg.get("total_prompt_tokens", 0),
                "Completion_Tokens": agg.get("total_completion_tokens", 0),
                "Total_Tokens": agg.get("total_prompt_tokens", 0) + agg.get("total_completion_tokens", 0),
                "Total_Compute_ms": agg.get("total_compute_time_ms", 0),
                "Total_API_ms": agg.get("total_api_time_ms", 0),
            })
            continue

        system = None
        try:
            print(f"\n[Evaluating {sys_name}]...")
            system = build_system(sys_name, backend=backend, embedding_fn=_mini_lm_embedding)

            all_qa_results = []
            total_rouge = 0.0
            hit1_count = 0
            hit5_count = 0
            hit10_count = 0
            total_prompt_tokens = 0
            total_completion_tokens = 0
            total_compute_time_ms = 0.0
            total_api_time_ms = 0.0
            total_qa = 0
            completed_convs = []
            peak_vram = 0.0

            if ckpt and not ckpt.get("completed"):
                print(f"  [Resume] From previous run ({len(ckpt.get('completed_conversations', []))} conversations done)")
                all_qa_results = ckpt.get("qa_results", [])
                agg = ckpt.get("partial_aggregated", {})
                total_rouge = agg.get("total_rouge", 0.0)
                total_compute_time_ms = agg.get("total_compute_time_ms", 0.0)
                total_api_time_ms = agg.get("total_api_time_ms", 0.0)
                total_prompt_tokens = agg.get("total_prompt_tokens", 0)
                total_completion_tokens = agg.get("total_completion_tokens", 0)
                hit1_count = agg.get("hit1_count", 0)
                hit5_count = agg.get("hit5_count", 0)
                hit10_count = agg.get("hit10_count", 0)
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
                    continue

                print(f"\n    [Conv {conv_idx+1}/{n_convs}] {conv_id} | {len(memories)} memories | {len(qa_to_run)} QA")
                backend.reset()
                system.reset()
                for mem in memories:
                    system.add_memory(mem)

                for qa_idx, qa in enumerate(qa_to_run):
                    q = qa["question"]
                    gt = qa["answer"]
                    ev_ids = set(qa.get("evidence", []))
                    print(f"      [QA {qa_idx+1}/{len(qa_to_run)}] {q[:60]}...", end=" ", flush=True)

                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    t0 = time.time()

                    retrieved = system.retrieve(q, top_k=TOP_K_RETRIEVE)
                    retrieved_text = "\n".join([r.get("text", "") for r in retrieved])

                    # Hit@1/5/10
                    hit_at_1 = False
                    hit_at_5 = False
                    hit_at_10 = False
                    if retrieved:
                        top1_id = retrieved[0].get("id", "")
                        if isinstance(top1_id, list):
                            hit_at_1 = any(rid in ev_ids for rid in top1_id)
                        else:
                            hit_at_1 = top1_id in ev_ids
                        for r in retrieved[:5]:
                            rid = r.get("id", "")
                            if isinstance(rid, list):
                                if any(ri in ev_ids for ri in rid):
                                    hit_at_5 = True
                                    break
                            else:
                                if rid in ev_ids:
                                    hit_at_5 = True
                                    break
                        for r in retrieved[:10]:
                            rid = r.get("id", "")
                            if isinstance(rid, list):
                                if any(ri in ev_ids for ri in rid):
                                    hit_at_10 = True
                                    break
                            else:
                                if rid in ev_ids:
                                    hit_at_10 = True
                                    break

                    if hit_at_1:
                        hit1_count += 1
                    if hit_at_5:
                        hit5_count += 1
                    if hit_at_10:
                        hit10_count += 1

                    # E2E: identity compress (no compression)
                    compressed = retrieved_text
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

                    print(f"ROUGE={eval_result['rouge_l']:.3f} | Hit@1={hit_at_1} | Tokens={eval_result.get('prompt_tokens',0)+eval_result.get('completion_tokens',0)}")

                    all_qa_results.append({
                        "qa_idx": total_qa,
                        "conversation_id": conv_id,
                        "question": q,
                        "ground_truth": gt,
                        "evidence_ids": list(ev_ids),
                        "retrieved_ids": [r.get("id", "") for r in retrieved],
                        "retrieved_text": retrieved_text,
                        "compressed_text": compressed,
                        "answer": eval_result["answer"],
                        "rouge_l": eval_result["rouge_l"],
                        "hit_at_1": hit_at_1,
                        "hit_at_5": hit_at_5,
                        "hit_at_10": hit_at_10,
                        "prompt_tokens": eval_result["prompt_tokens"],
                        "completion_tokens": eval_result["completion_tokens"],
                        "compute_time_ms": round(compute_time_ms, 1),
                        "api_time_ms": round(api_time_ms, 1),
                        "category": qa.get("category", 0),
                        "peak_vram_mb": round(vram, 1) if torch.cuda.is_available() else 0,
                    })
                    total_qa += 1

                completed_convs.append(conv_id)

                partial_agg = {
                    "total_rouge": total_rouge,
                    "hit1_count": hit1_count,
                    "hit5_count": hit5_count,
                    "hit10_count": hit10_count,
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
                "hit_at_1": round(hit1_count / n, 4) if n else 0,
                "hit_at_5": round(hit5_count / n, 4) if n else 0,
                "hit_at_10": round(hit10_count / n, 4) if n else 0,
                "total_prompt_tokens": total_prompt_tokens,
                "total_completion_tokens": total_completion_tokens,
                "total_compute_time_ms": round(total_compute_time_ms, 1),
                "total_api_time_ms": round(total_api_time_ms, 1),
            }
            results.append({
                "System": sys_name,
                "ROUGE-L": aggregated["avg_rouge_l"],
                "Hit@1": aggregated["hit_at_1"],
                "Hit@5": aggregated["hit_at_5"],
                "Hit@10": aggregated["hit_at_10"],
                "Total_Runtime_ms": round(total_compute_time_ms + total_api_time_ms, 1),
                "Peak_VRAM_MB": round(peak_vram, 1),
                "Prompt_Tokens": total_prompt_tokens,
                "Completion_Tokens": total_completion_tokens,
                "Total_Tokens": total_prompt_tokens + total_completion_tokens,
                "Total_Compute_ms": aggregated["total_compute_time_ms"],
                "Total_API_ms": aggregated["total_api_time_ms"],
            })
            print(f"  ROUGE-L={results[-1]['ROUGE-L']}, Hit@1={results[-1]['Hit@1']}, Time={results[-1]['Total_Runtime_ms']}ms")

            _save_json_result(sys_name, "e2e", all_qa_results, aggregated, JSON_DIR)
            _save_checkpoint(sys_name, "e2e", all_qa_results, aggregated, completed=True, completed_conversations=completed_convs)
        except Exception as e:
            import traceback
            print(f"\n[ERROR] {sys_name} failed: {e}")
            traceback.print_exc()
        finally:
            if system is not None:
                _release_system(system)

    csv_path = RESULTS_DIR / f"e2e_supp_plus_{_PLUS_EXP_NAME}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["System", "ROUGE-L", "Hit@1", "Hit@5", "Hit@10",
                                               "Total_Runtime_ms", "Peak_VRAM_MB",
                                               "Prompt_Tokens", "Completion_Tokens", "Total_Tokens",
                                               "Total_Compute_ms", "Total_API_ms"])
        writer.writeheader()
        writer.writerows(results)
    print(f"\n[Saved] {csv_path}")

    # Category grouping
    by_category_rows = []
    for sys_name in systems:
        sys_ckpt = _load_checkpoint(sys_name, "e2e")
        qa_list = sys_ckpt.get("qa_results", []) if sys_ckpt else []
        if not qa_list:
            continue
        cat_groups = {}
        for qa in qa_list:
            cat = qa.get("category", 0)
            cat_groups.setdefault(cat, []).append(qa)
        for cat, items in cat_groups.items():
            n = len(items)
            rouge_avg = round(sum(r["rouge_l"] for r in items) / n, 4) if n else 0
            hit1_avg = round(sum(1 for r in items if r.get("hit_at_1")) / n, 4) if n else 0
            hit5_avg = round(sum(1 for r in items if r.get("hit_at_5")) / n, 4) if n else 0
            hit10_avg = round(sum(1 for r in items if r.get("hit_at_10")) / n, 4) if n else 0
            by_category_rows.append({
                "System": sys_name,
                "Category": CATEGORY_MAP.get(cat, f"Unknown-{cat}"),
                "Category_ID": cat,
                "Count": n,
                "ROUGE-L": rouge_avg,
                "Hit@1": hit1_avg,
                "Hit@5": hit5_avg,
                "Hit@10": hit10_avg,
            })

    if by_category_rows:
        cat_csv = RESULTS_DIR / f"e2e_supp_plus_by_category_{_PLUS_EXP_NAME}.csv"
        with open(cat_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["System", "Category", "Category_ID", "Count",
                                                   "ROUGE-L", "Hit@1", "Hit@5", "Hit@10"])
            writer.writeheader()
            writer.writerows(by_category_rows)
        print(f"[Saved] {cat_csv}")

    return results


# ---------------------------------------------------------------------------
# Dashboard 2: Pure Compression Ablation (unified retrieval + LLM Judge)
# ---------------------------------------------------------------------------
def run_stress_ablation(conv_generator, max_qa: int = None, category_filter: int = None):
    """Stress: unified NaiveRAG retrieval, isolated comparison of 5 compressors x 3 budgets x 3 categories."""
    print("\n" + "="*60)
    print("Supp Plus Dashboard 2: Compression Ablation")
    if category_filter is not None:
        print(f"  [Filter] Using {CATEGORY_MAP.get(category_filter, category_filter)} QA only")
    print("="*60)

    conv_list = list(conv_generator)
    backend = _get_minilm_backend()

    # Unified retriever
    retriever = build_system("NaiveRAG", backend=backend, embedding_fn=_mini_lm_embedding)

    # Compressor unified interface: fn(text, budget) -> compressed_text
    from adapters.llmlingua2_adapter import LLMLingua2Adapter
    from adapters.selective_context_adapter import SelectiveContextAdapter
    from adapters.base_adapter import _token_aware_truncate

    qwen3_path = str(PROJECT_ROOT / "models" / "qwen3")
    llama_path = str(PROJECT_ROOT / "models" / "Llama-3.2-1B")
    smolLM2_path = str(PROJECT_ROOT / "models" / "SmolLM2-360M")

    compressors_cfg = [
        ("Truncation", None, lambda text, b: _token_aware_truncate(text, b)),
        ("LLMLingua2", None, None),  # special handling, needs adapter instance
        ("Selective-Context", qwen3_path, None),  # special handling
        ("Fisher-V2", qwen3_path, None),  # special handling, CoreMem instance
        ("Fisher-V2-Llama", llama_path, None),  # special handling
        ("Fisher-V2-SmolLM2", smolLM2_path, None),  # added SmolLM2
        ("Fisher-V3", qwen3_path, None),  # added V3
        ("Fisher-V3-Llama", llama_path, None),  # added V3 Llama
        ("Fisher-V3-SmolLM2", smolLM2_path, None),  # added V3 SmolLM2
    ]

    budgets = [1000, 500, 250]

    # Determine categories to run
    categories = [3] if category_filter is None else [category_filter]

    all_results = []

    for cat in categories:
        cat_name = CATEGORY_MAP.get(cat, f"Cat-{cat}")
        print(f"\n--- Category {cat}: {cat_name} ---")

        for comp_name, model_path, comp_fn in compressors_cfg:
            for budget in budgets:
                combo_name = f"{comp_name}_cat{cat}_budget{budget}"
                print(f"\n[Evaluating {combo_name}]...")

                ckpt = _load_checkpoint(combo_name, "stress")
                if ckpt and ckpt.get("completed"):
                    print(f"  [Skip] Already completed")
                    agg = ckpt["aggregated"]
                    all_results.append({
                        "Category": cat_name,
                        "Category_ID": cat,
                        "Compressor": comp_name,
                        "Token_Budget": budget,
                        "ROUGE-L": agg["avg_rouge_l"],
                        "Prompt_Tokens": agg["total_prompt_tokens"],
                        "Completion_Tokens": agg["total_completion_tokens"],
                        "Total_Tokens": agg["total_prompt_tokens"] + agg["total_completion_tokens"],
                        "Total_Compute_ms": agg["total_compute_time_ms"],
                        "Total_API_ms": agg["total_api_time_ms"],
                    })
                    continue

                # Initialize compressor instance
                comp_instance = None
                try:
                    if comp_name == "LLMLingua2":
                        from src.config import settings
                        llm_path = settings["models"]["llmlingua_path"]
                        comp_instance = LLMLingua2Adapter(embedding_fn=_mini_lm_embedding, backend=backend)
                        comp_instance._ensure_compressor()
                        def _compress_fn(text, b):
                            return comp_instance.compress(text, token_budget=b)
                    elif comp_name == "Selective-Context":
                        comp_instance = SelectiveContextAdapter(embedding_fn=_mini_lm_embedding, backend=backend, model_path=model_path)
                        comp_instance._ensure_compressor()
                        def _compress_fn(text, b):
                            return comp_instance.compress(text, token_budget=b)
                    elif comp_name.startswith("Fisher-V2") or comp_name.startswith("Fisher-V3"):
                        version = "v3" if comp_name.startswith("Fisher-V3") else "v2"
                        comp_instance = CoreMem(
                            embedding_fn=_mini_lm_embedding, backend=backend,
                            fisher_version=version,
                            distiller_path=model_path,
                        )
                        def _compress_fn(text, b):
                            return comp_instance.compress(text, token_budget=b)
                    else:  # Truncation
                        def _compress_fn(text, b):
                            return _token_aware_truncate(text, b)

                    all_qa_results = []
                    total_rouge = 0.0
                    total_prompt_tokens = 0
                    total_completion_tokens = 0
                    total_compute_time_ms = 0.0
                    total_api_time_ms = 0.0
                    total_qa = 0
                    completed_convs = []
                    peak_vram = 0.0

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

                        # Category filter
                        qa_pairs = [qa for qa in qa_pairs if qa.get("category") == cat]
                        qa_to_run = qa_pairs[:remaining] if remaining is not None else qa_pairs
                        if remaining is not None:
                            remaining -= len(qa_to_run)
                        if not qa_to_run:
                            continue

                        print(f"\n    [Conv {conv_idx+1}/{n_convs}] {conv_id} | {len(memories)} memories | {len(qa_to_run)} QA")
                        backend.reset()
                        retriever.reset()
                        for mem in memories:
                            retriever.add_memory(mem)

                        for qa_idx, qa in enumerate(qa_to_run):
                            q = qa["question"]
                            gt = qa["answer"]
                            print(f"      [QA {qa_idx+1}/{len(qa_to_run)}] {q[:60]}...", end=" ", flush=True)

                            if torch.cuda.is_available():
                                torch.cuda.reset_peak_memory_stats()
                            t0 = time.time()

                            # Unified retrieval
                            retrieved = retriever.retrieve(q, top_k=TOP_K_RETRIEVE)
                            retrieved_text = "\n".join([r.get("text", "") for r in retrieved])

                            # Compression
                            compressed = _compress_fn(retrieved_text, budget)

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
                                "peak_vram_mb": round(vram, 1) if torch.cuda.is_available() else 0,
                            })
                            total_qa += 1

                        completed_convs.append(conv_id)

                        partial_agg = {
                            "total_rouge": total_rouge,
                            "total_prompt_tokens": total_prompt_tokens,
                            "total_completion_tokens": total_completion_tokens,
                            "total_compute_time_ms": round(total_compute_time_ms, 1),
                            "total_api_time_ms": round(total_api_time_ms, 1),
                        }
                        _save_checkpoint(combo_name, "stress", all_qa_results, partial_agg,
                                         completed=False, completed_conversations=completed_convs)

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
                    all_results.append({
                        "Category": cat_name,
                        "Category_ID": cat,
                        "Compressor": comp_name,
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
                    _save_checkpoint(combo_name, "stress", all_qa_results, aggregated,
                                     completed=True, completed_conversations=completed_convs)
                except Exception as e:
                    import traceback
                    print(f"\n[ERROR] {combo_name} failed: {e}")
                    traceback.print_exc()
                finally:
                    if comp_instance is not None:
                        try:
                            comp_instance.reset()
                            _release_system(comp_instance)
                        except Exception:
                            pass

    csv_path = RESULTS_DIR / f"compression_ablation_supp_plus_{_PLUS_EXP_NAME}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Category", "Category_ID", "Compressor", "Token_Budget",
                                               "ROUGE-L", "Prompt_Tokens", "Completion_Tokens",
                                               "Total_Tokens", "Total_Compute_ms", "Total_API_ms"])
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\n[Saved] {csv_path}")
    return all_results


# ---------------------------------------------------------------------------
# LLM Judge (reuse run_locomo_eval logic, but for Plus experiments)
# ---------------------------------------------------------------------------
def run_llm_judge_plus(qa_list, results_dir, exp_name: str, dashboard: str = "e2e", json_glob: str = None):
    """Run LLM Judge on Plus experiment results."""
    json_dir = Path(JSON_DIR)
    if json_glob:
        pattern = json_glob
    else:
        pattern = f"{dashboard}_*_{exp_name}.json"
    json_files = [f for f in json_dir.glob(pattern) if exp_name in f.name]
    if not json_files:
        print(f"[LLM Judge Plus] No JSON files found for exp='{exp_name}', dashboard='{dashboard}', skipping.")
        return

    print(f"[LLM Judge Plus] Found {len(json_files)} files for {dashboard}")

    system_answers = {}
    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            data = json.load(f)
        sys_name = data["metadata"]["system"]
        answers = [qa["answer"] for qa in data["per_qa"]]
        system_answers[sys_name] = answers

    systems = list(system_answers.keys())
    valid_systems = [n for n in systems if len(system_answers[n]) == len(qa_list)]
    for name in systems:
        if name not in valid_systems:
            print(f"  [Skip {name}] Answer count mismatch ({len(system_answers[name])} vs {len(qa_list)})")
    systems = valid_systems
    if not systems:
        print("[LLM Judge Plus] No valid systems to judge, skipping.")
        return

    # ---- Resume: check partial results ----
    partial_path = json_dir / f"llm_judge_{dashboard}_{len(qa_list)}qa_{exp_name}_partial.json"
    judge_results = []
    start_idx = 0
    if partial_path.exists():
        try:
            with open(partial_path, "r", encoding="utf-8") as f:
                partial_data = json.load(f)
            existing_systems = partial_data.get("metadata", {}).get("systems", [])
            if set(existing_systems) == set(systems):
                judge_results = partial_data.get("per_qa", [])
                start_idx = len(judge_results)
                print(f"  [Resume] Found partial result with {start_idx}/{len(qa_list)} QA judged. Resuming...")
            else:
                print(f"  [Warning] Partial result systems mismatch ({existing_systems} vs {systems}), starting from scratch.")
        except Exception as e:
            print(f"  [Warning] Failed to load partial result: {e}, starting from scratch.")

    print("\n" + "="*60)
    print(f"Running LLM-as-a-Judge for {dashboard} (Binary Strict Mode)")
    print(f"  Systems: {', '.join(systems)}")
    print(f"  QA Count: {len(qa_list)} | Resuming from QA {start_idx+1}")
    print("="*60)

    for i, qa in enumerate(qa_list[start_idx:], start=start_idx):
        q = qa["question"]
        gt = qa["answer"]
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
            prompt = judge_prefix + f"Model Response: {sys_ans}\n\nIs the model response correct? Answer yes or no only."
            generated, _, _, _ = call_llm(prompt, max_tokens=2)
            ans_clean = re.sub(r'[^\w\s]', '', generated.strip().lower())
            scores[name] = 1 if ans_clean.startswith("yes") else 0

        judge_results.append({
            "qa_idx": i,
            "question": q,
            "ground_truth": gt,
            "scores": scores,
            "category": qa.get("category", 0),
        })
        print(f"  [Judge] QA {i+1}/{len(qa_list)} done.")

        # Save partial result every 100 QA
        if (len(judge_results) % 100) == 0:
            partial_data = {
                "metadata": {
                    "eval_date": datetime.datetime.now().isoformat(),
                    "num_qa": len(qa_list),
                    "completed_qa": len(judge_results),
                    "exp_name": exp_name,
                    "dashboard": dashboard,
                    "systems": systems,
                },
                "per_qa": judge_results,
            }
            with open(partial_path, "w", encoding="utf-8") as f:
                json.dump(partial_data, f, ensure_ascii=False, indent=2)
            print(f"    [Partial Saved] {partial_path.name} ({len(judge_results)}/{len(qa_list)} QA)")

    aggregated = {}
    for name in systems:
        acc_list = [r["scores"][name] for r in judge_results]
        aggregated[name] = {"Accuracy": round(sum(acc_list) / len(acc_list), 4)}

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

    judge_data = {
        "metadata": {
            "eval_date": datetime.datetime.now().isoformat(),
            "num_qa": len(qa_list),
            "exp_name": exp_name,
            "dashboard": dashboard,
        },
        "per_qa": judge_results,
        "aggregated": aggregated,
        "category_accuracy": category_accuracy,
        "ranking": ranking,
    }
    judge_path = json_dir / f"llm_judge_{dashboard}_{len(qa_list)}qa_{exp_name}.json"
    with open(judge_path, "w", encoding="utf-8") as f:
        json.dump(judge_data, f, ensure_ascii=False, indent=2)
    print(f"\n[Saved] {judge_path}")

    # Remove partial file
    if partial_path.exists():
        partial_path.unlink()
        print(f"[Cleaned] Partial checkpoint removed.")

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
        judge_csv_path = results_dir / f"llm_judge_{dashboard}_by_category_{exp_name}.csv"
        with open(judge_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["System", "Category", "Category_ID", "Count", "Accuracy"])
            writer.writeheader()
            writer.writerows(judge_csv_rows)
        print(f"[Saved] {judge_csv_path}")

    print("\n" + "="*60)
    print(f"LLM Judge Summary ({dashboard})")
    print("="*60)
    for name in ranking:
        print(f"  {name}: Accuracy = {aggregated[name]['Accuracy']}")
    print("="*60)
    return judge_data


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="SIGMA Supp Plus: MiniLM + Ablation")
    parser.add_argument("--max-qa", type=int, default=None, help="Maximum number of QA pairs to test")
    parser.add_argument("--dashboard", type=str, default="all", choices=["all", "e2e", "stress"])
    parser.add_argument("--category", type=int, default=None, help="Only evaluate the specified category in stress test")
    parser.add_argument("--exp-name", type=str, default=None, help="Experiment name suffix (default: auto timestamp)")
    parser.add_argument("--resume", action="store_true", default=False, help="Enable resumption from checkpoints")
    args = parser.parse_args()

    exp_name = args.exp_name if args.exp_name else datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    _set_plus_exp_name(exp_name)

    log_dir = RESULTS_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"run_supp_plus_{_PLUS_EXP_NAME}.log"
    _original_stdout = sys.stdout
    tee = Tee(log_file)
    sys.stdout = tee
    try:
        print(f"[Log] All output is also saved to: {log_file}")
        print(f"[Exp] Plus experiment name: {_PLUS_EXP_NAME}")

        print("="*60)
        print("SIGMA Supplementary Plus Experiment Framework")
        print("="*60)

        print("\n[Loading LOCOMO data]...")
        conv_gen_factory = load_locomo_data()

        total_conv = 0
        total_memories = 0
        total_qa = 0
        for conv_id, memories, qa_pairs in conv_gen_factory():
            total_conv += 1
            total_memories += len(memories)
            total_qa += len(qa_pairs)
        print(f"  Conversations: {total_conv}, Total memories: {total_memories}, Total QA: {total_qa}")

        # Build qa_list for Judge
        qa_for_judge = []
        for conv_id, memories, qa_pairs in conv_gen_factory():
            for qa in qa_pairs:
                qa_for_judge.append({
                    "question": qa["question"],
                    "answer": qa["answer"],
                    "category": qa.get("category", 0),
                })
        if args.max_qa:
            qa_for_judge = qa_for_judge[:args.max_qa]

        if args.dashboard in ("all", "e2e"):
            run_e2e_minilm(conv_gen_factory(), max_qa=args.max_qa)
            run_llm_judge_plus(qa_for_judge, RESULTS_DIR, _PLUS_EXP_NAME, dashboard="e2e")

        if args.dashboard in ("all", "stress"):
            run_stress_ablation(conv_gen_factory(), max_qa=args.max_qa, category_filter=args.category)
            # Stress LLM Judge: grouped by category, matching stress_*_*.json
            for cat in ([args.category] if args.category else [3]):
                cat_qa = [q for q in qa_for_judge if q.get("category") == cat]
                if cat_qa:
                    run_llm_judge_plus(cat_qa, RESULTS_DIR, _PLUS_EXP_NAME,
                                       dashboard="stress", json_glob=f"stress_*_{_PLUS_EXP_NAME}.json")

        print("\n" + "="*60)
        print("All Plus evaluations completed!")
        print(f"Results saved to: {RESULTS_DIR}")
        print("="*60)
    finally:
        sys.stdout = _original_stdout
        tee.close()


if __name__ == "__main__":
    main()
