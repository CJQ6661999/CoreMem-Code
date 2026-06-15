"""
Supplementary Experiment Script — Only run newly added/updated system configurations
===================================================================================

Does not modify run_locomo_eval.py, only reuses its infrastructure.

New experiments:
  - E2E: MemoryBank-Fixed, CoreMem-V3, CoreMem-V3-Pure, CoreMem-V3-Fusion
  - Synergy: Optimized 3×3 matrix (retriever + compressor both use optimized versions)
  - Stress: CoreMem-V3-Fusion, CoreMem-V3-V2, MemoryBank-Fixed

Usage:
    cd evaluator && python run_supplementary_experiments.py --exp-name supp_v1
    cd evaluator && python run_supplementary_experiments.py --dashboard e2e --max-qa 30
    cd evaluator && python run_supplementary_experiments.py --dashboard synergy --max-qa 30
    cd evaluator && python run_supplementary_experiments.py --dashboard stress --max-qa 30
"""

import os
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", os.path.join(_PROJECT_ROOT, ".cache", "huggingface"))
os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(_PROJECT_ROOT, ".cache", "transformers"))

import argparse
import csv
import datetime
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluator.run_locomo_eval import (
    Tee, _EXP_NAME, RESULTS_DIR, JSON_DIR, CHECKPOINT_DIR,
    CATEGORY_MAP, DASHBOARD_CATEGORY_DEFAULT, _save_json_result, _save_checkpoint, _load_checkpoint,
    _release_system, load_locomo_data, evaluate_answer, count_tokens,
    build_system, get_unified_backend, _shared_embedding, TOP_K_RETRIEVE,
    run_llm_judge, call_llm,
)

_SUPP_EXP_NAME = "supplementary_default"


def _set_supp_exp_name(name: str):
    """Set the global experiment name to isolate checkpoints"""
    global _SUPP_EXP_NAME
    _SUPP_EXP_NAME = name
    import evaluator.run_locomo_eval as _main_mod
    _main_mod._EXP_NAME = name


# ---------------------------------------------------------------------------
# Dashboard 1: E2E Supplementary Experiment
# ---------------------------------------------------------------------------

def run_e2e_supplementary(conv_generator, max_qa: int = None):
    """E2E: Run newly added/updated systems (MemoryBank fixed + Riemannian V3 series)"""
    systems = ["MemoryBank-Fixed", "CoreMem-V3", "CoreMem-V3-Pure", "CoreMem-V3-Fusion"]

    print("\n" + "="*60)
    print("Supplementary Dashboard 1: End-to-End Benchmark")
    print(f"Systems: {systems}")
    print("="*60)

    conv_list = list(conv_generator)
    backend = get_unified_backend()
    print(backend.describe())
    print(f"  [Storage] {backend.get_storage_stats()}")

    results = []
    for sys_name in systems:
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
            all_qa_results = []
            total_rouge = 0.0
            total_compute_time_ms = 0.0
            total_api_time_ms = 0.0
            peak_vram = 0.0
            hit1_count = 0
            hit5_count = 0
            hit10_count = 0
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
                hit1_count = agg.get("hit1_count", 0)
                hit5_count = agg.get("hit5_count", 0)
                hit10_count = agg.get("hit10_count", 0)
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

                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    t0 = time.time()

                    retrieved = system.retrieve(q, top_k=TOP_K_RETRIEVE)
                    retrieved_text = "\n".join([r.get("text", "") for r in retrieved])

                    # Hit@1 / Hit@5 / Hit@10
                    hit_at_1 = False
                    hit_at_5 = False
                    hit_at_10 = False
                    if retrieved:
                        # Hit@1
                        top1_id = retrieved[0].get("id", "")
                        if isinstance(top1_id, list):
                            hit_at_1 = any(rid in ev_ids for rid in top1_id)
                        else:
                            hit_at_1 = top1_id in ev_ids
                        # Hit@5
                        for r in retrieved[:5]:
                            rid = r.get("id", "")
                            if isinstance(rid, list):
                                if any(rid_item in ev_ids for rid_item in rid):
                                    hit_at_5 = True
                                    break
                            else:
                                if rid in ev_ids:
                                    hit_at_5 = True
                                    break
                        # Hit@10
                        for r in retrieved[:10]:
                            rid = r.get("id", "")
                            if isinstance(rid, list):
                                if any(rid_item in ev_ids for rid_item in rid):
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
                        "evidence_ids": list(ev_ids),
                        "retrieved_ids": [r.get("id") for r in retrieved],
                        "retrieved_text": retrieved_text,
                        "compressed_text": compressed,
                        "retrieved_tokens": retrieved_tokens,
                        "compressed_tokens": compressed_tokens,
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

                system.reset()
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
            print(f"  ROUGE-L={results[-1]['ROUGE-L']}, Hit@1={results[-1]['Hit@1']}, Time={results[-1]['Total_Runtime_ms']}ms, VRAM={results[-1]['Peak_VRAM_MB']}MB")

            _save_json_result(sys_name, "e2e", all_qa_results, aggregated, JSON_DIR)
            _save_checkpoint(sys_name, "e2e", all_qa_results, aggregated, completed=True, completed_conversations=completed_convs)
        except Exception as e:
            import traceback
            print(f"\n[ERROR] {sys_name} failed: {e}")
            traceback.print_exc()
        finally:
            if system is not None:
                _release_system(system)

    csv_path = RESULTS_DIR / f"e2e_supplementary_{_SUPP_EXP_NAME}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["System", "ROUGE-L", "Hit@1", "Hit@5", "Hit@10", "Total_Runtime_ms", "Peak_VRAM_MB", "Prompt_Tokens", "Completion_Tokens", "Total_Tokens", "Total_Compute_ms", "Total_API_ms"])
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
        cat_csv = RESULTS_DIR / f"e2e_supplementary_by_category_{_SUPP_EXP_NAME}.csv"
        with open(cat_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["System", "Category", "Category_ID", "Count", "ROUGE-L", "Hit@1", "Hit@5", "Hit@10"])
            writer.writeheader()
            writer.writerows(by_category_rows)
        print(f"[Saved] {cat_csv}")

    return results


# ---------------------------------------------------------------------------
# Dashboard 2: Synergy Matrix (optimized version, 3×3)
# ---------------------------------------------------------------------------

def run_synergy_supplementary(conv_generator, max_qa: int = None, category_filter: int = None):
    """Synergy: Re-run 3×3 matrix with optimized retriever and compressor

    Retrievers:
      - Cosine (NaiveRAG)
      - OS_Retrieval (MemoryOSAdapter)
      - Riemannian_V3_Fusion (CoreMem V3, alpha=0.5, zscore)

    Compressors:
      - Truncation (NaiveRAG)
      - LLMLingua2 (LLMLingua2Adapter)
      - Fisher_V2 (CoreMem fisher_version="v2")
    """
    if category_filter is None:
        category_filter = DASHBOARD_CATEGORY_DEFAULT.get("synergy", 2)

    print("\n" + "="*60)
    print("Supplementary Dashboard 2: Synergy Matrix (Optimized)")
    if category_filter is not None:
        print(f"  [Filter] Using {CATEGORY_MAP.get(category_filter, category_filter)} QA only")
    print("="*60)

    conv_list = list(conv_generator)
    backend = get_unified_backend()

    retrievers = {
        "Cosine": build_system("NaiveRAG"),
        "OS_Retrieval": build_system("MemoryOS"),
        "Riemannian_V3_Fusion": build_system("CoreMem-V3-Fusion"),
    }
    compressors = {
        "Truncation": build_system("NaiveRAG"),
        "LLMLingua2": build_system("LLMLingua2"),
        "Fisher_V2": build_system("CoreMem-V3-V2"),
    }

    # 4 pure baseline combos already completed in original experiment, skip
    SKIP_COMBOS = {
        "Cosine_Truncation", "Cosine_LLMLingua2",
        "OS_Retrieval_Truncation", "OS_Retrieval_LLMLingua2",
    }

    results = []
    for r_name, r_sys in retrievers.items():
        for c_name, c_sys in compressors.items():
            combo_name = f"{r_name}_{c_name}"
            if combo_name in SKIP_COMBOS:
                print(f"\n  [Skip {combo_name}] Already completed in original experiment")
                continue

            ckpt = _load_checkpoint(combo_name, "synergy")
            if ckpt and ckpt.get("completed"):
                print(f"\n  [Skip {combo_name}] Already completed")
                agg = ckpt["aggregated"]
                total_tokens = agg["total_prompt_tokens"] + agg["total_completion_tokens"]
                results.append({
                    "Retrieval": r_name,
                    "Compression": c_name,
                    "ROUGE-L": agg.get("avg_rouge_l", 0),
                    "Prompt_Tokens": agg.get("total_prompt_tokens", 0),
                    "Completion_Tokens": agg.get("total_completion_tokens", 0),
                    "Total_Tokens": total_tokens,
                    "Total_Compute_ms": agg.get("total_compute_time_ms", 0),
                    "Total_API_ms": agg.get("total_api_time_ms", 0),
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
                peak_vram = 0.0
                hit1_count = 0
                hit5_count = 0
                hit10_count = 0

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
                        ev_ids = set(qa.get("evidence", []))
                        print(f"      [QA {qa_idx+1}/{len(qa_to_run)}] {q[:60]}...", end=" ", flush=True)

                        if torch.cuda.is_available():
                            torch.cuda.reset_peak_memory_stats()
                        t0 = time.time()

                        retrieved = r_sys.retrieve(q, top_k=TOP_K_RETRIEVE)
                        retrieved_text = "\n".join([r.get("text", "") for r in retrieved])
                        compressed = c_sys.compress(retrieved_text, token_budget=300)
                        compute_time_ms = (time.time() - t0) * 1000
                        total_compute_time_ms += compute_time_ms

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

                        if hit_at_1:
                            hit1_count += 1
                        if hit_at_5:
                            hit5_count += 1
                        if hit_at_10:
                            hit10_count += 1

                        all_qa_results.append({
                            "qa_idx": total_qa,
                            "conversation_id": conv_id,
                            "question": q,
                            "ground_truth": gt,
                            "evidence_ids": list(ev_ids),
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
                    _save_checkpoint(combo_name, "synergy", all_qa_results, partial_agg, completed=False, completed_conversations=completed_convs)

                n = total_qa
                rouge_avg = round(total_rouge / n, 4) if n else 0
                total_tokens = total_prompt_tokens + total_completion_tokens
                aggregated = {
                    "avg_rouge_l": rouge_avg,
                    "hit_at_1": round(hit1_count / n, 4) if n else 0,
                    "hit_at_5": round(hit5_count / n, 4) if n else 0,
                    "hit_at_10": round(hit10_count / n, 4) if n else 0,
                    "total_prompt_tokens": total_prompt_tokens,
                    "total_completion_tokens": total_completion_tokens,
                    "total_compute_time_ms": round(total_compute_time_ms, 1),
                    "total_api_time_ms": round(total_api_time_ms, 1),
                }
                results.append({
                    "Retrieval": r_name,
                    "Compression": c_name,
                    "ROUGE-L": rouge_avg,
                    "Hit@1": aggregated["hit_at_1"],
                    "Hit@5": aggregated["hit_at_5"],
                    "Hit@10": aggregated["hit_at_10"],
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

    csv_path = RESULTS_DIR / f"synergy_matrix_supplementary_{_SUPP_EXP_NAME}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Retrieval", "Compression", "ROUGE-L", "Hit@1", "Hit@5", "Hit@10", "Prompt_Tokens", "Completion_Tokens", "Total_Tokens", "Total_Compute_ms", "Total_API_ms"])
        writer.writeheader()
        writer.writerows(results)
    print(f"\n[Saved] {csv_path}")
    return results


# ---------------------------------------------------------------------------
# Dashboard 3: Stress Compression Stress Test
# ---------------------------------------------------------------------------

def run_stress_supplementary(conv_generator, max_qa: int = None, category_filter: int = None):
    """Stress: Run new systems + budgets, focus on compression optimization comparison"""
    if category_filter is None:
        category_filter = DASHBOARD_CATEGORY_DEFAULT.get("stress", 3)

    print("\n" + "="*60)
    print("Supplementary Dashboard 3: Compression Stress Test")
    if category_filter is not None:
        print(f"  [Filter] Using {CATEGORY_MAP.get(category_filter, category_filter)} QA only")
    print("="*60)

    conv_list = list(conv_generator)
    backend = get_unified_backend()

    systems = {
        "Truncation": build_system("NaiveRAG"),
        "SelectiveContext": build_system("SelectiveContext"),
        "LLMLingua2": build_system("LLMLingua2"),
        "CoreMem-V3-V3": build_system("CoreMem-V3-V3"),
        "CoreMem-V3-V3-Llama": build_system("CoreMem-V3-V3-Llama"),
        "CoreMem-V3-V3-SmolLM2": build_system("CoreMem-V3-V3-SmolLM2"),
    }
    budgets = [1000, 500, 250]

    results = []
    for sys_name, system in systems.items():
        print(f"\n[Evaluating {sys_name}]...")

        for budget in budgets:
            combo_name = f"{sys_name}_budget{budget}"

            ckpt = _load_checkpoint(combo_name, "stress")
            if ckpt and ckpt.get("completed"):
                print(f"  [Skip {combo_name}] Already completed")
                agg = ckpt.get("aggregated") or ckpt.get("partial_aggregated", {})
                total_tokens = agg.get("total_prompt_tokens", 0) + agg.get("total_completion_tokens", 0)
                results.append({
                    "System": sys_name,
                    "Token_Budget": budget,
                    "ROUGE-L": agg.get("avg_rouge_l", 0),
                    "Hit@1": agg.get("hit_at_1", 0),
                    "Hit@5": agg.get("hit_at_5", 0),
                    "Hit@10": agg.get("hit_at_10", 0),
                    "Prompt_Tokens": agg.get("total_prompt_tokens", 0),
                    "Completion_Tokens": agg.get("total_completion_tokens", 0),
                    "Total_Tokens": total_tokens,
                    "Total_Compute_ms": agg.get("total_compute_time_ms", 0),
                    "Total_API_ms": agg.get("total_api_time_ms", 0),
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
                peak_vram = 0.0
                hit1_count = 0
                hit5_count = 0
                hit10_count = 0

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

                        if sys_name.startswith("CoreMem"):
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

                        if torch.cuda.is_available():
                            vram = torch.cuda.max_memory_allocated() / 1024**2
                            peak_vram = max(peak_vram, vram)

                        if hit_at_1:
                            hit1_count += 1
                        if hit_at_5:
                            hit5_count += 1
                        if hit_at_10:
                            hit10_count += 1

                        print(f"ROUGE={eval_result['rouge_l']:.3f} | Tokens={eval_result.get('prompt_tokens',0)+eval_result.get('completion_tokens',0)}")

                        all_qa_results.append({
                            "qa_idx": total_qa,
                            "conversation_id": conv_id,
                            "question": q,
                            "ground_truth": gt,
                            "evidence_ids": list(ev_ids),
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
                    "Token_Budget": budget,
                    "ROUGE-L": rouge_avg,
                    "Hit@1": aggregated["hit_at_1"],
                    "Hit@5": aggregated["hit_at_5"],
                    "Hit@10": aggregated["hit_at_10"],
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

    csv_path = RESULTS_DIR / f"compression_stress_supplementary_{_SUPP_EXP_NAME}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["System", "Token_Budget", "ROUGE-L", "Hit@1", "Hit@5", "Hit@10", "Prompt_Tokens", "Completion_Tokens", "Total_Tokens", "Total_Compute_ms", "Total_API_ms"])
        writer.writeheader()
        writer.writerows(results)
    print(f"\n[Saved] {csv_path}")
    return results


def run_stress_llm_judge(results_dir):
    """Run LLM Judge (Binary Strict Mode) on JSON results."""
    import re
    import evaluator.run_locomo_eval as _main_mod
    exp_name = _main_mod._EXP_NAME
    json_dir = results_dir / "json"
    json_files = [f for f in json_dir.glob(f"stress_*_{exp_name}.json")]
    if not json_files:
        print(f"[Stress LLM Judge] No stress JSON files found for exp='{_EXP_NAME}', skipping.")
        return

    print(f"\n[Stress LLM Judge] Found {len(json_files)} stress JSON files for exp='{_EXP_NAME}'")

    # Load each system's answers
    system_data = {}
    for jf in json_files:
        data = json.load(open(jf, encoding="utf-8"))
        sys_name = data["metadata"]["system"]
        per_qa = data.get("per_qa", data.get("qa_results", []))
        system_data[sys_name] = {
            "answers": [qa["answer"] for qa in per_qa],
            "questions": [qa["question"] for qa in per_qa],
            "ground_truths": [qa["ground_truth"] for qa in per_qa],
            "categories": [qa.get("category", 0) for qa in per_qa],
        }

    # Find common QA count
    qa_count = min(len(d["answers"]) for d in system_data.values())
    if not system_data:
        print("[Stress LLM Judge] No valid system data, skipping.")
        return

    systems = list(system_data.keys())
    print(f"  Systems: {systems}")
    print(f"  QA Count: {qa_count}")

    judge_results = []
    print("\n" + "="*60)
    print("Running LLM-as-a-Judge for Stress Results (Binary Strict Mode)")
    print("="*60)

    for i in range(qa_count):
        q = system_data[systems[0]]["questions"][i]
        gt = system_data[systems[0]]["ground_truths"][i]
        cat = system_data[systems[0]]["categories"][i]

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
            sys_ans = system_data[name]["answers"][i]
            prompt = judge_prefix + f"Model Response: {sys_ans}\n\nIs the model response correct? Answer yes or no only."
            generated, _, _, _ = call_llm(prompt, max_tokens=2)
            ans_clean = generated.strip().lower()
            ans_clean = re.sub(r'[^\w\s]', '', ans_clean)
            scores[name] = 1 if ans_clean.startswith("yes") else 0

        judge_results.append({
            "qa_idx": i,
            "question": q,
            "ground_truth": gt,
            "scores": scores,
            "category": cat,
        })
        print(f"  [Judge] QA {i+1}/{qa_count} done.")

    # Aggregate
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
        "metadata": {"eval_date": datetime.datetime.now().isoformat(), "num_qa": qa_count, "dashboard": "stress"},
        "per_qa": judge_results,
        "aggregated": aggregated,
        "category_accuracy": category_accuracy,
        "ranking": ranking,
    }
    judge_path = json_dir / f"llm_judge_binary_stress_{qa_count}qa_{_EXP_NAME}.json"
    with open(judge_path, "w", encoding="utf-8") as f:
        json.dump(judge_data, f, ensure_ascii=False, indent=2)

    # Save CSV
    judge_csv_rows = []
    for name in systems:
        judge_csv_rows.append({
            "System": name,
            "Overall_Accuracy": aggregated[name]["Accuracy"],
        })
        for cat_name, cat_data in category_accuracy.get(name, {}).items():
            judge_csv_rows.append({
                "System": f"{name}_{cat_name}",
                "Overall_Accuracy": cat_data["Accuracy"],
            })

    csv_path = results_dir / f"llm_judge_stress_{_EXP_NAME}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["System", "Overall_Accuracy"])
        writer.writeheader()
        writer.writerows(judge_csv_rows)

    print(f"\n{'='*60}")
    print("Stress LLM Judge Summary")
    print(f"{'='*60}")
    for name in ranking:
        print(f"  {name}: Accuracy = {aggregated[name]['Accuracy']}")
    print(f"\nSaved: {judge_path}")
    print(f"Saved: {csv_path}")


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="CORE-Mem Supplementary Experiments")
    parser.add_argument("--max-qa", type=int, default=None, help="Maximum number of QA pairs to test (default: no limit)")
    parser.add_argument("--dashboard", type=str, default="all", choices=["all", "e2e", "synergy", "stress"])
    parser.add_argument("--exp-name", type=str, default=None, help="Experiment name suffix (used to isolate result files; default: auto timestamp)")
    parser.add_argument("--category", type=int, default=None, help="Only evaluate QA of the specified category (overrides dashboard default)")
    parser.add_argument("--resume", action="store_true", default=False, help="Enable resumption from checkpoints: only load checkpoints matching current --exp-name")
    args = parser.parse_args()

    exp_name = args.exp_name if args.exp_name else datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    _set_supp_exp_name(exp_name)

    log_dir = RESULTS_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"run_supplementary_{_SUPP_EXP_NAME}.log"
    _original_stdout = sys.stdout
    tee = Tee(log_file)
    sys.stdout = tee
    try:
        print(f"[Log] All output is also saved to: {log_file}")
        print(f"[Exp] Supplementary experiment name: {_SUPP_EXP_NAME}")

        print("="*60)
        print("CORE-Mem Supplementary Experiment Framework")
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

        def _get_category_for(dashboard: str):
            if args.category is not None:
                return args.category
            return DASHBOARD_CATEGORY_DEFAULT.get(dashboard)

        if args.dashboard in ("all", "e2e"):
            run_e2e_supplementary(conv_gen_factory(), max_qa=args.max_qa)

        if args.dashboard in ("all", "synergy"):
            run_synergy_supplementary(conv_gen_factory(), max_qa=args.max_qa, category_filter=_get_category_for("synergy"))

        if args.dashboard in ("all", "stress"):
            run_stress_supplementary(conv_gen_factory(), max_qa=args.max_qa, category_filter=_get_category_for("stress"))

        if args.dashboard in ("all", "e2e"):
            print("\n[LLM Judge] Building qa_list from LOCOMO data...")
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
            # Ensure run_locomo_eval module's _EXP_NAME is synchronized
            import evaluator.run_locomo_eval as _main_mod
            _main_mod.run_llm_judge(qa_for_judge, RESULTS_DIR)

        if args.dashboard in ("all", "stress"):
            print("\n[Stress LLM Judge] Running judge for stress results...")
            run_stress_llm_judge(RESULTS_DIR)

        print("\n" + "="*60)
        print("All supplementary evaluations completed!")
        print(f"Results saved to: {RESULTS_DIR}")
        print("="*60)
    finally:
        sys.stdout = _original_stdout
        tee.close()


if __name__ == "__main__":
    main()
