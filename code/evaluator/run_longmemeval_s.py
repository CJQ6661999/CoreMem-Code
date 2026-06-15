"""
LongMemEval-S E2E Experiment — MiniLM Embedding
================================================

Run the full E2E comparison on LongMemEval-S (short-context variant),
supporting mixed multi-session + temporal-reasoning tests with per-type grouping.
The system list is consistent with LOCOMO MiniLM E2E, all using MiniLM (384-dim) embedding.

Dataset: datasets/longmemeval-cleaned/longmemeval_s_cleaned.json
Default filter: multi-session + temporal-reasoning = 266 QA
Metrics: ROUGE-L, Hit@1/5/10, Prompt/Completion Tokens, Runtime
      Global summary + multi-session separate + temporal-reasoning separate

Usage:
    cd evaluator && python run_longmemeval_s.py --exp-name lme_s_minilm_e2e_v1
    cd evaluator && python run_longmemeval_s.py --exp-name lme_s_minilm_e2e_v1 --dashboard e2e
    cd evaluator && python run_longmemeval_s.py --exp-name lme_s_minilm_e2e_v1 --dashboard judge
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
    _save_json_result, _save_checkpoint, _load_checkpoint,
    _release_system, evaluate_answer, count_tokens,
    build_system, call_llm, TOP_K_RETRIEVE,
)

from evaluator.longmemeval_loader import load_longmemeval_generator_factory

# ---------------------------------------------------------------------------
# Global experiment name
# ---------------------------------------------------------------------------
_LME_S_EXP_NAME = "lme_s_minilm_default"


def _set_lme_s_exp_name(name: str):
    """Set the global experiment name for LongMemEval-S to isolate checkpoints."""
    global _LME_S_EXP_NAME
    _LME_S_EXP_NAME = name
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
    db_path = RESULTS_DIR / "unified_memory_longmemeval_s.db"
    backend = UnifiedMemoryBackend(embedding_fn=_mini_lm_embedding, dim=384, db_path=str(db_path))
    return backend


# ---------------------------------------------------------------------------
# Helper for per-question_type grouped statistics
# ---------------------------------------------------------------------------
def _grouped_stats(qa_results: List[Dict]) -> Dict[str, Dict]:
    """Compute ROUGE-L and Hit@k grouped by question_type."""
    groups = {}
    for qa in qa_results:
        qtype = qa.get("question_type", "unknown")
        if qtype not in groups:
            groups[qtype] = []
        groups[qtype].append(qa)

    stats = {}
    for qtype, items in groups.items():
        n = len(items)
        if n == 0:
            continue
        stats[qtype] = {
            "Count": n,
            "ROUGE-L": round(sum(q["rouge_l"] for q in items) / n, 4),
            "Hit@1": round(sum(1 for q in items if q.get("hit_at_1")) / n, 4),
            "Hit@5": round(sum(1 for q in items if q.get("hit_at_5")) / n, 4),
            "Hit@10": round(sum(1 for q in items if q.get("hit_at_10")) / n, 4),
        }
    return stats


# ---------------------------------------------------------------------------
# Dashboard 1: E2E comparison (MiniLM + LongMemEval-S)
# ---------------------------------------------------------------------------
def run_e2e_longmemeval_s(conv_generator, max_qa: int = None):
    """E2E: full comparison of 7 systems, all using MiniLM embedding, no compression.

    The system list is consistent with LOCOMO MiniLM E2E (run_supp_minilm_ablation.py).
    Supports per-question_type grouping (multi-session / temporal-reasoning).
    """
    print("\n" + "="*60)
    print("LongMemEval-S Dashboard 1: End-to-End (MiniLM Embedding)")
    print("  Dataset: LongMemEval-S (short-context variant)")
    print("="*60)

    conv_list = list(conv_generator)
    backend = _get_minilm_backend()
    print(backend.describe())

    systems = [
        "NaiveRAG", "Mem0", "MemoryOS", "MemoryBank-Fixed",
        "CoreMem-V3", "CoreMem-V3-Pure", "CoreMem-V3-Fusion",
    ]

    results = []
    for sys_name in systems:
        ckpt = _load_checkpoint(sys_name, "e2e")
        if ckpt and ckpt.get("completed"):
            print(f"\n[Skip {sys_name}] Already completed")
            agg = ckpt.get("partial_aggregated", {})
            grouped = ckpt.get("grouped_stats", {})
            row = {
                "System": sys_name,
                "ROUGE-L": agg.get("avg_rouge_l", 0),
                "Hit@1": agg.get("hit_at_1", 0),
                "Hit@5": agg.get("hit_at_5", 0),
                "Hit@10": agg.get("hit_at_10", 0),
                "MS_ROUGE-L": grouped.get("multi-session", {}).get("ROUGE-L", 0),
                "MS_Hit@1": grouped.get("multi-session", {}).get("Hit@1", 0),
                "TR_ROUGE-L": grouped.get("temporal-reasoning", {}).get("ROUGE-L", 0),
                "TR_Hit@1": grouped.get("temporal-reasoning", {}).get("Hit@1", 0),
                "Total_Runtime_ms": round(agg.get("total_compute_time_ms", 0) + agg.get("total_api_time_ms", 0), 1),
                "Peak_VRAM_MB": 0,
                "Prompt_Tokens": agg.get("total_prompt_tokens", 0),
                "Completion_Tokens": agg.get("total_completion_tokens", 0),
                "Total_Tokens": agg.get("total_prompt_tokens", 0) + agg.get("total_completion_tokens", 0),
                "Total_Compute_ms": agg.get("total_compute_time_ms", 0),
                "Total_API_ms": agg.get("total_api_time_ms", 0),
            }
            results.append(row)
            continue

        system = None
        try:
            print(f"\n[Evaluating {sys_name}]...")
            system = build_system(sys_name, backend=backend, embedding_fn=_mini_lm_embedding)

            all_qa_results = []
            total_rouge = 0.0
            hit_count = 0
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
                hit_count = agg.get("hit_count", 0)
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

                print(f"    [Conv {conv_idx+1}/{n_convs}] {conv_id} | {len(memories)} memories | {len(qa_to_run)} QA")
                backend.reset()
                system.backend.add_memories(memories)
                if hasattr(system, '_retriever'):
                    system._retriever = None
                if hasattr(system, '_built'):
                    system._built = False
                system.reset()

                for qa_idx, qa in enumerate(qa_to_run):
                    q = qa["question"]
                    gt = qa["answer"]
                    ev_ids = set(qa.get("evidence", []))
                    qtype = qa.get("question_type", "unknown")
                    print(f"      [QA {qa_idx+1}/{len(qa_to_run)}] [{qtype[:8]}] {q[:55]}...", end=" ", flush=True)

                    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
                    t0 = time.time()

                    retrieved = system.retrieve(q, top_k=TOP_K_RETRIEVE)
                    retrieved_text = "\n".join([r.get("text", "") for r in retrieved])

                    # Hit@k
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
                                if any(rid_i in ev_ids for rid_i in rid):
                                    hit_at_5 = True
                                    break
                            elif rid in ev_ids:
                                hit_at_5 = True
                                break
                        for r in retrieved[:10]:
                            rid = r.get("id", "")
                            if isinstance(rid, list):
                                if any(rid_i in ev_ids for rid_i in rid):
                                    hit_at_10 = True
                                    break
                            elif rid in ev_ids:
                                hit_at_10 = True
                                break
                    if hit_at_1:
                        hit_count += 1
                    if hit_at_5:
                        hit5_count += 1
                    if hit_at_10:
                        hit10_count += 1

                    retrieved_tokens = count_tokens(retrieved_text)
                    compute_time_ms = (time.time() - t0) * 1000
                    total_compute_time_ms += compute_time_ms

                    eval_result = evaluate_answer(q, gt, retrieved_text)
                    api_time_ms = eval_result["api_time_ms"]
                    total_api_time_ms += api_time_ms
                    total_rouge += eval_result["rouge_l"]
                    total_prompt_tokens += eval_result.get("prompt_tokens", 0)
                    total_completion_tokens += eval_result.get("completion_tokens", 0)

                    if torch.cuda.is_available():
                        vram = torch.cuda.max_memory_allocated() / 1024**2
                        peak_vram = max(peak_vram, vram)

                    print(f"ROUGE={eval_result['rouge_l']:.3f} | "
                          f"Hit@1={int(hit_at_1)} | "
                          f"Retrieved={retrieved_tokens}t")

                    all_qa_results.append({
                        "qa_idx": total_qa,
                        "conversation_id": conv_id,
                        "question": q,
                        "ground_truth": gt,
                        "question_type": qtype,
                        "retrieved_ids": [r.get("id") for r in retrieved],
                        "retrieved_text": retrieved_text,
                        "retrieved_tokens": retrieved_tokens,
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
                    })
                    total_qa += 1

                system.reset()
                completed_convs.append(conv_id)

                # Compute grouped stats for checkpoint display
                current_grouped = _grouped_stats(all_qa_results)

                partial_agg = {
                    "total_rouge": total_rouge,
                    "hit_count": hit_count,
                    "hit5_count": hit5_count,
                    "hit10_count": hit10_count,
                    "total_prompt_tokens": total_prompt_tokens,
                    "total_completion_tokens": total_completion_tokens,
                    "total_compute_time_ms": round(total_compute_time_ms, 1),
                    "total_api_time_ms": round(total_api_time_ms, 1),
                }
                _save_checkpoint(sys_name, "e2e", all_qa_results, partial_agg,
                                 completed=False, completed_conversations=completed_convs)
                for gtype, gstat in current_grouped.items():
                    print(f"      [{gtype}] ROUGE={gstat['ROUGE-L']:.3f} Hit@1={gstat['Hit@1']:.3f} (n={gstat['Count']})")

            n = total_qa
            aggregated = {
                "avg_rouge_l": round(total_rouge / n, 4) if n else 0,
                "hit_at_1": round(hit_count / n, 4) if n else 0,
                "hit_at_5": round(hit5_count / n, 4) if n else 0,
                "hit_at_10": round(hit10_count / n, 4) if n else 0,
                "total_prompt_tokens": total_prompt_tokens,
                "total_completion_tokens": total_completion_tokens,
                "total_compute_time_ms": round(total_compute_time_ms, 1),
                "total_api_time_ms": round(total_api_time_ms, 1),
            }
            grouped_stats = _grouped_stats(all_qa_results)

            row = {
                "System": sys_name,
                "ROUGE-L": aggregated["avg_rouge_l"],
                "Hit@1": aggregated["hit_at_1"],
                "Hit@5": aggregated["hit_at_5"],
                "Hit@10": aggregated["hit_at_10"],
                "MS_ROUGE-L": grouped_stats.get("multi-session", {}).get("ROUGE-L", 0),
                "MS_Hit@1": grouped_stats.get("multi-session", {}).get("Hit@1", 0),
                "TR_ROUGE-L": grouped_stats.get("temporal-reasoning", {}).get("ROUGE-L", 0),
                "TR_Hit@1": grouped_stats.get("temporal-reasoning", {}).get("Hit@1", 0),
                "Total_Runtime_ms": round(total_compute_time_ms + total_api_time_ms, 1),
                "Peak_VRAM_MB": round(peak_vram, 1),
                "Prompt_Tokens": total_prompt_tokens,
                "Completion_Tokens": total_completion_tokens,
                "Total_Tokens": total_prompt_tokens + total_completion_tokens,
                "Total_Compute_ms": aggregated["total_compute_time_ms"],
                "Total_API_ms": aggregated["total_api_time_ms"],
            }
            results.append(row)
            print(f"  [FINAL] ROUGE-L={row['ROUGE-L']}, Hit@1={row['Hit@1']}, MS={row['MS_ROUGE-L']}, TR={row['TR_ROUGE-L']}")

            json_data = {
                "metadata": {
                    "system": sys_name,
                    "dashboard": "e2e",
                    "eval_date": datetime.datetime.now().isoformat(),
                    "num_qa": len(all_qa_results),
                    "exp_name": _EXP_NAME,
                    "dataset": "LongMemEval-S",
                },
                "per_qa": all_qa_results,
                "aggregated": aggregated,
                "grouped_stats": grouped_stats,
            }
            _save_json_result(sys_name, "e2e", all_qa_results, aggregated, JSON_DIR)
            import evaluator.run_locomo_eval as _main_mod
            full_json_path = JSON_DIR / f"e2e_full_{sys_name}_{_main_mod._EXP_NAME}.json"
            full_json_path.parent.mkdir(parents=True, exist_ok=True)
            with open(full_json_path, "w", encoding="utf-8") as f:
                json.dump(json_data, f, ensure_ascii=False, indent=2)

            _save_checkpoint(sys_name, "e2e", all_qa_results, aggregated, completed=True, completed_conversations=completed_convs)
        except Exception as e:
            import traceback
            print(f"\n[ERROR] {sys_name} failed: {e}")
            traceback.print_exc()
        finally:
            if system is not None:
                _release_system(system)

    import evaluator.run_locomo_eval as _main_mod
    csv_path = RESULTS_DIR / f"e2e_benchmark_{_main_mod._EXP_NAME}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "System", "ROUGE-L", "Hit@1", "Hit@5", "Hit@10",
            "MS_ROUGE-L", "MS_Hit@1", "TR_ROUGE-L", "TR_Hit@1",
            "Total_Runtime_ms", "Peak_VRAM_MB",
            "Prompt_Tokens", "Completion_Tokens", "Total_Tokens",
            "Total_Compute_ms", "Total_API_ms",
        ])
        writer.writeheader()
        writer.writerows(results)
    print(f"\n[Saved] {csv_path}")

    print("\n" + "="*80)
    print("Grouped Summary (LongMemEval-S)")
    print("="*80)
    print(f"{'System':<25} {'ROUGE-L':>8} {'Hit@1':>7} {'MS-R':>7} {'MS-H1':>7} {'TR-R':>7} {'TR-H1':>7}")
    print("-"*80)
    for r in results:
        print(f"{r['System']:<25} {r['ROUGE-L']:>8.4f} {r['Hit@1']:>7.4f} "
              f"{r['MS_ROUGE-L']:>7.4f} {r['MS_Hit@1']:>7.4f} "
              f"{r['TR_ROUGE-L']:>7.4f} {r['TR_Hit@1']:>7.4f}")
    print("="*80)
    return results


# ---------------------------------------------------------------------------
# Dashboard 2: LLM-as-a-Judge (Binary Strict Mode, per-type grouping)
# ---------------------------------------------------------------------------
def run_llm_judge_longmemeval_s(exp_name: str):
    """Run LLM Judge binary evaluation on LongMemEval-S E2E JSON results, grouped by question_type."""
    json_dir = Path(JSON_DIR)
    results_dir = Path(RESULTS_DIR)

    json_files = [f for f in json_dir.glob("e2e_*_*.json") if exp_name in f.name]
    if not json_files:
        print(f"[LLM Judge] No e2e JSON files found for exp='{exp_name}', skipping judge.")
        return

    print(f"[LLM Judge] Found {len(json_files)} e2e JSON files for exp='{exp_name}'")
    for jf in json_files:
        print(f"    - {jf.name}")

    system_answers = {}
    qa_list = None
    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            data = json.load(f)
        sys_name = data["metadata"]["system"]
        answers = [qa["answer"] for qa in data["per_qa"]]
        system_answers[sys_name] = answers

        if qa_list is None:
            qa_list = [
                {
                    "question": qa["question"],
                    "answer": qa["ground_truth"],
                    "category": qa.get("category", 0),
                    "question_type": qa.get("question_type", "unknown"),
                }
                for qa in data["per_qa"]
            ]

    systems = list(system_answers.keys())
    valid_systems = []
    for name in systems:
        if len(system_answers[name]) == len(qa_list):
            valid_systems.append(name)
        else:
            print(f"  [Skip {name}] Answer count mismatch ({len(system_answers[name])} vs {len(qa_list)})")
    systems = valid_systems
    if not systems:
        print("[LLM Judge] No valid systems to judge, skipping.")
        return

    judge_results = []

    print("\n" + "="*60)
    print("Running LLM-as-a-Judge (Binary Strict Mode)")
    print(f"  Systems: {', '.join(systems)}")
    print(f"  QA Count: {len(qa_list)}")
    print("="*60)

    for i, qa in enumerate(qa_list):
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

        row = {"qa_idx": i, "question": q, "ground_truth": gt, "question_type": qa["question_type"], "scores": {}}
        for name in systems:
            answer = system_answers[name][i]
            judge_prompt = judge_prefix + f"Response: {answer}\n\nAnswer (yes/no):"
            try:
                result = call_llm(judge_prompt)
                text = result[0] if isinstance(result, tuple) else result
                raw = text.strip().lower()
                score = 1 if "yes" in raw else 0
                row["scores"][name] = score
            except Exception as e:
                print(f"    [Judge Error] {name} QA {i}: {e}")
                row["scores"][name] = 0

        judge_results.append(row)
        if (i + 1) % 10 == 0 or i == len(qa_list) - 1:
            print(f"  Judge progress: {i+1}/{len(qa_list)}")

    aggregated = {}
    grouped_judge = {}
    for name in systems:
        acc_list = [r["scores"][name] for r in judge_results]
        aggregated[name] = {"Accuracy": round(sum(acc_list) / len(acc_list), 4)}

        type_acc = {}
        for qtype in ["multi-session", "temporal-reasoning"]:
            type_scores = [r["scores"][name] for r in judge_results if r["question_type"] == qtype]
            if type_scores:
                type_acc[qtype] = round(sum(type_scores) / len(type_scores), 4)
        grouped_judge[name] = type_acc

    ranking = sorted(systems, key=lambda n: aggregated[n]["Accuracy"], reverse=True)

    judge_data = {
        "metadata": {
            "eval_date": datetime.datetime.now().isoformat(),
            "num_qa": len(qa_list),
            "exp_name": exp_name,
            "dataset": "LongMemEval-S",
        },
        "per_qa": judge_results,
        "aggregated": aggregated,
        "grouped_judge": grouped_judge,
        "ranking": ranking,
    }
    judge_path = json_dir / f"llm_judge_binary_e2e_{len(qa_list)}qa_{exp_name}.json"
    with open(judge_path, "w", encoding="utf-8") as f:
        json.dump(judge_data, f, ensure_ascii=False, indent=2)
    print(f"\n[Saved] {judge_path}")

    judge_csv_rows = []
    for name in ranking:
        row = {
            "System": name,
            "Accuracy": aggregated[name]["Accuracy"],
            "Count": len(qa_list),
            "MS_Accuracy": grouped_judge[name].get("multi-session", ""),
            "TR_Accuracy": grouped_judge[name].get("temporal-reasoning", ""),
        }
        judge_csv_rows.append(row)
    judge_csv_path = results_dir / f"llm_judge_{exp_name}.csv"
    with open(judge_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["System", "Accuracy", "Count", "MS_Accuracy", "TR_Accuracy"])
        writer.writeheader()
        writer.writerows(judge_csv_rows)
    print(f"[Saved] {judge_csv_path}")

    print("\n" + "="*70)
    print("LLM Judge Summary (LongMemEval-S)")
    print("="*70)
    print(f"{'System':<25} {'Overall':>10} {'MS':>10} {'TR':>10}")
    print("-"*70)
    for name in ranking:
        ms = grouped_judge[name].get("multi-session", "N/A")
        tr = grouped_judge[name].get("temporal-reasoning", "N/A")
        ms_str = f"{ms:.4f}" if isinstance(ms, float) else str(ms)
        tr_str = f"{tr:.4f}" if isinstance(tr, float) else str(tr)
        print(f"{name:<25} {aggregated[name]['Accuracy']:>10.4f} {ms_str:>10} {tr_str:>10}")
    print("="*70)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="LongMemEval-S E2E Experiment (MiniLM)")
    parser.add_argument("--exp-name", type=str, default="lme_s_minilm_e2e_v1",
                        help="Experiment name suffix (used in checkpoint/CSV/JSON filenames)")
    parser.add_argument("--dashboard", type=str, default="all",
                        choices=["all", "e2e", "judge"],
                        help="Which dashboard to run")
    parser.add_argument("--max-qa", type=int, default=None,
                        help="Max QA items to evaluate (default: all)")
    parser.add_argument("--question-types", type=str, default="multi-session,temporal-reasoning",
                        help=(
                            "Comma-separated question types to include.\n"
                            "  multi-session,temporal-reasoning -> 266 QA (default)\n"
                            "  multi-session                    -> 133 QA\n"
                            "  temporal-reasoning               -> 133 QA\n"
                            "  all                              -> 500 QA\n"
                        ))
    args = parser.parse_args()

    _set_lme_s_exp_name(args.exp_name)

    log_dir = RESULTS_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"run_longmemeval_s_{args.exp_name}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    tee = Tee(log_path)
    sys.stdout = tee

    print(f"Experiment: {args.exp_name}")
    print(f"Dashboard: {args.dashboard}")
    print(f"Log: {log_path}")

    raw_types = args.question_types.strip()
    if raw_types.lower() == "all":
        question_types = ["multi-session", "temporal-reasoning", "knowledge-update",
                          "single-session-user", "single-session-assistant", "single-session-preference"]
    else:
        question_types = [t.strip() for t in raw_types.split(",") if t.strip()]
    print(f"Question types: {question_types}")

    data_path = PROJECT_ROOT / "datasets" / "longmemeval-cleaned" / "longmemeval_s_cleaned.json"

    all_conv_list = []
    seen_qids = set()
    for q_type in question_types:
        factory = load_longmemeval_generator_factory(
            data_path=str(data_path),
            question_type_filter=q_type,
        )
        for conv_id, memories, qa_pairs in factory():
            if qa_pairs:
                qid = qa_pairs[0].get("question_id", conv_id)
                if qid not in seen_qids:
                    seen_qids.add(qid)
                    for qa in qa_pairs:
                        qa["question_type"] = q_type
                    all_conv_list.append((conv_id, memories, qa_pairs))

    print(f"[Data] Loaded {len(all_conv_list)} unique QA items from LongMemEval-S")

    from collections import Counter
    type_counts = Counter(qa_pairs[0].get("question_type", "unknown") for _, _, qa_pairs in all_conv_list)
    for t, c in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"  {t}: {c}")

    def _merged_generator():
        yield from all_conv_list

    if args.dashboard in ("all", "e2e"):
        run_e2e_longmemeval_s(_merged_generator(), max_qa=args.max_qa)

    if args.dashboard in ("all", "judge"):
        run_llm_judge_longmemeval_s(args.exp_name)

    tee.close()
    print(f"\nDone. Log saved to {log_path}")


if __name__ == "__main__":
    main()
