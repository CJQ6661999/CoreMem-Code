"""
LongMemEval Multi-Session Experiment Script
============================================

Use all-MiniLM-L6-v2 (384-dim) as the embedding
and run E2E comparison + LLM Judge on LongMemEval multi-session QA (133 items).

Usage:
    cd evaluator && python run_longmemeval.py --exp-name lme_ms_v1
    cd evaluator && python run_longmemeval.py --exp-name lme_ms_v1 --dashboard e2e
    cd evaluator && python run_longmemeval.py --exp-name lme_ms_v1 --dashboard judge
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
_LME_EXP_NAME = "longmemeval_default"


def _set_lme_exp_name(name: str):
    """Set the global experiment name for LongMemEval to isolate checkpoints."""
    global _LME_EXP_NAME
    _LME_EXP_NAME = name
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
    db_path = RESULTS_DIR / "unified_memory_longmemeval.db"
    backend = UnifiedMemoryBackend(embedding_fn=_mini_lm_embedding, dim=384, db_path=str(db_path))
    return backend


# ---------------------------------------------------------------------------
# Dashboard 1: E2E comparison (MiniLM + LongMemEval multi-session)
# ---------------------------------------------------------------------------
def run_e2e_longmemeval(conv_generator, max_qa: int = None):
    """E2E: full comparison of 5 systems, all using MiniLM embedding, no compression."""
    print("\n" + "="*60)
    print("LongMemEval Dashboard 1: End-to-End (MiniLM Embedding)")
    print("  Dataset: LongMemEval multi-session QA")
    print("="*60)

    conv_list = list(conv_generator)
    backend = _get_minilm_backend()
    print(backend.describe())

    systems = ["NaiveRAG", "CoreMem-V3-Fusion"]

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
            hit_count = 0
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
                # Batch-add memories (LongMemEval single conversation can reach 5000 items; inserting one by one is too slow)
                system.backend.add_memories(memories)
                # Notify adapter that the index is invalidated
                if hasattr(system, '_retriever'):
                    system._retriever = None
                if hasattr(system, '_built'):
                    system._built = False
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

                    # Hit@1: strictly check whether the id of retrieved[0] is in evidence
                    hit_at_1 = False
                    if retrieved:
                        top1_id = retrieved[0].get("id", "")
                        if isinstance(top1_id, list):
                            hit_at_1 = any(rid in ev_ids for rid in top1_id)
                        else:
                            hit_at_1 = top1_id in ev_ids
                    if hit_at_1:
                        hit_count += 1

                    # E2E: no compression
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
                          f"Retrieved={retrieved_tokens} tokens | "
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

                # conversation-level real-time checkpoint save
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

    # Save overall CSV
    csv_path = RESULTS_DIR / f"e2e_benchmark_{_EXP_NAME}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "System", "ROUGE-L", "Hit@1", "Total_Runtime_ms", "Peak_VRAM_MB",
            "Prompt_Tokens", "Completion_Tokens", "Total_Tokens",
            "Total_Compute_ms", "Total_API_ms",
        ])
        writer.writeheader()
        writer.writerows(results)
    print(f"\n[Saved] {csv_path}")
    return results


# ---------------------------------------------------------------------------
# Dashboard 2: LLM-as-a-Judge (Binary Strict Mode)
# ---------------------------------------------------------------------------
def run_llm_judge_longmemeval(exp_name: str):
    """Run LLM Judge binary evaluation on LongMemEval E2E JSON results."""
    json_dir = Path(JSON_DIR)
    results_dir = Path(RESULTS_DIR)

    # 1. Find e2e JSON files for the current experiment
    json_files = [f for f in json_dir.glob("e2e_*_*.json") if exp_name in f.name]
    if not json_files:
        print(f"[LLM Judge] No e2e JSON files found for exp='{exp_name}', skipping judge.")
        return

    print(f"[LLM Judge] Found {len(json_files)} e2e JSON files for exp='{exp_name}'")
    for jf in json_files:
        print(f"    - {jf.name}")

    # 2. Load each system's answers
    system_answers = {}
    qa_list = None
    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            data = json.load(f)
        sys_name = data["metadata"]["system"]
        answers = [qa["answer"] for qa in data["per_qa"]]
        system_answers[sys_name] = answers

        # Build qa_list from the first JSON
        if qa_list is None:
            qa_list = [
                {
                    "question": qa["question"],
                    "answer": qa["ground_truth"],
                    "category": qa.get("category", 0),
                }
                for qa in data["per_qa"]
            ]

    systems = list(system_answers.keys())

    # 3. Filter out systems with mismatched answer counts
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

        scores = {}
        for name in systems:
            sys_ans = system_answers[name][i]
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
            "category": qa.get("category", 0),
        })
        print(f"  [Judge] QA {i+1}/{len(qa_list)} done.")

    # 4. Compute Accuracy
    aggregated = {}
    for name in systems:
        acc_list = [r["scores"][name] for r in judge_results]
        aggregated[name] = {"Accuracy": round(sum(acc_list) / len(acc_list), 4)}

    ranking = sorted(systems, key=lambda n: aggregated[n]["Accuracy"], reverse=True)

    # 5. Save JSON
    judge_data = {
        "metadata": {
            "eval_date": datetime.datetime.now().isoformat(),
            "num_qa": len(qa_list),
            "exp_name": exp_name,
            "dataset": "LongMemEval-multi-session",
        },
        "per_qa": judge_results,
        "aggregated": aggregated,
        "ranking": ranking,
    }
    judge_path = json_dir / f"llm_judge_binary_e2e_{len(qa_list)}qa_{exp_name}.json"
    with open(judge_path, "w", encoding="utf-8") as f:
        json.dump(judge_data, f, ensure_ascii=False, indent=2)
    print(f"\n[Saved] {judge_path}")

    # 6. Save CSV
    judge_csv_rows = []
    for name in ranking:
        judge_csv_rows.append({
            "System": name,
            "Accuracy": aggregated[name]["Accuracy"],
            "Count": len(qa_list),
        })
    judge_csv_path = results_dir / f"llm_judge_{exp_name}.csv"
    with open(judge_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["System", "Accuracy", "Count"])
        writer.writeheader()
        writer.writerows(judge_csv_rows)
    print(f"[Saved] {judge_csv_path}")

    # 7. Print summary
    print("\n" + "="*60)
    print("LLM Judge Summary (LongMemEval Multi-Session)")
    print("="*60)
    for name in ranking:
        print(f"  {name}: Accuracy = {aggregated[name]['Accuracy']}")
    print("="*60)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="LongMemEval Multi-Session Experiment")
    parser.add_argument("--exp-name", type=str, default="lme_ms_v1",
                        help="Experiment name suffix (used in checkpoint/CSV/JSON filenames)")
    parser.add_argument("--dashboard", type=str, default="all",
                        choices=["all", "e2e", "judge"],
                        help="Which dashboard to run")
    parser.add_argument("--max-qa", type=int, default=None,
                        help="Max QA items to evaluate (default: all)")
    args = parser.parse_args()

    _set_lme_exp_name(args.exp_name)

    # Log redirection
    log_dir = RESULTS_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"run_longmemeval_{args.exp_name}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    tee = Tee(log_path)
    sys.stdout = tee

    print(f"Experiment: {args.exp_name}")
    print(f"Dashboard: {args.dashboard}")
    print(f"Log: {log_path}")

    data_factory = load_longmemeval_generator_factory(question_type_filter="multi-session")

    if args.dashboard in ("all", "e2e"):
        run_e2e_longmemeval(data_factory(), max_qa=args.max_qa)

    if args.dashboard in ("all", "judge"):
        run_llm_judge_longmemeval(args.exp_name)

    tee.close()
    print(f"\nDone. Log saved to {log_path}")


if __name__ == "__main__":
    main()
