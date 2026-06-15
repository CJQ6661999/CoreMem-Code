"""
Structural Protection Ablation Script
======================================

Systematically disable the 6 structural protection mechanisms of FisherCompressorV3
and evaluate the value of each protection on the LOCOMO Stress Test (Temporal QA, 96 QA).

Supports both gte-Qwen2 and MiniLM embeddings.

Usage:
    cd evaluator && python run_structural_ablation.py --exp-name struct_abl_v1
    cd evaluator && python run_structural_ablation.py --use-minilm --exp-name struct_abl_minilm_v1
    cd evaluator && python run_structural_ablation.py --max-qa 10   # quick test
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
from typing import Dict, List, Callable, Optional

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluator.run_locomo_eval import (
    Tee, _EXP_NAME, RESULTS_DIR, JSON_DIR, CHECKPOINT_DIR,
    CATEGORY_MAP, DASHBOARD_CATEGORY_DEFAULT, _save_json_result, _save_checkpoint, _load_checkpoint,
    _release_system, load_locomo_data, evaluate_answer, count_tokens,
    build_system, get_unified_backend, _shared_embedding, TOP_K_RETRIEVE,
    call_llm,
)

_ABL_EXP_NAME = "structural_ablation_default"


def _set_abl_exp_name(name: str):
    global _ABL_EXP_NAME
    _ABL_EXP_NAME = name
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
# Ablation config definitions
# ---------------------------------------------------------------------------

ABLATION_CONFIGS = [
    # Baseline: all protections ON
    {"name": "Full", "protection": {}},

    # 6 single-variable ablations
    {"name": "-SentLvl",     "protection": {"sentence_level": False}},
    {"name": "-Keyword",     "protection": {"keyword_boost": False}},
    {"name": "-Punct",       "protection": {"punctuation_boost": False}},
    {"name": "-TurnDecay",   "protection": {"turn_decay": False}},
    {"name": "-Content",     "protection": {"content_word_boost": False}},
    {"name": "-GapFill",     "protection": {"local_gap_fill": False}},

    # 2 combination ablations
    {"name": "-AllProtect",  "protection": {
        "sentence_level": False,
        "keyword_boost": False,
        "punctuation_boost": False,
        "turn_decay": False,
        "content_word_boost": False,
        "local_gap_fill": False,
    }},
    {"name": "-Semantic",    "protection": {
        "keyword_boost": False,
        "content_word_boost": False,
        "turn_decay": False,
    }},
]


def run_structural_ablation(conv_generator, max_qa: int = None, category_filter: int = None,
                              use_minilm: bool = False):
    """Structural protection ablation on the Stress Test.

    Only tests CoreMem-V3-Fusion (since it uses both Riemannian retrieval + Fisher compression),
    controlling the compressor's protection switches via protection_config.

    Args:
        use_minilm: if True, use MiniLM 384-dim embedding and an isolated backend
    """
    if category_filter is None:
        category_filter = DASHBOARD_CATEGORY_DEFAULT.get("stress", 3)

    print("\n" + "=" * 70)
    print("Structural Protection Ablation — Stress Test (Temporal QA)")
    if use_minilm:
        print("  [Embedding] MiniLM-L6-v2 (384-dim)")
    else:
        print("  [Embedding] gte-Qwen2-1.5B (1536-dim)")
    if category_filter is not None:
        print(f"  [Filter] Using {CATEGORY_MAP.get(category_filter, category_filter)} QA only")
    print("=" * 70)

    conv_list = list(conv_generator)
    if use_minilm:
        backend = _get_minilm_backend()
        emb_fn = _mini_lm_embedding
    else:
        backend = get_unified_backend()
        emb_fn = None

    # Stress budgets: high compression ratios best expose protection defects
    budgets = [1000, 500, 250]

    results = []

    for cfg in ABLATION_CONFIGS:
        cfg_name = cfg["name"]
        protection = cfg["protection"]

        print(f"\n[Config: {cfg_name}]")
        print(f"  Protection override: {protection if protection else '(default — all ON)'}")

        # Build system instance, passing protection_config
        system = build_system("CoreMem-V3-Fusion", backend=backend, embedding_fn=emb_fn, protection_config=protection)

        for budget in budgets:
            combo_name = f"Fusion_{cfg_name}_b{budget}"

            ckpt = _load_checkpoint(combo_name, "stress")
            if ckpt and ckpt.get("completed"):
                print(f"  [Skip {combo_name}] Already completed")
                agg = ckpt.get("aggregated") or ckpt.get("partial_aggregated", {})
                total_tokens = agg.get("total_prompt_tokens", 0) + agg.get("total_completion_tokens", 0)
                results.append({
                    "Config": cfg_name,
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
                print(f"  Budget={budget}...", end="", flush=True)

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
                    # NOTE: do not reset the system within the same budget to avoid reloading the Fisher compressor repeatedly
                    # system.reset() is only called when switching budgets/configs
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

                        session_groups = {}
                        for r in retrieved:
                            sid = r.get("session_id", "default")
                            if sid not in session_groups:
                                session_groups[sid] = []
                            session_groups[sid].append(r.get("text", ""))
                        session_texts = ["\n".join(texts) for texts in session_groups.values()]
                        compressed = system.compress_sessions(session_texts, total_budget=budget)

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
                    "Config": cfg_name,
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
                print(f"\n[ERROR] Ablation combo {combo_name} failed: {e}")
                traceback.print_exc()

        try:
            system.reset()
            _release_system(system)
        except Exception as e:
            print(f"[WARN] Failed to release {cfg_name}: {e}")

    csv_path = RESULTS_DIR / f"structural_ablation_stress_{_ABL_EXP_NAME}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "Config", "Token_Budget", "ROUGE-L", "Hit@1", "Hit@5", "Hit@10",
            "Prompt_Tokens", "Completion_Tokens", "Total_Tokens",
            "Total_Compute_ms", "Total_API_ms"
        ])
        writer.writeheader()
        writer.writerows(results)
    print(f"\n[Saved] {csv_path}")
    return results


def run_ablation_llm_judge(results_dir):
    """Run LLM Judge (Binary Strict Mode) on all JSON results of the ablation experiment."""
    import re
    import evaluator.run_locomo_eval as _main_mod
    exp_name = _main_mod._EXP_NAME
    json_dir = results_dir / "json"
    json_files = [f for f in json_dir.glob(f"stress_*_{exp_name}.json")]
    if not json_files:
        print(f"[Ablation LLM Judge] No stress JSON files found for exp='{_EXP_NAME}', skipping.")
        return

    print(f"\n[Ablation LLM Judge] Found {len(json_files)} stress JSON files for exp='{_EXP_NAME}'")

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

    qa_count = min(len(d["answers"]) for d in system_data.values())
    if not system_data:
        print("[Ablation LLM Judge] No valid system data, skipping.")
        return

    systems = list(system_data.keys())
    print(f"  Systems: {systems}")
    print(f"  QA Count: {qa_count}")

    judge_results = []
    print("\n" + "=" * 60)
    print("Running LLM-as-a-Judge for Ablation Results (Binary Strict Mode)")
    print("=" * 60)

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
        "metadata": {"eval_date": datetime.datetime.now().isoformat(), "num_qa": qa_count, "dashboard": "stress_ablation"},
        "per_qa": judge_results,
        "aggregated": aggregated,
        "category_accuracy": category_accuracy,
        "ranking": ranking,
    }
    judge_path = json_dir / f"llm_judge_binary_ablation_{qa_count}qa_{_EXP_NAME}.json"
    with open(judge_path, "w", encoding="utf-8") as f:
        json.dump(judge_data, f, ensure_ascii=False, indent=2)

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

    csv_path = results_dir / f"llm_judge_ablation_{_EXP_NAME}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["System", "Overall_Accuracy"])
        writer.writeheader()
        writer.writerows(judge_csv_rows)

    print(f"\n{'='*60}")
    print("Ablation LLM Judge Summary")
    print(f"{'='*60}")
    for name in ranking:
        print(f"  {name}: Accuracy = {aggregated[name]['Accuracy']}")
    print(f"\nSaved: {judge_path}")
    print(f"Saved: {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="Structural Protection Ablation")
    parser.add_argument("--max-qa", type=int, default=None, help="Maximum number of QA pairs to test (default: no limit)")
    parser.add_argument("--exp-name", type=str, default=None, help="Experiment name suffix (used to isolate result files)")
    parser.add_argument("--category", type=int, default=None, help="Only evaluate QA of the specified category (default: Temporal=3)")
    parser.add_argument("--resume", action="store_true", default=False, help="Enable resumption from checkpoints")
    parser.add_argument("--use-minilm", action="store_true", default=False, help="Use MiniLM-L6-v2 (384-dim) embedding instead of gte-Qwen2")
    args = parser.parse_args()

    exp_name = args.exp_name if args.exp_name else datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    _set_abl_exp_name(exp_name)

    log_dir = RESULTS_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"run_structural_ablation_{_ABL_EXP_NAME}.log"
    _original_stdout = sys.stdout
    tee = Tee(log_file)
    sys.stdout = tee
    try:
        print(f"[Log] All output is also saved to: {log_file}")
        print(f"[Exp] Structural ablation experiment name: {_ABL_EXP_NAME}")

        print("=" * 70)
        print("Structural Protection Ablation Experiment")
        print("=" * 70)

        print("\n[Ablation configs]")
        for cfg in ABLATION_CONFIGS:
            print(f"  {cfg['name']}: {cfg['protection'] if cfg['protection'] else '(all ON)'}")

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

        category_filter = args.category if args.category is not None else DASHBOARD_CATEGORY_DEFAULT.get("stress", 3)

        run_structural_ablation(conv_gen_factory(), max_qa=args.max_qa, category_filter=category_filter,
                                use_minilm=args.use_minilm)

        print("\n[Ablation LLM Judge] Running judge for ablation results...")
        run_ablation_llm_judge(RESULTS_DIR)

        print("\n" + "=" * 70)
        print("All structural ablation evaluations completed!")
        print(f"Results saved to: {RESULTS_DIR}")
        print("=" * 70)
    finally:
        sys.stdout = _original_stdout
        tee.close()


if __name__ == "__main__":
    main()
