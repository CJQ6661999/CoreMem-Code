"""
Supplementary Experiment LLM Judge Standalone Script
======================================================

Run LLM-as-a-Judge binary evaluation on completed supplementary experiment E2E JSON results.
No need to re-run E2E experiments; directly load model answers and ground truth from JSON.

Usage:
    cd evaluator && python run_llm_judge_supplementary.py --exp-name sigma_final_supp_20250602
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
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluator.run_locomo_eval import (
    call_llm, CATEGORY_MAP, RESULTS_DIR, JSON_DIR
)


def run_llm_judge_for_exp(exp_name: str):
    """Run LLM Judge on JSON results."""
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

        # Build qa_list from the first JSON (all systems share the same QA set)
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

    # 3. Filter systems with mismatched answer counts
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
    print(f"  Systems: {', '.join(systems)}")
    print(f"  QA Count: {len(qa_list)}")
    print("="*60)

    for i, qa in enumerate(qa_list):
        q = qa["question"]
        gt = qa["answer"]

        # Build common prefix (cache-friendly)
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

            # Force max_tokens=2 to eliminate extra output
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

    # Group by Category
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

    # 5. Save JSON
    judge_data = {
        "metadata": {
            "eval_date": datetime.datetime.now().isoformat(),
            "num_qa": len(qa_list),
            "exp_name": exp_name,
        },
        "per_qa": judge_results,
        "aggregated": aggregated,
        "category_accuracy": category_accuracy,
        "ranking": ranking,
    }
    judge_path = json_dir / f"llm_judge_binary_e2e_{len(qa_list)}qa_{exp_name}.json"
    with open(judge_path, "w", encoding="utf-8") as f:
        json.dump(judge_data, f, ensure_ascii=False, indent=2)
    print(f"\n[Saved] {judge_path}")

    # 6. Save CSV grouped by Category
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
        judge_csv_path = results_dir / f"llm_judge_by_category_{exp_name}.csv"
        with open(judge_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["System", "Category", "Category_ID", "Count", "Accuracy"])
            writer.writeheader()
            writer.writerows(judge_csv_rows)
        print(f"[Saved] {judge_csv_path}")

    # 7. Print summary
    print("\n" + "="*60)
    print("LLM Judge Summary")
    print("="*60)
    for name in ranking:
        print(f"  {name}: Accuracy = {aggregated[name]['Accuracy']}")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description="Run LLM Judge for supplementary experiment results")
    parser.add_argument("--exp-name", type=str, default="sigma_final_supp_20250602",
                        help="Experiment name suffix in JSON filenames")
    args = parser.parse_args()

    run_llm_judge_for_exp(args.exp_name)


if __name__ == "__main__":
    main()
