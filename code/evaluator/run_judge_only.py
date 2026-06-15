import os, sys
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", os.path.join(_PROJECT_ROOT, ".cache", "huggingface"))
os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(_PROJECT_ROOT, ".cache", "transformers"))

import datetime
from pathlib import Path
sys.path.insert(0, str(_PROJECT_ROOT))

from evaluator.run_locomo_eval import load_locomo_data, RESULTS_DIR, JSON_DIR
from evaluator.run_supp_minilm_ablation import _set_plus_exp_name, run_llm_judge_plus

exp_name = "supp_plus_final"
_set_plus_exp_name(exp_name)

conv_gen_factory = load_locomo_data()
qa_for_judge = []
for conv_id, memories, qa_pairs in conv_gen_factory():
    for qa in qa_pairs:
        qa_for_judge.append({
            "question": qa["question"],
            "answer": qa["answer"],
            "category": qa.get("category", 0),
        })

print(f"[Judge Only] Loaded {len(qa_for_judge)} QA for exp={exp_name}")
run_llm_judge_plus(qa_for_judge, RESULTS_DIR, exp_name, dashboard="e2e")
