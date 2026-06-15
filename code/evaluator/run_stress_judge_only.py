"""Standalone script to run only the LLM Judge for stress_minilm_v2 results."""
import sys
sys.path.insert(0, "..")

import json
import datetime
import csv
from pathlib import Path

# Import from run_stress_minilm
from run_stress_minilm import _set_stress_exp_name, run_stress_llm_judge
from run_locomo_eval import RESULTS_DIR

if __name__ == "__main__":
    exp_name = "stress_minilm_v2"
    _set_stress_exp_name(exp_name)
    
    print(f"Running LLM Judge for {exp_name}")
    print(f"Results dir: {RESULTS_DIR}")
    
    run_stress_llm_judge(RESULTS_DIR)
    
    print("\nJudge completed!")
