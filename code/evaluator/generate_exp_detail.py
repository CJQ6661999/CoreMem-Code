#!/usr/bin/env python3
"""
Generate coremem_exp_detail.md by aggregating all experiment results.
"""

import csv
import json
import glob
import os
from collections import defaultdict
import statistics

RESULTS_DIR = "."
JSON_DIR = "./json"

def read_csv(path):
    """Read CSV and return list of dicts."""
    with open(path, encoding='utf-8') as f:
        reader = csv.DictReader(f)
        return list(reader)

def read_json_per_qa(path):
    """Read JSON with per_qa structure."""
    with open(path, encoding='utf-8') as f:
        d = json.load(f)
    if isinstance(d, dict) and 'per_qa' in d:
        return d['per_qa']
    elif isinstance(d, list):
        return d
    return []

# ========================================================================
# 1. Parse all CSV files
# ========================================================================

def parse_e2e_csv(filename):
    """Parse E2E CSV, return dict keyed by System."""
    rows = read_csv(os.path.join(RESULTS_DIR, filename))
    result = {}
    for row in rows:
        sys_name = row.get('System', row.get('Config', ''))
        result[sys_name] = row
    return result

def parse_stress_csv(filename):
    """Parse stress CSV, return dict keyed by (System, Budget)."""
    rows = read_csv(os.path.join(RESULTS_DIR, filename))
    result = {}
    for row in rows:
        sys_name = row.get('System', row.get('Config', ''))
        budget = row.get('Token_Budget', '')
        result[(sys_name, budget)] = row
    return result

def parse_judge_csv(filename):
    """Parse judge CSV."""
    rows = read_csv(os.path.join(RESULTS_DIR, filename))
    return rows

# ========================================================================
# 2. Compute compression ratio from JSON
# ========================================================================

def compute_compression_ratio(e2e_json_path, stress_json_path, category_filter=None):
    """
    Compute compression ratio: stress_prompt_tokens / e2e_prompt_tokens.
    Filters by category if provided.
    Returns avg ratio and details.
    """
    e2e_items = read_json_per_qa(e2e_json_path)
    stress_items = read_json_per_qa(stress_json_path)
    
    if category_filter is not None:
        e2e_items = [item for item in e2e_items if item.get('category') == category_filter]
    
    if not e2e_items or not stress_items:
        return None, None
    
    e2e_avg_prompt = statistics.mean(item['prompt_tokens'] for item in e2e_items)
    stress_avg_prompt = statistics.mean(item['prompt_tokens'] for item in stress_items)
    ratio = stress_avg_prompt / e2e_avg_prompt if e2e_avg_prompt > 0 else None
    
    return ratio, {
        'e2e_avg_prompt': e2e_avg_prompt,
        'stress_avg_prompt': stress_avg_prompt,
        'e2e_count': len(e2e_items),
        'stress_count': len(stress_items),
    }

# ========================================================================
# 3. Supplement missing hit@5, hit@10 from JSON
# ========================================================================

def compute_hit_k_from_json(json_path, k_values=[5, 10]):
    """
    Compute hit@k from JSON if evidence_ids and retrieved_ids are available.
    Returns dict of metrics or None if cannot compute.
    """
    items = read_json_per_qa(json_path)
    if not items:
        return None
    
    # Check if evidence_ids exists
    if 'evidence_ids' not in items[0]:
        return None
    
    metrics = {}
    for k in k_values:
        hits = 0
        total = 0
        for item in items:
            evidence = set(item.get('evidence_ids', []))
            retrieved = item.get('retrieved_ids', [])
            if not evidence or not retrieved:
                continue
            retrieved_k = set(retrieved[:k])
            if evidence & retrieved_k:
                hits += 1
            total += 1
        if total > 0:
            metrics[f'Hit@{k}'] = hits / total
    return metrics

# ========================================================================
# 4. Main analysis
# ========================================================================

def main():
    lines = []
    lines.append("# CoreMem Experiment Detail Summary")
    lines.append("")
    lines.append("> Generated from `evaluator/results/`")
    lines.append("")
    
    # ---- Section: Experiment Registry ----
    lines.append("## 1. Experiment Batches Overview")
    lines.append("")
    
    batches = {
        'sigma_v1_final_20250509': {
            'embedding': 'gte-Qwen2-1.5B (1536-dim)',
            'version': 'V1 (Old CoreMem)',
            'script': 'evaluator/run_locomo_eval.py',
            'systems': ['NaiveRAG', 'Mem0', 'MemoryOS', 'MemoryBank', 'CoreMem(Old)'],
            'experiments': ['E2E (1542 QA)', 'Stress', 'Synergy', 'Judge'],
        },
        'supp_plus_final': {
            'embedding': 'all-MiniLM-L6-v2 (384-dim)',
            'version': 'V3 (MiniLM Full)',
            'script': 'evaluator/run_supp_minilm_ablation.py',
            'systems': ['NaiveRAG', 'Mem0', 'MemoryOS', 'MemoryBank-Fixed', 'CoreMem-V3', 'CoreMem-V3-Pure', 'CoreMem-V3-Fusion'],
            'experiments': ['E2E (1542 QA)', 'Compression Ablation', 'Stress Ablation', 'Judge'],
        },
        'sigma_final_supp_20250602': {
            'embedding': 'gte-Qwen2-1.5B (1536-dim)',
            'version': 'V3 Supplementary',
            'script': 'evaluator/run_supplementary_experiments.py',
            'systems': ['MemoryBank-Fixed', 'CoreMem-V3', 'CoreMem-V3-Pure', 'CoreMem-V3-Fusion', 'CoreMem-V3-V2'],
            'experiments': ['E2E (1542 QA)', 'Stress', 'Synergy', 'Judge'],
        },
        'supp_v3_stress_fix': {
            'embedding': 'gte-Qwen2-1.5B (1536-dim)',
            'version': 'V3 Stress Fix',
            'script': 'evaluator/run_supplementary_experiments.py (modified)',
            'systems': ['Truncation', 'SelectiveContext', 'LLMLingua2', 'CoreMem-V3-V3(Qwen3)', 'CoreMem-V3-V3-Llama', 'CoreMem-V3-V3-SmolLM2'],
            'experiments': ['Stress (96 QA Temporal)'],
        },
        'stress_minilm_v2': {
            'embedding': 'all-MiniLM-L6-v2 (384-dim)',
            'version': 'V2 Stress (MiniLM)',
            'script': 'evaluator/run_stress_minilm.py',
            'systems': ['Truncation', 'LLMLingua2', 'SelectiveContext', 'Fisher-V3(Qwen3)', 'Fisher-V3-Llama', 'Fisher-V3-SmolLM2'],
            'experiments': ['Stress (96 QA Temporal)'],
        },
        'stress_minilm_v2_fixed': {
            'embedding': 'all-MiniLM-L6-v2 (384-dim)',
            'version': 'V2 Stress Fixed (Unified Retrieval)',
            'script': 'evaluator/run_stress_minilm_v2_fixed.py',
            'systems': ['Truncation', 'LLMLingua2', 'SelectiveContext', 'Fisher-V3(Qwen3)', 'Fisher-V3-Llama', 'Fisher-V3-SmolLM2'],
            'experiments': ['Stress (96 QA Temporal, unified NaiveRAG retrieval)'],
        },
        'struct_abl_minilm_v2': {
            'embedding': 'all-MiniLM-L6-v2 (384-dim)',
            'version': 'V3 Structural Ablation',
            'script': 'evaluator/run_structural_ablation.py',
            'systems': ['Full', '-SentLvl', '-Keyword', '-Punct', '-TurnDecay', '-Content', '-GapFill'],
            'experiments': ['Structural Protection Ablation (8 configs x 3 budgets)'],
        },
        'lme_s_minilm_e2e_v1': {
            'embedding': 'all-MiniLM-L6-v2 (384-dim)',
            'version': 'V3 LongMemEval-S',
            'script': 'evaluator/run_longmemeval_s.py',
            'systems': ['NaiveRAG', 'Mem0', 'MemoryOS', 'MemoryBank-Fixed', 'CoreMem-V3', 'CoreMem-V3-Pure', 'CoreMem-V3-Fusion'],
            'experiments': ['E2E (266 QA)'],
        },
        'lme_ms_v1': {
            'embedding': 'gte-Qwen2-1.5B (1536-dim)',
            'version': 'V3 LongMemEval-M',
            'script': 'evaluator/run_longmemeval.py',
            'systems': ['NaiveRAG', 'CoreMem-V3-Fusion'],
            'experiments': ['E2E (133 QA)'],
        },
    }
    
    for name, info in batches.items():
        lines.append(f"### {name}")
        lines.append(f"- **Embedding**: {info['embedding']}")
        lines.append(f"- **Version**: {info['version']}")
        lines.append(f"- **Script**: {info['script']}")
        lines.append(f"- **Systems**: {', '.join(info['systems'])}")
        lines.append(f"- **Experiments**: {', '.join(info['experiments'])}")
        lines.append("")
    
    # ---- Section: E2E Results ----
    lines.append("## 2. End-to-End Results")
    lines.append("")
    
    # 2.1 sigma_v1 (gte-Qwen2, Old CoreMem)
    lines.append("### 2.1 LOCOMO E2E — sigma_v1_final (gte-Qwen2, Old CoreMem)")
    lines.append("")
    lines.append("| System | ROUGE-L | Hit@1 | Hit@5 | Hit@10 | Prompt_Tokens | Completion_Tokens | Total_Runtime_ms | Peak_VRAM_MB |")
    lines.append("|--------|---------|-------|-------|--------|---------------|-------------------|------------------|--------------|")
    
    rows = read_csv(os.path.join(RESULTS_DIR, 'e2e_benchmark_sigma_v1_final_20250509.csv'))
    for row in rows:
        # Try to supplement Hit@5, Hit@10 from JSON
        sys_name = row['System']
        json_path = os.path.join(JSON_DIR, f'e2e_{sys_name}_1542qa_sigma_v1_final_20250509.json')
        hit5 = row.get('Hit@5', 'N/A')
        hit10 = row.get('Hit@10', 'N/A')
        if hit5 == 'N/A' or hit5 == '' or hit10 == 'N/A' or hit10 == '':
            metrics = compute_hit_k_from_json(json_path)
            if metrics:
                hit5 = f"{metrics.get('Hit@5', 'N/A'):.4f}" if isinstance(metrics.get('Hit@5'), float) else 'N/A'
                hit10 = f"{metrics.get('Hit@10', 'N/A'):.4f}" if isinstance(metrics.get('Hit@10'), float) else 'N/A'
            else:
                hit5 = 'N/A*'
                hit10 = 'N/A*'
        lines.append(f"| {sys_name} | {row.get('ROUGE-L','')} | {row.get('Hit@1','')} | {hit5} | {hit10} | {row.get('Prompt_Tokens','')} | {row.get('Completion_Tokens','')} | {row.get('Total_Runtime_ms','')} | {row.get('Peak_VRAM_MB','0')} |")
    lines.append("")
    lines.append("*\* N/A*: Cannot compute from available data (no evidence_ids in old JSON).")
    lines.append("")
    
    # 2.2 supp_plus (MiniLM, V3)
    lines.append("### 2.2 LOCOMO E2E — supp_plus_final (MiniLM, V3 Full)")
    lines.append("")
    lines.append("| System | ROUGE-L | Hit@1 | Hit@5 | Hit@10 | Prompt_Tokens | Completion_Tokens | Total_Runtime_ms | Peak_VRAM_MB |")
    lines.append("|--------|---------|-------|-------|--------|---------------|-------------------|------------------|--------------|")
    
    rows = read_csv(os.path.join(RESULTS_DIR, 'e2e_supp_plus_supp_plus_final.csv'))
    for row in rows:
        sys_name = row['System']
        lines.append(f"| {sys_name} | {row.get('ROUGE-L','')} | {row.get('Hit@1','')} | {row.get('Hit@5','')} | {row.get('Hit@10','')} | {row.get('Prompt_Tokens','')} | {row.get('Completion_Tokens','')} | {row.get('Total_Runtime_ms','')} | {row.get('Peak_VRAM_MB','')} |")
    lines.append("")
    
    # 2.3 sigma_final_supp (gte-Qwen2, V3)
    lines.append("### 2.3 LOCOMO E2E — sigma_final_supp_20250602 (gte-Qwen2, V3)")
    lines.append("")
    lines.append("| System | ROUGE-L | Hit@1 | Hit@5 | Hit@10 | Prompt_Tokens | Completion_Tokens | Total_Runtime_ms | Peak_VRAM_MB |")
    lines.append("|--------|---------|-------|-------|--------|---------------|-------------------|------------------|--------------|")
    
    rows = read_csv(os.path.join(RESULTS_DIR, 'e2e_supplementary_sigma_final_supp_20250602.csv'))
    for row in rows:
        sys_name = row['System']
        lines.append(f"| {sys_name} | {row.get('ROUGE-L','')} | {row.get('Hit@1','')} | {row.get('Hit@5','')} | {row.get('Hit@10','')} | {row.get('Prompt_Tokens','')} | {row.get('Completion_Tokens','')} | {row.get('Total_Runtime_ms','')} | {row.get('Peak_VRAM_MB','')} |")
    lines.append("")
    
    # 2.4 LongMemEval-S (MiniLM)
    lines.append("### 2.4 LongMemEval-S E2E — lme_s_minilm_e2e_v1 (MiniLM, 266 QA)")
    lines.append("")
    lines.append("| System | ROUGE-L | Hit@1 | Hit@5 | Hit@10 | Prompt_Tokens | Completion_Tokens | Total_Runtime_ms | Peak_VRAM_MB |")
    lines.append("|--------|---------|-------|-------|--------|---------------|-------------------|------------------|--------------|")
    
    rows = read_csv(os.path.join(RESULTS_DIR, 'e2e_benchmark_lme_s_minilm_e2e_v1.csv'))
    for row in rows:
        sys_name = row['System']
        lines.append(f"| {sys_name} | {row.get('ROUGE-L','')} | {row.get('Hit@1','')} | {row.get('Hit@5','')} | {row.get('Hit@10','')} | {row.get('Prompt_Tokens','')} | {row.get('Completion_Tokens','')} | {row.get('Total_Runtime_ms','')} | {row.get('Peak_VRAM_MB','')} |")
    lines.append("")
    
    # 2.5 LongMemEval-M (gte-Qwen2)
    lines.append("### 2.5 LongMemEval-M E2E — lme_ms_v1 (gte-Qwen2, 133 QA)")
    lines.append("")
    lines.append("| System | ROUGE-L | Hit@1 | Hit@5 | Hit@10 | Prompt_Tokens | Completion_Tokens | Total_Runtime_ms | Peak_VRAM_MB |")
    lines.append("|--------|---------|-------|-------|--------|---------------|-------------------|------------------|--------------|")
    
    rows = read_csv(os.path.join(RESULTS_DIR, 'e2e_benchmark_default.csv'))
    for row in rows:
        sys_name = row['System']
        lines.append(f"| {sys_name} | {row.get('ROUGE-L','')} | {row.get('Hit@1','')} | {row.get('Hit@5','')} | {row.get('Hit@10','')} | {row.get('Prompt_Tokens','')} | {row.get('Completion_Tokens','')} | {row.get('Total_Runtime_ms','')} | {row.get('Peak_VRAM_MB','')} |")
    lines.append("")
    
    # ---- Section: Stress Test Results ----
    lines.append("## 3. Compression Stress Test Results")
    lines.append("")
    
    # 3.1 sigma_v1 stress
    lines.append("### 3.1 Stress — sigma_v1_final (gte-Qwen2, Old CoreMem)")
    lines.append("")
    lines.append("| System | Budget | ROUGE-L | Hit@1 | Hit@5 | Hit@10 | Prompt_Tokens | Completion_Tokens | Total_Tokens | Total_Compute_ms | Total_API_ms |")
    lines.append("|--------|--------|---------|-------|-------|--------|---------------|-------------------|--------------|------------------|--------------|")
    
    rows = read_csv(os.path.join(RESULTS_DIR, 'compression_stress_sigma_v1_final_20250509.csv'))
    for row in rows:
        sys_name = row['System']
        budget = row['Token_Budget']
        # Try to supplement Hit@1/5/10 from JSON
        hit1 = row.get('Hit@1', 'N/A')
        hit5 = row.get('Hit@5', 'N/A')
        hit10 = row.get('Hit@10', 'N/A')
        if hit1 == 'N/A' or hit1 == '':
            hit1 = 'N/A*'
            hit5 = 'N/A*'
            hit10 = 'N/A*'
        lines.append(f"| {sys_name} | {budget} | {row.get('ROUGE-L','')} | {hit1} | {hit5} | {hit10} | {row.get('Prompt_Tokens','')} | {row.get('Completion_Tokens','')} | {row.get('Total_Tokens','')} | {row.get('Total_Compute_ms','')} | {row.get('Total_API_ms','')} |")
    lines.append("")
    lines.append("*\* N/A*: Old stress JSON lacks per-QA evidence_ids and hit@k fields.")
    lines.append("")
    
    # 3.2 sigma_final_supp stress
    lines.append("### 3.2 Stress — sigma_final_supp_20250602 (gte-Qwen2, V3)")
    lines.append("")
    lines.append("| System | Budget | ROUGE-L | Hit@1 | Hit@5 | Hit@10 | Prompt_Tokens | Completion_Tokens | Total_Tokens | Total_Compute_ms | Total_API_ms |")
    lines.append("|--------|--------|---------|-------|-------|--------|---------------|-------------------|--------------|------------------|--------------|")
    
    rows = read_csv(os.path.join(RESULTS_DIR, 'compression_stress_supplementary_sigma_final_supp_20250602.csv'))
    for row in rows:
        sys_name = row['System']
        budget = row['Token_Budget']
        lines.append(f"| {sys_name} | {budget} | {row.get('ROUGE-L','')} | {row.get('Hit@1','')} | {row.get('Hit@5','')} | {row.get('Hit@10','')} | {row.get('Prompt_Tokens','')} | {row.get('Completion_Tokens','')} | {row.get('Total_Tokens','')} | {row.get('Total_Compute_ms','')} | {row.get('Total_API_ms','')} |")
    lines.append("")
    
    # 3.3 supp_v3_stress_fix
    lines.append("### 3.3 Stress — supp_v3_stress_fix (gte-Qwen2, V3)")
    lines.append("")
    lines.append("| System | Budget | ROUGE-L | Hit@1 | Hit@5 | Hit@10 | Prompt_Tokens | Completion_Tokens | Total_Tokens | Total_Compute_ms | Total_API_ms |")
    lines.append("|--------|--------|---------|-------|-------|--------|---------------|-------------------|--------------|------------------|--------------|")
    
    rows = read_csv(os.path.join(RESULTS_DIR, 'compression_stress_supplementary_supp_v3_stress_fix.csv'))
    for row in rows:
        sys_name = row['System']
        budget = row['Token_Budget']
        lines.append(f"| {sys_name} | {budget} | {row.get('ROUGE-L','')} | {row.get('Hit@1','')} | {row.get('Hit@5','')} | {row.get('Hit@10','')} | {row.get('Prompt_Tokens','')} | {row.get('Completion_Tokens','')} | {row.get('Total_Tokens','')} | {row.get('Total_Compute_ms','')} | {row.get('Total_API_ms','')} |")
    lines.append("")
    
    # 3.4 stress_minilm_v2
    lines.append("### 3.4 Stress — stress_minilm_v2 (MiniLM, V2)")
    lines.append("")
    lines.append("| System | Budget | ROUGE-L | Hit@1 | Hit@5 | Hit@10 | Prompt_Tokens | Completion_Tokens | Total_Tokens | Total_Compute_ms | Total_API_ms |")
    lines.append("|--------|--------|---------|-------|-------|--------|---------------|-------------------|--------------|------------------|--------------|")
    
    rows = read_csv(os.path.join(RESULTS_DIR, 'compression_stress_minilm_stress_minilm_v2.csv'))
    for row in rows:
        sys_name = row['System']
        budget = row['Token_Budget']
        lines.append(f"| {sys_name} | {budget} | {row.get('ROUGE-L','')} | {row.get('Hit@1','')} | {row.get('Hit@5','')} | {row.get('Hit@10','')} | {row.get('Prompt_Tokens','')} | {row.get('Completion_Tokens','')} | {row.get('Total_Tokens','')} | {row.get('Total_Compute_ms','')} | {row.get('Total_API_ms','')} |")
    lines.append("")
    
    # 3.5 structural ablation
    lines.append("### 3.5 Structural Ablation — struct_abl_minilm_v2 (MiniLM, V3)")
    lines.append("")
    lines.append("| Config | Budget | ROUGE-L | Hit@1 | Hit@5 | Hit@10 | Prompt_Tokens | Completion_Tokens | Total_Tokens | Total_Compute_ms | Total_API_ms |")
    lines.append("|--------|--------|---------|-------|-------|--------|---------------|-------------------|--------------|------------------|--------------|")
    
    rows = read_csv(os.path.join(RESULTS_DIR, 'structural_ablation_stress_struct_abl_minilm_v2.csv'))
    for row in rows:
        config = row['Config']
        budget = row['Token_Budget']
        lines.append(f"| {config} | {budget} | {row.get('ROUGE-L','')} | {row.get('Hit@1','')} | {row.get('Hit@5','')} | {row.get('Hit@10','')} | {row.get('Prompt_Tokens','')} | {row.get('Completion_Tokens','')} | {row.get('Total_Tokens','')} | {row.get('Total_Compute_ms','')} | {row.get('Total_API_ms','')} |")
    lines.append("")
    
    # 3.6 compression ablation
    lines.append("### 3.6 Compression Ablation — supp_plus_final (MiniLM, Temporal 96 QA)")
    lines.append("")
    lines.append("| Category | Compressor | Budget | ROUGE-L | Prompt_Tokens | Completion_Tokens | Total_Tokens | Total_Compute_ms | Total_API_ms |")
    lines.append("|----------|------------|--------|---------|---------------|-------------------|--------------|------------------|--------------|")
    
    rows = read_csv(os.path.join(RESULTS_DIR, 'compression_ablation_supp_plus_supp_plus_final.csv'))
    for row in rows:
        comp = row.get('Compressor', row.get('System', ''))
        budget = row['Token_Budget']
        cat = row.get('Category', 'N/A')
        lines.append(f"| {cat} | {comp} | {budget} | {row.get('ROUGE-L','')} | {row.get('Prompt_Tokens','')} | {row.get('Completion_Tokens','')} | {row.get('Total_Tokens','')} | {row.get('Total_Compute_ms','')} | {row.get('Total_API_ms','')} |")
    lines.append("")
    
    # ---- Section: Compression Ratio ----
    lines.append("## 4. Compression Ratio Analysis")
    lines.append("")
    lines.append("Compression ratio = Stress avg prompt_tokens / E2E baseline avg prompt_tokens (same category).")
    lines.append("")
    lines.append("| Stress Batch | System | Budget | E2E Baseline | E2E Avg Prompt | Stress Avg Prompt | Compression Ratio |")
    lines.append("|--------------|--------|--------|--------------|----------------|-------------------|-------------------|")
    
    # Compute ratios for available combinations
    ratio_computations = [
        # (stress_json, e2e_json, category, stress_batch, system, budget, baseline_name)
        # supp_v3_stress_fix uses gte-Qwen2 -> baseline: sigma_final_supp E2E (CoreMem) or sigma_v1 E2E (baselines)
        ('json/stress_Truncation_budget1000_96qa_supp_v3_stress_fix.json', 'json/e2e_NaiveRAG_1542qa_sigma_v1_final_20250509.json', 3, 'supp_v3_stress_fix', 'Truncation', '1000', 'NaiveRAG (gte-Qwen2, approx from sigma_v1)'),
        ('json/stress_Truncation_budget500_96qa_supp_v3_stress_fix.json', 'json/e2e_NaiveRAG_1542qa_sigma_v1_final_20250509.json', 3, 'supp_v3_stress_fix', 'Truncation', '500', 'NaiveRAG (gte-Qwen2, approx from sigma_v1)'),
        ('json/stress_Truncation_budget250_96qa_supp_v3_stress_fix.json', 'json/e2e_NaiveRAG_1542qa_sigma_v1_final_20250509.json', 3, 'supp_v3_stress_fix', 'Truncation', '250', 'NaiveRAG (gte-Qwen2, approx from sigma_v1)'),
        ('json/stress_LLMLingua2_budget1000_96qa_supp_v3_stress_fix.json', 'json/e2e_NaiveRAG_1542qa_sigma_v1_final_20250509.json', 3, 'supp_v3_stress_fix', 'LLMLingua2', '1000', 'NaiveRAG (gte-Qwen2, approx from sigma_v1)'),
        ('json/stress_LLMLingua2_budget500_96qa_supp_v3_stress_fix.json', 'json/e2e_NaiveRAG_1542qa_sigma_v1_final_20250509.json', 3, 'supp_v3_stress_fix', 'LLMLingua2', '500', 'NaiveRAG (gte-Qwen2, approx from sigma_v1)'),
        ('json/stress_LLMLingua2_budget250_96qa_supp_v3_stress_fix.json', 'json/e2e_NaiveRAG_1542qa_sigma_v1_final_20250509.json', 3, 'supp_v3_stress_fix', 'LLMLingua2', '250', 'NaiveRAG (gte-Qwen2, approx from sigma_v1)'),
        ('json/stress_SelectiveContext_budget1000_96qa_supp_v3_stress_fix.json', 'json/e2e_NaiveRAG_1542qa_sigma_v1_final_20250509.json', 3, 'supp_v3_stress_fix', 'SelectiveContext', '1000', 'NaiveRAG (gte-Qwen2, approx from sigma_v1)'),
        ('json/stress_SelectiveContext_budget500_96qa_supp_v3_stress_fix.json', 'json/e2e_NaiveRAG_1542qa_sigma_v1_final_20250509.json', 3, 'supp_v3_stress_fix', 'SelectiveContext', '500', 'NaiveRAG (gte-Qwen2, approx from sigma_v1)'),
        ('json/stress_SelectiveContext_budget250_96qa_supp_v3_stress_fix.json', 'json/e2e_NaiveRAG_1542qa_sigma_v1_final_20250509.json', 3, 'supp_v3_stress_fix', 'SelectiveContext', '250', 'NaiveRAG (gte-Qwen2, approx from sigma_v1)'),
        ('json/stress_CoreMem-V3-V3_budget1000_96qa_supp_v3_stress_fix.json', 'json/e2e_CoreMem-V3_1542qa_sigma_final_supp_20250602.json', 3, 'supp_v3_stress_fix', 'CoreMem-V3-V3', '1000', 'CoreMem-V3 (gte-Qwen2)'),
        ('json/stress_CoreMem-V3-V3_budget500_96qa_supp_v3_stress_fix.json', 'json/e2e_CoreMem-V3_1542qa_sigma_final_supp_20250602.json', 3, 'supp_v3_stress_fix', 'CoreMem-V3-V3', '500', 'CoreMem-V3 (gte-Qwen2)'),
        ('json/stress_CoreMem-V3-V3_budget250_96qa_supp_v3_stress_fix.json', 'json/e2e_CoreMem-V3_1542qa_sigma_final_supp_20250602.json', 3, 'supp_v3_stress_fix', 'CoreMem-V3-V3', '250', 'CoreMem-V3 (gte-Qwen2)'),
        ('json/stress_CoreMem-V3-V3-Llama_budget1000_96qa_supp_v3_stress_fix.json', 'json/e2e_CoreMem-V3_1542qa_sigma_final_supp_20250602.json', 3, 'supp_v3_stress_fix', 'CoreMem-V3-V3-Llama', '1000', 'CoreMem-V3 (gte-Qwen2)'),
        ('json/stress_CoreMem-V3-V3-Llama_budget500_96qa_supp_v3_stress_fix.json', 'json/e2e_CoreMem-V3_1542qa_sigma_final_supp_20250602.json', 3, 'supp_v3_stress_fix', 'CoreMem-V3-V3-Llama', '500', 'CoreMem-V3 (gte-Qwen2)'),
        ('json/stress_CoreMem-V3-V3-Llama_budget250_96qa_supp_v3_stress_fix.json', 'json/e2e_CoreMem-V3_1542qa_sigma_final_supp_20250602.json', 3, 'supp_v3_stress_fix', 'CoreMem-V3-V3-Llama', '250', 'CoreMem-V3 (gte-Qwen2)'),
        ('json/stress_CoreMem-V3-V3-SmolLM2_budget1000_96qa_supp_v3_stress_fix.json', 'json/e2e_CoreMem-V3_1542qa_sigma_final_supp_20250602.json', 3, 'supp_v3_stress_fix', 'CoreMem-V3-V3-SmolLM2', '1000', 'CoreMem-V3 (gte-Qwen2)'),
        ('json/stress_CoreMem-V3-V3-SmolLM2_budget500_96qa_supp_v3_stress_fix.json', 'json/e2e_CoreMem-V3_1542qa_sigma_final_supp_20250602.json', 3, 'supp_v3_stress_fix', 'CoreMem-V3-V3-SmolLM2', '500', 'CoreMem-V3 (gte-Qwen2)'),
        ('json/stress_CoreMem-V3-V3-SmolLM2_budget250_96qa_supp_v3_stress_fix.json', 'json/e2e_CoreMem-V3_1542qa_sigma_final_supp_20250602.json', 3, 'supp_v3_stress_fix', 'CoreMem-V3-V3-SmolLM2', '250', 'CoreMem-V3 (gte-Qwen2)'),
        # stress_minilm_v2 uses MiniLM -> baseline: supp_plus E2E
        ('json/stress_Truncation_budget1000_96qa_stress_minilm_v2.json', 'json/e2e_NaiveRAG_1542qa_supp_plus_final.json', 3, 'stress_minilm_v2', 'Truncation', '1000', 'NaiveRAG (MiniLM)'),
        ('json/stress_Truncation_budget500_96qa_stress_minilm_v2.json', 'json/e2e_NaiveRAG_1542qa_supp_plus_final.json', 3, 'stress_minilm_v2', 'Truncation', '500', 'NaiveRAG (MiniLM)'),
        ('json/stress_Truncation_budget250_96qa_stress_minilm_v2.json', 'json/e2e_NaiveRAG_1542qa_supp_plus_final.json', 3, 'stress_minilm_v2', 'Truncation', '250', 'NaiveRAG (MiniLM)'),
        # sigma_v1 stress uses gte-Qwen2 -> baseline: sigma_v1 E2E
        ('json/stress_MemoryBank_budget1000_96qa_sigma_v1_final_20250509.json', 'json/e2e_MemoryBank_1542qa_sigma_v1_final_20250509.json', 3, 'sigma_v1', 'MemoryBank', '1000', 'MemoryBank (gte-Qwen2)'),
        ('json/stress_MemoryBank_budget500_96qa_sigma_v1_final_20250509.json', 'json/e2e_MemoryBank_1542qa_sigma_v1_final_20250509.json', 3, 'sigma_v1', 'MemoryBank', '500', 'MemoryBank (gte-Qwen2)'),
        ('json/stress_MemoryBank_budget300_96qa_sigma_v1_final_20250509.json', 'json/e2e_MemoryBank_1542qa_sigma_v1_final_20250509.json', 3, 'sigma_v1', 'MemoryBank', '300', 'MemoryBank (gte-Qwen2)'),
        ('json/stress_MemoryBank_budget150_96qa_sigma_v1_final_20250509.json', 'json/e2e_MemoryBank_1542qa_sigma_v1_final_20250509.json', 3, 'sigma_v1', 'MemoryBank', '150', 'MemoryBank (gte-Qwen2)'),
        # sigma_final_supp stress
        ('json/stress_CoreMem-V3-Fusion_budget1000_96qa_sigma_final_supp_20250602.json', 'json/e2e_CoreMem-V3-Fusion_1542qa_sigma_final_supp_20250602.json', 3, 'sigma_final_supp', 'CoreMem-V3-Fusion', '1000', 'CoreMem-V3-Fusion (gte-Qwen2)'),
        ('json/stress_CoreMem-V3-Fusion_budget500_96qa_sigma_final_supp_20250602.json', 'json/e2e_CoreMem-V3-Fusion_1542qa_sigma_final_supp_20250602.json', 3, 'sigma_final_supp', 'CoreMem-V3-Fusion', '500', 'CoreMem-V3-Fusion (gte-Qwen2)'),
        ('json/stress_CoreMem-V3-Fusion_budget250_96qa_sigma_final_supp_20250602.json', 'json/e2e_CoreMem-V3-Fusion_1542qa_sigma_final_supp_20250602.json', 3, 'sigma_final_supp', 'CoreMem-V3-Fusion', '250', 'CoreMem-V3-Fusion (gte-Qwen2)'),
        # stress_minilm_v2 more systems
        ('json/stress_LLMLingua2_budget1000_96qa_stress_minilm_v2.json', 'json/e2e_NaiveRAG_1542qa_supp_plus_final.json', 3, 'stress_minilm_v2', 'LLMLingua2', '1000', 'NaiveRAG (MiniLM)'),
        ('json/stress_LLMLingua2_budget500_96qa_stress_minilm_v2.json', 'json/e2e_NaiveRAG_1542qa_supp_plus_final.json', 3, 'stress_minilm_v2', 'LLMLingua2', '500', 'NaiveRAG (MiniLM)'),
        ('json/stress_LLMLingua2_budget250_96qa_stress_minilm_v2.json', 'json/e2e_NaiveRAG_1542qa_supp_plus_final.json', 3, 'stress_minilm_v2', 'LLMLingua2', '250', 'NaiveRAG (MiniLM)'),
        ('json/stress_SelectiveContext_budget1000_96qa_stress_minilm_v2.json', 'json/e2e_NaiveRAG_1542qa_supp_plus_final.json', 3, 'stress_minilm_v2', 'SelectiveContext', '1000', 'NaiveRAG (MiniLM)'),
        ('json/stress_SelectiveContext_budget500_96qa_stress_minilm_v2.json', 'json/e2e_NaiveRAG_1542qa_supp_plus_final.json', 3, 'stress_minilm_v2', 'SelectiveContext', '500', 'NaiveRAG (MiniLM)'),
        ('json/stress_SelectiveContext_budget250_96qa_stress_minilm_v2.json', 'json/e2e_NaiveRAG_1542qa_supp_plus_final.json', 3, 'stress_minilm_v2', 'SelectiveContext', '250', 'NaiveRAG (MiniLM)'),
        ('json/stress_CoreMem-V3-V3_budget1000_96qa_stress_minilm_v2.json', 'json/e2e_CoreMem-V3_1542qa_supp_plus_final.json', 3, 'stress_minilm_v2', 'CoreMem-V3-V3', '1000', 'CoreMem-V3 (MiniLM)'),
        ('json/stress_CoreMem-V3-V3_budget500_96qa_stress_minilm_v2.json', 'json/e2e_CoreMem-V3_1542qa_supp_plus_final.json', 3, 'stress_minilm_v2', 'CoreMem-V3-V3', '500', 'CoreMem-V3 (MiniLM)'),
        ('json/stress_CoreMem-V3-V3_budget250_96qa_stress_minilm_v2.json', 'json/e2e_CoreMem-V3_1542qa_supp_plus_final.json', 3, 'stress_minilm_v2', 'CoreMem-V3-V3', '250', 'CoreMem-V3 (MiniLM)'),
        # structural ablation (MiniLM)
        ('json/stress_Fusion_Full_b1000_96qa_struct_abl_minilm_v2.json', 'json/e2e_CoreMem-V3-Fusion_1542qa_supp_plus_final.json', 3, 'struct_abl_minilm_v2', 'Full', '1000', 'CoreMem-V3-Fusion (MiniLM)'),
        ('json/stress_Fusion_Full_b500_96qa_struct_abl_minilm_v2.json', 'json/e2e_CoreMem-V3-Fusion_1542qa_supp_plus_final.json', 3, 'struct_abl_minilm_v2', 'Full', '500', 'CoreMem-V3-Fusion (MiniLM)'),
        ('json/stress_Fusion_Full_b250_96qa_struct_abl_minilm_v2.json', 'json/e2e_CoreMem-V3-Fusion_1542qa_supp_plus_final.json', 3, 'struct_abl_minilm_v2', 'Full', '250', 'CoreMem-V3-Fusion (MiniLM)'),
        # compression ablation (MiniLM)
        ('json/stress_Truncation_cat3_budget1000_96qa_supp_plus_final.json', 'json/e2e_NaiveRAG_1542qa_supp_plus_final.json', 3, 'comp_abl_supp_plus', 'Truncation', '1000', 'NaiveRAG (MiniLM)'),
        ('json/stress_Truncation_cat3_budget500_96qa_supp_plus_final.json', 'json/e2e_NaiveRAG_1542qa_supp_plus_final.json', 3, 'comp_abl_supp_plus', 'Truncation', '500', 'NaiveRAG (MiniLM)'),
        ('json/stress_Truncation_cat3_budget250_96qa_supp_plus_final.json', 'json/e2e_NaiveRAG_1542qa_supp_plus_final.json', 3, 'comp_abl_supp_plus', 'Truncation', '250', 'NaiveRAG (MiniLM)'),
        ('json/stress_Fisher-V2_cat3_budget1000_96qa_supp_plus_final.json', 'json/e2e_CoreMem-V3_1542qa_supp_plus_final.json', 3, 'comp_abl_supp_plus', 'Fisher-V2', '1000', 'CoreMem-V3 (MiniLM)'),
        ('json/stress_Fisher-V2_cat3_budget500_96qa_supp_plus_final.json', 'json/e2e_CoreMem-V3_1542qa_supp_plus_final.json', 3, 'comp_abl_supp_plus', 'Fisher-V2', '500', 'CoreMem-V3 (MiniLM)'),
        ('json/stress_Fisher-V2_cat3_budget250_96qa_supp_plus_final.json', 'json/e2e_CoreMem-V3_1542qa_supp_plus_final.json', 3, 'comp_abl_supp_plus', 'Fisher-V2', '250', 'CoreMem-V3 (MiniLM)'),
    ]
    
    for stress_json, e2e_json, cat, batch, sys_name, budget, baseline in ratio_computations:
        if os.path.exists(stress_json) and os.path.exists(e2e_json):
            ratio, details = compute_compression_ratio(e2e_json, stress_json, cat)
            if ratio is not None:
                lines.append(f"| {batch} | {sys_name} | {budget} | {baseline} | {details['e2e_avg_prompt']:.1f} | {details['stress_avg_prompt']:.1f} | {ratio:.2%} |")
    lines.append("")
    
    # ---- Section: Synergy Matrix ----
    lines.append("## 5. Synergy Matrix")
    lines.append("")
    
    lines.append("### 5.1 sigma_v1_final (gte-Qwen2, Multi-hop 321 QA)")
    lines.append("")
    rows = read_csv(os.path.join(RESULTS_DIR, 'synergy_matrix_sigma_v1_final_20250509.csv'))
    headers = list(rows[0].keys())
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(row.get(h, '') for h in headers) + " |")
    lines.append("")
    
    lines.append("### 5.2 sigma_final_supp_20250602 (gte-Qwen2)")
    lines.append("")
    rows = read_csv(os.path.join(RESULTS_DIR, 'synergy_matrix_supplementary_sigma_final_supp_20250602.csv'))
    if rows:
        headers = list(rows[0].keys())
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for row in rows:
            lines.append("| " + " | ".join(row.get(h, '') for h in headers) + " |")
    lines.append("")
    
    # ---- Section: Judge Results ----
    lines.append("## 6. LLM-as-a-Judge Results")
    lines.append("")
    
    lines.append("### 6.1 sigma_v1_final (gte-Qwen2, per-category)")
    lines.append("")
    rows = read_csv(os.path.join(RESULTS_DIR, 'llm_judge_by_category_sigma_v1_final_20250509.csv'))
    if rows:
        headers = list(rows[0].keys())
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for row in rows:
            lines.append("| " + " | ".join(row.get(h, '') for h in headers) + " |")
    lines.append("")
    
    lines.append("### 6.2 supp_plus_final (MiniLM, per-category)")
    lines.append("")
    rows = read_csv(os.path.join(RESULTS_DIR, 'llm_judge_e2e_by_category_supp_plus_final.csv'))
    if rows:
        headers = list(rows[0].keys())
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for row in rows:
            lines.append("| " + " | ".join(row.get(h, '') for h in headers) + " |")
    lines.append("")
    
    lines.append("### 6.3 supp_v3_stress_fix (Judge accuracy)")
    lines.append("")
    rows = read_csv(os.path.join(RESULTS_DIR, 'llm_judge_stress_default.csv'))
    if rows:
        headers = list(rows[0].keys())
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for row in rows:
            lines.append("| " + " | ".join(row.get(h, '') for h in headers) + " |")
    lines.append("")
    
    # ---- Section: Retrieval-Aware Stress ----
    lines.append("## 7. Retrieval-Aware Stress Test")
    lines.append("")
    
    for fname, label in [
        ('retrieval_aware_stress_gteqwen2.csv', 'gte-Qwen2'),
        ('retrieval_aware_stress_minilm.csv', 'MiniLM V2'),
        ('retrieval_aware_stress_minilm_v3.csv', 'MiniLM V3'),
    ]:
        lines.append(f"### 7.x {label}")
        lines.append("")
        rows = read_csv(os.path.join(RESULTS_DIR, fname))
        if rows:
            headers = list(rows[0].keys())
            lines.append("| " + " | ".join(headers) + " |")
            lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
            for row in rows:
                lines.append("| " + " | ".join(row.get(h, '') for h in headers) + " |")
        lines.append("")
    
    # ---- Section: Code Paths ----
    lines.append("## 8. Code File Paths")
    lines.append("")
    lines.append("### 8.1 Experiment Runner Scripts")
    lines.append("")
    lines.append("| Script | Purpose |")
    lines.append("|--------|---------|")
    lines.append("| `evaluator/run_locomo_eval.py` | LOCOMO E2E evaluation (sigma_v1) |")
    lines.append("| `evaluator/run_supplementary_experiments.py` | V3 supplementary experiments (sigma_final_supp, supp_v3_stress) |")
    lines.append("| `evaluator/run_supp_minilm_ablation.py` | MiniLM full ablation (supp_plus) |")
    lines.append("| `evaluator/run_stress_minilm.py` | MiniLM stress test V2 |")
    lines.append("| `evaluator/run_stress_minilm_v2_fixed.py` | MiniLM stress test V2 fixed (unified retrieval) |")
    lines.append("| `evaluator/run_structural_ablation.py` | Structural protection ablation |")
    lines.append("| `evaluator/run_longmemeval.py` | LongMemEval-M evaluation |")
    lines.append("| `evaluator/run_longmemeval_s.py` | LongMemEval-S evaluation |")
    lines.append("| `evaluator/run_judge_only.py` | LLM Judge for E2E |")
    lines.append("| `evaluator/run_judge_v3_stress_fix.py` | LLM Judge for stress fix |")
    lines.append("| `evaluator/run_stress_judge_only.py` | LLM Judge for stress tests |")
    lines.append("| `evaluator/run_ablation_judge_only.py` | LLM Judge for ablation tests |")
    lines.append("| `evaluator/run_llm_judge_supplementary.py` | LLM Judge for supplementary experiments |")
    lines.append("")
    
    lines.append("### 8.2 Adapter Implementations")
    lines.append("")
    lines.append("| File | Purpose |")
    lines.append("|------|---------|")
    lines.append("| `adapters/base_adapter.py` | Base adapter class with token-aware truncate |")
    lines.append("| `adapters/core_mem.py` | CoreMem adapter (Riemannian + Fisher) |")
    lines.append("| `adapters/naive_rag.py` | NaiveRAG baseline (cosine + truncation) |")
    lines.append("| `adapters/mem0_adapter.py` | Mem0 baseline |")
    lines.append("| `adapters/memory_bank.py` | MemoryBank baseline |")
    lines.append("| `adapters/memory_os.py` | MemoryOS baseline |")
    lines.append("| `adapters/llmlingua2_adapter.py` | LLMLingua2 baseline |")
    lines.append("| `adapters/selective_context_adapter.py` | SelectiveContext baseline |")
    lines.append("")
    
    lines.append("### 8.3 Core Algorithm Implementations (src/)")
    lines.append("")
    lines.append("| File | Purpose | Used By |")
    lines.append("|------|---------|---------|")
    lines.append("| `src/local_memory_engine/riemannian_retriever_v3.py` | Riemannian retrieval with diagonal covariance + Woodbury (V3, main) | `adapters/core_mem.py` |")
    lines.append("| `src/distillation_service/fd_distiller_api_v3.py` | Fisher-Guided Discrete Token Distillation V3 (main) | `adapters/core_mem.py` |")
    lines.append("| `src/distillation_service/fd_distiller_api_v2.py` | FDTD V2 | `evaluator/run_supp_minilm_ablation.py` |")
    lines.append("| `src/config.py` | Configuration settings | All adapters and evaluators |")
    lines.append("")
    
    lines.append("### 8.4 Supporting Modules")
    lines.append("")
    lines.append("| File | Purpose |")
    lines.append("|------|---------|")
    lines.append("| `evaluator/unified_memory_backend.py` | Unified memory storage backend |")
    lines.append("| `evaluator/longmemeval_loader.py` | LongMemEval dataset loader |")
    lines.append("| `evaluator/model_cache.py` | Model caching for edge inference |")
    lines.append("| `evaluator/selective_context.py` | SelectiveContext implementation |")
    lines.append("| `evaluator/regenerate_embeddings.py` | Embedding regeneration utility |")
    lines.append("")
    
    lines.append("### 8.5 Unused src/ Files (Verified)")
    lines.append("")
    lines.append("The following files exist in `src/` but are **not imported** by any experiment runner or adapter used in the reported experiments:")
    lines.append("")
    lines.append("- `src/local_memory_engine/fisher_retriever.py`")
    lines.append("- `src/local_memory_engine/fisher_retriever_fast.py`")
    lines.append("- `src/local_memory_engine/gpu_fisher_retriever.py`")
    lines.append("- `src/local_memory_engine/optimized_fisher_retriever.py`")
    lines.append("- `src/local_memory_engine/optimized_retriever_v3.py`")
    lines.append("- `src/local_memory_engine/langevin_decay.py`")
    lines.append("- `src/local_memory_engine/sheaf_checker.py`")
    lines.append("- `src/local_memory_engine/sigma_storage.py`")
    lines.append("- `src/local_memory_engine/math_core/fisher.py`")
    lines.append("- `src/local_memory_engine/math_core/langevin.py`")
    lines.append("- `src/local_memory_engine/math_core/sheaf.py`")
    lines.append("- `src/evaluation/baseline_adapters.py`")
    lines.append("- `src/evaluation/experiment_a_baseline.py`")
    lines.append("- `src/evaluation/experiment_runner.py`")
    lines.append("- `src/cloud_agent/api_client.py`")
    lines.append("")
    lines.append("> **Note**: Verified by `grep`-ing all `from src.` and `import src.` statements across `adapters/*.py` and `evaluator/*.py`.")
    lines.append("")
    
    # ---- Section: Data Notes ----
    lines.append("## 9. Data Completeness Notes")
    lines.append("")
    lines.append("### 9.1 Missing Metrics")
    lines.append("")
    lines.append("| Batch | Missing Metric | Reason | Can Compute? |")
    lines.append("|-------|---------------|--------|--------------|")
    lines.append("| `sigma_v1_final` E2E | Hit@5, Hit@10 | Old JSON lacks `evidence_ids` | No |")
    lines.append("| `sigma_v1_final` Stress | Hit@1, Hit@5, Hit@10 | Old stress JSON lacks per-QA evidence and hit fields | No |")
    lines.append("| `sigma_v1_final` | Peak_VRAM_MB | Not recorded in old CSV | Partial (from JSON: some have 0) |")
    lines.append("| `lme_ms_v1` | Hit@5, Hit@10 | JSON not fully inspected | TBD |")
    lines.append("")
    
    lines.append("### 9.2 Compression Rate Notes")
    lines.append("")
    lines.append("- Compression ratio is computed as `stress_avg_prompt_tokens / e2e_baseline_avg_prompt_tokens` for the same question category.")
    lines.append("- Stress experiments typically use **Temporal (category=3)** only (96 QA).")
    lines.append("- E2E baseline is the corresponding system in the same embedding model family.")
    lines.append("- Prompt tokens include context + question + instruction; the ratio reflects overall prompt reduction.")
    lines.append("")
    
    # Write output
    with open('coremem_exp_detail.md', 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    
    print("Generated coremem_exp_detail.md")

if __name__ == '__main__':
    main()
