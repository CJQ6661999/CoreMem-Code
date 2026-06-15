#!/usr/bin/env python3
"""
Generate coremem_exp_detail_v2.md (revised):
- Remove old CoreMem data (sigma_v1)
- E2E: adjacent tables per embedding — Main Metrics + Judge by Category
- Stress: by budget, with distiller labels, include judge where available
- CA/AR explained in Retrieval-Aware section
"""

import csv, json, os, statistics
from collections import defaultdict

RDIR = "."
JDIR = "./json"

def read_csv(path):
    with open(path, encoding='utf-8') as f:
        return list(csv.DictReader(f))

def read_json(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as f:
        d = json.load(f)
    if isinstance(d, dict) and 'per_qa' in d:
        return d['per_qa']
    return d if isinstance(d, list) else []

def read_json_agg(path):
    """Read JSON and return aggregated accuracy dict."""
    if not os.path.exists(path):
        return {}
    with open(path, encoding='utf-8') as f:
        d = json.load(f)
    agg = d.get('aggregated', {})
    result = {}
    if isinstance(agg, dict):
        for k, v in agg.items():
            if isinstance(v, dict) and 'Accuracy' in v:
                result[k] = v['Accuracy']
            elif isinstance(v, (int, float)):
                result[k] = v
    return result

# =============================================================================
# 0. Hit@5/10 backfill for sigma_v1 (from LOCOMO dataset + JSON)
# =============================================================================
print("[0/6] Computing sigma_v1 Hit@5/Hit@10...")

with open('../../datasets/locomo/locomo-main/data/locomo10.json', encoding='utf-8') as f:
    locomo = json.load(f)

evidence_map = {}
for conv in locomo:
    conv_id = conv['sample_id']
    for qa in conv['qa']:
        evidence_map[(conv_id, qa['question'])] = set(qa.get('evidence', []))

sigma_v1_hitk = {}
for sys in ['NaiveRAG', 'Mem0', 'MemoryOS', 'MemoryBank']:
    items = read_json(f'{JDIR}/e2e_{sys}_1542qa_sigma_v1_final_20250509.json')
    h1 = h5 = h10 = 0
    for item in items:
        key = (item['conversation_id'], item['question'])
        ev = evidence_map.get(key, set())
        retrieved = item['retrieved_ids']
        top1 = retrieved[0]
        if isinstance(top1, list):
            hit1 = any(rid in ev for rid in top1)
        else:
            hit1 = top1 in ev
        flat = []
        for r in retrieved:
            if isinstance(r, list): flat.extend(r)
            else: flat.append(r)
        if hit1: h1 += 1
        if any(r in ev for r in flat[:5]): h5 += 1
        if any(r in ev for r in flat[:10]): h10 += 1
    n = len(items)
    sigma_v1_hitk[sys] = {'Hit@1': h1/n, 'Hit@5': h5/n, 'Hit@10': h10/n}

# =============================================================================
# 1. Load E2E Main Metrics
# =============================================================================
print("[1/6] Loading E2E main metrics...")

# Structure: list of dicts with keys: system, embedding, dataset, qa_count, plus metrics
E2E_MAIN = []

# --- sigma_v1 (gte-Qwen2, LOCOMO 1542) ---
rows = read_csv(os.path.join(RDIR, 'e2e_benchmark_sigma_v1_final_20250509.csv'))
for row in rows:
    sys_name = row.get('System', '')
    if sys_name == 'CoreMem':  # Skip old CoreMem
        continue
    hit5 = sigma_v1_hitk.get(sys_name, {}).get('Hit@5', '')
    hit10 = sigma_v1_hitk.get(sys_name, {}).get('Hit@10', '')
    E2E_MAIN.append({
        'batch': 'sigma_v1', 'embedding': 'gte-Qwen2-1.5B', 'dataset': 'LOCOMO', 'qa_count': 1542,
        'system': sys_name,
        'rouge_l': row.get('ROUGE-L', ''), 'hit1': row.get('Hit@1', ''),
        'hit5': f"{hit5:.4f}" if hit5 != '' else '',
        'hit10': f"{hit10:.4f}" if hit10 != '' else '',
        'prompt_tokens': row.get('Prompt_Tokens', ''), 'completion_tokens': row.get('Completion_Tokens', ''),
        'total_tokens': row.get('Total_Tokens', ''), 'runtime_ms': row.get('Total_Runtime_ms', ''),
        'vram_mb': row.get('Peak_VRAM_MB', '0'),
    })

# --- supp_plus (MiniLM, LOCOMO 1542) ---
rows = read_csv(os.path.join(RDIR, 'e2e_supp_plus_supp_plus_final.csv'))
for row in rows:
    sys_name = row.get('System', '')
    E2E_MAIN.append({
        'batch': 'supp_plus', 'embedding': 'all-MiniLM-L6-v2', 'dataset': 'LOCOMO', 'qa_count': 1542,
        'system': sys_name,
        'rouge_l': row.get('ROUGE-L', ''), 'hit1': row.get('Hit@1', ''),
        'hit5': row.get('Hit@5', ''), 'hit10': row.get('Hit@10', ''),
        'prompt_tokens': row.get('Prompt_Tokens', ''), 'completion_tokens': row.get('Completion_Tokens', ''),
        'total_tokens': row.get('Total_Tokens', ''), 'runtime_ms': row.get('Total_Runtime_ms', ''),
        'vram_mb': row.get('Peak_VRAM_MB', '0'),
    })

# --- sigma_final_supp (gte-Qwen2, LOCOMO 1542) ---
rows = read_csv(os.path.join(RDIR, 'e2e_supplementary_sigma_final_supp_20250602.csv'))
for row in rows:
    sys_name = row.get('System', '')
    E2E_MAIN.append({
        'batch': 'sigma_final_supp', 'embedding': 'gte-Qwen2-1.5B', 'dataset': 'LOCOMO', 'qa_count': 1542,
        'system': sys_name,
        'rouge_l': row.get('ROUGE-L', ''), 'hit1': row.get('Hit@1', ''),
        'hit5': row.get('Hit@5', ''), 'hit10': row.get('Hit@10', ''),
        'prompt_tokens': row.get('Prompt_Tokens', ''), 'completion_tokens': row.get('Completion_Tokens', ''),
        'total_tokens': row.get('Total_Tokens', ''), 'runtime_ms': row.get('Total_Runtime_ms', ''),
        'vram_mb': row.get('Peak_VRAM_MB', '0'),
    })

# --- lme_s (MiniLM, LongMemEval-S 266) ---
rows = read_csv(os.path.join(RDIR, 'e2e_benchmark_lme_s_minilm_e2e_v1.csv'))
for row in rows:
    sys_name = row.get('System', '')
    E2E_MAIN.append({
        'batch': 'lme_s', 'embedding': 'all-MiniLM-L6-v2', 'dataset': 'LongMemEval-S', 'qa_count': 266,
        'system': sys_name,
        'rouge_l': row.get('ROUGE-L', ''), 'hit1': row.get('Hit@1', ''),
        'hit5': row.get('Hit@5', ''), 'hit10': row.get('Hit@10', ''),
        'prompt_tokens': row.get('Prompt_Tokens', ''), 'completion_tokens': row.get('Completion_Tokens', ''),
        'total_tokens': row.get('Total_Tokens', ''), 'runtime_ms': row.get('Total_Runtime_ms', ''),
        'vram_mb': row.get('Peak_VRAM_MB', '0'),
    })

# --- lme_ms (gte-Qwen2, LongMemEval-M 133) ---
rows = read_csv(os.path.join(RDIR, 'e2e_benchmark_default.csv'))
for row in rows:
    sys_name = row.get('System', '')
    E2E_MAIN.append({
        'batch': 'lme_ms', 'embedding': 'gte-Qwen2-1.5B', 'dataset': 'LongMemEval-M', 'qa_count': 133,
        'system': sys_name,
        'rouge_l': row.get('ROUGE-L', ''), 'hit1': row.get('Hit@1', ''),
        'hit5': row.get('Hit@5', ''), 'hit10': row.get('Hit@10', ''),
        'prompt_tokens': row.get('Prompt_Tokens', ''), 'completion_tokens': row.get('Completion_Tokens', ''),
        'total_tokens': row.get('Total_Tokens', ''), 'runtime_ms': row.get('Total_Runtime_ms', ''),
        'vram_mb': row.get('Peak_VRAM_MB', '0'),
    })

# =============================================================================
# 2. Load E2E Judge Data (by category + overall)
# =============================================================================
print("[2/6] Loading E2E judge data...")

# Structure: dict[(batch, system)] = {'Overall': x, 'Single-hop(282)': x, ...}
E2E_JUDGE = defaultdict(dict)

# Category names with counts
CAT_LABELS = {
    1: 'Single-hop(282)',
    2: 'Multi-hop(321)',
    3: 'Temporal(96)',
    4: 'Open-domain(841)',
    5: 'Adversarial(2)',
}

# --- sigma_v1 category judge ---
for row in read_csv(os.path.join(RDIR, 'llm_judge_by_category_sigma_v1_final_20250509.csv')):
    sys_name = row['System']
    if sys_name == 'CoreMem':
        continue
    cat_id = int(row['Category_ID'])
    label = CAT_LABELS.get(cat_id, row['Category'])
    E2E_JUDGE[('sigma_v1', sys_name)][label] = row['Accuracy']

# --- supp_plus category judge ---
for row in read_csv(os.path.join(RDIR, 'llm_judge_e2e_by_category_supp_plus_final.csv')):
    sys_name = row['System']
    cat_id = int(row['Category_ID'])
    label = CAT_LABELS.get(cat_id, row['Category'])
    E2E_JUDGE[('supp_plus', sys_name)][label] = row['Accuracy']

# supp_plus overall judge (from JSON)
agg = read_json_agg(f'{JDIR}/llm_judge_e2e_1542qa_supp_plus_final.json')
for sys_name, acc in agg.items():
    E2E_JUDGE[('supp_plus', sys_name)]['Overall'] = f"{acc:.4f}"

# --- sigma_final_supp category judge ---
for row in read_csv(os.path.join(RDIR, 'llm_judge_by_category_sigma_final_supp_20250602.csv')):
    sys_name = row['System']
    cat_id = int(row['Category_ID'])
    label = CAT_LABELS.get(cat_id, row['Category'])
    E2E_JUDGE[('sigma_final_supp', sys_name)][label] = row['Accuracy']

# sigma_final_supp overall judge (from JSON)
agg = read_json_agg(f'{JDIR}/llm_judge_binary_e2e_1542qa_sigma_final_supp_20250602.json')
for sys_name, acc in agg.items():
    E2E_JUDGE[('sigma_final_supp', sys_name)]['Overall'] = f"{acc:.4f}"

# --- lme_s overall judge (from CSV) ---
for row in read_csv(os.path.join(RDIR, 'llm_judge_lme_s_minilm_e2e_v1.csv')):
    sys_name = row['System']
    E2E_JUDGE[('lme_s', sys_name)]['Overall'] = row['Accuracy']
    if 'MS_Accuracy' in row:
        E2E_JUDGE[('lme_s', sys_name)]['MS'] = row['MS_Accuracy']
    if 'TR_Accuracy' in row:
        E2E_JUDGE[('lme_s', sys_name)]['TR'] = row['TR_Accuracy']

# --- lme_ms overall judge (from CSV) ---
for row in read_csv(os.path.join(RDIR, 'llm_judge_lme_ms_v1.csv')):
    sys_name = row['System']
    E2E_JUDGE[('lme_ms', sys_name)]['Overall'] = row['Accuracy']

# =============================================================================
# 3. Load Stress Data
# =============================================================================
print("[3/6] Loading stress data...")

STRESS = []

stress_defs = [
    ('sigma_v1', 'gte-Qwen2-1.5B', 'compression_stress_sigma_v1_final_20250509.csv', {
        'MemoryBank': '', 'LLMLingua2': '',  # CoreMem removed
    }),
    ('sigma_final_supp', 'gte-Qwen2-1.5B', 'compression_stress_supplementary_sigma_final_supp_20250602.csv', {
        'CoreMem-V3-Fusion': 'Qwen3-0.6B', 'CoreMem-V3-V2': 'Qwen3-0.6B', 'MemoryBank-Fixed': ''
    }),
    ('supp_v3_stress_fix', 'gte-Qwen2-1.5B', 'compression_stress_supplementary_supp_v3_stress_fix.csv', {
        'Truncation': '', 'SelectiveContext': '', 'LLMLingua2': '',
        'CoreMem-V3-V3': 'Qwen3-0.6B', 'CoreMem-V3-V3-Llama': 'Llama-3.2-1B', 'CoreMem-V3-V3-SmolLM2': 'SmolLM2-360M'
    }),
    ('stress_minilm_v2', 'all-MiniLM-L6-v2', 'compression_stress_minilm_stress_minilm_v2.csv', {
        'Truncation': '', 'SelectiveContext': '', 'LLMLingua2': '',
        'CoreMem-V3-V3': 'Qwen3-0.6B', 'CoreMem-V3-V3-Llama': 'Llama-3.2-1B', 'CoreMem-V3-V3-SmolLM2': 'SmolLM2-360M'
    }),
]

for batch_name, emb, csv_path, distiller_map in stress_defs:
    rows = read_csv(os.path.join(RDIR, csv_path))
    for row in rows:
        sys_name = row.get('System', '')
        if batch_name == 'sigma_v1' and sys_name == 'CoreMem':
            continue  # Skip old CoreMem
        budget = row.get('Token_Budget', '')
        distiller = distiller_map.get(sys_name, '')
        STRESS.append({
            'batch': batch_name, 'embedding': emb, 'system': sys_name,
            'distiller': distiller, 'budget': budget,
            'rouge_l': row.get('ROUGE-L', ''), 'hit1': row.get('Hit@1', ''),
            'hit5': row.get('Hit@5', ''), 'hit10': row.get('Hit@10', ''),
            'judge': '', 'prompt_tokens': row.get('Prompt_Tokens', ''),
            'total_tokens': row.get('Total_Tokens', ''),
            'compute_ms': row.get('Total_Compute_ms', ''), 'api_ms': row.get('Total_API_ms', ''),
        })

# Load stress judge (supp_v3_stress_fix only)
# From CSV: llm_judge_stress_default.csv
stress_judge_csv = {}
for row in read_csv(os.path.join(RDIR, 'llm_judge_stress_default.csv')):
    sys = row['System']
    # Entries like "Truncation_budget1000" or "Truncation_budget1000_Temporal"
    if '_Temporal' not in sys:
        stress_judge_csv[sys] = row['Overall_Accuracy']

for item in STRESS:
    if item['batch'] == 'supp_v3_stress_fix':
        key = f"{item['system']}_budget{item['budget']}"
        if key in stress_judge_csv:
            item['judge'] = stress_judge_csv[key]

# Also try JSON for supp_v3_stress_fix
agg = read_json_agg(f'{JDIR}/llm_judge_binary_stress_96qa_default.json')
for item in STRESS:
    if item['batch'] == 'supp_v3_stress_fix':
        key = f"{item['system']}_budget{item['budget']}"
        if key in agg and not item['judge']:
            item['judge'] = f"{agg[key]:.4f}"

# =============================================================================
# 4. Compression Ratio
# =============================================================================
print("[4/6] Computing compression ratios...")

def get_baseline_prompt(batch, system, category):
    json_map = {
        ('sigma_v1', 'NaiveRAG'): f'{JDIR}/e2e_NaiveRAG_1542qa_sigma_v1_final_20250509.json',
        ('supp_plus', 'NaiveRAG'): f'{JDIR}/e2e_NaiveRAG_1542qa_supp_plus_final.json',
    }
    path = json_map.get((batch, system))
    if not path or not os.path.exists(path):
        return None
    items = read_json(path)
    cat_items = [item for item in items if item.get('category') == category]
    if not cat_items:
        return None
    return statistics.mean(item['prompt_tokens'] for item in cat_items)

def get_stress_prompt(json_path):
    if not os.path.exists(json_path):
        return None
    items = read_json(json_path)
    if not items:
        return None
    return statistics.mean(item['prompt_tokens'] for item in items)

RATIO = []

# supp_v3_stress_fix (gte-Qwen2, cat=3)
baseline = get_baseline_prompt('sigma_v1', 'NaiveRAG', 3)
for sys, dist in [('Truncation', ''), ('SelectiveContext', ''), ('LLMLingua2', ''),
                   ('CoreMem-V3-V3', 'Qwen3-0.6B'), ('CoreMem-V3-V3-Llama', 'Llama-3.2-1B'),
                   ('CoreMem-V3-V3-SmolLM2', 'SmolLM2-360M')]:
    for budget in ['1000', '500', '250']:
        sp = get_stress_prompt(f'{JDIR}/stress_{sys}_budget{budget}_96qa_supp_v3_stress_fix.json')
        if baseline and sp:
            RATIO.append({
                'batch': 'supp_v3_stress_fix', 'embedding': 'gte-Qwen2-1.5B',
                'system': sys, 'distiller': dist, 'budget': budget,
                'baseline': baseline, 'stress': sp, 'ratio': sp/baseline
            })

# stress_minilm_v2 (MiniLM, cat=3)
baseline = get_baseline_prompt('supp_plus', 'NaiveRAG', 3)
for sys, dist in [('Truncation', ''), ('SelectiveContext', ''), ('LLMLingua2', ''),
                   ('CoreMem-V3-V3', 'Qwen3-0.6B'), ('CoreMem-V3-V3-Llama', 'Llama-3.2-1B'),
                   ('CoreMem-V3-V3-SmolLM2', 'SmolLM2-360M')]:
    for budget in ['1000', '500', '250']:
        sp = get_stress_prompt(f'{JDIR}/stress_{sys}_budget{budget}_96qa_stress_minilm_v2.json')
        if baseline and sp:
            RATIO.append({
                'batch': 'stress_minilm_v2', 'embedding': 'all-MiniLM-L6-v2',
                'system': sys, 'distiller': dist, 'budget': budget,
                'baseline': baseline, 'stress': sp, 'ratio': sp/baseline
            })

# =============================================================================
# 5. Generate Markdown
# =============================================================================
print("[5/6] Generating markdown...")

lines = []
lines.append("# CoreMem Experiment Detail Summary v2 (Revised)")
lines.append("")
lines.append("> Generated: 2026-04-02 | Reorganized by embedding, judge by category, old data removed")
lines.append("")

# ---- Section 1: LOCOMO E2E ----
lines.append("## 1. LOCOMO End-to-End Results (1,542 QA)")
lines.append("")
lines.append("Each embedding configuration has **two adjacent tables**: Main Metrics + Judge by Category.")
lines.append("Judge: LLM-as-a-Judge (binary strict, GPT-4o-mini). Categories: Single-hop(282), Multi-hop(321), Temporal(96), Open-domain(841), Adversarial(2).")
lines.append("")

def emit_locomo_tables(embedding_label, batches, system_order):
    """Emit main + judge tables for a given embedding on LOCOMO."""
    # Table A: Main Metrics
    lines.append(f"### {embedding_label} — Main Metrics")
    lines.append("")
    lines.append("| System | R-L | H@1 | H@5 | H@10 | P-Tok | C-Tok | Tot-Tok | Time(ms) | VRAM(MB) |")
    lines.append("|--------|-----|-----|-----|------|-------|-------|---------|----------|----------|")
    
    for sys_name in system_order:
        # Find item from any of the batches
        item = None
        for batch in batches:
            candidates = [x for x in E2E_MAIN if x['batch'] == batch and x['system'] == sys_name]
            if candidates:
                item = candidates[0]
                break
        if not item:
            continue
        lines.append(f"| {sys_name} | {item['rouge_l']} | {item['hit1']} | {item['hit5']} | {item['hit10']} | "
                    f"{item['prompt_tokens']} | {item['completion_tokens']} | {item['total_tokens']} | "
                    f"{item['runtime_ms']} | {item['vram_mb']} |")
    lines.append("")
    
    # Table B: Judge by Category
    lines.append(f"### {embedding_label} — Judge by Category")
    lines.append("")
    lines.append("| System | Overall | Single-hop(282) | Multi-hop(321) | Temporal(96) | Open-domain(841) | Adversarial(2) |")
    lines.append("|--------|---------|-----------------|----------------|--------------|------------------|----------------|")
    
    for sys_name in system_order:
        judge_dict = {}
        for batch in batches:
            key = (batch, sys_name)
            if key in E2E_JUDGE and E2E_JUDGE[key]:
                judge_dict = E2E_JUDGE[key]
                break
        
        overall = judge_dict.get('Overall', '')
        sh = judge_dict.get('Single-hop(282)', '')
        mh = judge_dict.get('Multi-hop(321)', '')
        tmp = judge_dict.get('Temporal(96)', '')
        od = judge_dict.get('Open-domain(841)', '')
        adv = judge_dict.get('Adversarial(2)', '')
        lines.append(f"| {sys_name} | {overall} | {sh} | {mh} | {tmp} | {od} | {adv} |")
    lines.append("")

# gte-Qwen2 LOCOMO: sigma_v1 (baselines) + sigma_final_supp (new systems)
# System order: baselines first, then our methods
gte_qwen2_systems = ['NaiveRAG', 'Mem0', 'MemoryOS', 'MemoryBank', 'MemoryBank-Fixed',
                     'CoreMem-V3', 'CoreMem-V3-Pure', 'CoreMem-V3-Fusion']
emit_locomo_tables('gte-Qwen2-1.5B', ['sigma_v1', 'sigma_final_supp'], gte_qwen2_systems)

# MiniLM LOCOMO: supp_plus only
minilm_systems = ['NaiveRAG', 'Mem0', 'MemoryOS', 'MemoryBank-Fixed',
                  'CoreMem-V3', 'CoreMem-V3-Pure', 'CoreMem-V3-Fusion']
emit_locomo_tables('all-MiniLM-L6-v2', ['supp_plus'], minilm_systems)

# ---- Section 2: LongMemEval E2E ----
lines.append("## 2. LongMemEval End-to-End Results")
lines.append("")

# LongMemEval-S (MiniLM, 266 QA) - merged table with judge
lines.append("### LongMemEval-S (266 QA, all-MiniLM-L6-v2)")
lines.append("")
lines.append("| System | R-L | H@1 | H@5 | H@10 | Judge | MS-Judge | TR-Judge | P-Tok | C-Tok | Tot-Tok | Time(ms) | VRAM(MB) |")
lines.append("|--------|-----|-----|-----|------|-------|----------|----------|-------|-------|---------|----------|----------|")

lme_s_systems = ['NaiveRAG', 'Mem0', 'MemoryOS', 'MemoryBank-Fixed',
                 'CoreMem-V3', 'CoreMem-V3-Pure', 'CoreMem-V3-Fusion']
for sys_name in lme_s_systems:
    items = [x for x in E2E_MAIN if x['batch'] == 'lme_s' and x['system'] == sys_name]
    if not items:
        continue
    item = items[0]
    judge = E2E_JUDGE.get(('lme_s', sys_name), {})
    overall = judge.get('Overall', '')
    ms = judge.get('MS', '')
    tr = judge.get('TR', '')
    lines.append(f"| {sys_name} | {item['rouge_l']} | {item['hit1']} | {item['hit5']} | {item['hit10']} | "
                f"{overall} | {ms} | {tr} | {item['prompt_tokens']} | {item['completion_tokens']} | "
                f"{item['total_tokens']} | {item['runtime_ms']} | {item['vram_mb']} |")
lines.append("")

# LongMemEval-M (gte-Qwen2, 133 QA) - merged table with judge
lines.append("### LongMemEval-M (133 QA, gte-Qwen2-1.5B)")
lines.append("")
lines.append("| System | R-L | H@1 | H@5 | H@10 | Judge | P-Tok | C-Tok | Tot-Tok | Time(ms) | VRAM(MB) |")
lines.append("|--------|-----|-----|-----|------|-------|-------|-------|---------|----------|----------|")

lme_ms_systems = ['NaiveRAG', 'CoreMem-V3-Fusion']
for sys_name in lme_ms_systems:
    items = [x for x in E2E_MAIN if x['batch'] == 'lme_ms' and x['system'] == sys_name]
    if not items:
        continue
    item = items[0]
    judge = E2E_JUDGE.get(('lme_ms', sys_name), {})
    overall = judge.get('Overall', '')
    lines.append(f"| {sys_name} | {item['rouge_l']} | {item['hit1']} | {item['hit5']} | {item['hit10']} | "
                f"{overall} | {item['prompt_tokens']} | {item['completion_tokens']} | "
                f"{item['total_tokens']} | {item['runtime_ms']} | {item['vram_mb']} |")
lines.append("")

# ---- Section 3: Stress Test ----
lines.append("## 3. Compression Stress Test (LOCOMO Temporal, 96 QA)")
lines.append("")
lines.append("All tests on Temporal category. **Compression models**: Qwen3-0.6B / Llama-3.2-1B / SmolLM2-360M.")
lines.append("")

for idx, (batch_name, emb, csv_path, distiller_map) in enumerate(stress_defs):
    lines.append(f"### 3.{idx+1} {batch_name} ({emb})")
    lines.append("")
    
    batch_items = [s for s in STRESS if s['batch'] == batch_name]
    if not batch_items:
        lines.append("*No data available.*")
        lines.append("")
        continue
    
    has_judge = any(item['judge'] for item in batch_items)
    if has_judge:
        lines.append("| System | Distiller | Budget | R-L | H@1 | H@5 | H@10 | Judge | P-Tok | Tot-Tok | Comp(ms) | API(ms) |")
        lines.append("|--------|-----------|--------|-----|-----|-----|------|-------|-------|---------|----------|---------|")
    else:
        lines.append("| System | Distiller | Budget | R-L | H@1 | H@5 | H@10 | P-Tok | Tot-Tok | Comp(ms) | API(ms) |")
        lines.append("|--------|-----------|--------|-----|-----|-----|------|-------|-------|---------|----------|---------|")
    
    budgets = sorted(set(int(s['budget']) for s in batch_items if s['budget'].isdigit()))
    for b in budgets:
        b_str = str(b)
        b_items = [s for s in batch_items if s['budget'] == b_str]
        for item in b_items:
            if has_judge:
                lines.append(f"| {item['system']} | {item['distiller']} | {item['budget']} | "
                            f"{item['rouge_l']} | {item['hit1']} | {item['hit5']} | {item['hit10']} | {item['judge']} | "
                            f"{item['prompt_tokens']} | {item['total_tokens']} | {item['compute_ms']} | {item['api_ms']} |")
            else:
                lines.append(f"| {item['system']} | {item['distiller']} | {item['budget']} | "
                            f"{item['rouge_l']} | {item['hit1']} | {item['hit5']} | {item['hit10']} | "
                            f"{item['prompt_tokens']} | {item['total_tokens']} | {item['compute_ms']} | {item['api_ms']} |")
    lines.append("")

# ---- Section 4: Compression Ratio ----
lines.append("## 4. Compression Ratio")
lines.append("")
lines.append("Ratio = Stress avg prompt_tokens / E2E baseline avg prompt_tokens (Temporal category=3).")
lines.append("")
lines.append("| Batch | Embedding | System | Distiller | Budget | Baseline | Stress | Ratio |")
lines.append("|-------|-----------|--------|-----------|--------|----------|--------|-------|")

for batch_name in ['supp_v3_stress_fix', 'stress_minilm_v2']:
    batch_ratios = [r for r in RATIO if r['batch'] == batch_name]
    budgets = sorted(set(int(r['budget']) for r in batch_ratios))
    for b in budgets:
        b_items = [r for r in batch_ratios if int(r['budget']) == b]
        for item in b_items:
            lines.append(f"| {item['batch']} | {item['embedding']} | {item['system']} | {item['distiller']} | "
                        f"{item['budget']} | {item['baseline']:.1f} | {item['stress']:.1f} | {item['ratio']:.2%} |")
lines.append("")

# ---- Section 5: Synergy Matrix ----
lines.append("## 5. Synergy Matrix (Retrieval × Compression)")
lines.append("")
lines.append("> **⚠️ Not used in paper**: Synergy matrix results are poor. Riemannian underperforms cosine on Multi-hop (0.0463 vs 0.0668), and aggressive compression degrades all retrieval strategies. The Fusion interpolator (α=0.5) was designed to address these complementary weaknesses.")
lines.append("")

synergy_files = [
    ('synergy_matrix_sigma_v1_final_20250509.csv', 'sigma_v1 (gte-Qwen2, Multi-hop 321 QA)'),
    ('synergy_matrix_supplementary_sigma_final_supp_20250602.csv', 'sigma_final_supp (gte-Qwen2)'),
]
for csv_path, label in synergy_files:
    lines.append(f"### {label}")
    lines.append("")
    rows = read_csv(os.path.join(RDIR, csv_path))
    if rows:
        headers = list(rows[0].keys())
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for row in rows:
            lines.append("| " + " | ".join(row.get(h, '') for h in headers) + " |")
    lines.append("")

# ---- Section 6: Retrieval-Aware Stress ----
lines.append("## 6. Retrieval-Aware Stress Test")
lines.append("")
lines.append("**Definitions**:")
lines.append("- **Conditional Accuracy (CA)** = P(Stress Correct | Retrieval Correct). Measures how often the compressed stress answer is correct *given that* the uncompressed retrieval baseline already got it right. CA ≈ 1 means compression preserves correctness; CA ≪ 1 means compression destroys it.")
lines.append("- **Agreement Rate (AR)** = P(Stress Answer == Retrieval Answer, regardless of correctness). Measures answer consistency between stress and retrieval. AR ≈ 1 means compression does not change the answer; AR ≪ 1 means compression alters the answer pattern.")
lines.append("")
lines.append("**Interpretation**: High CA + High AR → compression is safe. Low CA + High AR → compression preserves wrong answers. Low CA + Low AR → compression is harmful and unpredictable.")
lines.append("")
lines.append("> **⚠️ Important**: The following three sub-sections differ in retrieval setup. Only results from **unified retrieval** (MiniLM V2/V3) provide fair compression comparison. The gte-Qwen2 results use independent retrievers and are included for completeness only.")
lines.append("")

# gte-Qwen2: independent retrievers (design flaw)
lines.append("### gte-Qwen2 (⚠️ Independent Retrievers — Design Flaw)")
lines.append("")
lines.append("> **Setup**: Each system uses its own retriever (CoreMem-V3-Fusion uses Riemannian, CoreMem-V3-Pure uses Pure Riemannian, etc.). This confounds retrieval quality with compression quality, making cross-compressor comparison unfair. Results shown for reference only.")
lines.append("")
rows = read_csv(os.path.join(RDIR, 'retrieval_aware_stress_gteqwen2.csv'))
if rows:
    headers = list(rows[0].keys())
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(row.get(h, '') for h in headers) + " |")
lines.append("")

# MiniLM V2: unified NaiveRAG
lines.append("### MiniLM V2 (✅ Unified NaiveRAG Retrieval)")
lines.append("")
lines.append("> **Setup**: All compressors share the same NaiveRAG retriever (cosine similarity, MiniLM embeddings). Only compression method differs. Fair comparison.")
lines.append("")
rows = read_csv(os.path.join(RDIR, 'retrieval_aware_stress_minilm.csv'))
if rows:
    headers = list(rows[0].keys())
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(row.get(h, '') for h in headers) + " |")
lines.append("")

# MiniLM V3: unified NaiveRAG
lines.append("### MiniLM V3 (✅ Unified NaiveRAG Retrieval)")
lines.append("")
lines.append("> **Setup**: Same unified NaiveRAG retriever as V2, but uses V3 compression with structural protection. Fair comparison.")
lines.append("")
rows = read_csv(os.path.join(RDIR, 'retrieval_aware_stress_minilm_v3.csv'))
if rows:
    headers = list(rows[0].keys())
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(row.get(h, '') for h in headers) + " |")
lines.append("")

# ---- Section 7: Ablation ----
lines.append("## 7. Ablation Studies")
lines.append("")

lines.append("### 7.1 Structural Protection Ablation (MiniLM, Temporal 96 QA)")
lines.append("")
lines.append("| Config | Budget | R-L | H@1 | H@5 | H@10 | P-Tok | C-Tok | Tot-Tok | Comp(ms) | API(ms) |")
lines.append("|--------|--------|-----|-----|-----|------|-------|-------|---------|----------|---------|")
rows = read_csv(os.path.join(RDIR, 'structural_ablation_stress_struct_abl_minilm_v2.csv'))
for row in rows:
    lines.append(f"| {row.get('Config','')} | {row.get('Token_Budget','')} | {row.get('ROUGE-L','')} | "
                f"{row.get('Hit@1','')} | {row.get('Hit@5','')} | {row.get('Hit@10','')} | "
                f"{row.get('Prompt_Tokens','')} | {row.get('Completion_Tokens','')} | {row.get('Total_Tokens','')} | "
                f"{row.get('Total_Compute_ms','')} | {row.get('Total_API_ms','')} |")
lines.append("")

lines.append("### 7.2 Compression Ablation (MiniLM, Temporal 96 QA)")
lines.append("")
lines.append("| Category | Compressor | Budget | R-L | H@1 | H@5 | H@10 | P-Tok | C-Tok | Tot-Tok | Comp(ms) | API(ms) |")
lines.append("|----------|------------|--------|-----|-----|-----|------|-------|-------|---------|----------|---------|")
rows = read_csv(os.path.join(RDIR, 'compression_ablation_supp_plus_supp_plus_final.csv'))
for row in rows:
    lines.append(f"| {row.get('Category','')} | {row.get('Compressor','')} | {row.get('Token_Budget','')} | "
                f"{row.get('ROUGE-L','')} | {row.get('Hit@1','')} | {row.get('Hit@5','')} | {row.get('Hit@10','')} | "
                f"{row.get('Prompt_Tokens','')} | {row.get('Completion_Tokens','')} | {row.get('Total_Tokens','')} | "
                f"{row.get('Total_Compute_ms','')} | {row.get('Total_API_ms','')} |")
lines.append("")

# ---- Section 8: Code Paths ----
lines.append("## 8. Code File Paths")
lines.append("")
lines.append("### 8.1 Experiment Runners")
lines.append("")
lines.append("| Script | Purpose | Batches |")
lines.append("|--------|---------|---------|")
lines.append("| `evaluator/run_locomo_eval.py` | LOCOMO E2E + Stress + Synergy | sigma_v1 |")
lines.append("| `evaluator/run_supplementary_experiments.py` | V3 supplementary | sigma_final_supp, supp_v3_stress_fix |")
lines.append("| `evaluator/run_supp_minilm_ablation.py` | MiniLM full ablation | supp_plus, comp_abl |")
lines.append("| `evaluator/run_stress_minilm.py` | MiniLM stress V2 | stress_minilm_v2 |")
lines.append("| `evaluator/run_stress_minilm_v2_fixed.py` | MiniLM stress V2 fixed | stress_minilm_v2_fixed |")
lines.append("| `evaluator/run_structural_ablation.py` | Structural ablation | struct_abl_minilm_v2 |")
lines.append("| `evaluator/run_longmemeval.py` | LongMemEval-M | lme_ms_v1 |")
lines.append("| `evaluator/run_longmemeval_s.py` | LongMemEval-S | lme_s_minilm_e2e_v1 |")
lines.append("")

lines.append("### 8.2 Core Algorithms (src/)")
lines.append("")
lines.append("| File | Purpose | Used By |")
lines.append("|------|---------|---------|")
lines.append("| `src/local_memory_engine/riemannian_retriever_v3.py` | Riemannian retrieval V3 (diagonal + Woodbury) | `adapters/core_mem.py` |")
lines.append("| `src/distillation_service/fd_distiller_api_v3.py` | FDTD V3 (Fisher-guided token distillation) | `adapters/core_mem.py` |")
lines.append("| `src/distillation_service/fd_distiller_api_v2.py` | FDTD V2 | `evaluator/run_supp_minilm_ablation.py` |")
lines.append("| `src/config.py` | Configuration | All |")
lines.append("")

lines.append("### 8.3 Verified Unused src/ Files")
lines.append("")
lines.append("`fisher_retriever.py`, `fisher_retriever_fast.py`, `gpu_fisher_retriever.py`, `optimized_fisher_retriever.py`, `optimized_retriever_v3.py`, `langevin_decay.py`, `sheaf_checker.py`, `sigma_storage.py`, `math_core/fisher.py`, `math_core/langevin.py`, `math_core/sheaf.py`, `evaluation/baseline_adapters.py`, `evaluation/experiment_a_baseline.py`, `evaluation/experiment_runner.py`, `cloud_agent/api_client.py`")
lines.append("")

# Write
with open('coremem_exp_detail_v3.md', 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines))

print(f"[6/6] Done! Generated coremem_exp_detail_v3.md ({len(lines)} lines)")
