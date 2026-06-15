# CoreMem: Riemannian Retrieval and Fisher-Guided Distillation for Long-Term Memory in Dialogue Agents

This repository contains the implementation, experiments, and paper source for **CoreMem**, an edge-cloud hybrid memory architecture for dialogue agents grounded in information geometry.

## Overview

CoreMem addresses three critical limitations of existing memory systems under consumer-grade hardware constraints (e.g., 8 GB VRAM):

1. **Riemannian Retrieval** — Replaces isotropic cosine similarity with a locally adaptive Fisher-Rao metric via Mahalanobis distance, mitigating the hubness problem in high-dimensional embedding spaces. Features Woodbury acceleration for O(Ndr) query-time complexity.
2. **Fisher-Guided Discrete Token Distillation (FDTD)** — Derives per-token sensitivity scores from Fisher information traces, providing a principled compression-KL tradeoff with theoretical bounds. Includes hierarchical sentence-level distillation and structural syntax protection.
3. **Systematic Synergy Analysis** — First study of retrieval x compression interaction, revealing complementary strengths of Riemannian and cosine metrics.

## Key Results

- **LOCOMO** (1,542 QA): CoreMem-Fusion achieves state-of-the-art accuracy, with largest gains on Open-domain (+4.51 pp) and Temporal (+4.17 pp) reasoning.
- **LongMemEval-S** (266 QA): Highest temporal-reasoning accuracy among all baselines.
- **VRAM Budget**: Peak memory under 4 GB, fitting consumer-grade laptops.

## Repository Structure

```
github-project/
├── code/               # Core implementation with English comments
│   ├── adapters/       # Memory system adapters (CoreMem, baselines)
│   ├── src/            # Core algorithms
│   │   ├── local_memory_engine/     # Riemannian retriever V3
│   │   └── distillation_service/    # FDTD compressor V2/V3
│   └── evaluator/      # Experiment runners and result generators
├── results/            # Key experimental results (CSV, MD)
│   ├── coremem_exp_detail_v3.md     # Comprehensive result summary
│   ├── case_study_compression_stress.md
│   ├── case_study_e2e_retrieval.md
│   └── *.csv                         # Benchmark and ablation tables
├── docs/               # Documentation and experiment registry
├── paper/              # EMNLP LaTeX source
│   ├── acl_latex.tex   # Main paper
│   ├── custom.bib      # Bibliography
│   ├── acl.sty         # ACL style file
│   ├── acl_natbib.bst  # BibTeX style
│   ├── appendix.tex    # Appendix content
│   └── fig*.pdf        # Figures
└── Readme.md           # This file
```

## Installation

We recommend using a Conda environment named `sigma-memory`:

```bash
conda create -n sigma-memory python=3.11
conda activate sigma-memory

# Core dependencies
pip install torch transformers sentence-transformers numpy

# Evaluation dependencies
pip install datasets rouge-score openai

# Optional: for local distillation microservice
pip install fastapi uvicorn
```

## Quick Start

### 1. Configure Models

Download the required models locally and update `src/config.py`:

- **Embedding**: `gte-Qwen2-1.5B` (1536-dim) or `all-MiniLM-L6-v2` (384-dim)
- **Distiller**: `Qwen3-0.6B`, `Llama-3.2-1B`, or `SmolLM2-360M`

### 2. Run End-to-End Evaluation on LOCOMO

```bash
conda activate sigma-memory
python code/evaluator/run_locomo_eval.py
```

This evaluates CoreMem-Fusion against all baselines (NaiveRAG, Mem0, MemoryBank, MemoryOS) on the LOCOMO benchmark.

### 3. Run Compression Stress Test

```bash
python code/evaluator/run_stress_minilm_v2_fixed.py
```

Evaluates compression quality at token budgets of 250, 500, and 1000.

### 4. Run Structural Ablation

```bash
python code/evaluator/run_structural_ablation.py
```

Ablation study for FDTD structural protection mechanisms.

### 5. Generate Result Summaries

```bash
python code/evaluator/generate_v3.py
```

Generates `coremem_exp_detail_v3.md` with comprehensive tables.

## Core Algorithms

### Riemannian Retriever V3

**File**: `code/src/local_memory_engine/riemannian_retriever_v3.py`

Key features:
- **Adaptive epsilon**: Automatically estimates ridge smoothing from empirical variance.
- **Query centering**: Eliminates global offset bias by centering queries and memories.
- **Dynamic rank selection**: Truncates SVD rank based on cumulative variance threshold (default 95%).
- **Hybrid metric**: Convex combination of cosine and Riemannian similarities (alpha=0.5).
- **Woodbury acceleration**: Precomputes inverse covariance via low-rank SVD correction, reducing per-query cost to O(Ndr).

### FDTD Compressor V3

**File**: `code/src/distillation_service/fd_distiller_api_v3.py`

Key features:
- **Fisher sensitivity**: Per-token importance from diagonal Fisher Information Matrix traces.
- **Hierarchical sentence-level distillation**: Sentence-level selection with intra-sentence pruning.
- **Structural protection masks**:
  - Inference keyword boost (1.2x): Preserves logical connectors (but, because, although).
  - Punctuation preservation (1.3-1.5x): Protects syntax boundaries.
  - Content-word boost (1.3-1.4x): Retains proper nouns and digits.
  - Turn-level decay (1.0 -> 0.6): Linear relevance decay by dialogue turn depth.
  - Local gap filling: Auto-recovers tokens within gaps <= 3.

## Datasets

- **LOCOMO** (Xu et al., 2024): 10 conversations, 1,542 QA pairs across Single-hop, Multi-hop, Temporal, Open-domain, and Adversarial categories.
- **LongMemEval-S** (Wu et al., 2025): 266 QA pairs testing aggregation across distant sessions.

## Citation

If you use this code or results in your research, please cite:

```bibtex
@inproceedings{coremem2025,
  title = {CoreMem: Riemannian Retrieval and Fisher-Guided Distillation for Long-Term Memory in Dialogue Agents},
  year = {2025},
  note = {Under review at EMNLP}
}
```

## License

This project is released for research purposes. Please refer to individual baseline licenses in `code/baselines/`.
