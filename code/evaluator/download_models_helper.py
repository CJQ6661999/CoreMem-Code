"""
Model Download Helper Script
============================

Check and download required models into the ./models/ directory.
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def check_and_download():
    models_dir = PROJECT_ROOT / "models"

    # 1. MiniLM-L6-v2 (public model, auto-download)
    minilm_dir = models_dir / "all-MiniLM-L6-v2"
    if minilm_dir.exists() and any(minilm_dir.iterdir()):
        print(f"[OK] MiniLM-L6-v2 found at: {minilm_dir}")
    else:
        print("[MISSING] MiniLM-L6-v2 not found. Downloading...")
        from huggingface_hub import snapshot_download
        os.makedirs(minilm_dir, exist_ok=True)
        snapshot_download(
            repo_id="sentence-transformers/all-MiniLM-L6-v2",
            local_dir=str(minilm_dir),
        )
        print(f"[DONE] MiniLM-L6-v2 downloaded to: {minilm_dir}")

    # 2. Llama-3.2-1B (Gated model, manual download required)
    llama_dir = models_dir / "Llama-3.2-1B"
    if llama_dir.exists() and any(llama_dir.iterdir()):
        print(f"[OK] Llama-3.2-1B found at: {llama_dir}")
    else:
        print("[MISSING] Llama-3.2-1B not found.")
        print("""
[Llama-3.2-1B requires manual download]

Because meta-llama/Llama-3.2-1B is a gated model, you need to:
1. Apply for access at https://huggingface.co/meta-llama/Llama-3.2-1B
2. Obtain a HuggingFace Token (https://huggingface.co/settings/tokens)
3. Run the following commands to download:

    cd <PROJECT_ROOT>
    huggingface-cli login
    # Enter your HF Token
    huggingface-cli download meta-llama/Llama-3.2-1B --local-dir ./models/Llama-3.2-1B

Or use Python:

    from huggingface_hub import snapshot_download
    snapshot_download(
        repo_id="meta-llama/Llama-3.2-1B",
        local_dir="./models/Llama-3.2-1B",
        token="YOUR_HF_TOKEN"
    )
""")

    # 3. Other existing models
    for name in ["gte-qwen2", "qwen3", "llmlingua-2-xlm-roberta-large-meetingbank"]:
        p = models_dir / name
        if p.exists() and any(p.iterdir()):
            print(f"[OK] {name} found")
        else:
            print(f"[WARN] {name} not found at {p}")


if __name__ == "__main__":
    check_and_download()
