"""
Regenerate memory_pool_with_embeddings.json
=============================================

Correct loading method for sentence-transformers (gte-Qwen2-1.5B)
(Follow modules.json: Transformer -> Pooling(lasttoken) -> Normalize)
Overwrite old file to ensure precomputed embeddings exactly match runtime SharedEmbedding.
"""

import os
import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_PATH = str(PROJECT_ROOT / "models" / "gte-qwen2")
LOCOMO_PATH = PROJECT_ROOT / "datasets" / "locomo" / "locomo-main" / "data" / "locomo10.json"
OUTPUT_PATH = PROJECT_ROOT / "experiments" / "retrieval_comparison" / "data" / "memory_pool_with_embeddings.json"

# Force environment variables to avoid downloading to C drive
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(PROJECT_ROOT / ".cache" / "sentence_transformers"))

# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------
print("[Load] Loading SentenceTransformer...")
device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
model = SentenceTransformer(MODEL_PATH, device=device, local_files_only=True)
print(f"[Load] Model loaded on {model.device}, dim={model.get_sentence_embedding_dimension()}")

# ---------------------------------------------------------------------------
# Read LOCOMO data
# ---------------------------------------------------------------------------
print(f"[Load] Reading {LOCOMO_PATH}...")
data = json.load(open(LOCOMO_PATH, encoding="utf-8"))

memories = []
for conv in data:
    conv_id = conv.get("sample_id", "")
    session = conv.get("conversation", {})
    for key in session:
        if key.startswith("session_") and not key.endswith("_date_time"):
            turns = session.get(key, [])
            if not isinstance(turns, list):
                continue
            date_time = session.get(f"{key}_date_time", "")
            for turn in turns:
                speaker = turn.get("speaker", "")
                text = turn.get("text", "")
                memories.append({
                    "id": turn.get("dia_id", ""),
                    "text": f"{speaker}: {text}",
                    "speaker": speaker,
                    "session_id": key,
                    "conversation_id": conv_id,
                    "time": date_time,
                })

print(f"[Encode] Total memories to encode: {len(memories)}")

# ---------------------------------------------------------------------------
# Batch encoding
# ---------------------------------------------------------------------------
texts = [m["text"] for m in memories]
embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True,
)
print(f"[Encode] Embeddings shape: {embeddings.shape}")

# ---------------------------------------------------------------------------
# Assemble output
# ---------------------------------------------------------------------------
output = []
for mem, emb in zip(memories, embeddings):
    output.append({
        "id": mem["id"],
        "text": mem["text"],
        "speaker": mem["speaker"],
        "session_id": mem["session_id"],
        "conversation_id": mem["conversation_id"],
        "embedding_gte": emb.tolist(),
    })

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

print(f"[Save] Saved to {OUTPUT_PATH} ({len(output)} memories)")

# ---------------------------------------------------------------------------
# Consistency spot check
# ---------------------------------------------------------------------------
sample_idx = 0
sample_text = output[sample_idx]["text"]
sample_emb = np.array(output[sample_idx]["embedding_gte"], dtype=np.float32)
re_enc = model.encode(sample_text, normalize_embeddings=True)
re_enc = np.array(re_enc, dtype=np.float32)
diff = np.linalg.norm(sample_emb - re_enc)
cos = np.dot(sample_emb, re_enc)
print(f"[Verify] Sample re-encode diff={diff:.6f}, cos_sim={cos:.6f}")
