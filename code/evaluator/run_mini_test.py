"""Minimal test: run only 1 QA with NaiveRAG"""
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluator.run_locomo_eval import load_locomo_data, build_system, evaluate_answer

memories, qa_pairs = load_locomo_data(max_qa=1)
print(f"Loaded {len(memories)} memories, {len(qa_pairs)} QA")

system = build_system("NaiveRAG")
for m in memories:
    system.add_memory(m)

qa = qa_pairs[0]
q, gt = qa["question"], qa["answer"]
ev_ids = set(qa.get("evidence", []))

print(f"\nQ: {q}")
print(f"GT: {gt}")
print(f"Evidence: {ev_ids}")

retrieved = system.retrieve(q, top_k=5)
retrieved_text = "\n".join([r.get("text", "") for r in retrieved])
retrieved_ids = [r.get("id", "") for r in retrieved[:1]]
hit = any(rid in ev_ids for rid in retrieved_ids)

print(f"\nRetrieved IDs: {[r.get('id') for r in retrieved]}")
print(f"Hit@1: {hit}")

compressed = system.compress(retrieved_text, token_budget=200)
print(f"Compressed length: {len(compressed)} chars")

result = evaluate_answer(q, gt, compressed)
print(f"Generated: {result['answer']}")
print(f"ROUGE-L: {result['rouge_l']:.4f}")
