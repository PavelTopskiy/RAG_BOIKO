# src/backend/app/eval_pipeline.py
import os
import yaml
import argparse
import numpy as np
from utils import retrieve_ids_qdrant

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
yaml_path = os.path.join(BASE_DIR, "eval_dataset.yaml")

with open(yaml_path, encoding="utf-8") as f:
    eval_samples = yaml.safe_load(f)

print(f"Loaded {len(eval_samples)} evaluation samples.")

def precision_at_k(retrieved_ids, relevant_ids, k):
    if k <= 0:
        return 0.0
    rel = set(relevant_ids)
    return sum(1 for rid in retrieved_ids[:k] if rid in rel) / k

def recall_at_k(retrieved_ids, relevant_ids, k):
    if not relevant_ids:
        return 0.0
    rel = set(relevant_ids)
    return sum(1 for rid in retrieved_ids[:k] if rid in rel) / len(rel)

def run_eval(metric: str, k: int):
    scores = []
    skipped = 0

    for i, sample in enumerate(eval_samples, 1):
        query = sample["query"]
        # Приводим expected к строковым ID и отбрасываем всё, что не похоже на ID (защита от "Boston"/"studio")
        expected_raw = sample.get("expected", []) or []
        relevant_ids = [str(x) for x in expected_raw if isinstance(x, (str, int))]



        if not relevant_ids:
            skipped += 1
            print(f"\n#{i} Query: {query}\nSkipped (no valid ID ground truth in `expected`).")
            continue

        hits = retrieve_ids_qdrant(query, k=max(k, 10))
        retrieved_ids = [hid for (hid, _score) in hits]

        print(f"\n#{i} Query: {query}")
        print(f"Relevant IDs: {relevant_ids}")
        print(f"Top-{k} retrieved (id, score):")
        for hid, sc in hits[:k]:
            print(f"  - {hid}  (score={sc:.4f})")

        if metric == "precision":
            s = precision_at_k(retrieved_ids, relevant_ids, k)
            print(f"Precision@{k}: {s:.4f}")
        else:
            s = recall_at_k(retrieved_ids, relevant_ids, k)
            print(f"Recall@{k}: {s:.4f}")

        scores.append(s)

    if scores:
        avg = float(np.mean(scores))
        print(f"\nAverage {metric.capitalize()}@{k}: {avg:.4f}")
    else:
        print("\nNo valid samples to evaluate (all skipped).")

    if skipped:
        print(f"\nNote: skipped {skipped} sample(s) without ID ground truth.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metric", choices=["precision", "recall"], required=True)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    run_eval(metric=args.metric, k=args.k)
