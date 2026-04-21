from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from toy_mmrag.data.synthetic import build_synthetic_dataset
from toy_mmrag.pipeline.assemble import (
    run_docs_only,
    run_full_method,
    run_no_compression,
    summarize_outputs,
)


def main() -> None:
    examples = build_synthetic_dataset(num_examples=36, seed=7)
    total_budget = 80

    no_comp = [run_no_compression(ex) for ex in examples]
    docs_only = [run_docs_only(ex, total_budget=total_budget) for ex in examples]
    full = [run_full_method(ex, total_budget=total_budget) for ex in examples]

    summaries = [
        summarize_outputs("No Compression", examples, no_comp),
        summarize_outputs("Docs Only Compression", examples, docs_only),
        summarize_outputs("Full Method", examples, full),
    ]

    print("=== Toy Multimodal RAG Compression Experiment ===")
    for summary in summaries:
        print(f"\n[{summary['method']}]")
        print(f"toy_accuracy: {summary['toy_accuracy']:.3f}")
        print(f"avg_cost:     {summary['avg_cost']:.2f}")
        print(f"avg_docs:     {summary['avg_docs']:.2f}")
        print(f"avg_images:   {summary['avg_images']:.2f}")

    type_counter = Counter(out.predicted_type for out in full)
    print("\nPredicted query types in Full Method:")
    for k, v in sorted(type_counter.items()):
        print(f"- {k}: {v}")

    print("\nExample prompt from Full Method:\n")
    print(full[0].prompt)


if __name__ == "__main__":
    main()
