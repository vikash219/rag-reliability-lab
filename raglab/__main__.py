"""Run a labelled retrieval comparison."""
import argparse
import json
from pathlib import Path
from statistics import mean
from .metrics import evaluate
from .retrieval import rank

def benchmark(dataset, k):
    docs, questions = dataset["documents"], dataset["questions"]
    if not docs or not questions:
        raise ValueError("documents and questions must not be empty")
    ids = {d["id"] for d in docs}
    if len({q["id"] for q in questions}) != len(questions):
        raise ValueError("question IDs must be unique")
    if any(not set(q["relevant"]) <= ids for q in questions):
        raise ValueError("relevance labels must refer to existing documents")
    results = {}
    for method in ["overlap", "bm25"]:
        rows = []
        for q in questions:
            ranked = rank(q["query"], docs, method, k)
            rows.append({"id": q["id"], "retrieved": ranked,
                         **evaluate(ranked, q["relevant"], k)})
        results[method] = {
            "macro": {m: round(mean(r[m] for r in rows), 6)
                      for m in ("precision", "recall", "mrr", "ndcg")},
            "queries": rows,
        }
    return {"k": k, "query_count": len(questions), "methods": results}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(benchmark(json.loads(args.dataset.read_text()), args.k), indent=2) + "\n"
    if args.output:
        args.output.write_text(result)
    else:
        print(result, end="")

if __name__ == "__main__":
    main()
