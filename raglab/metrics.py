"""Binary relevance metrics for a single query."""
from math import log2

def evaluate(ranked, relevant, k):
    if k < 1:
        raise ValueError("k must be positive")
    relevant = set(relevant)
    if not relevant:
        raise ValueError("each question must have at least one labelled relevant document")
    if len(set(ranked)) != len(ranked):
        raise ValueError("ranked results must be unique")
    hits = [int(doc_id in relevant) for doc_id in ranked[:k]]
    dcg = sum(hit / log2(i + 2) for i, hit in enumerate(hits))
    ideal = sum(1 / log2(i + 2) for i in range(min(k, len(relevant))))
    return {
        "precision": sum(hits) / k,
        "recall": sum(hits) / len(relevant),
        "mrr": next((1 / (i + 1) for i, h in enumerate(hits) if h), 0.0),
        "ndcg": dcg / ideal,
    }
