# RAG Reliability Lab

An independent starter for diagnosing retrieval quality before introducing LLM generation.

## Problem

A RAG pipeline can produce incorrect answers when retrieval fails to find the evidence required by a user question. This lab starts with a repeatable comparison of lexical retrieval methods and labelled relevance.

## Quick start

Python 3.10+; no third-party runtime requirements.

```bash
python -m unittest discover -s tests -v
python -m raglab examples/synthetic.json --k 3 --output report.json
```

## What is implemented

- Token-overlap and BM25 lexical retrieval.
- Precision@k, recall@k, reciprocal rank and nDCG@k.
- Per-query retrieval results and macro averages in JSON.
- Deterministic sample corpus, unit tests and GitHub Actions CI configuration.

The sample report is a smoke test on fictional documents, not an empirical claim about enterprise performance.

## Architecture

```mermaid
flowchart LR
  D[Documents] --> R[Retrieval baselines]
  Q[Queries] --> R
  R --> E[Metric evaluation]
  L[Relevance labels] --> E
  E --> J[Per-query and aggregate JSON]
```

## Roadmap

1. Public benchmark dataset and error analysis.
2. Embedding and hybrid-search adapters, reranking.
3. Chunking comparisons.
4. Grounded generated answers and citation scoring.
5. Cost, latency and regression reports.

See [limitations](docs/limitations.md) for scope. Contributions are welcome; see CONTRIBUTING.md. Licensed under the MIT License (see LICENSE).
