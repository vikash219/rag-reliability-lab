# RAG Reliability Lab

[![Tests](https://github.com/vikash219/rag-reliability-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/vikash219/rag-reliability-lab/actions/workflows/ci.yml) · [Live dashboard](https://vikash219.github.io/rag-reliability-lab/)

Open-source toolkit for measuring and debugging retrieval and grounded-answer reliability. Built for independent engineering experiments using public benchmarks and synthetic examples, not confidential customer data.

## Run the dashboard

Python 3.10+; no third-party runtime dependencies for the dashboard, lexical retrieval, offline answer extraction or tests.

```bash
python server.py
# open http://127.0.0.1:8000
python run_tests.py
```

Compare retrieval experiments, filter failure categories, inspect ranked versus labelled document IDs, review the answer audit, and try the local document playground. Try the [public browser demo](https://vikash219.github.io/rag-reliability-lab/). The static dashboard runs lexical retrieval and extractive quote checks locally in your browser without sending documents to a server. Optional LLM mode requires the local Python API.

## Reproducible evidence

| Experiment | Data | Scope |
|---|---|---|
| [Lexical retrieval](SCIFACT_BENCHMARK.md) | BEIR SciFact: 5,183 documents, 300 test queries | BM25, overlap, TF-IDF, lexical RRF |
| [Neural retrieval](MODEL_DOWNLOADS.md) | BEIR SciFact | MiniLM ONNX embedding, semantic RRF, cross-encoder reranking |
| [Answer audit](MODEL_DOWNLOADS.md) | SQuAD 2.0 dev, deterministic balanced 300-question sample | Oracle passage, extractive baseline, EM/F1 and abstention |

Previous lexical run: BM25 recall@10 **78.76%**, nDCG@10 **66.05%**;
lexical RRF recall@10 **79.85%**, nDCG@10 **66.01%**. Fusion improved
recall but not ranking quality. SQuAD baseline token F1 **38.22%**,
abstention on unanswerable questions **65.33%**, response on answerable
questions **48%**. Every returned extractive quote occurred in its supplied
passage, but that does not establish answer correctness.

## Architecture

```text
Public labelled datasets --> rankers --> metrics + per-query audit --> JSON
                                  |                                    |
                                  +--> optional neural reranking       v
Local documents --> retrieval --> extractive / optional LLM --> quote gate
                                                                       |
                                                                  Dashboard
```

## Optional LLM mode

Set trusted provider configuration in your shell (never commit API keys):

```bash
export RAGLAB_LLM_ENDPOINT="http://localhost:1234/v1/chat/completions"
export RAGLAB_LLM_MODEL="your-local-model"
# For a remote HTTPS provider, set RAGLAB_LLM_API_KEY securely if required.
python server.py
```

Choose the configured LLM answer mode explicitly in the playground. Retrieved
documents and the question are sent to that configured provider. The optional
adapter expects an OpenAI-compatible chat-completions API returning JSON;
malformed responses and missing/invented citation quotes are rejected. The
adapter has mocked transport tests, not a live paid-provider benchmark.
The default offline mode requires no provider, account or key.

## Container

```bash
docker build -t rag-reliability-lab .
docker run --rm -p 127.0.0.1:8000:8000 rag-reliability-lab
```

Container instructions are supplied for local use; the image has not been
built in the development environment (Docker is unavailable). The built-in HTTP
server is a development/demo server, not an authenticated production service.

## Reproduce the experiments

See [lexical benchmark](SCIFACT_BENCHMARK.md) and [model downloads and SQuAD](MODEL_DOWNLOADS.md).
Use only the train split or a separate dev set for tuning. No model weights
or source dataset archives are redistributed. [Demo walkthrough](DEMO.md).

## Limitations

- Retrieval relevance labels are incomplete; failure categories are not proven root causes.
- The answer audit uses gold passages, not end-to-end RAG. Lexical abstention is a weak heuristic.
- Quote validation tests source presence only; it cannot certify faithfulness, entailment or absence of hallucinations.
- Provider integration is optional and unbenchmarked against a live external model.
- No enterprise deployment, production SLA, sensitive-data or clinical accuracy claims.
- English data, fixed chunk/passage settings, CPU quantized neural models.

MIT license. See [contributing guidelines](CONTRIBUTING.md).
