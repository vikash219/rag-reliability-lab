# Public-data, local LLM pilot (2026-12-23)

**Experimental, not a production quality claim.** The measured result is from actual CPU inference, with no API calls or external side effects. Existing evaluations remain intact. The small quantized model is not approved for application decisions. A larger evaluation and stronger model are required before activation.

## Dataset and task

SQuAD 2.0 answerable questions and Wikipedia passages, transformed by Enterprise Knowledge Assistant; CC BY-SA 4.0. [Original dataset](https://rajpurkar.github.io/SQuAD-explorer/).

Six fixed held-out answerable questions from 240 existing cases; lexical BM25 over 1,204 paragraphs, one retrieved paragraph passed to the LLM. No claim that the previous BEIR retrieval benchmark is a generative result.

Source file Git blob hashes are enforced by `prepare_pilot.py`. Fixed case IDs are in `manifest.json`; input hashes are recorded in the report. Raw data is downloaded locally rather than redistributed here. Data licenses and original attribution still apply. The benchmark lexical ranker is copied from [RAG Reliability Lab at the audited commit](https://github.com/vikash219/rag-reliability-lab/tree/be0d6f352180278cfb08738db83c80087c04b6dc).

## Recorded results

| Metric | Result |
|---|---:|
| Inference cases | 6 |
| Exact match | 0.00% |
| Mean normalized token F1 | 12.13% |
| Literal source match | 33.33% |
| Gated exact match | 0.00% |
| Gold context present | 66.67% |
| Median per-case local inference | 3.145 s |

Model: [Qwen2.5-0.5B-Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF), official SHA-256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`; llama-cpp-python 0.3.38, CPU, two threads, 1024-token context, greedy temperature 0, seed 42. Classification constrained to one-letter grammar; generation max 24 tokens and a literal source gate. Latency varies with hardware. Exact match is case/punctuation normalized (not the official SQuAD scorer). A literal span must still be judged for correctness; source gating does not guarantee correct answers.

## Reproduce

From the repository root (Python 3.11+; C++ build tools may be needed):

```bash
cd benchmark_v2
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p inputs
curl -fL 'https://raw.githubusercontent.com/vikash219/enterprise-knowledge-assistant/54e2f98693fcff993bf4402b861c4d393ab4b26d/corpus.json' -o inputs/corpus.json
python prepare_pilot.py rag --source inputs/corpus.json --output inputs
curl -fL 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf' -o inputs/model.gguf
python run_pilot.py --model inputs/model.gguf --threads 2 --output-dir rerun rag
python verify_report.py rag-report.json rerun/rag-report.json
```

The verifier recomputes saved row-level aggregates without inference; it does not independently validate gold annotations or the aggregate-only full-data rule benchmark. Compare row IDs, input hashes, predictions, and aggregates, not wall-clock timings. The benchmark pilot itself ran locally; the portable download path has not been independently rerun on a fresh clone in this environment. No inference is added to the application, no external service is called, and no model weights are committed. Preserve existing rules and approval boundaries.

Next: evaluate a stronger model on a larger held-out set, include negative/adversarial examples and confidence intervals, establish task-specific acceptance criteria, and only then consider optional shadow-mode application integration.

## Second model and full-split preparation (2026-12-23)

The same 6 pilot inputs were independently run with the official Qwen2.5-1.5B-Instruct Q4_K_M weights (SHA256 `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`), llama-cpp-python 0.3.38, CPU, four threads, greedy decoding and the original prompt. Result: **exact match 50.00%, mean token F1 56.25%**. See [row-level results](rag-qwen15-report.json). Both models' aggregates were verified; the source reconstruction script was executed from staged raw, pinned source artifacts and reproduced every original prepared input exactly. [Reconstruction evidence](rag-reconstruction.json). This was not a fresh-clone dependency installation.

The full eligible dataset was also prepared (corpus-docs.json: 1204; qa.json: 240). Full-split LLM inference **has not yet been run**. Do not market pilot accuracy as a full-dataset result. The scalable runner supports bounded disjoint chunks and the combiner verifies matching models and expected unique case count.

To reproduce the second model pilot, follow earlier download/preparation instructions and substitute:
```bash
curl -fL 'https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf' -o inputs/model15.gguf
python run_extended.py --model inputs/model15.gguf --threads 4 --output-dir rerun15 rag
python verify_models.py rag-qwen15-report.json rerun15/rag-report.json
```

For a full benchmark, use the same source flags as the earlier prepare command but with `prepare_extended.py --full --output full_inputs`. Run `python run_extended.py --model inputs/model15.gguf --threads 4 --data-dir full_inputs --all-qa --offset 0 --limit 100 --output-dir chunk000 rag`, then repeat at offsets 100, 200, etc., each with a unique output directory. Set the final chunk limit to the remaining count. Combine the chunk files using `python combine_reports.py --expected N --output whole-report.json chunk*/rag-report.json`, where N is the eligible case count (not corpus-document count). Verify using `python verify_models.py whole-report.json`. A long CPU run can take hours. Full-split chunk execution has not been independently completed yet.

## Full indexed retrieval evaluation

240/240 answerable queries, exact indexed BM25, same scoring equation as the lexical reference. Hit@1 **75.83%**, hit@5 **91.67%** (all corpus). Ten small-corpus top-five parity checks and six recorded pilot top-one checks passed. [Full retrieval rows](rag-retrieval-full.json). This is retrieval only, not generation accuracy. Reproduce: `python full_retrieval.py rag --data-dir full_inputs --pilot-report rag-qwen15-report.json --output retrieval-full-rerun.json`.

A shared resumable generation runner is available: `shared_qa.py` takes both full retrieval reports and uses a Qwen2.5 1.5B local model. It reuses only identical question/source prompts across the two scopes and records inference provenance; no external tools or actions are executed. Full generation results pending.

### Shared full-generation CI

[One-shot shared QA workflow](https://github.com/vikash219/rag-reliability-lab/actions/workflows/full-shared-qa.yml) evaluates all 240 questions across both RAG and role-filtered Enterprise scopes in four disjoint 60-question shards, reusing inference exactly when question and source are identical. Standard public runners, no external app actions, no secrets, no artifact/cache storage. Output is emitted to jobs as verified compressed reports and metrics summaries. Full-generation accuracy is pending until all four shards complete and the paired reports are merged with `python combine_shared_qa.py --expected 240 --output combined reports/*-report.json`. The prepared retrieval reports and pinned model SHA are verified; context IDs and answers are hashed, not raw prompt texts.
