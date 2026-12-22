# SciFact retrieval audit — 2026-12-22

Independent benchmark on the official BEIR SciFact test split (5,183
scientific abstracts, 300 labelled test queries). No employer or client data
was used. The archive is downloaded separately rather than redistributed.

## Reproduce

```bash
curl -fL -o scifact.zip https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
python benchmark_scifact.py scifact.zip --k 10 --depth 100 --output scifact_report.json
python -m unittest discover -s tests -v
python -m unittest test_scifact -v
```

The script verifies the archive SHA-256. The methods are token overlap,
BM25, TF-IDF cosine ranking (query normalization is constant for a query),
and reciprocal rank fusion of BM25 and TF-IDF (both lexical rankers).
Parameters are fixed; the training labels were not used.

| Method | Recall@10 | nDCG@10 | MRR@10 | Precision@10 |
|---|---:|---:|---:|---:|
| Overlap | .596944 | .483091 | .457013 | .065000 |
| BM25 | .787611 | .660464 | .626970 | .087000 |
| TF-IDF | .780167 | .631774 | .591697 | .086333 |
| Lexical RRF | .798500 | .660070 | .622603 | .088667 |

Against BM25, fusion improved nDCG on 30 queries, regressed on 29 and
was unchanged on 241. 31 fusion queries had no labelled evidence in the
100-result candidate pool and 23 had evidence below the top-10 cutoff.
These categories are observations, not proven root causes. The full
report includes per-query retrieval IDs, relevance IDs and metrics.

## Limits

Relevance is binary; an unlabelled document is not necessarily irrelevant.
No generative answer, hallucination or security claim is established here.
Timing is machine-dependent and excludes indexing and loading. This is not a
production dataset or evidence of clinical accuracy. No statistical
significance claim is made. The test set should not be used for tuning:
use train labels or a separate dev set for future parameter selection.

## Sources

- BEIR: https://github.com/beir-cellar/beir
- SciFact: https://github.com/allenai/scifact
- Dataset card: https://huggingface.co/datasets/BeIR/scifact
