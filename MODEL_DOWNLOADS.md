# Reproducing neural retrieval and answer benchmarks

The optional neural experiment uses CPU ONNX quantized MiniLM models.
Model weights and datasets are downloaded separately; they are not included
in the repository. Use an x86-64 CPU with AVX2 for the supplied model variants.

```sh
python -m pip install -r requirements-neural.txt
mkdir -p models/embedding models/reranker
E=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
R=https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/resolve/233902d25c440f23af6f7d6e94d2946bac0bee0a
curl -fL "$E/tokenizer.json" -o models/embedding/tokenizer.json
curl -fL "$E/onnx/model_quint8_avx2.onnx" -o models/embedding/model.onnx
curl -fL "$R/tokenizer.json" -o models/reranker/tokenizer.json
curl -fL "$R/onnx/model_quint8_avx2.onnx" -o models/reranker/model.onnx
curl -fL https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip -o scifact.zip
python neural_benchmark.py scifact.zip --embedding models/embedding --reranker models/reranker --threads 1 --max-tokens 128
curl -fL https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json -o squad-dev-v2.json
python squad_benchmark.py squad-dev-v2.json
```

The neural experiment compares BM25, dense embeddings, reciprocal rank fusion
and cross-encoder reranking. It uses title + abstract, 128 tokens by default,
CPU quantization, 100 candidates, reranking of the first 20. Model hashes and
dataset hash are recorded in the report. No training or fine-tuning is performed.
Use the official train split or a separate development set to tune parameters,
not the test split.

SQuAD is a separate oracle-passage benchmark (not end-to-end retrieval), using a
fixed balanced sample of 150 answerable and 150 unanswerable questions selected
by sorted hash of question ID. Scores are short-span exact match and token F1;
the baseline returns sentences, which can lower span scores. The report also
shows abstention behavior and source-quote presence. Quote presence is not
a semantic faithfulness or factual accuracy score.

Sources:
- [BEIR SciFact](https://huggingface.co/datasets/BeIR/scifact)
- [SciFact original project](https://github.com/allenai/scifact)
- [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/)
- [Embedding model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [Reranker](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)

Published full run: 5,183 documents and 300 test queries, 128 tokens, 1 ONNX intra-op thread. See [neural_report.json](neural_report.json). Lexical and SQuAD reports were also reproduced exactly.
