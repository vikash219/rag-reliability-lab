"""CPU ONNX dense retrieval and cross-encoder reranking on BEIR SciFact."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter
from statistics import mean
from time import perf_counter
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from benchmark_scifact import Index, fuse, diagnose, load_archive, SHA256, SOURCE
from raglab.metrics import evaluate

EMBEDDING = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
EMBEDDING_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
RERANKER_REV = "233902d25c440f23af6f7d6e94d2946bac0bee0a"

class Model:
    def __init__(self, directory, length=128, threads=4):
        directory = Path(directory)
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=length)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(directory / "model.onnx"), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.input_names = {x.name for x in self.session.get_inputs()}
        self.hashes = {n: hashlib.sha256((directory/n).read_bytes()).hexdigest()
                       for n in ("model.onnx", "tokenizer.json")}
    def batches(self, items, batch_size=24):
        for start in range(0, len(items), batch_size):
            encodings = self.tokenizer.encode_batch(items[start:start+batch_size])
            mask = np.array([x.attention_mask for x in encodings], dtype=np.int64)
            feed = {"input_ids": np.array([x.ids for x in encodings], dtype=np.int64),
                    "attention_mask": mask,
                    "token_type_ids": np.array([x.type_ids for x in encodings], dtype=np.int64)}
            output = self.session.run(None, {key: val for key, val in feed.items()
                                             if key in self.input_names})[0]
            yield output, mask
    def embed(self, items, batch_size=24):
        vectors = []
        for output, mask in self.batches(items, batch_size):
            if output.ndim != 3:
                raise ValueError("expected token hidden states")
            pooled = (output * mask[:,:,None]).sum(1) / mask.sum(1)[:,None].clip(1)
            vectors.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True).clip(1e-12))
        return np.concatenate(vectors).astype(np.float32)
    def score(self, query, documents):
        result = []
        for output, _ in self.batches([(query, doc) for doc in documents]):
            result.extend(output.reshape(-1).tolist())
        return result

def top_ids(ids, scores, limit):
    return sorted(ids, key=lambda d: (-float(scores[d]), d))[:limit]

def run(archive, embedding_dir, reranker_dir, k=10, depth=100, rerank_depth=20,
        length=128, threads=4, query_limit=None):
    if not 1 <= k <= rerank_depth <= depth or length < 8:
        raise ValueError("require k <= rerank depth <= candidate depth and length >= 8")
    docs, queries, relevant = load_archive(archive)
    if query_limit is not None:
        if query_limit < 1:
            raise ValueError("query limit must be positive")
        queries = dict(list(queries.items())[:query_limit])
    ids = sorted(docs)
    index = Index(docs)
    embedding = Model(embedding_dir, length, threads)
    reranker = Model(reranker_dir, length, threads)
    t = perf_counter()
    corpus = embedding.embed([docs[d] for d in ids])
    index_seconds = perf_counter()-t
    print(f"Encoded {len(ids)} documents in {index_seconds:.1f}s", flush=True)
    names = ("bm25","dense","semantic_rrf","cross_encoder")
    sums = {name: [] for name in names}
    diag = {name: Counter() for name in names}
    pair = {name: Counter() for name in names}
    timing = {name: [] for name in names}
    rows = []
    for i, (qid, query) in enumerate(queries.items()):
        t = perf_counter()
        bm = index.rank(query, "bm25", depth)
        bms = perf_counter()-t
        t = perf_counter()
        vector = embedding.embed([query])[0]
        scores = corpus @ vector
        dense = [ids[j] for j in np.argsort(-scores, kind="stable")[:depth]]
        dens = perf_counter()-t
        t = perf_counter()
        hybrid = fuse([bm,dense], depth)
        hybs = perf_counter()-t + bms + dens
        t = perf_counter()
        candidates = hybrid[:rerank_depth]
        logits = dict(zip(candidates, reranker.score(query, [docs[d] for d in candidates])))
        reranked = top_ids(candidates, logits, rerank_depth) + hybrid[rerank_depth:]
        rers = perf_counter()-t + hybs
        rankings = dict(zip(names,(bm,dense,hybrid,reranked)))
        base = evaluate(bm,relevant[qid],k)
        row={"query_id":qid, "labelled_doc_ids":sorted(relevant[qid]), "methods":{}}
        for name, elapsed in zip(names,(bms,dens,hybs,rers)):
            ranked=rankings[name]
            result=evaluate(ranked,relevant[qid],k)
            failure=diagnose(ranked,relevant[qid],k)
            change=result["ndcg"]-base["ndcg"]
            sums[name].append(result); diag[name][failure]+=1
            pair[name]["improved" if change>1e-12 else "regressed" if change<-1e-12 else "unchanged"]+=1
            timing[name].append(elapsed*1000)
            row["methods"][name]={"retrieved":ranked[:k],"diagnosis":failure,"metrics":result}
        rows.append(row)
        if (i+1)%25==0: print(f"Completed {i+1}/{len(queries)} queries",flush=True)
    methods={name:{"macro":{metric:round(mean(row[metric] for row in sums[name]),6)
                           for metric in ("precision","recall","mrr","ndcg")},
                   "diagnoses":dict(diag[name]),"paired_ndcg_vs_bm25":dict(pair[name]),
                   "mean_query_ms":round(mean(timing[name]),3)} for name in names}
    return {"source":SOURCE,"archive_sha256":SHA256,"split":"test","corpus_size":len(docs),
            "query_count":len(queries),"k":k,"candidate_depth":depth,"rerank_depth":rerank_depth,
            "max_tokens":length,"embedding_model":EMBEDDING,"embedding_revision":EMBEDDING_REV,
            "reranker_model":RERANKER,"reranker_revision":RERANKER_REV,
            "model_sha256":{"embedding":embedding.hashes,"reranker":reranker.hashes},
            "index_seconds":round(index_seconds,3),"methods":methods,"queries":rows,
            "notes":["Quantized CPU ONNX models; text truncated to max_tokens.",
                     "Cross encoder reranks only the first rerank_depth hybrid candidates.",
                     "Timing measured locally, excludes indexing; not production latency.",
                     "Public retrieval judgments only; no answer correctness claims."]}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path); p.add_argument("--embedding",type=Path,required=True)
    p.add_argument("--reranker",type=Path,required=True); p.add_argument("--output",type=Path,default=Path("neural_report.json"))
    p.add_argument("--query-limit",type=int); p.add_argument("--max-tokens",type=int,default=128)
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    result=run(a.archive,a.embedding,a.reranker,length=a.max_tokens,threads=a.threads,query_limit=a.query_limit)
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="queries"},indent=2))
