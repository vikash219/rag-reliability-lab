"""Reproducible public-data retrieval audit (no model keys or dependencies).

Download the official BEIR SciFact archive and pass its path to this script.
Only the official test qrels are scored; train qrels are not used.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter
from zipfile import ZipFile
from raglab.metrics import evaluate
from raglab.retrieval import tokens

SOURCE = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
SHA256 = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"
METHODS = ("overlap", "bm25", "tfidf", "hybrid_rrf")

def load_archive(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError("SciFact archive SHA-256 differs from the audited source")
    with ZipFile(path) as z:
        def rows(name):
            return [json.loads(line) for line in z.read("scifact/" + name).splitlines()]
        docs = {d["_id"]: (d.get("title", "") + " " + d["text"])
                for d in rows("corpus.jsonl")}
        queries = {q["_id"]: q["text"] for q in rows("queries.jsonl")}
        relevant = defaultdict(set)
        with io.TextIOWrapper(z.open("scifact/qrels/test.tsv"), encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if int(row["score"]) > 0:
                    relevant[row["query-id"]].add(row["corpus-id"])
    if not relevant or any(q not in queries or not ids <= docs.keys()
                           for q, ids in relevant.items()):
        raise ValueError("Invalid relevance judgments")
    return docs, {q: queries[q] for q in sorted(relevant)}, relevant

class Index:
    def __init__(self, docs):
        self.n = len(docs)
        if self.n == 0:
            raise ValueError("empty corpus")
        self.postings = defaultdict(dict)
        self.lengths = {}
        self.norms = defaultdict(float)
        for doc, content in docs.items():
            counts = Counter(tokens(content))
            self.lengths[doc] = sum(counts.values())
            for term, count in counts.items():
                self.postings[term][doc] = count
        self.avglen = max(mean(self.lengths.values()), 1)
        for term, posting in self.postings.items():
            idf = self.idf(term)
            for doc, tf in posting.items():
                self.norms[doc] += ((1 + math.log(tf)) * idf) ** 2
        self.norms = {d: math.sqrt(n) for d, n in self.norms.items()}

    def idf(self, term):
        return math.log((1 + self.n) / (1 + len(self.postings.get(term, {})))) + 1

    def rank(self, query, method, k):
        scores = defaultdict(float)
        for term in sorted(set(tokens(query))):
            posting = self.postings.get(term, {})
            df = len(posting)
            bm_idf = math.log(1 + (self.n - df + .5) / (df + .5))
            for doc, tf in posting.items():
                if method == "overlap":
                    score = 1
                elif method == "bm25":
                    norm = 1.2 * (.25 + .75 * self.lengths[doc] / self.avglen)
                    score = bm_idf * tf * 2.2 / (tf + norm)
                elif method == "tfidf":
                    score = ((1 + math.log(tf)) * self.idf(term)**2) / self.norms[doc]
                else:
                    raise ValueError("unsupported ranker")
                scores[doc] += score
        return [d for d, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]]

def fuse(rankings, k, offset=60):
    scores = defaultdict(float)
    for ranking in rankings:
        for i, doc in enumerate(ranking, 1):
            scores[doc] += 1 / (offset + i)
    return [d for d, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]]

def diagnose(ranked, relevant, k):
    hits = set(ranked[:k]) & relevant
    if hits == relevant:
        return "all_labelled_evidence_retrieved"
    if hits:
        return "partial_labelled_evidence"
    if set(ranked) & relevant:
        return "evidence_below_cutoff"
    return "no_labelled_evidence_in_candidate_pool"

def run(docs, queries, relevant, k=10, depth=100):
    if not 1 <= k <= depth:
        raise ValueError("require 1 <= k <= candidate depth")
    index = Index(docs)
    metrics = defaultdict(list)
    diagnoses = defaultdict(Counter)
    comparisons = defaultdict(Counter)
    failures = []
    durations = defaultdict(list)
    for qid, query in queries.items():
        targets = set(relevant[qid])
        rankings = {}
        for method in METHODS[:3]:
            start = perf_counter()
            rankings[method] = index.rank(query, method, depth)
            durations[method].append((perf_counter() - start) * 1000)
        start = perf_counter()
        rankings["hybrid_rrf"] = fuse([rankings["bm25"], rankings["tfidf"]], depth)
        durations["hybrid_rrf"].append((perf_counter() - start) * 1000
            + durations["bm25"][-1] + durations["tfidf"][-1])
        baseline = evaluate(rankings["bm25"], targets, k)
        row = {"query_id": qid, "labelled_doc_ids": sorted(targets), "methods": {}}
        for method, ranked in rankings.items():
            result = evaluate(ranked, targets, k)
            diagnosis = diagnose(ranked, targets, k)
            metrics[method].append(result)
            diagnoses[method][diagnosis] += 1
            delta = result["ndcg"] - baseline["ndcg"]
            comparisons[method]["improved" if delta > 1e-12 else
                                "regressed" if delta < -1e-12 else "unchanged"] += 1
            row["methods"][method] = {"retrieved": ranked[:k], "diagnosis": diagnosis,
                                       "metrics": result}
        failures.append(row)
    methods = {}
    for method in METHODS:
        methods[method] = {
            "macro": {m: round(mean(r[m] for r in metrics[method]), 6)
                      for m in ("precision", "recall", "mrr", "ndcg")},
            "diagnoses": dict(diagnoses[method]),
            "paired_ndcg_vs_bm25": dict(comparisons[method]),
            "mean_query_ms": round(mean(durations[method]), 3),
        }
    return {"source": SOURCE, "archive_sha256": SHA256, "split": "test",
            "corpus_size": len(docs), "query_count": len(queries),
            "k": k, "candidate_depth": depth, "methods": methods,
            "notes": ["Binary positive relevance judgments; unlabelled is not necessarily irrelevant.",
                      "Hybrid is lexical fusion, not neural semantic retrieval.",
                      "Timing includes retrieval and fusion, excludes indexing and loading.",
                      "No generated answer, hallucination, or production performance is measured."],
            "queries": failures}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--depth", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("scifact_report.json"))
    args = parser.parse_args()
    report = run(*load_archive(args.archive), k=args.k, depth=args.depth)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "queries"}, indent=2))

if __name__ == "__main__":
    main()
