import unittest
from math import log2
from pathlib import Path
import json
from raglab.retrieval import rank
from raglab.metrics import evaluate
from raglab.__main__ import benchmark

class MetricsTests(unittest.TestCase):
    def test_exact(self):
        values = evaluate(["a"], ["a"], 1)
        self.assertEqual(values, dict(precision=1, recall=1, mrr=1, ndcg=1))
    def test_second_hit(self):
        values = evaluate(["x","a"], ["a","b"], 2)
        self.assertEqual(values["precision"], .5)
        self.assertEqual(values["recall"], .5)
        self.assertEqual(values["mrr"], .5)
        self.assertAlmostEqual(values["ndcg"], (1/log2(3))/(1+1/log2(3)))
    def test_empty_results(self):
        self.assertEqual(evaluate([], ["a"], 3), dict(precision=0, recall=0, mrr=0, ndcg=0))
    def test_invalid(self):
        for args in [(["a","a"],["a"],2),([],[],1),([],["a"],0)]:
            with self.assertRaises(ValueError):
                evaluate(*args)

class RetrievalTests(unittest.TestCase):
    def test_retrieves_and_no_match(self):
        docs = [{"id":"a","text":"Apple apple"},{"id":"b","text":"Banana"}]
        for method in ("bm25","overlap"):
            self.assertEqual(rank("apple",docs,method), ["a"])
            self.assertEqual(rank("kiwi",docs,method), [])
    def test_benchmark(self):
        data = json.loads((Path(__file__).parents[1]/"examples"/"synthetic.json").read_text())
        result = benchmark(data, 3)
        self.assertEqual(result["query_count"],6)
        self.assertEqual(set(result["methods"]), {"overlap","bm25"})
        for method in result["methods"].values():
            self.assertTrue(all(0 <= v <= 1 for v in method["macro"].values()))

if __name__ == "__main__":
    unittest.main()
