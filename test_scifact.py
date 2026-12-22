import unittest
from benchmark_scifact import Index, diagnose, fuse, run
from raglab.retrieval import rank

class AuditTests(unittest.TestCase):
    docs = {"a":"apple apple fruit", "b":"apple banana", "c":"pear pie"}

    def test_index_matches_original_baselines(self):
        index = Index(self.docs)
        old_docs = [{"id": k, "text": v} for k, v in self.docs.items()]
        for method in ("bm25", "overlap"):
            for query in ("apple", "banana fruit", "missing"):
                self.assertEqual(index.rank(query, method, 3),
                                 rank(query, old_docs, method, 3))

    def test_fusion_unique_and_consensus(self):
        self.assertEqual(fuse([["a", "b"], ["b", "c"]], 3), ["b", "a", "c"])

    def test_failure_taxonomy(self):
        self.assertEqual(diagnose(["a","b"], {"a"}, 1), "all_labelled_evidence_retrieved")
        self.assertEqual(diagnose(["a","b"], {"a","b"}, 1), "partial_labelled_evidence")
        self.assertEqual(diagnose(["a","b"], {"b"}, 1), "evidence_below_cutoff")
        self.assertEqual(diagnose(["a","b"], {"c"}, 1), "no_labelled_evidence_in_candidate_pool")

    def test_full_report(self):
        report = run(self.docs, {"q": "apple"}, {"q": {"a"}}, k=1, depth=3)
        self.assertEqual(report["query_count"], 1)
        for result in report["methods"].values():
            self.assertEqual(sum(result["diagnoses"].values()), 1)
            self.assertEqual(sum(result["paired_ndcg_vs_bm25"].values()), 1)
        with self.assertRaises(ValueError):
            run(self.docs, {"q":"apple"}, {"q":{"a"}}, k=4, depth=3)

if __name__ == "__main__":
    unittest.main()
