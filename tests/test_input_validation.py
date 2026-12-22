import unittest
from answer_audit import search_and_answer

class InputValidationTests(unittest.TestCase):
    def test_boolean_k_rejected(self):
        for k in (True, False):
            with self.subTest(k=k), self.assertRaises(ValueError):
                search_and_answer('test', [{'id':'a','text':'test'}], k=k)
