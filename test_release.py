import contextlib, io, json, os, threading, unittest
from unittest.mock import patch
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from http.server import ThreadingHTTPServer
from answer_audit import extract_answer, verify_citations, token_f1, exact_match, search_and_answer
from server import Handler, generate

DOCS=[{"id":"a","text":"The warranty is valid for 12 months from the purchase date."},
      {"id":"b","text":"Returns are accepted within 30 days."}]

class AnswerTests(unittest.TestCase):
    def test_answer_and_quote(self):
        result=search_and_answer("How long is the warranty valid?",DOCS)
        self.assertFalse(result["answer"]["abstained"])
        self.assertTrue(result["verification"]["answer_verbatim_in_valid_quote"])
    def test_abstain(self):
        result=extract_answer("What color is the car?",DOCS)
        self.assertTrue(result["abstained"])
        self.assertTrue(verify_citations(result,DOCS)["consistent_abstention"])
    def test_bad_citation(self):
        self.assertFalse(verify_citations({"answer":"fake","citations":[{"doc_id":"a","quote":"fake"}]},DOCS)["all_quotes_present"])
    def test_metrics(self):
        self.assertEqual(exact_match("The Moon","moon"),1)
        self.assertAlmostEqual(token_f1("red car","car"),2/3)
        self.assertEqual(token_f1("",""),1)
    def test_bad_inputs(self):
        for args in [("",DOCS),("test",[]),("test",[DOCS[0],DOCS[0]])]:
            with self.assertRaises(ValueError): search_and_answer(*args)

class ProviderTests(unittest.TestCase):
    def test_provider_validated(self):
        result={"answer":"12 months","abstained":False,"citations":[{"doc_id":"a","quote":"12 months"}]}
        fake=io.BytesIO(json.dumps({"choices":[{"message":{"content":json.dumps(result)}}]}).encode())
        with patch.dict(os.environ,{"RAGLAB_LLM_ENDPOINT":"http://localhost:1234/v1/chat/completions","RAGLAB_LLM_MODEL":"test"},clear=True):
            ans,check=generate("warranty?",DOCS,transport=lambda *args,**kwargs:fake)
        self.assertEqual(ans["answer"],"12 months");self.assertTrue(check["all_quotes_present"])
    def test_provider_rejects_invented_quote(self):
        result={"answer":"fake","abstained":False,"citations":[{"doc_id":"a","quote":"fake"}]}
        fake=io.BytesIO(json.dumps({"choices":[{"message":{"content":json.dumps(result)}}]}).encode())
        with patch.dict(os.environ,{"RAGLAB_LLM_ENDPOINT":"http://localhost:1234/v1/chat/completions","RAGLAB_LLM_MODEL":"test"},clear=True):
            with self.assertRaises(ValueError):generate("warranty?",DOCS,transport=lambda *args,**kwargs:fake)
    def test_unconfigured(self):
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaises(ValueError):generate("test",DOCS)

class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start()
        cls.url="http://127.0.0.1:"+str(cls.server.server_port)
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.thread.join()
    def test_health_and_dashboard(self):
        with urlopen(self.url+"/api/health") as r:self.assertTrue(json.load(r)["ok"])
        with urlopen(self.url) as r:self.assertIn(b"RAG Reliability Lab",r.read())
    def test_valid_and_invalid_request(self):
        body=json.dumps({"query":"How long is the warranty valid?","documents":DOCS}).encode()
        with urlopen(Request(self.url+"/api/ask",data=body,headers={"Content-Type":"application/json"})) as r:
            self.assertTrue(json.load(r)["verification"]["all_quotes_present"])
        for payload in (b"{}",b"not json"):
            with self.assertRaises(HTTPError) as e:
                urlopen(Request(self.url+"/api/ask",data=payload,headers={"Content-Type":"application/json"}))
            self.assertEqual(e.exception.code,400)
    def test_no_arbitrary_file_or_cross_origin(self):
        with self.assertRaises(HTTPError) as e:urlopen(self.url+"/server.py")
        self.assertEqual(e.exception.code,404)
        with self.assertRaises(HTTPError) as e:
            urlopen(Request(self.url+"/api/ask",data=b"{}",headers={"Content-Type":"application/json","Origin":"https://example.com"}))
        self.assertEqual(e.exception.code,403)

if __name__=="__main__": unittest.main()
