"""Transparent grounded-answer baseline, citation checks and QA metrics."""
from collections import Counter
import re
import string
from math import sqrt
from benchmark_scifact import Index
from raglab.retrieval import tokens

STOP = set("a an the is are was were be been being of for from with and or in on at as to by what which who whom whose where when why how did does do can could would should will has have had it its this that these those".split())

def terms(text):
    return set(tokens(text)) - STOP

def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]

def extract_answer(query, documents, min_coverage=.65):
    """Return one verbatim quote or abstain. This is not an LLM."""
    q = terms(query)
    if not q:
        return {"answer":"","abstained":True,"citations":[],"coverage":0.0}
    best = None
    for doc in documents:
        for sentence in sentences(doc["text"]):
            s = terms(sentence)
            coverage = len(q & s)/len(q)
            score = len(q & s)/sqrt(max(len(s),1))
            if best is None or (coverage,score) > best[0]:
                best = ((coverage,score), doc["id"], sentence)
    if best is None or best[0][0] < min_coverage:
        return {"answer":"","abstained":True,"citations":[],
                "coverage":round(best[0][0],3) if best else 0.0}
    return {"answer":best[2],"abstained":False,
            "citations":[{"doc_id":best[1],"quote":best[2]}],"coverage":round(best[0][0],3)}

def verify_citations(answer, documents):
    """Deterministic quote presence check; not entailment or factuality."""
    mapping = {d["id"]:d["text"] for d in documents}
    details = []
    for citation in answer.get("citations",[]):
        doc_id, quote = citation.get("doc_id"),citation.get("quote","")
        valid = isinstance(quote,str) and bool(quote.strip()) and doc_id in mapping and quote in mapping[doc_id]
        details.append({"doc_id":doc_id,"quote_present":valid})
    abstained=answer.get("abstained") is True
    response=answer.get("answer","")
    # For an extractive baseline only, a verbatim answer in a cited quote is checkable.
    answer_in_quote=bool(response) and any(d["quote_present"] and response in c.get("quote","")
        for d,c in zip(details,answer.get("citations",[])))
    return {"citation_count":len(details),"valid_quotes":sum(d["quote_present"] for d in details),
            "all_quotes_present":bool(details) and all(d["quote_present"] for d in details),
            "answer_verbatim_in_valid_quote":answer_in_quote,
            "consistent_abstention":not abstained or (not response and not details),
            "checks":details,"scope":"Quote presence only; no semantic entailment guarantee."}

def normalize(text):
    text = text.lower().translate(str.maketrans("","",string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b"," ",text).split())

def exact_match(prediction, reference):
    return int(normalize(prediction)==normalize(reference))

def token_f1(prediction,reference):
    p,r=normalize(prediction).split(),normalize(reference).split()
    if not p or not r: return float(p==r)
    common=sum((Counter(p)&Counter(r)).values())
    return 2*common/(len(p)+len(r))

def search_and_answer(query, docs, method="bm25", k=5):
    if not isinstance(query,str) or not query.strip() or len(query)>2000:
        raise ValueError("query must be 1–2000 characters")
    if not isinstance(docs,list) or not 1<=len(docs)<=100:
        raise ValueError("provide 1–100 documents")
    if not isinstance(k,int) or not 1<=k<=10:
        raise ValueError("k must be 1–10")
    if method not in ("bm25","overlap","tfidf"):
        raise ValueError("unknown search method")
    mapping={}
    for doc in docs:
        if not isinstance(doc,dict) or not isinstance(doc.get("id"),str) or not doc["id"] or len(doc["id"])>100:
            raise ValueError("each document needs a short string id")
        if doc["id"] in mapping: raise ValueError("duplicate document id")
        if not isinstance(doc.get("text"),str) or not doc["text"].strip() or len(doc["text"])>20000:
            raise ValueError("each document must contain 1–20000 characters")
        mapping[doc["id"]]=doc["text"]
    ranked=Index(mapping).rank(query,method,k)
    context=[{"id":d,"text":mapping[d]} for d in ranked]
    answer=extract_answer(query,context)
    return {"retrieved":context,"answer":answer,"verification":verify_citations(answer,context),
            "mode":"offline extractive baseline"}
