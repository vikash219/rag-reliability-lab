"""Reuse exact BM25 work across queries, with deterministic doc-ID tie breaks."""
from collections import Counter
from math import log
from retrieval import tokens,rank as reference_rank
class BM25Index:
 def __init__(self, documents):
  if len({d["id"] for d in documents})!=len(documents):raise ValueError("document IDs must be unique")
  self.doc_ids=[d["id"] for d in documents]
  self.bags=[Counter(tokens(d["text"])) for d in documents]
  sizes=[sum(b.values()) for b in self.bags];avg=sum(sizes)/max(len(sizes),1)
  self.norms=[1.2*(0.25+0.75*n/max(avg,1)) for n in sizes]
  self.df=Counter(t for bag in self.bags for t in bag)
 def rank(self, query,k=1):
  if k<1:raise ValueError("k must be positive")
  q=set(tokens(query));n=len(self.bags);idf={t:log(1+(n-self.df[t]+0.5)/(self.df[t]+0.5)) for t in q}
  scores=[]
  for doc,bag,norm in zip(self.doc_ids,self.bags,self.norms):
   # Preserve exact arithmetic and summation order of the reference.
   score=0.0
   for term in q:
    tf=bag[term];score+=idf[term]*tf*2.2/(tf+norm)
   if score>0:scores.append((doc,score))
  return [doc for doc,_ in sorted(scores,key=lambda x:(-x[1],x[0]))[:k]]
