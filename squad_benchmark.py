"""Fixed 300-question stratified SQuAD 2.0 dev audit, with oracle passage."""
import argparse, hashlib, json
from pathlib import Path
from statistics import mean
from answer_audit import extract_answer, verify_citations, exact_match, token_f1
SOURCE="https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"

def run(path, per_class=150):
    data=json.loads(path.read_text())
    rows=[]
    for article in data["data"]:
        for paragraph in article["paragraphs"]:
            for q in paragraph["qas"]:
                rows.append((q,paragraph["context"]))
    chosen=[]
    for impossible in (False,True):
        candidates=[(q,p) for q,p in rows if q["is_impossible"]==impossible]
        candidates.sort(key=lambda pair:hashlib.sha256(pair[0]["id"].encode()).hexdigest())
        if len(candidates)<per_class: raise ValueError("insufficient questions")
        chosen.extend(candidates[:per_class])
    output=[]
    for q, passage in chosen:
        context=[{"id":"oracle","text":passage}]
        ans=extract_answer(q["question"],context)
        verification=verify_citations(ans,context)
        refs=[a["text"] for a in q["answers"]] or [""]
        output.append({"id":q["id"],"answerable":not q["is_impossible"],
                       "abstained":ans["abstained"],"exact_match":max(exact_match(ans["answer"],r) for r in refs),
                       "token_f1":max(token_f1(ans["answer"],r) for r in refs),
                       "quote_valid":verification["all_quotes_present"] if not ans["abstained"] else None})
    answered=[r for r in output if not r["abstained"]]
    return {"source":SOURCE,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"split":"dev-v2.0",
       "sampling":"150 answerable + 150 unanswerable selected by sorted SHA-256(question ID)",
       "count":len(output),"mode":"oracle passage, lexical extractive sentence baseline (no LLM)",
       "metrics":{"exact_match":round(mean(r["exact_match"] for r in output),6),
                  "token_f1":round(mean(r["token_f1"] for r in output),6),
                  "unanswerable_abstention":round(mean(r["abstained"] for r in output if not r["answerable"]),6),
                  "answerable_response":round(mean(not r["abstained"] for r in output if r["answerable"]),6),
                  "valid_quote_rate":round(mean(r["quote_valid"] for r in answered),6) if answered else None,
                  "answered_count":len(answered)},
       "limitations":["Sentence extraction is scored against short labelled spans, not equivalent-answer judgement.",
                      "Oracle passage is supplied, so this is not end-to-end RAG.",
                      "Quote validity checks source presence only, not factual correctness.",
                      "Balanced sample is not the full development split."],"queries":output}
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("dataset",type=Path)
    p.add_argument("--output",type=Path,default=Path("answer_report.json"));a=p.parse_args()
    result=run(a.dataset);a.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="queries"},indent=2))
