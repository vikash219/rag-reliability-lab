"""Full QA evaluation across two retrieval scopes; reuse only identical prompts.
Each row retains actual generation provenance. Checkpoint after each question.
"""
import argparse,hashlib,json,os,statistics,time
from pathlib import Path
from llama_cpp import Llama,__version__
from run_extended import answer,digest,norm,f1
from batch_score import MODELS,atomic
def main(a):
 data=Path(a.data_dir);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 docs={d["id"]:d for d in json.loads((data/"corpus-docs.json").read_text())}
 qs=json.loads((data/"qa.json").read_text());assert len({q["id"] for q in qs})==len(qs)
 qs=qs[a.offset:a.offset+a.limit if a.limit else None]
 assert qs
 names=["rag","enterprise"];paths=[Path(a.rag),Path(a.enterprise)]
 ranks={n:{r["id"]:r["top5"] for r in json.loads(p.read_text())["rows"]} for n,p in zip(names,paths)}
 with open(a.model,"rb") as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
 assert sha in MODELS
 m=Llama(model_path=a.model,n_ctx=1024,n_threads=a.threads,n_batch=128,seed=42,n_gpu_layers=0,verbose=False)
 model={"name":m.metadata["general.name"],"architecture":m.metadata["general.architecture"],"file_type":m.metadata["general.file_type"],"sha256":sha,"llama_cpp_python":__version__,"n_ctx":1024,"threads":a.threads,"seed":42,"temperature":0}
 meta={"model":model,"expected":len(qs),"data_sha256":{n:hashlib.sha256((data/n).read_bytes()).hexdigest() for n in ["corpus-docs.json","qa.json"]},"retrieval_sha256":{n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in zip(names,paths)}}
 cp=out/"checkpoint.jsonl";mp=out/"manifest.json"
 if mp.exists():assert json.loads(mp.read_text())==meta
 else:atomic(mp,meta)
 done={}
 if cp.exists():
  for line in cp.read_text().splitlines():
   r=json.loads(line);assert r["id"] not in done;done[r["id"]]=r
 assert not set(done)-{q["id"] for q in qs}
 for q in qs:
  if q["id"] in done:continue
  responses={};record={"id":q["id"],"tasks":{}}
  for name in names:
   hits=ranks[name][q["id"]];source=hits[0] if hits else None;ctx=docs[source]["text"] if source else ""
   key=digest(json.dumps([q["question"],ctx],ensure_ascii=False));reuse=key in responses
   if not reuse:responses[key]=answer(m,q["question"],ctx)
   response,t,usage=responses[key];gold=q["answers"];exact=any(norm(response)==norm(v) for v in gold);score=max(f1(response,v) for v in gold);literal=bool(response and response in ctx)
   record["tasks"][name]={"id":q["id"],"source":source,"gold_context_hit":source==q["gold"],"context_sha256":digest(ctx),"answer_sha256":digest(response),"inference_key":key,"reused_identical_prompt":reuse,"exact_match":exact,"token_f1":score,"literal_source":literal,"gated_exact":literal and exact,"gated_f1":score if literal else 0,"seconds":round(t,4),"tokens":usage}
  with cp.open("a") as f:f.write(json.dumps(record,separators=(",",":"))+"\n");f.flush();os.fsync(f.fileno())
  done[q["id"]]=record
  print("QA",len(done),"/",len(qs),"new_calls",len(responses),"sec",round(sum(x[1] for x in responses.values()),2),flush=True)
 allkeys={r["tasks"][n]["inference_key"] for r in done.values() for n in names}
 actual=sum(not r["tasks"][n]["reused_identical_prompt"] for r in done.values() for n in names)
 for n in names:
  rows=[done[q["id"]]["tasks"][n] for q in qs]
  report={"task":n,"mode":"actual local LLM generation, identical-prompt inference reuse across two scopes, literal source gate","model":model,"sample":len(rows),"joint_actual_inference_calls":actual,"joint_distinct_prompt_hashes":len(allkeys),"joint_eval_rows":2*len(rows),"reused_identical_prompts":sum(r["reused_identical_prompt"] for r in rows),"exact_match":statistics.mean(r["exact_match"] for r in rows),"mean_token_f1":statistics.mean(r["token_f1"] for r in rows),"source_exact_rate":statistics.mean(r["literal_source"] for r in rows),"gated_exact_match":statistics.mean(r["gated_exact"] for r in rows),"gated_mean_f1":statistics.mean(r["gated_f1"] for r in rows),"gold_context_hit_rate":statistics.mean(r["gold_context_hit"] for r in rows),"median_seconds":statistics.median(r["seconds"] for r in rows),"rows":rows}
  atomic(out/(n+"-full-report.json"),report)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--data-dir",required=True);p.add_argument("--rag",required=True);p.add_argument("--enterprise",required=True);p.add_argument("--model",required=True);p.add_argument("--threads",type=int,default=4);p.add_argument("--output",required=True);p.add_argument("--limit",type=int,default=0);p.add_argument("--offset",type=int,default=0);main(p.parse_args())
