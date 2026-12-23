"""Measure all 240 answerable questions with exact indexed BM25; verify pilot parity."""
import argparse,json,time
from pathlib import Path
from indexed_retrieval import BM25Index
from retrieval import rank
p=argparse.ArgumentParser();p.add_argument("task",choices=["rag","enterprise"]);p.add_argument("--data-dir",required=True);p.add_argument("--pilot-report",required=True);p.add_argument("--output",required=True);a=p.parse_args()
path=Path(a.data_dir);docs=json.loads((path/"corpus-docs.json").read_text());qs=json.loads((path/"qa.json").read_text())
groups={r:[d for d in docs if d["role"]==r] for r in {q["role"] for q in qs}}
indexes={r:BM25Index(g) for r,g in groups.items()};index=BM25Index(docs)
small=docs[:24];ix=BM25Index(small)
for q in qs[:10]:assert ix.rank(q["question"],5)==rank(q["question"],small,k=5)
pilot=json.loads(Path(a.pilot_report).read_text())
prev={r["id"]:r["source"] for r in pilot["rows"]}
rows=[];start=time.perf_counter()
for q in qs:
 hits=(index.rank(q["question"],5) if a.task=="rag" else indexes[q["role"]].rank(q["question"],5))
 if q["id"] in prev:assert (hits[0] if hits else None)==prev[q["id"]],q["id"]
 rows.append({"id":q["id"],"gold_id":q["gold"],"top5":hits,"hit_at_1":bool(hits and hits[0]==q["gold"]),"hit_at_5":q["gold"] in hits})
assert len(prev)==sum(r["id"] in prev for r in rows)
report={"task":a.task,"method":"exact indexed BM25; same lexical scoring formula","scope":"all corpus" if a.task=="rag" else "role-filtered corpus","sample":len(rows),"hit_at_1":sum(x["hit_at_1"] for x in rows)/len(rows),"hit_at_5":sum(x["hit_at_5"] for x in rows)/len(rows),"elapsed_seconds":round(time.perf_counter()-start,3),"small_corpus_top5_parity_checks":10,"recorded_pilot_top1_parity_checks":len(prev),"rows":rows}
Path(a.output).write_text(json.dumps(report,indent=2)+"\n");print(a.task,report["sample"],report["hit_at_1"],report["hit_at_5"],report["elapsed_seconds"])
