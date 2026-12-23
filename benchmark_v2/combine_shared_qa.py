"""Merge both scopes' reports after disjoint sharded shared generation."""
import argparse, json, statistics
from pathlib import Path
from batch_score import atomic
p=argparse.ArgumentParser();p.add_argument("--expected",type=int,required=True);p.add_argument("--output",required=True);p.add_argument("reports",nargs="+");a=p.parse_args()
reports=[json.loads(Path(f).read_text()) for f in a.reports]
groups={n:[r for r in reports if r["task"]==n] for n in ["rag","enterprise"]}
assert all(groups.values());model=reports[0]["model"];assert all(r["model"]==model for r in reports)
rows={n:[row for r in rs for row in r["rows"]] for n,rs in groups.items()}
assert all(len(v)==len({r["id"] for r in v})==a.expected for v in rows.values())
assert {r["id"] for r in rows["rag"]}=={r["id"] for r in rows["enterprise"]}
keys={r["inference_key"] for v in rows.values() for r in v};calls=sum(not r["reused_identical_prompt"] for v in rows.values() for r in v)
assert calls==sum(r["joint_actual_inference_calls"] for r in groups["rag"])==sum(r["joint_actual_inference_calls"] for r in groups["enterprise"])
out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
for n,rs in rows.items():
 r=groups[n][0].copy();r.update(sample=len(rs),joint_actual_inference_calls=calls,joint_distinct_prompt_hashes=len(keys),joint_eval_rows=2*len(rs),reused_identical_prompts=sum(x["reused_identical_prompt"] for x in rs),rows=rs,median_seconds=statistics.median(x["seconds"] for x in rs))
 for k,f in [("exact_match","exact_match"),("mean_token_f1","token_f1"),("source_exact_rate","literal_source"),("gated_exact_match","gated_exact"),("gated_mean_f1","gated_f1"),("gold_context_hit_rate","gold_context_hit")]:r[k]=statistics.mean(x[f] for x in rs)
 atomic(out/(n+"-full-report.json"),r)
print("verified unique IDs per scope",a.expected,"actual generation calls",calls)
