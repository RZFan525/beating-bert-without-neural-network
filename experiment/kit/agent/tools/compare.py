"""Paired analysis, preserving both gains and regressions in retrieval and ranking."""
from pathlib import Path
import argparse
import itertools
import json
from collections import Counter
import sys
sys.dont_write_bytecode=True
from core import read,jsonl,qrels,write_line,save,sha,require,METRICS

def compare(a,b,out,data):
    ma,mb=read(a/"metrics.json"),read(b/"metrics.json")
    require(ma['data']==mb['data']==sha(data/"manifest.json") and ma['n']==mb['n'],
            "Use the same query set, depth and split")
    labels=qrels(data/"dev")
    out.mkdir(parents=True,exist_ok=False)
    counts=Counter()
    n=0
    streams=[jsonl(p/f) for p in (a,b) for f in ("ranking.jsonl.gz","per_query.jsonl")]
    with (out/"changes.jsonl").open('x',encoding='utf8') as f:
        for r,x,s,y in itertools.zip_longest(*streams):
            require(all(z is not None for z in (r,x,s,y)) and r['qid']==s['qid']==x['qid']==y['qid'],
                    "Mismatched qid or missing records")
            q=x['qid']
            hits={d for d,g in labels[q].items() if g>0}
            new=sorted((hits & set(s['ids']))-set(r['ids']))
            lost=sorted((hits & set(r['ids']))-set(s['ids']))
            tag=("rescued" if not x['hits'] and y['hits'] else
                 "dropped" if x['hits'] and not y['hits'] else
                 "both_missed" if not x['hits'] else
                 "rr_up" if y['mrr10']>x['mrr10'] else
                 "rr_down" if y['mrr10']<x['mrr10'] else "same_rr")
            counts[tag]+=1
            delta={k:y[k]-x[k] for k in METRICS}
            write_line(f,dict(qid=q,tag=tag,first_a=x["first"],first_b=y["first"],
                              new_positives=new,lost_positives=lost,delta=delta))
            n+=1
    require(n==ma['n'],"Incomplete comparison")
    summary=dict(n=n,counts=dict(counts),delta={k:mb[k]-ma[k] for k in METRICS},
                 before=ma["source"],after=mb["source"],data=ma['data'],
                 before_run=sha(a/"ranking.jsonl.gz"),after_run=sha(b/"ranking.jsonl.gz"))
    save(out/"comparison.json",summary)
    print(json.dumps({"n":n,"counts":dict(counts),"delta":summary["delta"]},indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("before",type=Path)
    p.add_argument("after",type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--data",default=Path("data"),type=Path)
    a=p.parse_args()
    compare(a.before,a.after,a.out,a.data)
