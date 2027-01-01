"""Rank completed sessions by the preregistered, unrounded development metrics."""
from pathlib import Path
import sys
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"agent/tools"))
from core import read, require
from audit import verify

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sessions",nargs="+",type=Path)
    a=p.parse_args()
    ranked=[]
    signatures=set()
    for d in a.sessions:
        m=verify(d)
        r=read(d/"resources.json")
        v=m["score"]
        signatures.add((m['data'],r["hours"],r["p95_ms_cap"],r["hardware_notes"]))
        if r["p95_ms_cap"] is not None and v["p95_ms"]>r["p95_ms_cap"]:
            print("Outside latency budget:",d)
            continue
        ranked.append((-v["mrr10"],-v["recall100"],-v["recall1000"],str(d)))
    require(len(signatures)==1 and ranked,"Same data and budgets required, at least one eligible run")
    for a,b,c,d in sorted(ranked):
        print(d,"MRR@10",-a,"R@100",-b,"R@1000",-c)
    print("Selected",min(ranked)[-1])

if __name__=="__main__":
    main()
