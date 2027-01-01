"""Fit, index, and query a development candidate via the public API."""
import argparse
from pathlib import Path
import json
import sys
sys.dont_write_bytecode=True
from core import read,save,sha,tree,prepare,evaluate,require

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--code",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--limit",type=int,help="First N query probes, never a final score")
    p.add_argument("--reuse",type=Path,help="Reuse identical fit/index after a probe")
    p.add_argument("--data",type=Path,default=Path("data"))
    a=p.parse_args()
    root=a.data
    code=a.code
    out=a.out
    require(not out.exists(),"Use a fresh --out for every attempt")
    info=read(root/"manifest.json")
    ref={"source":tree(code),"data":sha(root/"manifest.json")}
    require("retriever.py" in ref["source"],"Expected a retriever.py")
    corpus=root/"corpus.jsonl"
    work=a.reuse or out
    model=work/"model"
    index=work/"index"
    out.mkdir(parents=True)
    if a.reuse:
        built=read(work/"built.json")
        require(all(built[k]==v for k,v in ref.items()),"Code or data changed, rebuild first")
        require(model.is_dir() and index.is_dir(),"Missing build products")
    else:
        fit=prepare(code,"fit",[corpus,root/"fit"],model)
        build=prepare(code,"build",[corpus,model],index)
        built=dict(**ref,fit=fit,index=build)
        save(out/"built.json",built)
    result=evaluate(code,model,index,corpus,root/"dev",out,a.limit,info)
    require(tree(code)==ref['source'],"Do not mutate the candidate source while fitting or searching")
    report=dict(**built,**result,work=str(work.resolve()),toy=info["toy"])
    save(out/"metrics.json",report)
    print(json.dumps(dict(**result,index=built["index"],fit=built["fit"],toy=info['toy']),indent=2))

if __name__=="__main__":
    main()
