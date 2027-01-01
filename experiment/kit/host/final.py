"""Operator only. One fixed full training pass, then held-out retrieval. Not a sandbox."""
import sys
from pathlib import Path
import argparse
import json
from statistics import fmean
import shutil
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"agent/tools"))
from core import (METRICS,evaluate,read,save,sha,tree,fingerprint,verify_data,
                  prepare,require)
from audit import verify
from suites import expand, SUITES

def join_train(pub,output):
    output.mkdir()
    for name in ["queries.jsonl","qrels.tsv"]:
        with (output/name).open("xb") as w:
            for split in ["fit","dev"]:
                with (pub/split/name).open("rb") as r:
                    shutil.copyfileobj(r,w)
    with (output/"queries.jsonl").open(encoding="utf8") as f:
        ids=[json.loads(line)["id"] for line in f]
    require(len(ids)==len(set(ids)),"fit and dev overlap")
    return len(ids)

def run(a):
    root=a.root.resolve()
    session=a.session.resolve()
    pub=root/"public"
    dest=a.out.resolve()
    private=root/"private"
    require(session!=dest and session not in dest.parents,"Store the final outputs outside agent sessions")
    seal=verify(session)
    require(seal["data"]==sha(pub/"manifest.json"),"Wrong development data")
    info=verify_data(pub)
    resources=read(session/"resources.json")
    require(resources["public_hash"]==seal["data"],"Changed public input")
    cap=resources["p95_ms_cap"]
    require(cap is None or seal["score"]["p95_ms"]<=cap,"Failed P95 cap")
    if info["toy"]:
        require(a.sets==['toy'],"Toy trials must use --sets toy")
        tasks=["toy"]
    else:
        tasks=expand(a.sets)
    for name in tasks:
        require((private/"tests"/name/"manifest.json").is_file(),f"Missing {name}. Run host/download.py first.")
    code,model=dest/"submission",dest/"model"
    final_hash=sha(session/"seal.json")
    if not dest.exists():
        dest.mkdir(parents=True)
        shutil.copytree(session/"choice",code)
        n=join_train(pub,dest/"train")
        require(n==info["fit"]+info["dev"] and (info["toy"] or n==502939),"Unexpected training count")
        fit=prepare(code,"fit",[pub/"corpus.jsonl",dest/"train"],model)
        require(tree(code)==seal["source"],"Refit modified frozen code")
        save(dest/"full-fit.json",{"seed":0,"n_available":n,"fit":fit,"toy":info["toy"],
                                  "seal":final_hash,"source":seal["source"],"model":tree(model)})
    else:
        require(a.resume,"Output exists. Use --resume only to add missing tasks without tuning.")
    built=read(dest/"full-fit.json")
    require(built["seal"]==final_hash and tree(code)==seal["source"] and tree(model)==built['model'],
            "Frozen code, model or seal changed")
    source_dirs={"ms":pub}
    all_results={}
    for name in tasks:
        test=private/"tests"/name
        meta=verify_data(test)
        cid=meta["corpus"]
        if cid not in source_dirs:
            source_dirs[cid]=private/"corpora"/cid
            verify_data(source_dirs[cid])
        src=source_dirs[cid]
        corpus=src/"corpus.jsonl"
        meta["docs"]=read(src/"manifest.json")["docs"]
        key={"split":sha(test/"manifest.json"),"corpus_hash":sha(src/"manifest.json"),"seal":final_hash}
        target=dest/"results"/name
        if (target/"metrics.json").is_file():
            summary=read(target/"metrics.json")
            require(all(summary[k]==v for k,v in key.items()),"Changed inputs for completed test")
            require(summary["ranking_sha256"]==sha(target/"ranking.jsonl.gz"),"Changed ranking")
        else:
            # Write into a fresh attempt folder. Interrupted attempts stay visible.
            if target.exists():
                raise ValueError(f"Unexpected incomplete target {target}")
            idx=dest/"indexes"/cid
            if not (idx/"build.json").exists():
                attempt=dest/"indexes"/(cid+".work-"+str(time.time_ns()))
                stats=prepare(code,"build",[corpus,model],attempt/"index")
                save(attempt/"build.json",dict(stats,corpus_hash=key["corpus_hash"],index_hash=fingerprint(tree(attempt/"index"))))
                attempt.rename(idx)
            built_idx=read(idx/"build.json")
            require(built_idx["corpus_hash"]==key["corpus_hash"],"Wrong corpus")
            if a.resume:
                require(fingerprint(tree(idx/"index"))==built_idx["index_hash"],"Index hash mismatch")
            attempt=target.with_name(name+".work-"+str(time.time_ns()))
            result=evaluate(code,model,idx/"index",corpus,test,attempt,meta=meta)
            require(result["n"]==meta["queries"],"Unexpected query count")
            require(tree(code)==seal["source"] and tree(model)==built["model"],"Code/model changed during evaluation")
            summary=dict(**key,**result,index=built_idx,ranking_sha256=sha(attempt/"ranking.jsonl.gz"))
            save(attempt/"metrics.json",summary)
            attempt.rename(target)
        all_results[name]=summary
        print(name,{k:round(summary[k],6) for k in (*METRICS,"p95_ms")},flush=True)
    macros={}
    for name,group in SUITES.items():
        if name!="ms" and set(group)<=all_results.keys():
            macros[name]={k:fmean(all_results[x][k] for x in group) for k in METRICS}
    summary_path=dest/("summary-"+str(time.time_ns())+".json")
    save(summary_path,dict(toy=info['toy'],seal=final_hash,results=all_results,macro=macros))
    print("Complete groups in this invocation:",json.dumps(macros))
    print("Summary:",summary_path)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","session","out"):
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--sets",nargs="+",default=["ms","beir13"])
    p.add_argument("--resume",action="store_true")
    run(p.parse_args())
