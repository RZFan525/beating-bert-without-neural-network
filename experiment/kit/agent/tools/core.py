"""Shared evaluator. Standard library only. Separate process boundaries are NOT a security sandbox."""
import hashlib
import gzip
import json
import math
import os
from pathlib import Path
from statistics import fmean
import subprocess
import sys
import tempfile
from time import perf_counter

HERE = Path(__file__).resolve().parent
METRICS = ("mrr10","ndcg10","recall100","recall1000","success5")
DEPTH=1000

def require(b,msg):
    if not b:
        raise ValueError(msg)

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def save(path,value):
    with path.open("x",encoding="utf8") as f:
        json.dump(value,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(8<<20),b''):
            h.update(block)
    return h.hexdigest()

def tree(folder):
    require(folder.is_dir() and not folder.is_symlink(),f"Missing or linked directory: {folder}")
    out={}
    for p in sorted(folder.rglob("*")):
        require(not p.is_symlink(),f"No symlinks in {folder}")
        if p.is_file():
            out[p.relative_to(folder).as_posix()]=sha(p)
    return out

def fingerprint(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()

def verify_data(root):
    m=read(root/"manifest.json")
    for rel,digest in m["sha256"].items():
        require(sha(root/rel)==digest,f"Data hash mismatch {root/rel}")
    return m

def size(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())

def prepare(code,phase,inputs,dest):
    require(phase in {"fit","build"},"Unknown stage")
    dest.mkdir(parents=True,exist_ok=False)
    t=perf_counter()
    execute(code,phase,[*inputs,dest])
    return {"seconds":perf_counter()-t,"bytes":size(dest)}

def execute(code,phase,paths,**io):
    env=dict(os.environ,PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1",PYTHONNOUSERSITE="1")
    with tempfile.TemporaryDirectory(prefix="ir-stage-") as cwd:
        subprocess.run([sys.executable,"-B","-s",str(HERE/"engine.py"),phase,
                        str(code.resolve()),*[str(x.resolve()) for x in paths]],
                       check=True,cwd=cwd,env=env,**io)

def jsonl(path):
    op=gzip.open if path.suffix==".gz" else open
    with op(path,"rt",encoding="utf8") as f:
        for line in f:
            yield json.loads(line)

def qrels(d):
    rel={}
    with (d/"qrels.tsv").open(encoding="utf8") as f:
        for line in f:
            q,did,v=line.rstrip("\r\n").split("\t")
            rel.setdefault(q,{})[did]=int(v)
    return rel

def metrics(ids,rel,threshold=1):
    # trec_eval ndcg_cut uses linear gains. Binary measures for TREC DL use grade >=2.
    gold={d for d,v in rel.items() if v>=threshold}
    ranks=[i for i,d in enumerate(ids,1) if d in gold]
    r=ranks[0] if ranks else 0
    def dcg(grades):
        return sum(max(0,g)/math.log2(i+2) for i,g in enumerate(grades))
    best=dcg(sorted(rel.values(),reverse=True)[:10])
    return {"mrr10":1/r if 0<r<=10 else 0.0,
            "ndcg10":dcg([rel.get(d,0) for d in ids[:10]])/best if best else 0.0,
            "recall100":sum(i<=100 for i in ranks)/max(1,len(gold)),
            "recall1000":sum(i<=1000 for i in ranks)/max(1,len(gold)),
            "success5":int(0<r<=5),"first":r,"hits":len(ranks),"relevant":len(gold)}

def write_line(f,x):
    f.write(json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':'))+"\n")

def evaluate(code,model,index,corpus,split,out,limit=None,meta=None):
    meta=meta or {}
    threshold=meta.get("threshold",1)
    qs=list(jsonl(split/"queries.jsonl"))
    require(len(qs)>0 and len({r["id"] for r in qs})==len(qs),"Bad queries")
    if limit is not None:
        require(0<limit<=len(qs),"Invalid probe size")
        qs=qs[:limit]
    qids=[q["id"] for q in qs]
    exclude=read(split/"exclude.json") if (split/"exclude.json").is_file() else {}
    # All queries receive the same depth, including on BRIGHT.
    k=DEPTH+max((len(x) for x in exclude.values()),default=0)+int(meta.get("remove_self",False))
    out.mkdir(parents=True,exist_ok=True)
    warm=min(10,len(qs))
    with tempfile.TemporaryFile() as inputs, tempfile.TemporaryFile() as outputs:
        for q in qs[:warm]+qs:
            inputs.write((json.dumps([q["text"],k],ensure_ascii=False)+'\n').encode())
        inputs.seek(0)
        t=perf_counter()
        execute(code,"search",[model,index],stdin=inputs,stdout=outputs)
        elapsed=perf_counter()-t
        outputs.seek(0)
        def take():
            ids,ns=json.loads(outputs.readline())
            require(len(ids)<=k and len(set(ids))==len(ids) and all(isinstance(i,str) for i in ids),
                    "Invalid ranking")
            require(isinstance(ns,int) and ns>=0,"Invalid timer result")
            return ids,ns
        startup=[take()[0] for _ in range(warm)]
        # Only the parent loads gold. Validate after search so the model and ID set do not share peak RAM.
        rel=qrels(split)
        require(set(qids)<=set(rel),"Missing qrels")
        if limit is None:
            require(set(qids)==set(rel),"Unmatched qrels")
        if meta.get("corpus")=="ms" and meta.get("docs")==8841823:
            # MS MARCO v1 has sequential numeric docids. Verify this once during the data build.
            valid=None
        else:
            valid={z['id'] for z in jsonl(corpus)}
            if "docs" in meta:
                require(len(valid)==meta['docs'],"Corpus count or doc-ID uniqueness mismatch")
        per=[]
        times=[]
        with gzip.open(out/"ranking.jsonl.gz","xt",encoding="utf8",compresslevel=2) as ranks, \
             (out/"per_query.jsonl").open("x",encoding="utf8") as each:
            for i,q in enumerate(qids):
                ids,ns=take()
                require(i>=warm or ids==startup[i],"Repeated input changed ranking: "+q)
                if valid is not None:
                    require(all(d in valid for d in ids),"Unknown returned ID for "+q)
                else:
                    require(all(d.isascii() and d.isdecimal() and len(d)<=7 and str(int(d))==d and
                                int(d)<8841823 for d in ids),"Invalid MS MARCO ID")
                skip=set(exclude.get(q,[]))
                if meta.get("remove_self"):
                    skip.add(q)
                result=[d for d in ids if d not in skip][:DEPTH]
                row=metrics(result,rel[q],threshold)
                per.append(row)
                times.append(ns/1e6)
                write_line(ranks,{"qid":q,"ids":result})
                write_line(each,dict(qid=q,ms=times[-1],returned=len(result),**row))
        require(not outputs.read(1),"Too many result rows")
    def pct(p):
        return sorted(times)[math.ceil(len(times)*p)-1]
    return dict(n=len(qs),probe=limit is not None,depth=DEPTH,
                warmup=warm,p50_ms=pct(.5),p95_ms=pct(.95),
                serial_qps=1000/max(fmean(times),1e-9),search_wall_s=elapsed,
                **{k:fmean(z[k] for z in per) for k in METRICS})
