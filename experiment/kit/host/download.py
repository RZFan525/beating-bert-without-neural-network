"""Prepare only requested datasets. Run outside a coding agent's workspace."""
import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile
from contextlib import contextmanager
from suites import BEIR, MS, SUITES, expand

def put(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf8')

def digest(path, algo="sha256"):
    h = hashlib.new(algo)
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()

def check(value, message):
    if not value:
        raise ValueError(message)

def cleanid(v):
    v = str(v)
    check(v and not any(x in v for x in "\t\r\n"), "Bad qid or docid")
    return v

def emit(out, rec):
    out.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")

@contextmanager
def stage(target):
    target.parent.mkdir(parents=True, exist_ok=True)
    check(not target.exists(), f"{target} exists. Choose a fresh root to replace it.")
    tmp = Path(tempfile.mkdtemp(dir=target.parent, prefix="." + target.name + "-"))
    try:
        yield tmp
        tmp.rename(target)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)

def done(d):
    if (d/"manifest.json").exists():
        print("Ready:", d, flush=True)
        return True
    return False

def corpus(path, docs, check_ms=False):
    n = 0
    if check_ms:
        seen = bytearray(8841823)
    with path.open("x", encoding="utf8") as out:
        for did, title, text in docs:
            if check_ms:
                i = int(did)
                check(0 <= i < len(seen) and str(i) == str(did) and not seen[i], "Invalid MS MARCO v1 passage id")
                seen[i] = 1
            emit(out, dict(id=cleanid(did), title=title or "", text=text or ""))
            n += 1
            if n % 1000000 == 0:
                print(f"  {n:,} documents", flush=True)
    check(n, "Empty corpus")
    return n

def manifest(path, **meta):
    files = {str(p.relative_to(path)):digest(p) for p in sorted(path.rglob("*")) if p.is_file()}
    put(path/"manifest.json", dict(**meta, sha256=files))

def load_questions(pairs, judgements, seen=None):
    labels, qs = {}, {}
    for q,d,v in judgements:
        if seen is not None:
            seen.append(1)
        q, d = cleanid(q), cleanid(d)
        values = labels.setdefault(q, {})
        values[d] = max(int(v), values.get(d, -1))
    for q, text in pairs:
        q = cleanid(q)
        if q in labels:
            check(q not in qs or qs[q] == text, f"Ambiguous query {q}")
            qs[q] = text
    missing = set(labels) - set(qs)
    check(not missing, f"Missing query texts: {sorted(missing)[:4]}")
    check(qs, "Empty judged split")
    return qs, labels

def questions(path, qs, rel, ids):
    path.mkdir(exist_ok=True, parents=True)
    n = 0
    with (path/"queries.jsonl").open('x',encoding="utf8") as qf, (path/"qrels.tsv").open('x',encoding="utf8") as rf:
        for q in ids:
            emit(qf, {"id":q, "text":qs[q]})
            for d, v in sorted(rel[q].items()):
                rf.write(f"{q}\t{d}\t{v}\n")
                n += 1
    return n

def split(qs, ndev):
    # Identical normalized queries stay in one split. Skip groups that do not fit.
    groups = {}
    for q, s in qs.items():
        groups.setdefault(" ".join(s.casefold().split()), []).append(q)
    key = lambda t: hashlib.sha256(("ir-v1:0:" + t).encode()).digest()
    dev, fit = [], []
    for s in sorted(groups, key=key):
        group = sorted(groups[s])
        (dev if len(dev)+len(group) <= ndev else fit).extend(group)
    check(len(dev) == ndev and fit, "Cannot form a complete grouped split")
    return fit,dev

def tsv(path, qrels=False):
    with path.open(encoding="utf8") as f:
        for line in f:
            if qrels:
                q, _, d, r = line.split()
                yield q,d,int(r)
            else:
                yield line.rstrip('\r\n').split('\t',1)

def ids_docs(ds):
    return ((d.doc_id, "", d.text) for d in ds.docs_iter())

def ids_questions(ds, seen=None):
    return load_questions(((q.query_id,q.text) for q in ds.queries_iter()),
                          ((r.query_id,r.doc_id,r.relevance) for r in ds.qrels_iter()), seen)

def train(root, local=None, toy=False):
    dest = root/"public"
    if done(dest):
        check(json.loads((dest/"manifest.json").read_text())['toy'] == toy, "Never mix toy and real data")
        return
    rows = []
    with stage(dest) as d:
        if toy:
            docs = [(str(i), "", v) for i,v in enumerate([
                "a blue mountain bicycle", "a red racing bicycle", "red apple fruit",
                "golden apple pie", "train arrival times", "railway station and train",
                "deep blue ocean", "apple tree", "mountain range", "blue racing car",
                "city subway map", "subway train timetable"])]
            pairs = [(str(i),q) for i,q in enumerate(["blue bike","racing bicycle","red apple",
                    "apple pie","train times","station","ocean blue","tree","mountain",
                    "racing car","metro map","subway train"])]
            qs, rel = load_questions(pairs, [(q,q,1) for q,_ in pairs]+[("4","11",1)])
            src = "Synthetic smoke fixture"
        elif local:
            docs = ((did,"",t) for did,t in tsv(local/"collection.tsv"))
            qs,rel = load_questions(tsv(local/"queries.train.tsv"),tsv(local/"qrels.train.tsv",True), rows)
            src = "MS MARCO v1 local TSV"
        else:
            import ir_datasets
            ds = ir_datasets.load("msmarco-passage/train/judged")
            qs,rel = ids_questions(ds, rows)
            docs = ids_docs(ds)
            src = "ir_datasets msmarco-passage/train/judged " + importlib.metadata.version("ir-datasets")
        n = corpus(d/"corpus.jsonl", docs, check_ms=not toy)
        fit, dev = split(qs, 4 if toy else 10000)
        nf = questions(d/"fit", qs,rel,fit)
        nd = questions(d/"dev", qs,rel,dev)
        if not toy:
            # The official qrels.train.tsv has 532,761 rows, 10 of them exact repeats: 532,751 distinct pairs.
            check((n,len(qs),len(rows),nf+nd)==(8841823,502939,532761,532751),
                  f"Expected MS MARCO v1. Got {n} passages, {len(qs)} queries, {len(rows)} qrels rows, {nf+nd} distinct pairs")
        manifest(d, corpus="ms", source=src, toy=toy, seed=0, docs=n, fit=len(fit), dev=len(dev),
                 fit_qrels=nf, dev_qrels=nd, split="ir-v1:0: normalized query groups, SHA-256")
    print("Prepared",dest,n,"passages,",len(fit),"fit,",len(dev),"dev")

def get_beir(root, name):
    archive = root/"cache"/(name+".zip")
    archive.parent.mkdir(parents=True,exist_ok=True)
    if not archive.exists():
        url = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/"+name+".zip"
        tmp = archive.with_suffix(".zip.part")
        cmd = ["curl","-fL","--retry","4","--connect-timeout","60","-o",str(tmp)]
        result = subprocess.run(cmd+["-C","-",url])
        if result.returncode in (33, 36) or (result.returncode==0 and digest(tmp,"md5")!=BEIR[name]):
            subprocess.run(cmd+[url], check=True)
        elif result.returncode:
            result.check_returncode()
        check(digest(tmp,"md5")==BEIR[name], "BEIR checksum mismatch. Inspect " + str(tmp))
        tmp.rename(archive)
    else:
        check(digest(archive,"md5")==BEIR[name], "BEIR checksum mismatch. Inspect " + str(archive))
    return archive

def beir_rows(z, suffix):
    candidates = [x for x in z.namelist() if (x==suffix or x.endswith("/"+suffix)) and "__MACOSX" not in x]
    check(len(candidates)==1, "Missing or ambiguous "+suffix)
    with z.open(candidates[0]) as raw, io.TextIOWrapper(raw,encoding="utf-8-sig") as f:
        if suffix.endswith(".tsv"):
            for row in csv.DictReader(f,delimiter="\t"):
                yield row["query-id"], row["corpus-id"], int(row["score"])
        else:
            for line in f:
                rec = json.loads(line)
                if suffix.startswith("queries"):
                    yield rec["_id"],rec["text"]
                else:
                    yield rec["_id"],rec.get("title"),rec.get("text")

def save_corpus(root,cid,docs,source):
    target=root/"private"/"corpora"/cid
    if not done(target):
        with stage(target) as tmp:
            n = corpus(tmp/"corpus.jsonl",docs)
            manifest(tmp,corpus=cid,docs=n,source=source)

def task(root,name,cid,qs,rel,source,threshold=1,exclude=None):
    with stage(root/"private"/"tests"/name) as tmp:
        n = questions(tmp,qs,rel,sorted(qs))
        if exclude:
            put(tmp/"exclude.json",exclude)
        manifest(tmp,corpus=cid,source=source,queries=len(qs),qrels=n,threshold=threshold,
                 remove_self=name.startswith('beir-'))
    print("Prepared",name,len(qs),"queries",flush=True)

def one(root,name,revision=None):
    if done(root/"private"/"tests"/name):
        return
    print("Preparing",name,flush=True)
    if name in MS:
        import ir_datasets
        part,count=MS[name]
        src="msmarco-passage/"+part
        qs,rel=ids_questions(ir_datasets.load(src))
        check(len(qs)==count, "Wrong query count for "+name)
        task(root,name,"ms",qs,rel,src,1 if name=="msmarco" else 2)
    elif name.startswith("beir-"):
        key = name[5:]
        with zipfile.ZipFile(get_beir(root,key)) as z:
            src = f"BEIR {key} md5 {BEIR[key]}"
            save_corpus(root,name,beir_rows(z,"corpus.jsonl"),src)
            qs,rel=load_questions(beir_rows(z,"queries.jsonl"),beir_rows(z,"qrels/test.tsv"))
            task(root,name,name,qs,rel,src)
    elif name.startswith("lotte-"):
        import ir_datasets
        _,domain,kind = name.split("-")
        src = f"lotte/{domain}/test/{kind}"
        ds=ir_datasets.load(src)
        save_corpus(root,"lotte-"+domain,ids_docs(ds),f"lotte/{domain}/test")
        task(root,name,"lotte-"+domain,*ids_questions(ds),src)
    elif name.startswith("bright-"):
        from datasets import load_dataset
        from huggingface_hub import HfApi
        key=name[7:]
        pin=root/"private"/"bright-revision.txt"
        pin.parent.mkdir(parents=True,exist_ok=True)
        if not pin.exists():
            sha=HfApi().dataset_info("xlangai/BRIGHT",revision=revision).sha
            pin.write_text(sha+"\n")
        sha=pin.read_text().strip()
        check(not revision or revision==sha, f"This root uses BRIGHT revision {sha}")
        src="xlangai/BRIGHT@"+sha
        def get(cfg):
            return load_dataset("xlangai/BRIGHT",cfg,split=key,revision=sha,streaming=True)
        save_corpus(root,name,((row["id"],"",row["content"]) for row in get("documents")),src)
        examples=list(get("examples"))
        qs,rel=load_questions(((r["id"],r["query"]) for r in examples),
                              ((r["id"],d,1) for r in examples for d in r["gold_ids"]))
        check(len(qs)==len(examples),"Unexpected duplicate or unjudged BRIGHT queries")
        exclude={str(r["id"]):[str(x) for x in r["excluded_ids"] if x and x!="N/A"] for r in examples}
        task(root,name,name,qs,rel,src,exclude=exclude)
    else:
        raise ValueError(name)

def toy(root):
    train(root,toy=True)
    if done(root/"private"/"tests"/"toy"):
        return
    qs,rel=load_questions([("4","red bicycle"),("t","apple tree")],
                          [("4","1",3),("4","0",1),("t","7",2)])
    task(root,"toy","ms",qs,rel,"Synthetic fixture",threshold=2)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--sets",nargs="+",default=["train"],help="train, ms, beir13, lotte, bright, individual names or toy")
    p.add_argument("--local-ms",type=Path,help="Directory with collection.tsv, queries.train.tsv and qrels.train.tsv")
    p.add_argument("--bright-revision",help="HF commit SHA, pinned at first BRIGHT download by default")
    p.add_argument("--list",action="store_true")
    a=p.parse_args()
    if a.list:
        print(json.dumps(SUITES,indent=2))
        return
    root=a.root.resolve()
    root.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("IR_DATASETS_HOME",str(root/"cache"/"ir_datasets"))
    os.environ.setdefault("HF_HOME",str(root/"cache"/"hf"))
    if a.sets==["toy"]:
        toy(root)
        return
    tasks=expand([k for k in a.sets if k!="train"])
    if (root/"public"/"manifest.json").is_file():
        check(not json.loads((root/"public"/"manifest.json").read_text())['toy'],"Use a different root for toy data")
    if "train" in a.sets:
        train(root,a.local_ms)
    for name in tasks:
        one(root,name,a.bright_revision)

if __name__=="__main__":
    main()
