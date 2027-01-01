"""Developer-side freeze manifest. A checksum detects changes, not scientific validity."""
import argparse
from pathlib import Path
import sys
sys.dont_write_bytecode=True
from core import sha,tree,read,save,require

DOCS = ("ideas.md","trials.md","freeze.md","report.md","next-skill.md","prompt.md",
        "task.md","api.md","resources.json","explore-policy/SKILL.md","lbg.md")
def record(folder):
    files={f:sha(folder/f) for f in DOCS}
    require(all((folder/f).stat().st_size for f in DOCS),"Empty evidence file")
    for d in ("choice","tools","contrast","pairs"):
        for f,h in tree(folder/d).items():
            if f.endswith(".pyc") or "__pycache__" in f:
                raise ValueError(f"Move generated Python caches out of {d}")
            files[d+"/"+f]=h
    for d in ("runs/start","runs/final"):
        for f in ("ranking.jsonl.gz","per_query.jsonl","metrics.json"):
            files[d+"/"+f]=sha(folder/d/f)
    final=read(folder/"runs/final/metrics.json")
    start=read(folder/"runs/start/metrics.json")
    m=read(folder/"data/manifest.json")
    conf=read(folder/"resources.json")
    if conf["start"] is not None:
        require(conf["start"]==start["source"],"Supplied start source changed")
    require(sha(folder/"data/manifest.json")==conf["public_hash"],"Wrong public manifest")
    require(final["source"]==tree(folder/"choice"),"Final source changed after dev run")
    require(final["data"]==start["data"]==sha(folder/"data/manifest.json"),"Data mismatch")
    require(not final["probe"] and not start["probe"] and final["n"]==start["n"]==m["dev"],"Need two full dev runs")
    if (folder/"start").exists():
        require(tree(folder/"start")==start["source"],"Modified start code")
    a=read(folder/"contrast/comparison.json")
    require(a["before_run"]==files["runs/start/ranking.jsonl.gz"] and
            a["after_run"]==files["runs/final/ranking.jsonl.gz"] and a["n"]==m["dev"],"Incorrect final pairing")
    require(any(read(p)["before"]!=read(p)["after"] and read(p)["data"]==final["data"]
                for p in (folder/"pairs").glob("*/comparison.json")),"Need a paired experiment with changed code")
    return {"files":files,"score":{k:final[k] for k in ("mrr10","recall100","recall1000","p95_ms","toy")},
            "source":final["source"],"data":final["data"]}

def verify(d):
    require(read(d/"seal.json")==record(d),"Seal mismatch")
    return read(d/"seal.json")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    d=Path.cwd()
    if not a.check:
        save(d/"seal.json",record(d))
    print("Verified",verify(d)["score"])
