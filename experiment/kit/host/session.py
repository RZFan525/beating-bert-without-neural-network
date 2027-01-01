"""Create a fresh, self-contained development directory. Never copy the vault."""
import argparse
from pathlib import Path
import shutil
import sys

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/"agent/tools"))
from core import require,read,sha,tree,save
from audit import verify

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--prompt",choices=["seed","base","extended","revised"],default="seed")
    p.add_argument("--start",help="bm25 or a sealed session directory")
    p.add_argument("--mode",choices=["copy","link","mount"],default="copy")
    p.add_argument("--hours",type=float,help="Common wall-clock budget in hours per session")
    p.add_argument("--note",default="",help="Local hardware, storage or scheduler limits")
    p.add_argument("--p95-ms",type=float,help="Optional dev P95 cap set in advance")
    a=p.parse_args()
    source=a.root.resolve()/"public"
    dest=a.out.resolve()
    require((source/"manifest.json").is_file(),"Prepare --sets train or toy first")
    require(dest!=a.root.resolve() and a.root.resolve() not in dest.parents,"Keep session outside data storage")
    require(not dest.exists(),"Use a new workspace")
    require(bool(a.start)==(a.prompt!="seed"),"Seed starts empty. Other prompts need --start bm25 or --start PATH")
    require(a.hours is None or a.hours>0,"Hours must be positive")
    require(a.p95_ms is None or a.p95_ms>0,"Latency must be positive")
    start=None
    if a.start=="bm25":
        start=BASE/"agent/baseline"
    elif a.start:
        prev=Path(a.start).resolve()
        require(verify(prev)["data"]==sha(source/"manifest.json"),"Starting recipe trained under a different split")
        start=prev/"choice"
    dest.mkdir(parents=True)
    for f in ["lbg.md","task.md","api.md"]:
        shutil.copyfile(BASE/"agent"/f,dest/f)
    shutil.copyfile(BASE/"prompts"/(a.prompt+".md"),dest/"prompt.md")
    for name in ["explore-policy","tools"]:
        folder=BASE/"agent"
        if name=="explore-policy" and a.prompt!="revised":
            folder=folder/"original"
        shutil.copytree(folder/name,dest/name,ignore=shutil.ignore_patterns("__pycache__","*.pyc",".DS_Store"))
    if start:
        shutil.copytree(start,dest/"start",ignore=shutil.ignore_patterns("__pycache__","*.pyc",".DS_Store"))
    if a.mode=="copy":
        shutil.copytree(source,dest/"data")
        for f in (dest/"data").rglob("*"):
            if f.is_file():
                f.chmod(0o444)
    elif a.mode=="link":
        (dest/"data").symlink_to(source,target_is_directory=True)
    else:
        (dest/"data").mkdir()
        print("Bind-mount read-only",source,"at",dest/"data")
    resources={"prompt":a.prompt,"hours":a.hours,"p95_ms_cap":a.p95_ms,"hardware_notes":a.note,
               "seed":0,"toy":read(source/"manifest.json")["toy"],"public_hash":sha(source/"manifest.json"),
               "start":tree(dest/"start") if start else None}
    save(dest/"resources.json",resources)
    print("Session:",dest)
    print("Send the contents of prompt.md in a new session. Expose ONLY this directory.")
    if resources["toy"]:
        print("Synthetic fixture only. Do not treat as a research trial.")

if __name__=="__main__":
    main()
