"""Verify supplied code and instructions against the operator's copy."""
from pathlib import Path
from core import require,sha,read
import seal

BASE=Path(__file__).resolve().parents[1]

def verify(session):
    saved=seal.verify(session)
    arm=read(session/"resources.json")["prompt"]
    require(arm in ("seed","base","extended","revised"),"Bad prompt name")
    src=BASE/"agent"
    files={x:src/x for x in ("lbg.md","task.md","api.md")}
    files["prompt.md"]=BASE/"prompts"/(arm+".md")
    files["explore-policy/SKILL.md"]=(src if arm=="revised" else src/"original")/"explore-policy/SKILL.md"
    for p in (src/"tools").glob("*.py"):
        files["tools/"+p.name]=p
    for f,p in files.items():
        require(saved["files"].get(f)==sha(p),"Operator resource changed: "+f)
    return saved
