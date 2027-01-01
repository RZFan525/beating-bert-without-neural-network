"""Offline integration test using synthetic fixtures. No downloads and no research results."""
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import zipfile
import math

BASE=Path(__file__).resolve().parents[1]
sys.path[0:0]=[str(BASE/"agent/tools"),str(BASE/"host")]
import download
import core
from suites import BEIR

def check(condition, msg):
    if not condition:
        raise AssertionError(msg)

def cli(*args,cwd=BASE,fail=False):
    cmd=[sys.executable,"-B",*map(str,args)]
    print(">", " ".join(cmd),flush=True)
    r=subprocess.run(cmd,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    if (r.returncode==0)==fail:
        raise AssertionError(r.stdout)
    return r.stdout

def main():
    check(len(BEIR)==13,"BEIR suite")
    qs={'a':'Hello  World','b':'hello WORLD','c':'how','d':'who','e':'when'}
    fit,dev=download.split(qs,3)
    check(('a' in fit)==('b' in fit) and len(dev)==3,"Query group split")
    check(download.split(dict(reversed(list(qs.items()))),3)==(fit,dev),"Stable groups")
    row=core.metrics(['x','y','z'],{'x':1,'y':3,'a':2},2)
    wanted=(1+3/math.log2(3))/(3+2/math.log2(3)+.5)
    check(abs(row['ndcg10']-wanted)<1e-10 and row['mrr10']==.5 and row["recall100"]==.5,"TREC threshold")
    check(core.metrics([],{'a':1})['mrr10']==0,"Empty output")
    with TemporaryDirectory(prefix="ir-offline-") as tmp:
        t=Path(tmp)
        root=t/"vault"
        cli('host/download.py','--root',root,'--sets','toy')
        agent=t/"A"
        cli('host/session.py','--root',root,'--out',agent,'--prompt','revised','--start','bm25')
        check(not (agent/'private').exists() and not (agent/'data/private').exists(),"No hidden files")
        check((agent/'explore-policy/SKILL.md').is_file(),"Skill location")
        def run(*args,fail=False):
            return cli(*args,cwd=agent,fail=fail)
        run("tools/run.py","--code","start","--out","runs/probe","--limit",2)
        run("tools/run.py","--code","start","--out","runs/start","--reuse","runs/probe")
        choice=agent/'choice'
        choice.mkdir()
        # Deliberately tiny, exhaustive overlap baseline to exercise both code paths.
        (choice/'retriever.py').write_text(
            "import json,shutil\n"
            "def fit(corpus,train,out,seed):\n"
            "    (out/'n').write_text(str(sum(1 for _ in (train/'queries.jsonl').open())))\n"
            "def build(corpus,model,index): shutil.copyfile(corpus,index/'docs')\n"
            "def load(model,index):\n"
            "    docs=[json.loads(x) for x in (index/'docs').read_text().splitlines()]\n"
            "    def search(text,k):\n"
            "        score=lambda x:len(set(text.split()) & set(x['text'].split()))\n"
            "        return [x['id'] for x in sorted(docs,key=score,reverse=True)][:k]\n"
            "    return search\n")
        run("tools/run.py","--code","choice","--out","runs/bad-reuse","--reuse","runs/probe",fail=True)
        run("tools/run.py","--code","choice","--out","runs/final")
        run("tools/compare.py","runs/probe","runs/final","--out","pairs/invalid",fail=True)
        run("tools/compare.py","runs/start","runs/final","--out","pairs/check")
        run("tools/compare.py","runs/start","runs/final","--out","contrast")
        check((agent/"runs/final/model/n").read_text()=="8","Fit sees only 8 examples")
        for name in ["ideas","trials","freeze","report","next-skill"]:
            (agent/(name+'.md')).write_text("Synthetic interface test only.\n")
        run("tools/seal.py")
        run("tools/seal.py","--check")
        cli("host/choose.py",agent)
        cli("host/session.py","--root",root,"--out",t/"B","--start",agent,"--prompt","extended")
        cli("host/session.py","--root",root,"--out",t/"C","--prompt","seed")
        check(not (t/"C/start").exists() and not (t/"C/baseline").exists(),"Blank seed")
        check(core.tree(t/"B/start")==core.tree(choice),"Winner transfer")
        final=t/"blind"
        cmd=["host/final.py","--root",root,"--session",agent,"--out",final,"--sets","toy"]
        cli(*cmd)
        cli(*cmd,"--resume")
        check((final/"model/n").read_text()=="12","Full fit")
        check(core.read(final/"results/toy/metrics.json")["n"]==2,"Final coverage")
        (choice/"retriever.py").write_text("# modified after seal\n")
        run("tools/seal.py","--check",fail=True)
        # Use the official BEIR layout, with no network access.
        z=t/"mini/cache/scifact.zip"
        z.parent.mkdir(parents=True)
        with zipfile.ZipFile(z,'w') as arc:
            arc.writestr("scifact/corpus.jsonl",''.join(json.dumps(dict(_id=d,title="",text="A"))+'\n' for d in ['q','p','r']))
            arc.writestr("scifact/queries.jsonl",'{"_id":"q","text":"A"}\n{"_id":"train","text":"x"}\n')
            arc.writestr("scifact/qrels/test.tsv","query-id\tcorpus-id\tscore\nq\tp\t1\n")
        old=BEIR['scifact']
        BEIR['scifact']=download.digest(z,"md5")
        download.one(t/"mini","beir-scifact")
        BEIR["scifact"]=old
        split=t/"mini/private/tests/beir-scifact"
        corpus=t/"mini/private/corpora/beir-scifact/corpus.jsonl"
        index=t/"other-index"
        core.prepare(final/"submission","build",[corpus,final/"model"],index)
        sample=core.evaluate(final/"submission",final/"model",index,corpus,split,t/"other-run",meta=core.read(split/"manifest.json"))
        check(sample["mrr10"]==1 and sample["n"]==1,"BEIR self-ID filter and test-only queries")
        (split/"exclude.json").write_text('{"q":["r"]}')
        core.evaluate(final/"submission",final/"model",index,corpus,split,t/"other-run2",meta=core.read(split/"manifest.json"))
        check(next(core.jsonl(t/"other-run2/ranking.jsonl.gz"))["ids"]==['p'],"Exclusion list")
        invalid=t/"bad-code"
        invalid.mkdir()
        (invalid/"retriever.py").write_text("def load(m,i): return lambda q,k: ['x','x']\n")
        try:
            with tempfile_io(b'["x",2]\n') as r:
                core.execute(invalid,"search",[final/"model",index],stdin=r,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        except subprocess.CalledProcessError:
            pass
        else:
            raise AssertionError("Duplicate IDs should be rejected")
    print("PASS: synthetic data, split, metrics, C++ BM25, rebuild, probes, pairing, seal, next round, blind refit, resume, BEIR archive, filters and invalid outputs.")

def tempfile_io(buf):
    import tempfile
    f=tempfile.TemporaryFile()
    f.write(buf)
    f.seek(0)
    return f

if __name__=="__main__":
    main()
