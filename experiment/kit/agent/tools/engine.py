"""Single child process; prediction sees texts and depths, never qids or qrels via the API."""
import contextlib
import json
from pathlib import Path
from time import perf_counter_ns
import sys

def main():
    phase,folder,*args=sys.argv[1:]
    sys.path.insert(0,folder)
    wire=sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        import retriever
        if phase=="fit":
            corpus,train,out=map(Path,args)
            retriever.fit(corpus,train,out,0)
        elif phase=="build":
            retriever.build(*map(Path,args))
        elif phase=="search":
            search=retriever.load(*map(Path,args))
            for line in sys.stdin.buffer:
                text,k=json.loads(line)
                t=perf_counter_ns()
                docs=list(search(text,k))
                ns=perf_counter_ns()-t
                if len(docs)>k or any(type(d)!=str or not d for d in docs) or len(docs)!=len(set(docs)):
                    raise ValueError("Expected at most k distinct nonempty string IDs")
                wire.buffer.write((json.dumps([docs,ns],ensure_ascii=False,separators=(',',':'))+'\n').encode())
        else:
            raise ValueError(phase)
if __name__=="__main__":
    main()
