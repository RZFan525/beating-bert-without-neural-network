"""Questions joined with their labelled units."""
from corpus import *
class Labels:
    """questions with their labelled units; ids are only used to join files"""
    def __init__(s,c,train):
        qs=list(jsonl(Path(train)/'queries.jsonl')); ix={q['id']:i for i,q in enumerate(qs)}; s.texts=[q['text'] for q in qs]; rel=[]
        with open(Path(train)/'qrels.tsv',encoding='utf8') as f:
            for l in f:
                a=l.rstrip('\n').split('\t')
                if len(a)==3 and int(a[2])>0 and a[0] in ix: rel.append((ix[a[0]],a[1]))
        need={d for _,d in rel}; b=(c.dir/'ids.bin').read_bytes(); o=np.fromfile(c.dir/'idoff.bin',np.int64).tolist(); pos={}
        for i in range(len(o)-1):
            x=b[o[i]:o[i+1]].decode('utf8')
            if x in need: pos[x]=i
        first=np.searchsorted(c.unit,np.arange(c.nd+1)); s.g=[[] for _ in qs]
        for i,d in rel:
            if d in pos: s.g[i]+=range(first[pos[d]],first[pos[d]+1])
        s.g=[np.array(sorted(set(x)),np.uint32) for x in s.g]; s.ok=np.flatnonzero([len(x)>0 for x in s.g]); s.rows=len(rel)
