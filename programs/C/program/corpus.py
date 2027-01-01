"""Corpus arrays: forward index aligned to the model vocabulary, stems, document frequencies, postings, question tokens."""
from base import *
import re
MONTHS='january february march april june july august september october november december jan feb mar apr jun jul aug sep sept oct nov dec'.split()
VERBS='is are was were has have had can will would may might could should must does do did means mean refers refer includes include contains contain became become becomes began provides provide helps help causes cause occurs occur makes make requires require takes take gives give'.split()
def symbol_class(words):
    """1 short number, 2 year, 3 long number, 4 month, 0 other"""
    m=set(MONTHS); o=np.zeros(len(words),np.uint8)
    for i,w in enumerate(words):
        c=w[:1]
        if '0'<=c<='9':
            if w.isdigit(): o[i]=2 if len(w)==4 and w[0] in '12' and w[1] in '890' else 1 if len(w)<=3 else 3
            elif re.fullmatch(r'[0-9.]+',w): o[i]=1
        elif w in m: o[i]=4
    return o
class Corpus:
    def __init__(s,lib,d,words=None,search_only=False):
        d=Path(d); s.lib=lib; s.dir=d; r=lambda n,t:np.fromfile(d/n,t)
        s.tok=r('tok.bin',np.uint32); s.off=r('off.bin',np.int64); s.flg=r('flg.bin',np.uint8); s.unit=r('unit.bin',np.uint32); s.nu=len(s.off)-1
        s.words=open(d/'voc.txt',encoding='utf8',newline='\n').read().split('\n')[:-1]; s.s1,s.d1=idmap(stem_words(lib,s.words,1)); s.s2,s.d2=idmap(stem_words(lib,s.words,2)); s.sid={w:i for i,w in enumerate(s.words)}; s.cls=symbol_class(s.words); s.nt=len(s.d1)
        if not search_only: s.fmt=r('fmt.bin',np.uint64); s.sty=r('sty.bin',np.uint8); s.hash=r('hash.bin',np.uint64); s.cf=r('cf.bin',np.uint32); s.nd=len(s.hash)
    def postings(s):
        L=s.lib; s.ptr=np.zeros(s.nt+1,np.int64); n=L.inv_count(p(s.tok),p(s.off),s.nu,p(s.s1),s.nt,p(s.ptr),T); s.doc=np.empty(n,np.uint32); s.tf=np.empty(n,np.uint8); s.dl=np.empty(s.nu,np.uint32); L.inv_fill(p(s.tok),p(s.off),s.nu,p(s.s1),s.nt,p(s.ptr),p(s.doc),p(s.tf),p(s.dl),T); s.df1=np.diff(s.ptr); return s
    def questions(s,texts):
        w,_,o=words_of(s.lib,texts); return o.astype(np.int64),s.alive(np.array([s.sid.get(x,NO) for x in w],np.uint32))
    def alive(s,t):
        """drop words that no passage of this corpus contains and that have no learned translation"""
        d=getattr(s,'dead',None); return t if d is None else np.where((t!=NO)&d[s.s1[np.where(t==NO,0,t)]],NO,t).astype(np.uint32)
    def bind(s):
        """hand the arrays to the native kernels"""
        L=s.lib; verb=np.zeros(len(s.words),np.uint8); verb[[s.sid[x] for x in VERBS if x in s.sid]]=1; s.verb=verb; L.hold['corpus']=s
        L.fx_init(p(s.tok),p(s.off),p(s.flg),p(s.s1),p(s.s2),p(s.idf),s.nu); L.p2_init(p(s.tok),p(s.off),p(s.flg),p(s.s1),p(s.s2),p(s.cls),p(s.idf),8000); L.p2_fmt(p(s.fu)); return s
def idf_of(df,n): return np.log(1+(n-df+.5)/(df+.5)).astype(np.float32)
PRIOR=2000.
def blended_idf(c,df0,n0):
    """document share of a stem in the current corpus, smoothed by its share in the training corpus as if PRIOR passages had been seen; identical to idf_of on the training corpus itself"""
    a=np.zeros(c.nt); m=min(len(df0),c.nt); a[:m]=df0[:m]/n0; return idf_of((c.df1+PRIOR*a)*(c.nu/(c.nu+PRIOR)),c.nu)
TRAINING,SERVING=(200,200,110),(120,80,45)      # texts longer than the first number of tokens are cut into windows of the second, starting every third
def analyse(lib,src,out,windows,preset=''):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); b=preset.encode(); n=lib.analyse(os.fsencode(src),os.fsencode(out),b,len(b),*windows,T)
    if n<=0: raise RuntimeError('corpus analysis failed')
    return n
