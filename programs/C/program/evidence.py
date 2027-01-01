"""Additive evidence for one (question, passage) pair: role, coverage, aboutness, askability, translation, alignment, wording/format blocks, ownership. One ridge conditional logit."""
from blocks import *
from page import *
NB=15; OWN=4; NBL=4; SIB=4; LATE=NBL+Page.DIM+SIB      # bins per dense column; ownership columns; residual blocks; columns on the owners of near-duplicate siblings; columns that only the final decision sees (the blocks, the page around the unit, the owners of siblings)
def question_format(lib,texts):
    b=[t.encode('utf8','replace') for t in texts]; o=np.zeros(len(b)+1,np.int64); np.cumsum([len(x) for x in b],out=o[1:]); m=np.empty(len(b),np.uint32); lib.fmt_qs(b''.join(b),p(o),len(b),p(m)); return m
def stem_sets(c,qo,qt):
    """distinct stems of every question, ascending"""
    n=len(qo)-1; row=np.repeat(np.arange(n,dtype=np.int64),np.diff(qo)); ok=qt!=NO; k=np.unique((row[ok]<<32)|c.s1[qt[ok]].astype(np.int64)); o=np.zeros(n+1,np.int64); np.cumsum(np.bincount(k>>32,minlength=n),out=o[1:]); return o,(k&0xffffffff).astype(np.uint32)
class Owned:
    """questions that labelled passages were chosen for. A passage is recognised by a fingerprint of its own text, never by its id"""
    FILES=('h','po','pq','qo','qt','key')
    @staticmethod
    def learn(c,qo,qt,g,ids,keys):
        s=Owned(); rows=np.repeat(np.arange(len(ids)),[len(g[i]) for i in ids]); s.h,inv=np.unique(c.hash[c.unit[np.concatenate([g[i] for i in ids])]],return_inverse=True); o=np.argsort(inv,kind='stable'); s.po=np.zeros(len(s.h)+1,np.int64); np.cumsum(np.bincount(inv),out=s.po[1:]); s.pq=rows[o].astype(np.uint32); s.qo,s.qt=stem_sets(c,*pick(qo,qt,ids)); s.key=keys[ids].astype(np.uint64); return s
    def save(s,f): np.savez(f,**{k:getattr(s,k) for k in s.FILES})
    @staticmethod
    def load(f): z=np.load(f); s=Owned(); [setattr(s,k,z[k]) for k in s.FILES]; return s
    def locate(s,c):
        """owner lists per unit of the current corpus"""
        j=np.minimum(np.searchsorted(s.h,c.hash),len(s.h)-1); ok=s.h[j]==c.hash; o=np.where(ok,j,-1)[c.unit]; n=np.where(o>=0,np.diff(s.po)[o],0); uo=np.zeros(c.nu+1,np.int64); np.cumsum(n,out=uo[1:]); k=np.flatnonzero(n); l=[s.pq[s.po[a]:s.po[a+1]] for a in o[k]]; return uo,(np.concatenate(l) if l else np.zeros(0,np.uint32)).astype(np.uint32)
    SHARE=.15; CAP=16
    @staticmethod
    def siblings(c,uo):
        """units that repeat a good part (6-grams) of a labelled unit: (offsets, rows of the labelled units, overlap)"""
        L=c.lib; lab=np.flatnonzero(np.diff(uo)).astype(np.uint32); h=L.sib_make(p(c.tok),p(c.off),c.nu,p(lab),len(lab),Owned.SHARE,Owned.CAP,T); n=L.sib_n(h); o=np.empty(c.nu+1,np.int64); l=np.empty(n,np.uint32); f=np.empty(n,np.float32); L.sib_get(h,p(o),p(l),p(f)); return o,l,f
    def related(s,c,so,st,sk,n,co,cd):
        """how alike the question is to the owners of a candidate's near-duplicate siblings: overlap x likeness of the best one, its likeness, the overlap, the number of owners; zero without such siblings"""
        o=np.empty((len(cd),SIB),np.float32); c.lib.sib_own(p(s.so),p(s.sl),p(s.sf),p(s.lo),p(s.lq),p(s.qo),p(s.qt),p(s.w),p(s.key),p(so),p(st),p(sk),n,p(co),p(cd),p(o),SIB,T); return o
    LEVELS=np.array([.2,.35,.5,.65,.8,.95],np.float32); GAP=4
    def gap(s,c,so,st,sk,n,co,cd):
        """one-hot table of the most similar owner: words of the question it lacks x words of its own the question lacks, then the level of similarity"""
        z=np.empty((len(cd),2),np.int32); c.lib.own_gap(p(s.uo),p(s.uq),p(s.qo),p(s.qt),p(s.w),p(s.key),p(so),p(st),p(sk),n,p(co),p(cd),p(s.LEVELS),len(s.LEVELS)+1,s.GAP,p(z),T); m=(s.GAP+1)**2; o=np.zeros((len(cd),m+len(s.LEVELS)+1),np.float32); r=np.flatnonzero(z[:,0]>=0); o[r,z[r,0]]=1; o[r,m+z[r,1]]=1; return o
    def bind(s,c,uo,uq,sib=None):
        s.so,s.sl,s.sf=s.siblings(c,uo) if sib is None else sib; s.lo,s.lq=pick(uo,uq,np.flatnonzero(np.diff(uo))); s.uo,s.uq=uo,uq; s.w=np.maximum(c.idf,.3).astype(np.float32); c.lib.hold['owned']=s; return s
    def features(s,c,so,st,sk,n,co,cd): o=np.empty((len(cd),OWN),np.float32); c.lib.own(p(s.uo),p(s.uq),p(s.qo),p(s.qt),p(s.w),p(s.key),p(so),p(st),p(sk),n,p(co),p(cd),p(o),OWN,T); return o
def soft_columns(c,sp_,tr,qo,qt,n,co,cd): o=np.empty((len(cd),10),np.float32); c.lib.soft(p(c.tok),p(c.off),p(c.flg),p(c.s1),p(c.idf),*tr.args(),c.nt,p(sp_.V1),128,len(sp_.V1),p(sp_.W),sp_.W.shape[1],len(sp_.W),p(qo),p(qt),n,p(co),p(cd),p(o),T); return o
class Questions:
    """everything read from the question text"""
    def __init__(s,c,texts,fix=None): s.o,s.t=c.questions(texts) if fix is None else fix(c,texts); s.fm=question_format(c.lib,texts); s.key=np.zeros(len(texts),np.uint64); s.n=len(texts)      # key: row + 1 of a training question, 0 for any other text
    def part(s,ids): q=object.__new__(Questions); q.o,q.t=pick(s.o,s.t,ids); q.fm=s.fm[ids]; q.key=s.key[ids]; q.n=len(ids); return q
    def split(s,r):
        """one question repeated for r candidate chunks"""
        q=object.__new__(Questions); m=len(s.t); q.o=np.arange(r+1,dtype=np.int64)*m; q.t=np.tile(s.t,r); q.fm=np.repeat(s.fm,r); q.key=np.repeat(s.key,r); q.n=r; q.one=s; return q
class Reader:
    """computes the dense columns [pattern, term, relation, evidence block, page(8), owners of siblings(4)] soft(10) first(1) expected(6) alignment(8) owned(4) for a batch of questions; those in brackets only with blocks"""
    def __init__(s,c,sp_,tr,ex,al,asked,ow,bl=(),pg=None): s.c,s.sp,s.tr,s.ex,s.al,s.asked,s.ow,s.bl,s.pg=c,sp_,tr,ex,al,asked,ow,bl,pg
    def columns(s,q,co,cd,first):
        c=s.c; n=q.n; one=getattr(q,'one',None); z=q if one is None else one; so,st=stem_sets(c,z.o,z.t); a=[]
        rep=(lambda o,x:(o,x)) if one is None else (lambda o,x:(np.arange(n+1,dtype=np.int64)*len(x),np.tile(x,n))); so,st=rep(so,st); base=[soft_columns(c,s.sp,s.tr,q.o,q.t,n,co,cd),first[:,None],s.ex.features(c,q.o,q.t,n,co,cd),s.al.features(c,s.tr,s.asked,q.o,q.t,n,co,cd),s.ow.features(c,so,st,q.key,n,co,cd)]
        if s.bl:
            wo,wi,_,_=wording(c,z.o,z.t,np.arange(z.n),z.fm,s.bl[0].feat); xo,xi=rep(wo,wi); a=[s.bl[0].score(c,q.o,q.t,n,co,cd,xo,xi)[:,None]]+[b.score(c,q.o,q.t,n,co,cd)[:,None] for b in s.bl[1:3]]
            if len(s.bl)>3: eo,ei,_=with_classes(c,z.o,z.t,np.arange(z.n),wo,wi,s.bl[0].Fq,s.bl[3].qf); eo,ei=rep(eo,ei); a.append(s.bl[3].score(c,q,co,cd,np.ascontiguousarray(np.concatenate([a[0]*s.bl[3].scale]+base,1),np.float32),eo,ei)[:,None]); a+=[s.pg.features(c,s.tr,q.o,q.t,n,co,cd),s.ow.related(c,so,st,q.key,n,co,cd)]
        return np.ascontiguousarray(np.concatenate(a+base,1),np.float32)
class EvidenceBlock:
    """(wording features + word classes of the question) x bins of the additive model: how much each kind of evidence counts depends on how and about what kind of thing the question is asked"""
    def __init__(s,ed,scale,qf,M=None): s.ed,s.scale,s.qf,s.M=ed,float(scale),qf,M
    def words(s,c,q,feat): r=np.arange(q.n); xo,xi,_,n0=wording(c,q.o,q.t,r,q.fm,feat); return with_classes(c,q.o,q.t,r,xo,xi,n0,s.qf)
    def design(s,c,q,o,A,w):
        """rows of the additive model without their linear terms; A holds the pattern column and the base columns, w the question features"""
        k=type('X',(),{})(); k.o=o; R_=Rows(c,q,o.co,o.cd,A,s.ed); k.F=R_.m; k.uo=np.arange(o.n+1,dtype=np.int64); k.ub=o.co.copy(); k.xo,k.xi,k.Fq=w; nb=s.ed.shape[1]; k.ro=np.zeros(len(o.cd)+1,np.int64); c.lib.fx_onehot(R_.h,nb,p(k.ro),None,T); k.ri=np.empty(k.ro[-1],np.uint32); c.lib.fx_onehot(R_.h,nb,p(k.ro),p(k.ri),T); R_.close(); return k
    def score(s,c,q,co,cd,A,xo,xi): L=c.lib; o=np.empty(len(cd),np.float32); L.fx_aux(p(A),A.shape[1],s.ed.shape[1],p(s.ed)); L.fx_fmt(p(c.fu),p(q.fm)); L.fx_evidence(p(q.o),p(q.t),q.n,p(co),p(cd),p(xo),p(xi),p(s.M),s.M.shape[1],p(o),T); L.fx_aux(None,0,0,None); L.fx_fmt(None,None); return o
def quantiles(A): return np.stack([np.quantile(A[:,k],np.linspace(0,1,NB+2)[1:-1]) for k in range(A.shape[1])]).astype(np.float32)
def sparse_edges(A):
    """columns that are zero for nearly all rows: one bin for zero, the other edges from the rest"""
    x=[a[a>0] for a in A.T]; return np.stack([np.r_[1e-6,np.quantile(v if len(v) else np.ones(1),np.linspace(0,1,NB+1)[1:-1])] for v in x]).astype(np.float32)
def edges(A):
    """ownership columns are zero for nearly all rows"""
    return np.concatenate([quantiles(A[:,:-OWN]),sparse_edges(A[:,-OWN:])])
class Rows:
    """stored sparse rows of the additive model for a training pool"""
    def __init__(s,c,q,co,cd,A,ed): L=c.lib; s.L=L; s.co=co; s.n=q.n; z=np.zeros(len(cd),np.float32); L.fx_aux(p(A),A.shape[1],ed.shape[1],p(ed)); L.fx_fmt(p(c.fu),p(q.fm)); s.h=L.fx_make(p(q.o),p(q.t),q.n,p(co),p(cd),p(z),T); s.m=L.fx_dim()+A.shape[1]*(NB+2); L.fx_aux(None,0,0,None); L.fx_fmt(None,None)
    def score(s,w): o=np.empty(s.co[-1],np.float32); s.L.fx_score(s.h,p(w),p(o),T); return o
    def close(s): s.L.fx_free(s.h); s.h=None
def direct(c,q,co,cd,A,ed,w): L=c.lib; o=np.empty(len(cd),np.float32); L.fx_aux(p(A),A.shape[1],ed.shape[1],p(ed)); L.fx_fmt(p(c.fu),p(q.fm)); L.fx_direct(p(q.o),p(q.t),q.n,p(co),p(cd),p(w),p(o),T); L.fx_aux(None,0,0,None); L.fx_fmt(None,None); return o
GRID=np.array([0,.05,.1,.2,.35,.5,.7,.85,1,1.25,1.6,2.,2.6,3.5,5.])
def newton(parts,lam=40.,centre=None,it=10,tol=1e-4,name='additive model',mu=0.,fresh=None):
    """conditional logit over one or more row sets (rows, labels, log importance offsets), optionally tilted by mu x the smoothed reciprocal rank, ridge (one strength, or one per weight) centred at `centre` (default 0): Newton direction from the full curvature matrix by Cholesky, line search on the true objective.
    fresh: number of first steps that compute the curvature anew (default: all); later steps keep the last one and cost one gradient pass"""
    m=parts[0][0].m; z0=np.zeros(m) if centre is None else centre; w=z0.copy(); parts=[(R_,y.astype(np.uint8),lo.astype(np.float32)) for R_,y,lo in parts]; n=sum(R_.n for R_,_,_ in parts); s0=[R_.score(w) for R_,_,_ in parts]; h=np.empty((m,m)); gi=np.empty(m); lam=np.broadcast_to(np.asarray(lam,float),(m,))
    for k in range(it):
        g=np.zeros(m); new=fresh is None or k<fresh; hp=p(h) if new else None
        if new: H=np.zeros((m,m)); H[np.diag_indices(m)]=lam
        for R_,y,lo in parts:
            R_.L.fx_newton(R_.h,p(w),p(y),p(lo),m,p(gi),hp,T); g+=gi
            if new: H+=h
            if mu:
                R_.L.fx_rr(R_.h,p(w),p(y),p(lo),m,WIDTH,p(gi),hp,T); g+=mu*gi
                if new: H+=mu*h
        if new: cf=sl.cho_factor(H,overwrite_a=True,check_finite=False)
        e=w-z0; g+=lam*e; d=-sl.cho_solve(cf,g,check_finite=False); s1=[R_.score(d) for R_,_,_ in parts]; J=((lam*e)@e+2*GRID*((lam*e)@d)+GRID**2*((lam*d)@d))/2; u=np.empty(len(GRID))
        for (R_,y,lo),a,b in zip(parts,s0,s1):
            R_.L.fx_line(p(a),p(b),p(y),p(lo),p(R_.co),R_.n,p(GRID),len(GRID),p(u),T); J=J+u
            if mu: R_.L.fx_rrline(p(a),p(b),p(y),p(lo),p(R_.co),R_.n,WIDTH,p(GRID),len(GRID),p(u),T); J=J+mu*u
        j=int(np.argmin(J)); al=GRID[j]
        if 0<j<len(GRID)-1: z=np.polyfit(GRID[j-1:j+2],J[j-1:j+2],2); al=float(np.clip(-z[1]/(2*z[0]),GRID[j-1],GRID[j+1])) if z[0]>0 else al
        w=w+al*d; s0=[R_.score(w) for R_,_,_ in parts]; say(f'  {name} step {k}: objective/question {J[0]/n:.4f} -> {J[j]/n:.4f}, step {al:.2f}')
        if J[0]-J[j]<tol*n: break
    return w
def spread(parts,w,mu,g=np.arange(.5,12.01,.1)):
    """the factor at which the scores of w minimise the tilted objective: a rank objective wants a wider spread than the likelihood"""
    J=np.zeros(len(g)); u=np.empty(len(g))
    for R_,y,lo in parts:
        y=y.astype(np.uint8); lo=lo.astype(np.float32); x=R_.score(w); z=np.zeros_like(x); R_.L.fx_line(p(z),p(x),p(y),p(lo),p(R_.co),R_.n,p(g),len(g),p(u),T); J+=u
        if mu: R_.L.fx_rrline(p(z),p(x),p(y),p(lo),p(R_.co),R_.n,WIDTH,p(g),len(g),p(u),T); J+=mu*u
    a=round(float(g[J.argmin()]),1); say(f'  best factor of the centre for mu {mu:.0f}: {a}'); return a
def make_pool(od,os_,g,ids,strata,rng,x=None):
    """for every question: labelled candidates of its list, the best strata[0] others and samples of deeper ranks with log importance offsets.
    Ranks follow the first stage, or for the first x.shape[1] candidates the better score x, which then also is the offset. The pool keeps the first-stage margin of every row"""
    I_,C_,Y,O,S,X=[],[],[],[],[],[]
    for r,i in enumerate(ids):
        z=od[r]; m=int((z!=NO).sum()); z=z[:m]; s=os_[r,:m]-os_[r,0]; h=np.isin(z,g[i])
        if not h.any(): continue
        a=np.flatnonzero(~h); n=0 if x is None else int((a<x.shape[1]).sum())
        if n: a[:n]=a[:n][np.argsort(-x[r][a[:n]],kind='stable')]
        k=[np.flatnonzero(h)]; o=[np.zeros(len(k[0]),np.float32)]
        for lo_,hi,cnt in strata:
            b=a[lo_:hi]; t=min(cnt,len(b))
            if t: k.append(b if t==len(b) else b[rng.permutation(len(b))[:t]]); o.append(np.full(t,np.log(len(b)/t),np.float32))
        k_=np.concatenate(k); I_.append(i); C_.append(z[k_]); S.append(s[k_]); O.append(np.concatenate(o)); y=np.zeros(len(k_),np.uint8); y[:len(k[0])]=1; Y.append(y)
        if x is not None: w=x.shape[1]; X.append(np.where(k_<w,x[r][np.minimum(k_,w-1)]-x[r][:m].max(),s[k_]))
    co,cd=csr(C_); f=np.concatenate(S).astype(np.float32); return Pool(np.array(I_),co,cd,np.concatenate(Y),np.concatenate(O),f if x is None else np.concatenate(X).astype(np.float32),f)
def reciprocal(co,cd,s,gold,k=10):
    r=np.zeros(len(co)-1)
    for i in range(len(r)): a,b=co[i],co[i+1]; o=np.lexsort((cd[a:b],-s[a:b]))[:k]; h=np.flatnonzero(np.isin(cd[a:b][o],gold[i])); r[i]=1/(h[0]+1) if len(h) else 0
    return r
