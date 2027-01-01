"""Bilinear residual blocks, each a ridge conditional logit fitted on top of an offset score.
pattern block:  (question wording + question format) x (symbol patterns of a passage in which matched terms are abstracted)
term block:     (one question term in its wording context) x (how the passage treats that term, where and how strongly it translates a missing one, and which words of the same kind appear instead or beside it)
relation block: (how the question connects two neighbouring content terms) x (how the passage connects them, or their translations)"""
from stage import *
import copy
class Pool:
    """candidate lists with positives, log importance offsets, an offset score and (optional) first-stage margins"""
    def __init__(s,ids,co,cd,y,lo,score,first=None): s.ids,s.co,s.cd,s.y,s.lo,s.s,s.f=ids,co,cd,y,lo,score,first; s.n=len(ids)
    def shifted(s,x): return Pool(s.ids,s.co,s.cd,s.y,s.lo,(s.s+x).astype(np.float32),s.f)
def posterior(o,s):
    """probability of every row, and (share of the row among the positives) - probability"""
    s=s.astype(np.float64)+o.lo; st=o.co[:-1]; q=np.repeat(np.arange(o.n),np.diff(o.co)); m=np.maximum.reduceat(s,st)[q]; e=np.exp(s-m); pr=e/np.add.reduceat(e,st)[q]; r=e*o.y; r=r/np.maximum(np.add.reduceat(r,st)[q],1e-300); return pr.astype(np.float32),(r-pr).astype(np.float32)
def nll(o,s): pr,_=posterior(o,s); return float(-np.log(np.maximum(np.add.reduceat(pr*o.y,o.co[:-1]),1e-30)).sum())
HM=1<<21
def wording(c,qo,qt,ids,fm,feat=None,minc=200,nfmt=30):
    """bias, stems, stem bigrams, first 1-3 stems, plus question-format flags -> CSR over the feature list"""
    rows=[];key=[]
    for r,i in enumerate(ids):
        z=qt[qo[i]:qo[i+1]]; s=np.where(z==NO,HM-2,c.s1[np.where(z==NO,0,z)]).astype(np.int64)+1; s=np.minimum(s,HM-1); k=[0]+s.tolist()+[(int(a)*HM+int(b))|(1<<60) for a,b in zip(s[:-1],s[1:])]
        for L_ in (1,2,3):
            if len(s)>=L_:
                h=L_
                for a in s[:L_]: h=(h*1000003+int(a))&((1<<59)-1)
                k.append(h|(1<<61))
        k=sorted(set(k)); rows.append(np.full(len(k),r)); key.append(np.array(k,np.int64))
    row=np.concatenate(rows); key=np.concatenate(key)
    if feat is None: u,n=np.unique(key,return_counts=True); feat=u[n>=minc]
    j=np.searchsorted(feat,key); j[j>=len(feat)]=0; ok=feat[j]==key; a,k=np.nonzero((fm[:,None]>>np.arange(1,nfmt,dtype=np.uint32)[None])&1); row=np.concatenate([row[ok],a]); j=np.concatenate([j[ok],len(feat)+k]); o=np.argsort(row,kind='stable'); xo=np.zeros(len(ids)+1,np.int64); np.cumsum(np.bincount(row,minlength=len(ids)),out=xo[1:]); return xo,j[o].astype(np.uint32),feat,len(feat)+nfmt-1
def class_wording(c,qo,qt,ids,feat=None,minc=200):
    """which distributional classes (1000 and 100 of them) the content words of a question belong to, the class of its rarest word, and that class together with the first word(s) -> (rows, columns) over the feature list"""
    sp_=c.sp; n=len(sp_.wc); rows=[];key=[]
    for r,i in enumerate(ids):
        z=qt[qo[i]:qo[i+1]]; w=z[z!=NO].astype(np.int64)
        if not len(w): continue
        v=c.idf[c.s1[w]]; m=np.minimum(w,n-1); j=int(np.argmax(v)); s0=int(c.s1[z[0]]) if z[0]!=NO else HM-2; s1=int(c.s1[z[1]]) if len(z)>1 and z[1]!=NO else HM-3; k=[]
        for u,(cl,none) in enumerate(((sp_.wc,1500),(sp_.ws,150))): a=np.where(w<n,cl[m].astype(np.int64),none); k+=[(1<<58)|(u<<40)|int(x) for x,y in zip(a,v) if y>2.2]; k+=[(1<<58)|(u<<40)|(1<<20)|int(a[j]),(1<<57)|(u<<40)|(s0<<12)|int(a[j])]
        k.append((1<<56)|(((s0*1000003)^s1)&((1<<40)-1))<<8|int(a[j])); k=sorted(set(k)); rows.append(np.full(len(k),r)); key.append(np.array(k,np.int64))
    row=np.concatenate(rows) if rows else np.zeros(0,np.int64); key=np.concatenate(key) if key else np.zeros(0,np.int64)
    if feat is None: u,n=np.unique(key,return_counts=True); return u[n>=minc]
    if not len(feat): return row[:0],row[:0]
    j=np.searchsorted(feat,key); j[j>=len(feat)]=0; ok=feat[j]==key; return row[ok],j[ok]
def with_classes(c,qo,qt,ids,xo,xi,n0,feat):
    """append the class features to the wording features of the same questions"""
    a,b=class_wording(c,qo,qt,ids,feat); row=np.concatenate([np.repeat(np.arange(len(ids)),np.diff(xo)),a]); j=np.concatenate([xi.astype(np.int64),n0+b]); o=np.argsort(row,kind='stable'); eo=np.zeros(len(ids)+1,np.int64); np.cumsum(np.bincount(row,minlength=len(ids)),out=eo[1:]); return eo,j[o].astype(np.uint32),n0+len(feat)
class PatternBlock:
    # 2 trigrams, 4 neighbourhood of matched terms, 8 opening words, 16 format, 32 best sentence, 64 classes of rare words, 128 left/right neighbourhood, 256 first sentence, 512 repeated symbols
    MODE=2|4|8|16|32|64|128|256|512
    def __init__(s,voc,feat,M=None): s.voc,s.feat,s.M=voc,feat,M; s.F=len(voc); s.Fq=len(feat)+29
    def bind(s,c): c.lib.hold['p2']=s; c.lib.p2_dict(p(s.voc),s.F); return s
    @staticmethod
    def vocabulary(c,qo,qt,o,F,nq=40000): so,st=pick(qo,qt,o.ids); n=min(nq,o.n); v=np.empty(F,np.uint64); F=c.lib.p2_vocab(p(so),p(st),n,p(o.co),p(o.cd),PatternBlock.MODE,F,p(v),T); return v[:F].copy()
    def design(s,c,qo,qt,fmq,o):
        L=c.lib; so,st=pick(qo,qt,o.ids); k=type('X',(),{})(); k.o=o; k.Fq,k.F=s.Fq,s.F; k.uo=np.arange(o.n+1,dtype=np.int64); k.ub=o.co.copy(); k.xo,k.xi,_,_=wording(c,qo,qt,o.ids,fmq[o.ids],s.feat); k.ro=np.zeros(len(o.cd)+1,np.int64); L.p2_rows(p(so),p(st),o.n,p(o.co),p(o.cd),s.MODE,p(k.ro),None,T); k.ri=np.empty(k.ro[-1],np.uint32); L.p2_rows(p(so),p(st),o.n,p(o.co),p(o.cd),s.MODE,p(k.ro),p(k.ri),T); return k
    def score(s,c,so,st,n,co,cd,xo,xi): o=np.empty(len(cd),np.float32); c.lib.p2_score(p(so),p(st),n,p(co),p(cd),p(xo),p(xi),p(s.M),s.F,s.MODE,p(o),T); return o
class UnitBlock:
    """block whose units are parts of the question"""
    def __init__(s,vq,vd,M=None): s.vq,s.vd,s.M=vq,vd,M; s.Fq,s.F=len(vq),len(vd)
    @classmethod
    def fn(k,c,name): return getattr(c.lib,k.PRE+'_'+name)
    def bind(s,c): c.lib.hold[s.PRE]=s; s.fn(c,'dict')(p(s.vq),s.Fq,p(s.vd),s.F); return s
    @classmethod
    def vocabulary(k,c,qo,qt,o,Fq=12000,F=12000,nd=12000): so,st=pick(qo,qt,o.ids); a=np.empty(Fq,np.uint64); b=np.empty(F,np.uint64); r=np.zeros(2,np.int64); k.fn(c,'vocab')(p(so),p(st),o.n,min(nd,o.n),p(o.co),p(o.cd),Fq,40,p(a),F,30,p(b),p(r),T); return a[:r[0]].copy(),b[:r[1]].copy()
    def design(s,c,qo,qt,fmq,o):
        so,st=pick(qo,qt,o.ids); n=o.n; k=type('X',(),{})(); k.o=o; k.Fq,k.F=s.Fq,s.F; k.uo=np.zeros(n+1,np.int64); s.fn(c,'units')(p(so),p(st),n,p(k.uo),T); k.ub=np.zeros(n+1,np.int64); np.cumsum(np.diff(o.co)*np.diff(k.uo),out=k.ub[1:]); k.xo=np.zeros(k.uo[-1]+1,np.int64); s.fn(c,'qrows')(p(so),p(st),n,p(k.uo),p(k.xo),None,T); k.xi=np.empty(k.xo[-1],np.uint32); s.fn(c,'qrows')(p(so),p(st),n,p(k.uo),p(k.xo),p(k.xi),T); k.ro=np.zeros(k.ub[-1]+1,np.int64); s.fn(c,'rows')(p(so),p(st),n,p(o.co),p(o.cd),p(k.ub),p(k.ro),None,T); k.ri=np.empty(k.ro[-1],np.uint32); s.fn(c,'rows')(p(so),p(st),n,p(o.co),p(o.cd),p(k.ub),p(k.ro),p(k.ri),T); return k
    def score(s,c,so,st,n,co,cd): o=np.empty(len(cd),np.float32); s.fn(c,'score')(p(so),p(st),n,p(co),p(cd),p(s.M),s.F,p(o),T); return o
class TermBlock(UnitBlock): PRE='p3'
class RelationBlock(UnitBlock): PRE='p6'
def _a(k): return [k.o.n]+[p(x) for x in (k.o.co,k.uo,k.ub,k.ro,k.ri)]
def design_score(c,k,M): s=np.empty(len(k.o.cd),np.float32); c.lib.b_score(*_a(k),p(k.xo),p(k.xi),p(M),k.F,p(s),T); return s
def covariance(c,ks,l2,pairs_=4,seed=12345):
    """Cholesky factor of W+l2, W = pooled within-list covariance of the passage features under the offset model"""
    F_=ks[0].F; W=np.zeros((F_,F_),np.float32)
    for k in ks: c.lib.b_cov(*_a(k),p(posterior(k.o,k.o.s)[0]),None,pairs_,F_,p(W),seed,T)
    W/=max(sum(int(k.uo[-1]) for k in ks),1); W[np.diag_indices(F_)]+=l2; return sl.cho_factor(W.T,lower=True,overwrite_a=True,check_finite=False)
WIDTH=1.  # score difference over which the smoothed rank counts a competitor as half above, half below
def residual(c,o,s,mu):
    """minus the derivative of the list objective by every row score"""
    r=np.empty(len(o.cd),np.float32); c.lib.rk_resid(p(o.co),o.n,p(s),p(o.y),p(o.lo),mu,WIDTH,p(r),T); return r
def span(c,o,s,X,a,mu,deriv=True):
    """objective at s+Xa, with its negative gradient and curvature in the few coordinates a"""
    K=X.shape[1]; g=np.zeros(K); H=np.zeros((K,K)); a=np.asarray(a,np.float64); f=c.lib.rk_span(p(o.co),o.n,p(s),p(X),K,p(a),p(o.y),p(o.lo),mu,WIDTH,p(g) if deriv else None,p(H) if deriv else None,T); return f,g,H
def solve(c,ks,l1,l2,its,Wf,name='',mu=0.):
    """ks: designs of one block on several pools. Objective: negative log likelihood of the labelled rows, minus mu x their smoothed reciprocal rank, plus the penalty (Q+l1)M(W+l2)-QMW.
    The normal matrix stays (Q+l1) x (W+l2); every step takes its Newton direction and then the exact optimum of the objective in the span of this and the previous direction (2x2 Newton), which converges in a few steps"""
    L=c.lib; Fq,F_=ks[0].Fq,ks[0].F; s_=[k.o.s.astype(np.float32) for k in ks]; n=sum(k.o.n for k in ks); Q=np.zeros((Fq,Fq),np.float32)
    for k in ks: L.b_cqq(int(k.uo[-1]),p(k.xo),p(k.xi),Fq,p(Q),T)
    Qf=np.asfortranarray(Q.copy()); Qf[np.diag_indices(Fq)]+=l1; Qf=sl.cho_factor(Qf,lower=True,overwrite_a=True,check_finite=False); M=np.zeros((Fq,F_),np.float32); PM=np.zeros_like(M); a0=0.; prev=None; dot=lambda x,y:float(sum(np.dot(x[i],y[i]) for i in range(Fq)))
    for it in range(its):
        G=np.zeros((Fq,F_),np.float32)
        for k,s in zip(ks,s_): L.b_grad(*_a(k),p(k.xo),p(k.xi),p(residual(c,k.o,s,mu)),Fq,F_,p(G),T)
        G-=PM; X=sl.cho_solve(Qf,G,check_finite=False); del G; D=np.ascontiguousarray(sl.cho_solve(Wf,X.T,check_finite=False).T).astype(np.float32); PD=l1*X+l2*(Q@D); del X
        dirs=[(D,PD,[design_score(c,k,D) for k in ks])]+([prev] if prev else []); K=len(dirs); a=np.zeros(K); lin=np.array([dot(M,d[1]) for d in dirs]); qd=np.array([[dot(x[0],y[1]) for y in dirs] for x in dirs]); qd=(qd+qd.T)/2; Xs=[np.ascontiguousarray(np.stack([d[2][h] for d in dirs],1).astype(np.float32)) for h in range(len(ks))]
        pen=lambda a:.5*(a0+2*a@lin+a@qd@a); obj=lambda a:sum(span(c,k.o,s,x,a,mu,False)[0] for k,s,x in zip(ks,s_,Xs))+pen(a); f0=fa=obj(a)
        for _ in range(6):
            v=[span(c,k.o,s,x,a,mu) for k,s,x in zip(ks,s_,Xs)]; g=sum(z[1] for z in v)-(lin+qd@a); H=sum(z[2] for z in v)+qd; d=np.linalg.solve(H+1e-9*np.trace(H)*np.eye(K),g); st=1.; fb=obj(a+d)
            while fb>fa and st>1e-3: st*=.5; fb=obj(a+st*d)
            if fb>fa: break
            a=a+st*d; dn=fa-fb; fa=fb
            if dn<1e-6*n: break
        nd=sum(ai*d[0] for ai,d in zip(a,dirs)).astype(np.float32); npd=sum(ai*d[1] for ai,d in zip(a,dirs)).astype(np.float32); nt=[(x@a).astype(np.float32) for x in Xs]; M+=nd; PM+=npd; a0=dot(M,PM); s_=[s+x for s,x in zip(s_,nt)]; prev=(nd,npd,nt); say(f'  {name} step {it}: objective/question {f0/n:.4f} -> {fa/n:.4f}')
        if f0-fa<6e-4*n: break
    return M
def moved(k,s):
    """the same design on top of another offset score"""
    z=copy.copy(k); z.o=Pool(k.o.ids,k.o.co,k.o.cd,k.o.y,k.o.lo,s.astype(np.float32),k.o.f); return z
def best_scale(pairs):
    """the factor at which scores from models that never saw the questions fit them best; pairs: (pool, scores)"""
    g=np.arange(0,2.6,.25); n=sum(o.n for o,_ in pairs); J=[sum(nll(o,(o.s+a*x).astype(np.float32)) for o,x in pairs) for a in g]; j=int(np.clip(np.argmin(J),1,len(g)-2)); z=np.polyfit(g[j-1:j+2],J[j-1:j+2],2); a=float(np.clip(-z[1]/(2*z[0]),g[j-1],g[j+1])) if z[0]>0 else float(g[np.argmin(J)]); say(f'  honest objective/question {J[0]/n:.4f} -> {min(J)/n:.4f} at scale {a:.2f}'); return a
def mixture(o,X,it=30):
    """conditional logit on a few dense columns, Newton with step halving: how much each finished score should count"""
    X=X.astype(np.float64); v=np.zeros(X.shape[1]); v[0]=1.; f=nll(o,(X@v).astype(np.float32))
    for _ in range(it):
        pr,r=posterior(o,(X@v).astype(np.float32)); xp=X*pr[:,None]; mu=np.add.reduceat(xp,o.co[:-1],axis=0); d=np.linalg.solve(X.T@xp-mu.T@mu+1e-6*np.eye(len(v)),X.T@r); a=1.
        while a>1e-4 and nll(o,(X@(v+a*d)).astype(np.float32))>f: a/=2
        v=v+a*d; g=nll(o,(X@v).astype(np.float32)); done=f-g<1e-7*f; f=g
        if done: break
    return v
