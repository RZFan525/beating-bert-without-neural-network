"""First stage: every unit of the collection is scored by exact-term and translated evidence accumulated from postings."""
from tables import *
class First:
    MINLIFT,MAXSRC=2.,200
    def __init__(s,c,tr): s.c=c; s.tr=tr; s.bind()
    def bind(s): c=s.c; c.lib.hold['first']=s; c.lib.fs_init(p(c.ptr),p(c.doc),p(c.tf),p(c.dl),p(c.idf),c.nu,*s.tr.args(),p(c.tok),p(c.off),p(c.s1),c.nt,s.MINLIFT,s.MAXSRC); s.dim=c.lib.fs_dim(); return s
    def rows(s,qo,qt,n,co,cd): L=s.c.lib; ro=np.zeros(len(cd)+1,np.int64); L.fs_rows(p(qo),p(qt),n,p(co),p(cd),p(ro),None,T); ri=np.empty(ro[-1],np.uint16); L.fs_rows(p(qo),p(qt),n,p(co),p(cd),p(ro),p(ri),T); return ro,ri
    def pair_scores(s,qo,qt,n,co,cd,w): ro,ri=s.rows(qo,qt,n,co,cd); o=np.empty(len(cd),np.float32); s.c.lib.cl_score(len(o),p(ro),p(ri),p(w.astype(np.float64)),p(o),T); return o
    def search(s,qo,qt,n,w,K,inner=0): od=np.empty((n,K),np.uint32); sc=np.empty((n,K),np.float32); w=w.astype(np.float32); s.c.lib.fs_search(p(qo),p(qt),n,p(w),K,p(od),p(sc),inner,T); return od,sc
    @staticmethod
    def prior():
        """starting table before any label is seen: saturated tf x idf with length damping, translated mass worth a fraction of it"""
        IB,TB,LB,NL,CB,NC=8,7,6,40,11,5; w=np.zeros(IB*TB*LB+IB*2*NL+CB*NC+5*NC+10); idf=[.7,1.7,2.7,3.8,5.2,7.,9.,12.]; tf=[1,2,3,4,5.5,8,13]; ln=[.35,.6,.9,1.25,1.75,2.6]; k=0
        for i in idf:
            for t in tf:
                for l in ln: w[k]=.55*i*t*1.6/(t+.6*(.4+.6*l)); k+=1
        for i in idf:
            for pr in (0,1):
                for z in range(NL): w[k]=.55*i*(.35 if pr==0 else .15)*min(1.,max(0.,(z-12)/14)); k+=1
        return w
def logit(lib,co,ro,ri,y,lo,m,w,lam=10.,it=12):
    """ridge conditional logit on id-list rows, Newton with step halving"""
    n=len(co)-1; w=w.copy(); G=np.empty(m); H=np.empty((m,m)); y=y.astype(np.uint8); lo=lo.astype(np.float32); tmp=np.empty(m); f=lambda v:lib.cl_newton(n,p(co),p(ro),p(ri),p(y),p(lo),p(v),m,p(tmp),None,T)+lam/2*v@v
    for k in range(it):
        a=lib.cl_newton(n,p(co),p(ro),p(ri),p(y),p(lo),p(w),m,p(G),p(H),T)+lam/2*w@w; H[np.diag_indices(m)]+=lam; d=-sl.cho_solve(sl.cho_factor(H,overwrite_a=True,check_finite=False),G+lam*w,check_finite=False); al=1.; b=f(w+d)
        while b>a and al>1e-3: al/=2; b=f(w+al*d)
        w=w+al*d
        if a-b<1e-5*a: break
    return w
def recall(od,gold,ks=(10,100,200,1000)):
    r=np.zeros((len(od),len(ks))); m=np.zeros(len(od))
    for i in range(len(od)): h=np.flatnonzero(np.isin(od[i],gold[i])); m[i]=1/(h[0]+1) if len(h) and h[0]<10 else 0; r[i]=[(h<k).sum()/max(len(gold[i]),1) for k in ks]
    return m.mean(),r.mean(0)
def learn_first(c,tr,qo,qt,g,ids,rounds=5,n=4000,K=1000,ntop=100,nmid=60,nrnd=30,seed=0):
    """corpus-wide conditional logit: the current model's best 100 enter exactly, ranks 100-1000 and the rest of the collection through importance-weighted samples"""
    f=First(c,tr); w=First.prior(); rng=np.random.RandomState(seed); pools=[]; used=0
    n=min(n,len(ids)//rounds)
    for r in range(rounds):
        q=ids[r*n:(r+1)*n]; used+=len(q); so,st=pick(qo,qt,q); od,_=f.search(so,st,len(q),w,K); Lc=[];Y=[];O=[]
        for j,i in enumerate(q):
            z=od[j]; z=z[(z!=NO)&~np.isin(z,g[i])]; rest=z[ntop:]; k=min(nmid,len(rest)); mid=rest[rng.permutation(len(rest))[:k]]; rd=rng.randint(0,c.nu,nrnd).astype(np.uint32); rd=rd[~np.isin(rd,z)&~np.isin(rd,g[i])]; x=np.concatenate([g[i],z[:ntop],mid,rd]); y=np.zeros(len(x),np.uint8); y[:len(g[i])]=1; o=np.zeros(len(x),np.float32); a=len(g[i])+len(z[:ntop]); o[a:a+k]=np.log(max(len(rest),1)/max(k,1)); o[a+k:]=np.log(c.nu/nrnd); Lc.append(x);Y.append(y);O.append(o)
        co,cd=csr(Lc); ro,ri=f.rows(so,st,len(q),co,cd); pools.append((co,ro,ri,np.concatenate(Y),np.concatenate(O))); pools=pools[-3:]; m,rc=recall(od,[g[i] for i in q]); say(f'first stage round {r}: before refit MRR {m:.4f} recall@10/100/200/1000',rc.round(4))
        C0=[np.zeros(1,np.int64)];R0=[np.zeros(1,np.int64)]
        for x in pools: C0.append(x[0][1:]+C0[-1][-1]); R0.append(x[1][1:]+R0[-1][-1])
        w=logit(c.lib,np.concatenate(C0),np.concatenate(R0),np.concatenate([x[2] for x in pools]),np.concatenate([x[3] for x in pools]),np.concatenate([x[4] for x in pools]),f.dim,w)
    return w,used
