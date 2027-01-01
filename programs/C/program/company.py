"""Last step: evidence that a candidate only has in the company of the other strong candidates of the same question. One weight per column on top of the finished rank scores, same tilted objective.
(a) traces. The training collection is a union of small batches, each gathered for one question by one version of an extraction program. The passages of a batch share the traces of their extraction,
    so the share of traces among the other strong candidates tells which version of a passage belongs here;
(b) crowds of near-duplicates: what a member adds to or lacks from its siblings, and how far each kind of evidence lies above or below the mean of its crowd;
(c) owners of siblings: a near-duplicate of the candidate was labelled for another question; how alike the two questions are, and how much text the two passages share.
(d) the owner of the candidate itself: in how many words its question and the present one differ on either side (the decision only knows how similar the two are).
Traces and near-duplicates are read off the text, never off ids or the order of the collection."""
from evidence import *
def rows_of(co): return np.repeat(np.arange(len(co)-1),np.diff(co))
def ranks(co,row,x):
    """0 for the best row of every list"""
    k=np.lexsort((-np.asarray(x,np.float64),row)); r=np.empty(len(k),np.int64); r[k]=np.arange(len(k))-np.repeat(co[:-1],np.diff(co)); return r
def best(co,cd,sc,M):
    """rows of the M best candidates per question, best first"""
    r=[]; o=np.zeros(len(co),np.int64)
    for i in range(len(co)-1): a,b=co[i],co[i+1]; k=a+np.lexsort((cd[a:b],-sc[a:b]))[:M]; r.append(k); o[i+1]=o[i]+len(k)
    return o,np.concatenate(r)
def complete(o):
    """rows of a training pool that form a complete list, as at search time: the best candidates, which were taken without sampling, and a labelled one only if it scores among them.
    Sampled rows must stay out: a labelled passage is in the pool with certainty, another one of the same rank only by chance, so any statistic over the list would recognise it.
    A labelled row from beyond the rescored depth carries its first-stage margin instead of a score. Rows are put in the order of the collection: pools store labelled rows first, which would decide ties"""
    st=o.co[:-1]; row=rows_of(o.co); ex=(o.lo==0)&~((o.y>0)&(o.s==o.f)&(o.f<0)); least=np.minimum.reduceat(np.where(ex&(o.y==0),o.s,np.inf),st); r=np.flatnonzero(ex&(o.s>=least[row])); r=r[np.lexsort((o.cd[r],row[r]))]; co=np.zeros(o.n+1,np.int64); np.cumsum(np.bincount(row[r],minlength=o.n),out=co[1:]); return r,co
def usable(o,r,co):
    """the complete lists that hold a labelled and an unlabelled row: (pool, positions in r)"""
    n=np.diff(co); row=rows_of(co); y=np.bincount(row,o.y[r],o.n); keep=(y>0)&(y<n); i=np.flatnonzero(keep[row]); z=r[i]; c_=np.zeros(int(keep.sum())+1,np.int64); np.cumsum(n[keep],out=c_[1:]); return Pool(o.ids[keep],c_,o.cd[z],o.y[z],o.lo[z],o.s[z],o.f[z]),i
class Company:
    N=100; M=40; TC=.8; TJ=.4; FLAT=2.; ALIKE=np.array([1.02,1.15,1.3,1.45,1.6,1.8],np.float32); OVER=np.array([1.3,1.45,1.6,1.8,1.95],np.float32); CELLS=(len(ALIKE)+1)*(len(OVER)+1)
    def __init__(s,a=None): s.a=a
    @staticmethod
    def share(co,row,mark,x):
        """share of marked passages among the other candidates of the list, weighted by a flattened softmax of their likelihood scores"""
        st=co[:-1]; q=np.asarray(x,np.float64)/Company.FLAT; q=np.exp(q-np.maximum.reduceat(q,st)[row]); a=np.add.reduceat(mark*q,st); b=np.add.reduceat(q,st); return (a[row]-mark*q)/np.maximum(b[row]-q,1e-6)
    @staticmethod
    def crowds(c,ex,q,co,cd,h,own):
        """contrasts of every row against its near-duplicates, and the number of its crowd inside the list"""
        V=np.empty((len(cd),c.lib.contrast_dim()),np.float32); l=np.empty(len(cd),np.int32); c.lib.contrast(p(c.tok),p(c.off),p(c.s1),p(c.idf),p(ex.ptr),p(ex.d),p(ex.t),c.nt,p(q.o),p(q.t),q.n,p(co),p(cd),p(h),p(np.ascontiguousarray(own)),p(c.fu),Company.TC,Company.TJ,p(V),p(l),T); return V,l
    @staticmethod
    def columns(c,ex,ow,q,co,cd,x,h,A,kind):
        """traces(4), contrasts inside crowds(36), rank score and dense decision columns minus the mean of the crowd(46), table of sibling owners(42), table of the own owner(32), for complete lists of the best candidates.
        x: likelihood scores, h: rank scores, A: dense decision columns, kind: kind of trace per row"""
        n=len(cd); row=rows_of(co); nc=c.lib.contrast_dim(); F=1+A.shape[1]; O=np.zeros((n,4+nc+F+Company.CELLS+(ow.GAP+1)**2+len(ow.LEVELS)+1),np.float32); u=Company.share(co,row,(kind>0).astype(np.float64),x)
        for j in (1,2): O[:,j-1]=kind==j; O[:,j+1]=(kind==j)*u
        h=np.ascontiguousarray(h,np.float32); V,l=Company.crowds(c,ex,q,co,cd,h,A[:,-OWN]); O[:,4:4+nc]=V; del V
        _,g,m=np.unique(row*(1<<20)+l,return_inverse=True,return_counts=True); r=np.flatnonzero(m[g]>1)
        if len(r): g=g[r]; D=np.concatenate([h[r,None],A[r]],1); o=np.argsort(g,kind='stable'); s_=g[o]; st=np.flatnonzero(np.r_[True,s_[1:]!=s_[:-1]]); k=np.cumsum(np.r_[True,s_[1:]!=s_[:-1]])-1; D=D[o]; O[r[o],4+nc:4+nc+F]=D-(np.add.reduceat(D.astype(np.float64),st)/np.diff(np.r_[st,len(o)])[:,None])[k]
        so,st=stem_sets(c,q.o,q.t); Z=ow.related(c,so,st,q.key,q.n,co,cd); r=np.flatnonzero(Z[:,3]>0); O[r,4+nc+F+np.searchsorted(Company.ALIKE,Z[r,1],side='right')*(len(Company.OVER)+1)+np.searchsorted(Company.OVER,Z[r,2],side='right')]=1; O[:,4+nc+F+Company.CELLS:]=ow.gap(c,so,st,q.key,q.n,co,cd); return O
    @staticmethod
    def learn(c,parts,mu,lam=100.,it=40,tol=2e-6,name='company step'):
        """parts: (pool, rank scores, columns). Newton directions with the curvature of the first point, line search on the tilted objective; ridge on columns in units of their root mean square"""
        sd=np.sqrt(np.mean([np.square(X[::7]).mean(0) for _,_,X in parts],0)); used=sd>0; sd=np.where(used,sd,1.); K=len(sd); a=np.zeros(K); n=sum(o.n for o,_,_ in parts); f0=None; cur=[h.astype(np.float32) for _,h,_ in parts]; L=c.lib; y=[o.y.astype(np.uint8) for o,_,_ in parts]; lo=[o.lo.astype(np.float32) for o,_,_ in parts]
        H=sum(span(c,o,s,X,a,mu)[2] for (o,_,X),s in zip(parts,cur))/np.outer(sd,sd); cf=sl.cho_factor(H+np.diag(np.full(K,lam)))
        for i in range(it):
            g=sum(X.T@residual(c,o,s,mu) for (o,_,X),s in zip(parts,cur))/sd-lam*a; d=sl.cho_solve(cf,g); ds=[(X@(d/sd).astype(np.float32)).astype(np.float32) for _,_,X in parts]; J=lam*(a@a+2*GRID*(a@d)+GRID**2*(d@d))/2; u=np.empty(len(GRID))
            for (o,_,_),s,e,y_,l_ in zip(parts,cur,ds,y,lo): L.fx_line(p(s),p(e),p(y_),p(l_),p(o.co),o.n,p(GRID),len(GRID),p(u),T); J=J+u; L.fx_rrline(p(s),p(e),p(y_),p(l_),p(o.co),o.n,WIDTH,p(GRID),len(GRID),p(u),T); J=J+mu*u
            j=int(np.argmin(J)); al=GRID[j]; f0=J[0] if f0 is None else f0
            if 0<j<len(GRID)-1: z=np.polyfit(GRID[j-1:j+2],J[j-1:j+2],2); al=float(np.clip(-z[1]/(2*z[0]),GRID[j-1],GRID[j+1])) if z[0]>0 else al
            a=a+al*d; cur=[s+np.float32(al)*e for s,e in zip(cur,ds)]
            if J[0]-J[j]<tol*n: break
        say(f'{name}: {K} weights, {n} questions, {i+1} steps, objective/question {f0/n:.5f} -> {J[j]/n:.5f}'); return Company(a/sd)
    def __call__(s,c,ex,ow,q,co,cd,x,h,A,kind,M=None):
        """finished scores: the M best rows of every list by rank score receive their company evidence, the others keep the rank score"""
        o,i=best(co,cd,h,M or s.M); f=np.array(h,np.float64); f[i]+=s.columns(c,ex,ow,q,o,cd[i],x[i],h[i],np.ascontiguousarray(A[i]),kind[i])@s.a; return f
