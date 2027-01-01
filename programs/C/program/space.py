"""Unsupervised maps of the training corpus: collocation strength, topical stem vectors, distributional word vectors and classes. All closed form (counts, eigenvectors, k-means)."""
from corpus import *
import scipy.sparse as sp
def collocations(c,minc=8):
    L=c.lib; h=L.bg_make(p(c.tok),p(c.off),p(c.flg),c.nu,p(c.cf),minc,T); n=L.bg_n(h); cap=1
    while cap<n*2: cap*=2
    k=np.empty(cap,np.uint64); v=np.zeros(cap,np.float32); L.bg_get(h,p(k),p(v),cap); return k,v
def topics(c,k=128,over=32,iters=8,mindf=20,seed=0):
    """leading eigenvectors of X'X for the L2-normalised tf-idf passage matrix (block subspace iteration with Rayleigh-Ritz)"""
    ok=np.flatnonzero(c.df1>=mindf); loc=np.full(c.nt,NO,np.uint32); loc[ok]=np.arange(len(ok)); mp=loc[c.s1]; wt=c.idf[ok].astype(np.float32); K=min(k+over,len(ok)); Q=np.random.RandomState(seed).standard_normal((len(ok),K)).astype(np.float32); Q=np.linalg.qr(Q)[0].astype(np.float32,order='C'); Z=np.empty_like(Q)
    for it in range(iters):
        c.lib.gram(p(c.tok),p(c.off),c.nu,8 if it<iters//2 else 1,p(mp),p(wt),len(ok),K,p(Q),p(Z),T)
        if it<iters-1: Q=np.linalg.qr(Z)[0].astype(np.float32,order='C')
    B=(Q.T@Z).astype(np.float64); ev,R_=np.linalg.eigh((B+B.T)/2); o=np.argsort(-ev)[:k]; U=(Q@R_[:,o].astype(np.float32))*(np.maximum(ev[o],1e-9)**-.25).astype(np.float32); return ok,U.astype(np.float32,order='C')
def word_vectors(c,mincf=15,cx=2000,dim=200):
    """Hellinger-PCA of neighbouring-word counts, unit length"""
    V=int((c.cf>=mincf).sum()); X=np.zeros((V,3*cx),np.float32); c.lib.ctxcount(p(c.tok),p(c.off),p(c.flg),c.nu,1,V,cx,p(X),T)
    for b in range(3): S=X[:,b*cx:(b+1)*cx]; m=S.sum(0); m/=max(m.sum(),1); n=S.sum(1,keepdims=True); S+=5*m; S/=n+5; np.sqrt(S,out=S); S-=np.sqrt(m)
    w=np.log1p(c.cf[:V].astype(np.float32)); Y=X*np.sqrt(w)[:,None]; G=(Y.T@Y).astype(np.float64); del Y; ev,R_=np.linalg.eigh(G); E=X@R_[:,::-1][:,:dim].astype(np.float32); E/=np.linalg.norm(E,axis=1,keepdims=True)+1e-9; return E.astype(np.float32)
def word_classes(E,cf,K,iters=20,seed=0):
    """spherical k-means over the word vectors, words weighted by log frequency"""
    V=len(E); w=np.log1p(cf[:V].astype(np.float32)); rg=np.random.RandomState(seed); top=min(V,60000); K=min(K,top); Z=E[rg.choice(top,K,replace=False)].copy()
    for it in range(iters):
        a=np.concatenate([(E[s:s+20000]@Z.T).argmax(1) for s in range(0,V,20000)]); M=sp.csr_matrix((w,(a,np.arange(V))),shape=(K,V))@E; nr=np.linalg.norm(M,axis=1); e=np.flatnonzero(nr<1e-6); M[e]=E[rg.choice(top,len(e))]; Z=M/np.maximum(np.linalg.norm(M,axis=1,keepdims=True),1e-9)
    return a.astype(np.uint16)
def unit(U,k): X=U[:,:k]; return (X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-9)).astype(np.float32)
class Space:
    """vectors indexed by stem / word id of the current corpus; unseen words have none"""
    FILES=('bk','bv','ok','U','W','wc','ws','wl')
    @staticmethod
    def learn(c):
        s=Space(); s.bk,s.bv=collocations(c); say('collocations',int((s.bk!=2**64-1).sum())); s.ok,s.U=topics(c); say('topical vectors',s.U.shape); s.W=word_vectors(c); s.wc,s.ws,s.wl=[word_classes(s.W,c.cf,K) for K in (1000,100,5000)]; say('word vectors',s.W.shape,'classes',[int(x.max())+1 for x in (s.wc,s.ws,s.wl)]); return s
    def save(s,d): d=Path(d); d.mkdir(exist_ok=True); [np.save(d/f'{k}.npy',getattr(s,k) if k!='W' else s.W.astype(np.float16)) for k in s.FILES]
    @staticmethod
    def load(d): s=Space(); [setattr(s,k,np.load(Path(d)/f'{k}.npy')) for k in s.FILES]; s.W=s.W.astype(np.float32); return s
    def bind(s,c):
        L=c.lib; c.sp=s; n=int(s.ok.max())+1; s.E=np.zeros((n,96),np.float32); s.E[s.ok]=unit(s.U,96); s.V1=np.zeros((n,128),np.float32); s.V1[s.ok]=unit(s.U,128); L.hold['space']=s; L.fx_ex(p(s.bk),p(s.bv),len(s.bk),p(s.E),96,n,p(c.verb)); L.p2_wc(p(s.wc),len(s.wc)); L.p3_wc(p(s.wc),p(s.ws),p(s.wl),len(s.wc)); s.W=np.ascontiguousarray(s.W,np.float32); L.p3_vec(p(s.W),len(s.W),s.W.shape[1]); L.p6_init(p(c.tok),p(c.off),p(c.flg),p(c.s1),p(c.s2),p(c.cls),p(c.idf),4000,p(s.wc),len(s.wc)); return s
