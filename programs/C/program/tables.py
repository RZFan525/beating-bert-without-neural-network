"""Supervised counts from (question, labelled passage) pairs: translation table, reversed translation table, askability weights, alignment of questions with passages."""
from space import *
import scipy.linalg as sl
def pairs(c,qo,qt,g,ids):
    ql=[];pd=[]
    for i in ids:
        z=qt[qo[i]:qo[i+1]]; u=np.unique(c.s1[z[z!=NO]])
        for d in g[i]: ql.append(u); pd.append(d)
    o,a=csr(ql); return o,a,np.array(pd,np.uint32)
class Translation:
    """T(question stem | passage stem), IBM Model 1 by EM; rows grouped by question stem"""
    @staticmethod
    def learn(c,qo,qt,g,ids,iters=5,kappa=5.,selfp=.5,minp=1e-4):
        L=c.lib; o,a,pd=pairs(c,qo,qt,g,ids); h=L.em_fit(p(c.tok),p(c.off),p(c.s1),p(o),p(a),p(pd),len(pd),iters,kappa,selfp,T); n=L.em_get(h,minp,None,None,None); q=np.empty(n,np.uint32); d=np.empty(n,np.uint32); t=np.empty(n,np.float32); L.em_get(h,minp,p(q),p(d),p(t)); L.em_free(h); s=Translation(); s.ptr=np.zeros(c.nt+1,np.int64); np.cumsum(np.bincount(q,minlength=c.nt),out=s.ptr[1:]); k=np.argsort(q,kind='stable'); s.d=d[k]; s.t=t[k]; s.bg=(np.bincount(a,minlength=c.nt)/len(pd)).astype(np.float32); return s
    def save(s,f): np.savez(f,ptr=s.ptr,d=s.d,t=s.t,bg=s.bg)
    @staticmethod
    def load(f): z=np.load(f); s=Translation(); s.ptr,s.d,s.t,s.bg=[z[k] for k in ('ptr','d','t','bg')]; return s
    def grow(s,nt):
        """new stems of another corpus have no translations"""
        n=len(s.ptr)-1
        if nt>n: s.ptr=np.concatenate([s.ptr,np.full(nt-n,s.ptr[-1],np.int64)]); s.bg=np.concatenate([s.bg,np.zeros(nt-n,np.float32)])
        return s
    def args(s): return [p(s.ptr),p(s.d),p(s.t),p(s.bg)]
    def bind(s,c):
        L=c.lib; L.hold['translation']=s; L.fx_m1(*s.args(),c.nt); L.p3_init(p(c.tok),p(c.off),p(c.flg),p(c.s1),p(c.s2),p(c.cls),p(c.idf),4000,*s.args(),c.nt); L.p6_tr(*s.args(),c.nt); return s
class Expected:
    """lift of passage stems given question stems (reversed Model 1 with a background competitor)"""
    @staticmethod
    def learn(c,qo,qt,g,ids,iters=4,kappa=20.,nullw=1.,minlift=1.5):
        L=c.lib; o,a,pd=pairs(c,qo,qt,g,ids); df=c.df1.astype(np.float64); bg=((df+.5)/df.sum()).astype(np.float32); h=L.rem_fit(p(c.tok),p(c.off),p(c.s1),p(o),p(a),p(pd),len(pd),p(bg),iters,kappa,nullw,T); n=L.rem_get(h,minlift,p(bg),None,None,None); q=np.empty(n,np.uint32); s=Expected(); s.d=np.empty(n,np.uint32); s.t=np.empty(n,np.float32); L.rem_get(h,minlift,p(bg),p(q),p(s.d),p(s.t)); L.rem_free(h); s.ptr=np.zeros(c.nt+1,np.int64); np.cumsum(np.bincount(q,minlength=c.nt),out=s.ptr[1:]); return s
    def save(s,f): np.savez(f,ptr=s.ptr,d=s.d,t=s.t)
    @staticmethod
    def load(f): z=np.load(f); s=Expected(); s.ptr,s.d,s.t=[z[k] for k in ('ptr','d','t')]; return s
    def grow(s,nt): n=len(s.ptr)-1; s.ptr=np.concatenate([s.ptr,np.full(max(0,nt-n),s.ptr[-1],np.int64)]); return s
    def features(s,c,qo,qt,n,co,cd): o=np.empty((len(cd),6),np.float32); c.lib.rem_feat(p(c.tok),p(c.off),p(c.s1),p(c.idf),p(s.ptr),p(s.d),p(s.t),c.nt,p(qo),p(qt),n,p(co),p(cd),p(o),6,T); return o
class Asked:
    """log-odds that a passage stem is what somebody asks about; logistic regression by IRLS on one-hot context descriptors"""
    @staticmethod
    def setup(c,sp_,idt):
        s=Asked(); s.idt=idt; s.tid=np.full(c.nt,NO,np.uint32); s.tid[idt]=np.arange(len(idt)); s.wc=sp_.wc; c.lib.hold['asked']=s; s.dim=c.lib.ask_init(p(c.tok),p(c.off),p(c.flg),p(c.s1),p(c.cls),p(c.idf),p(s.wc),len(s.wc),p(sp_.bk),p(sp_.bv),len(sp_.bk),p(sp_.E),96,len(sp_.E),p(c.verb),3000,p(s.tid),len(idt)); return s
    @staticmethod
    def learn(c,sp_,qo,qt,g,ids,nid=12000,lam=5.,ns=4,iters=6):
        L=c.lib; q=np.repeat(ids,[len(g[i]) for i in ids]); so,st=pick(qo,qt,q); pd=np.concatenate([g[i] for i in ids]).astype(np.uint32); cnt=np.bincount(c.s1[st[st!=NO]],minlength=c.nt); idt=np.argsort(-cnt,kind='stable')[:nid]; idt=idt[cnt[idt]>=8]; s=Asked.setup(c,sp_,idt); n=L.ask_make(p(so),p(st),p(pd),len(pd),ns,T); w=np.zeros(s.dim); G=np.empty(s.dim); H=np.empty((s.dim,s.dim)); prev=None
        for it in range(iters):
            f=L.ask_newton(p(w),p(G),p(H),T)+lam/2*w@w
            if prev and f>prev[0]: w=(w+prev[1])/2; continue
            if prev and prev[0]-f<1e-4*f: prev=(f,w.copy()); break
            prev=(f,w.copy()); H[np.diag_indices(s.dim)]+=lam; w=w-sl.cho_solve(sl.cho_factor(H,lower=True,overwrite_a=True,check_finite=False),G+lam*w,check_finite=False)
        L.ask_free(); s.w=prev[1].astype(np.float32); return s
    def all(s,c): o=np.empty(len(c.tok),np.int8); c.lib.ask_all(p(s.w),c.nu,p(o),T); return o
class Alignment:
    """Model 1 in which passage words explain question words in proportion to their askability, and the jump weights of the walk a question takes along its passage"""
    FILES=('ptr','d','t','bg','jump','none')
    @staticmethod
    def learn(c,qo,qt,g,ids,asked,fold,walk,iters=5,kappa=5.,selfp=.5,minp=1e-4):
        """asked: askability of every corpus word per fold, from models that never saw the questions of the fold; fold: fold of every question"""
        L=c.lib; o,a,pd=pairs(c,qo,qt,g,ids); n=c.off[pd.astype(np.int64)+1]-c.off[pd]; ao=np.zeros(len(pd)+1,np.int64); np.cumsum(n,out=ao[1:]); ak=np.empty(ao[-1],np.int8); f=np.repeat(fold[ids],[len(g[i]) for i in ids])
        for k in np.unique(f): r=np.flatnonzero(f==k); j=np.repeat(c.off[pd[r]]-ao[r],n[r])+(q:=np.repeat(ao[r]-(np.cumsum(n[r])-n[r]),n[r])+np.arange(n[r].sum())); ak[q]=asked[k][j]
        h=L.al_fit(p(c.tok),p(c.off),p(c.s1),p(o),p(a),p(pd),p(ao),p(ak),len(pd),iters,kappa,selfp,T); m=L.al_get(h,minp,None,None,None); q=np.empty(m,np.uint32); d=np.empty(m,np.uint32); t=np.empty(m,np.float32); L.al_get(h,minp,p(q),p(d),p(t)); L.al_free(h); s=Alignment(); s.ptr=np.zeros(c.nt+1,np.int64); np.cumsum(np.bincount(q,minlength=c.nt),out=s.ptr[1:]); s.d=d; s.t=t; s.bg=(np.bincount(a,minlength=c.nt)/len(pd)).astype(np.float32); s.jump,s.none=walk; return s
    @staticmethod
    def walk(c,tr,qo,qt,g,ids,iters=6):
        """Baum-Welch on pairs the translation table has not seen"""
        q=np.repeat(ids,[len(g[i]) for i in ids]); so,st=pick(qo,qt,q); pd=np.concatenate([g[i] for i in ids]).astype(np.uint32); w=np.ones(34,np.float32); z=np.full(1,.4,np.float32)
        for it in range(iters): f=c.lib.al_walk(p(c.tok),p(c.off),p(c.flg),p(c.s1),*tr.args(),c.nt,p(so),p(st),p(pd),len(pd),p(w),p(z),T)
        say(f'walk from {len(pd)} pairs: log likelihood per question {f:.3f}, unexplained words {z[0]:.3f}, jump weights inside a sentence',w[:17].round(2)); return w,z
    def save(s,f): np.savez(f,**{k:getattr(s,k) for k in s.FILES})
    @staticmethod
    def load(f): z=np.load(f); s=Alignment(); [setattr(s,k,z[k]) for k in s.FILES]; return s
    def grow(s,nt): return Translation.grow(s,nt)
    def features(s,c,tr,asked,qo,qt,n,co,cd): o=np.empty((len(cd),8),np.float32); c.lib.al_feat(p(c.tok),p(c.off),p(c.flg),p(c.s1),p(c.idf),p(asked),*tr.args(),p(s.ptr),p(s.d),p(s.t),p(s.bg),c.nt,p(s.jump),float(s.none[0]),p(qo),p(qt),n,p(co),p(cd),p(o),T); return o
def bind_asked(c,tokens): c.lib.hold['askt']=tokens; c.lib.fx_ask(p(tokens))
