"""Word forms: a prior for the translation tables. The labelled pairs never show most rare question words, yet such a word resembles passage words by form: another ending (caffeinated, caffeine), another spelling (pangea, pangaea), written together or apart (wifi, wi fi).
Which resemblances carry meaning is counted from the labelled pairs: the strength of a kind of resemblance is the number of question words explained through pairs of that kind per occurrence of their passage words.
The learned entries of a table stay as they are, pairs it does not hold are added. No word lists; at build time the pairs are looked up again in the vocabulary of the current collection."""
from tables import *
import copy
class Forms:
    """pairs of stems (w: question side, d: passage side) of the current vocabulary related by form, with four small descriptors (frequency share of w, kind of resemblance, common passages, common topic) and the group of the parts that differ"""
    SHARE=np.array([-13,-10,-8,-6,-4.5,-3,-1.7,-.8]); TOGETHER=np.array([.5,2,4,6,9]); TOPIC=np.array([.15,.3,.45,.6,.75,.87]); DIM=(9,15,6,7); MINDF=20
    def __init__(s,c,df0=None,cf0=None):
        """df0, cf0: frequencies in the training corpus when another collection is indexed. Then only pairs with a stem that the training corpus did not have are looked up, and a word counts with the larger of its two frequencies"""
        L=c.lib; big=lambda a,b:a.astype(np.float64) if b is None else np.maximum(a,np.r_[b,np.zeros(max(0,len(a)-len(b)))][:len(a)]); df=big(c.df1,df0); cf=big(c.cf,cf0); N=float(cf.sum()); b=[x.encode('utf8','replace') for x in c.words]; so=np.zeros(len(b)+1,np.int64); np.cumsum([len(x) for x in b],out=so[1:]); sb=np.frombuffer(b''.join(b)+b' ',np.uint8).copy()
        n=L.form_make(p(sb),p(so),len(b),p(c.s1),p(df.astype(np.uint32)),s.MINDF,T); w,d,key,grp=[np.empty(n,np.uint32) for _ in range(4)]; L.form_get(p(w),p(d),p(key),p(grp),T); room=1<<22; ow,oa,ob=[np.empty(room,np.uint32) for _ in range(3)]; ov=np.empty(room,np.float32); m=L.form_joined(p(sb),p(so),len(b),p(c.sp.bk),p(c.sp.bv),len(c.sp.bk),p(ow),p(oa),p(ob),p(ov),room,T); ow,oa,ob,ov=[x[:m].copy() for x in (ow,oa,ob,ov)]
        cl=key&3; pr=key>>2&31; lw=key>>7&31; ld=key>>12&31; ed=key>>17&3; mx=np.maximum(lw,ld); mn=np.minimum(lw,ld); share=np.log2(df[c.s1[w]]/np.maximum(df[c.s1[w]]+df[c.s1[d]],1)+1e-9); kind=np.where(cl==0,np.where(pr>=.85*mx,0,np.where(pr>=.72*mx,1,2)),3+np.where(ed==1,0,3)+np.where(mn<6,0,np.where(mn<8,1,2)))
        nab=np.exp(ov.astype(np.float64))*cf[oa]*cf[ob]/N; v=np.maximum(cf[ow],1); pm=np.where(ov<4,0,np.where(ov<7,1,2)); apart=np.log2(nab/(nab+v)+1e-9); joined=lambda x:np.log2(np.minimum(nab/np.maximum(cf[x],1),1)*v/(nab+v)+1e-9)      # share of the spelling that the question uses; a part only speaks for the whole as often as it stands in the pair
        w,d,share,kind=[np.concatenate(x) for x in ((w,oa,ob,ow,ow),(d,ow,ow,oa,ob),(share,apart,apart,joined(oa),joined(ob)),(kind,9+pm,9+pm,12+pm,12+pm))]; grp=np.r_[grp.astype(np.int64)+(cl.astype(np.int64)<<32),np.full(4*m,-1)]; a,b=c.s1[w].astype(np.int64),c.s1[d].astype(np.int64); ok=np.flatnonzero((a!=b)&(df[a]>0)&(c.df1[b]>0)&((np.maximum(a,b)>=len(df0)) if df0 is not None else True)); share,kind,grp,a,b=[x[ok] for x in (share,kind,grp,a,b)]
        o=np.lexsort((kind,b,a)); k=o[np.r_[True,(a[o][1:]!=a[o][:-1])|(b[o][1:]!=b[o][:-1])][:len(o)]]; share,kind,s.grp,a,b=[x[k] for x in (share,kind,grp,a,b)]; s.w,s.d=a.astype(np.uint32),b.astype(np.uint32); n=len(k)      # one entry per pair of stems: the closest relation
        f=np.empty(n,np.float32); L.form_cooc(p(c.ptr),p(c.doc),p(c.tok),p(c.off),p(c.s1),p(s.w),p(s.d),n,256,p(f),T); lift=np.log2((f+.5)/(c.df1[a].astype(np.float64)*c.df1[b]/c.nu+.5)); V,r=s.topics(c,np.unique(np.r_[a,b])); z=np.empty(n,np.float32)
        for i in range(0,n,1<<20): j=slice(i,i+(1<<20)); z[j]=np.einsum('ij,ij->i',V[r[a[j]]],V[r[b[j]]])
        s.f=np.stack([np.searchsorted(s.SHARE,share,side='right'),kind,np.searchsorted(s.TOGETHER,lift,side='right'),np.searchsorted(s.TOPIC,z,side='right')],1).astype(np.uint8); s.nt=c.nt; say('pairs of stems related by form',n,'words written together or apart',m)
    @staticmethod
    def topics(c,ids,cap=64):
        """unit topical direction of the passages around a stem; a stem without passages in this collection keeps its own direction, if it has one"""
        E=c.sp.E; o=np.zeros((len(ids),E.shape[1]),np.float32); ids=ids.astype(np.uint32); c.lib.form_topic(p(c.ptr),p(c.doc),p(c.tok),p(c.off),p(c.s1),p(c.idf),len(E),p(E),E.shape[1],cap,len(ids),p(ids),p(o),T); k=np.flatnonzero((c.df1[ids]==0)&(ids<len(E))); o[k]=E[ids[k]]; o/=np.linalg.norm(o,axis=1,keepdims=True)+1e-9; r=np.zeros(c.nt,np.int64); r[ids]=np.arange(len(ids)); return o,r
class FormPrior:
    """log strength = kind of resemblance + frequency share + common passages + common topic (Poisson regression by Newton), times a factor per pair of parts that differ (shrunk towards 1); mass: how many question words every passage stem explained in the labelled pairs"""
    KAPPA,SELFP,SCALE,CAP=5.,.5,50.,.3; FILES=('b','group','factor','mass')
    def save(s,f): np.savez(f,**{k:getattr(s,k) for k in s.FILES})
    @staticmethod
    def load(f): z=np.load(f); s=FormPrior(); [setattr(s,k,z[k]) for k in s.FILES]; return s
    @staticmethod
    def design(F): u,i=np.unique(np.ravel_multi_index(tuple(F.f.T.astype(np.int64)),Forms.DIM),return_inverse=True); X=np.zeros((len(u),sum(Forms.DIM))); X[np.arange(len(u))[:,None],np.stack(np.unravel_index(u,Forms.DIM),1)+np.r_[0,np.cumsum(Forms.DIM)][:4]]=1; return X,i
    @staticmethod
    def learn(c,F,tr,o,a,pd,rounds=2):
        s=FormPrior(); n=c.nt; q=np.repeat(np.arange(n),np.diff(tr.ptr)); u,ix=np.unique(np.concatenate([q.astype(np.int64)*n+tr.d,F.w.astype(np.int64)*n+F.d]),return_inverse=True); t=np.zeros(len(u),np.float32); t[ix[:len(q)]]=tr.t; fi=ix[len(q):]; w=u//n; d=(u%n).astype(np.uint32); ptr=np.zeros(n+1,np.int64); np.cumsum(np.bincount(w,minlength=n),out=ptr[1:]); same=w==d; X,cell=s.design(F); cn=np.empty(len(u),np.float32); sd=np.empty(n)
        for r in range(rounds):
            c.lib.form_estep(p(c.tok),p(c.off),p(c.s1),p(o),p(a),p(pd),len(pd),p(ptr),p(d),p(t),n,p(cn),p(sd),T); prior=np.zeros(len(u),np.float32); prior[fi]=s.regress(X,cell,F,cn[fi].astype(np.float64),sd[F.d]); prior[same]=s.SELFP; t=((cn+s.KAPPA*prior)/(sd[d]+s.KAPPA)).astype(np.float32)
        s.mass=sd.astype(np.float32); return s
    def regress(s,X,cell,F,obs,exp,ridge=1.,a=3.,it=25):
        K=X.shape[1]; O=np.bincount(cell,obs,len(X)); E=np.bincount(cell,exp,len(X)); ok=E>0; i0,i1=np.cumsum(Forms.DIM)[:2]; mid=slice(i0,i1); b=np.zeros(K); b[mid]=np.log((O.sum()+1)/(E.sum()+1)); R_=np.full(K,ridge); R_[mid]=ridge*.0025; f=lambda b:float((E*np.exp(X@b)-O*(X@b))[ok].sum()+.5*(R_*np.square(b-np.where(R_<ridge,b[mid].mean(),0))).sum())
        for _ in range(it):
            mu=np.where(ok,E*np.exp(X@b),0); g=X.T@(np.where(ok,O,0)-mu)-R_*(b-np.where(R_<ridge,b[mid].mean(),0)); d=np.linalg.solve((X*mu[:,None]).T@X+np.diag(R_+1e-6),g); st=1.; f0=f(b)
            while f(b+st*d)>f0 and st>1e-4: st*=.5
            b=b+st*d
            if np.abs(st*d).max()<1e-4: break
        s.b=b; r=np.exp(X@b)[cell]; s.group,gi=np.unique(F.grp,return_inverse=True); s.factor=(np.bincount(gi,obs)+a)/(np.bincount(gi,exp*r)+a); s.factor[s.group<0]=1.; return s.capped(F,r*s.factor[gi])
    def capped(s,F,r): return (r/np.maximum(1.,np.bincount(F.d,r,F.nt)/(1-s.SELFP))[F.d]).astype(np.float32)
    def strength(s,F): X,cell=s.design(F); r=np.exp(X@s.b)[cell]; j=np.minimum(np.searchsorted(s.group,F.grp),len(s.group)-1); return s.capped(F,r*np.where(s.group[j]==F.grp,s.factor[j],1.))
    def entries(s,F,bg):
        """(w, d, probability) of all form pairs that can matter; bg: share of questions that use a stem"""
        m=np.r_[s.mass,np.zeros(max(0,F.nt-len(s.mass)),np.float32)]; t=s.KAPPA*np.minimum(s.CAP,s.SCALE*s.strength(F))/(m[F.d]+s.KAPPA); k=np.flatnonzero((t>=1e-5)&((t>=1e-4)|(t>=2*(bg[F.w]+1e-6)))); return F.w[k],F.d[k],t[k].astype(np.float32)
def enlarge(tr,new):
    """a table with the entries it does not hold yet; learned entries keep their value"""
    w,d,t=new; n=len(tr.ptr)-1; q=np.repeat(np.arange(n),np.diff(tr.ptr)); u,i=np.unique(np.concatenate([q.astype(np.int64)*n+tr.d,w.astype(np.int64)*n+d]),return_index=True); s=copy.copy(tr); s.t=np.concatenate([tr.t,t])[i]; s.d=(u%n).astype(np.uint32); s.ptr=np.zeros(n+1,np.int64); np.cumsum(np.bincount(u//n,minlength=n),out=s.ptr[1:]); return s
