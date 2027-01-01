"""The record of a passage: what the candidate lists of all known questions say about a text that is a candidate again.
A collection like the training corpus is a union of small batches, each gathered for one question. A passage that known questions wanted badly, but never got, was probably gathered for one of them and not for the present question.
(a) claims: the probability with which the known questions would have chosen the text, summed over six levels of likeness between them and the present question;
(b) memories: how much more or less often than expected the text was chosen, kept for the text itself, its beginnings and endings, its sentences, its five-word pieces, and pairs of a question word and one of the first words of the text.
Texts are recognised by a fingerprint of their words. A text that is not part of the training corpus has no record and receives nothing, so on any other collection this step is empty."""
from company import *
class Blank:
    """ownership evidence of a collection in which nothing was labelled"""
    def features(s,c,so,st,sk,n,co,cd): return np.zeros((len(cd),OWN),np.float32)
    def related(s,c,so,st,sk,n,co,cd): return np.zeros((len(cd),SIB),np.float32)
class Record:
    FILES=('h','po','pq','pp','ko','kt','mem','b'); TOP=300; M=40; LEAST=.001; CELLS=1<<24; KINDS=6; EDGES=np.array([.05,.2,.4,.6,.8],np.float32); DIM=KINDS+len(EDGES)+1
    PRIOR=10.; LIKE=.024      # strength of the prior of a memory cell, in units of the mean squared residual; the mean squared residual of a plain likelihood
    @staticmethod
    def learn(c,q,g,ids,od,x,h,mu,step):
        """ids: known questions; od: their best first-stage candidates; x, h: likelihood and rank scores of these without any evidence of ownership"""
        s=Record(); L=c.lib; n,K=od.shape; ok=od!=NO; x=np.where(ok,x,-1e9); pr=np.exp(x-x.max(1,keepdims=True)); pr[~ok]=0; pr=np.ascontiguousarray(pr/np.maximum(pr.sum(1,keepdims=True),1e-30),np.float32); d=np.where(ok,c.unit[np.where(ok,od,0)],NO).astype(np.uint32); del x
        o=np.empty(c.nd+1,np.int64); m=L.rec_index(p(d),p(pr),n,K,Record.LEAST,c.nd,p(o),None,None); pq=np.empty(m,np.uint32); pp=np.empty(m,np.float32); L.rec_index(p(d),p(pr),n,K,Record.LEAST,c.nd,p(o),p(pq),p(pp)); del pr,d
        k=np.argsort(c.hash,kind='stable'); s.h=c.hash[k]; z=np.diff(o)[k]; s.po=np.zeros(c.nd+1,np.int64); np.cumsum(z,out=s.po[1:]); z=np.repeat(o[k]-s.po[:-1],z)+np.arange(m); s.pq=pq[z]; s.pp=pp[z].astype(np.float16); s.ko,s.kt=stem_sets(c,*pick(q.o,q.t,ids)); del z,pq,pp
        k=np.argsort(-np.where(ok,h,-1e9),axis=1,kind='stable')[:,:Record.M]; cd=np.take_along_axis(od,k,1); h=np.take_along_axis(h,k,1); y=np.stack([np.isin(cd[r],g[i]) for r,i in enumerate(ids)]); ok=cd!=NO; r=np.flatnonzero((y&ok).any(1)&(ok.sum(1)>1)); ok=ok[r]; co=np.zeros(len(r)+1,np.int64); np.cumsum(ok.sum(1),out=co[1:]); cd=cd[r][ok]; h=h[r][ok].astype(np.float32); o=Pool(ids[r],co,cd,y[r][ok].astype(np.uint8),np.zeros(len(cd),np.float32),h,h)
        e=residual(c,o,h,mu); var=float((e.astype(np.float64)**2).mean())/Record.LIKE; a=s.source(c,q.part(o.ids),step); s.mem=np.empty((Record.KINDS,Record.CELLS),np.float16)
        for k in range(Record.KINDS): u=np.zeros(Record.CELLS,np.int64); v=np.zeros(Record.CELLS,np.int64); L.rec_sum(k,*a,o.n,p(co),p(cd),p(e),Record.CELLS,p(u),p(v),T); s.mem[k]=u/(v+Record.PRIOR*var*2.**24)
        say(f'record of {n} known questions: {m} claims, {o.n} lists behind the memories'); s.n=n; s.b=np.zeros(Record.DIM); return s
    def save(s,f): np.savez(f,**{k:getattr(s,k) for k in s.FILES})
    @staticmethod
    def load(f): z=np.load(f); s=Record(); [setattr(s,k,z[k]) for k in s.FILES]; return s
    @staticmethod
    def locate(h,c):
        """the row of the record for every unit of a collection, -1 without one"""
        j=np.minimum(np.searchsorted(h,c.hash),len(h)-1); return np.where(h[j]==c.hash,j,-1)[c.unit].astype(np.int32)
    def bind(s,c,at,step): s.at,s.step=at,step; s.w=np.maximum(c.idf,.3).astype(np.float32); s.table=s.mem.astype(np.float32); s.strength=s.pp.astype(np.float32); c.lib.hold['record']=s; return s
    @staticmethod
    def source(c,q,step): so,st=stem_sets(c,q.o,q.t); c.lib.hold['record questions']=(q,so,st); return [p(c.tok),p(c.off),p(c.flg),p(c.s1),p(c.unit),c.nu,step,p(q.o),p(q.t),p(so),p(st)]
    def columns(s,c,q,co,cd):
        """memories(6), logarithm of the claims by likeness(6)"""
        L=c.lib; o=np.empty((len(cd),s.DIM),np.float32); a=s.source(c,q,s.step); K=s.KINDS
        for k in range(K): L.rec_memory(k,*a,q.n,p(co),p(cd),p(s.at),s.CELLS,p(s.table[k]),p(o[:,k:]),s.DIM,T)
        L.rec_claims(p(s.po),p(s.pq),p(s.strength),p(s.ko),p(s.kt),p(s.w),p(s.EDGES),p(s.at),a[-2],a[-1],q.n,p(co),p(cd),p(o[:,K:]),s.DIM,T); o[:,K:]=np.log(o[:,K:]+.003); return o
    def __call__(s,c,q,co,cd): return s.columns(c,q,co,cd)@s.b
