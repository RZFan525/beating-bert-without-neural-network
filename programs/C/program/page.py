"""The page around a unit: what other windows of the same page say about the question words the unit itself lacks. Units are neighbours when they share word 8-grams; windows cut from one text by this program are neighbours by construction.
Nothing here is learned: the lists are counted from whatever collection is being searched. How much they are worth is decided by the final model."""
from tables import *
class Page:
    NEAR=8; CAP=96; DIM=8      # neighbours kept per unit, words kept per unit, evidence columns
    @staticmethod
    def make(c):
        L=c.lib; s=Page(); h=L.pg_graph(p(c.tok),p(c.off),p(c.unit),c.nu,Page.NEAR,T); n=L.pg_n(h); s.no=np.empty(c.nu+1,np.int64); s.nb=np.empty(n,np.uint32); L.pg_get(h,p(s.no),p(s.nb),None); h=L.pg_bags(p(c.tok),p(c.off),p(c.s1),p(c.unit),c.nu,p(s.no),p(s.nb),Page.CAP,T); n=L.pg_n(h); s.bo=np.empty(c.nu+1,np.int64); s.bw=np.empty(n,np.uint32); s.bk=np.empty(n,np.uint8); L.pg_get(h,p(s.bo),p(s.bw),p(s.bk)); say('pages: units with neighbours',int((np.diff(s.no)>0).sum()),'with words around them',int((np.diff(s.bo)>0).sum()),'words',n); return s
    FILES=('no','nb','bo','bw','bk')
    def save(s,f): np.savez(f,**{k:getattr(s,k) for k in s.FILES})
    @staticmethod
    def load(f): z=np.load(f); s=Page(); [setattr(s,k,z[k]) for k in s.FILES]; return s
    def features(s,c,tr,qo,qt,n,co,cd): o=np.empty((len(cd),Page.DIM),np.float32); c.lib.pg_cols(p(c.tok),p(c.off),p(c.s1),p(c.idf),c.nt,p(s.bo),p(s.bw),p(s.bk),p(tr.ptr),p(tr.d),p(tr.t),p(qo),p(qt),n,p(co),p(cd),p(o),T); return o
    def around(s,d,known):
        """neighbours of the units d that are not among the known ones, ascending"""
        d=np.asarray(d,np.int64); a=s.no[d]; m=s.no[d+1]-a; n=np.unique(s.nb[np.repeat(a-np.cumsum(m)+m,m)+np.arange(m.sum())]); return n[~np.isin(n,known)].astype(np.uint32)
