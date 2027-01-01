"""Spelling repair of rare question words, learned from (question, labelled passage) pairs: which frequent word nearby in edit distance does the answer actually use?"""
from evidence import *
class Speller:
    CAP=48; RARE=40
    def __init__(s,w=None): s.w=w
    def bind(s,c,cft,ndt):
        """a word counts as known if it is frequent in the training corpus or, relative to size, in the current one"""
        cf=c.cf*max(1.,ndt/max(c.nd,1)); m=min(len(cft),len(cf)); cf[:m]=np.maximum(cf[:m],cft[:m]); s.cf=cf; a=np.frombuffer(open(c.dir/'voc.txt','rb').read(),np.uint8); nl=np.flatnonzero(a==10); s.vo=np.concatenate([[0],nl-np.arange(len(nl))]).astype(np.int64); s.vb=a[a!=10].copy(); s.good=np.array([i for i in np.flatnonzero((cf>=s.RARE)&(c.cf>0)) if len(c.words[i])>=3 and c.words[i].isalpha()],np.uint32); s.c=c; return s
    def rare(s,x): return len(x)>=4 and x.isalpha() and s.cf[s.c.sid[x]]<s.RARE if x in s.c.sid else len(x)>=4 and x.isalpha()
    def near(s,ws):
        qs=[x.encode('utf8','replace') for x in ws]; qo=np.zeros(len(qs)+1,np.int64); np.cumsum([len(x) for x in qs],out=qo[1:]); qb=np.frombuffer(b''.join(qs)+b' ',np.uint8).copy(); oi=np.zeros((len(qs),s.CAP),np.uint32); od=np.zeros((len(qs),s.CAP),np.uint8); on=np.zeros(len(qs),np.int32); s.c.lib.sp_near(p(s.vb),p(s.vo),p(s.good),len(s.good),p(qb),p(qo),len(qs),s.CAP,p(oi),p(od),p(on),T); return oi,od,on
    def table(s,w,j,oi,od):
        """rows: keep the word, or replace it by one neighbour"""
        c=s.c; x=w[j]; cw=float(s.cf[c.sid[x]]) if x in c.sid else 0.; oth=sorted({int(c.s1[c.sid[z]]) for k,z in enumerate(w) if k!=j and z in c.sid}); oth=np.array([t for t in oth if c.idf[t]>3.2 and c.df1[t]>5][:4],np.uint32); L=[[1,min(cw,1.),np.log1p(cw)]+[0]*11]; st=c.s1[oi].astype(np.uint32); J=np.zeros((max(len(oth),1),len(oi)))
        if len(oth): c.lib.sp_cooc(p(c.ptr),p(c.doc),p(oth),len(oth),p(st),len(oi),4096,p(J),T)
        for k,(v,d) in enumerate(zip(oi,od)):
            y=c.words[v]; best=0.
            for a,t in enumerate(oth):
                if J[a,k]>0: best=max(best,np.log((J[a,k]+.1)*c.nu/(float(c.df1[t])*float(c.df1[st[k]])+1.)))
            pre=0
            for u,z in zip(x,y):
                if u!=z: break
                pre+=1
            L.append([0,0,0,d==1,d==2,d==1 and len(x)==len(y) and sorted(x)==sorted(y),x[0]==y[0],x[-1]==y[-1],np.log(s.cf[v]),best,best>0,pre/len(x),len(x)/10,x+'s'==y or y+'s'==x])
        return np.array(L,float)
    def learn(s,texts,g,ids,n=6000,seed=4):
        c=s.c; w,_,o=words_of(c.lib,[texts[i] for i in ids]); sus=[(r,j) for r in range(len(ids)) for j in range(o[r],o[r+1]) if s.rare(w[j])]; sus=[sus[k] for k in np.random.RandomState(seed).permutation(len(sus))[:n]]; oi,od,on=s.near([w[j] for _,j in sus]); X=[];Y=[]
        for k,(r,j) in enumerate(sus):
            if not on[k]: continue
            f=s.table(w[o[r]:o[r+1]],j-o[r],oi[k][:on[k]],od[k][:on[k]]); st=set()
            for u in g[ids[r]]: st|=set(c.s1[c.tok[c.off[u]:c.off[u+1]]].tolist())
            y=np.array([w[j] in c.sid and int(c.s1[c.sid[w[j]]]) in st]+[int(c.s1[v]) in st for v in oi[k][:on[k]]])
            if y.any() and not y.all(): X.append(f); Y.append(y)
        v=np.zeros(14)
        for it in range(15):
            G=v.copy(); H=np.eye(14)
            for f,y in zip(X,Y): z=f@v; e=np.exp(z-z.max()); pr=e/e.sum(); r=e*y; r/=max(r.sum(),1e-300); G-=f.T@(r-pr); mu=f.T@pr; H+=(f*pr[:,None]).T@f-np.outer(mu,mu)
            d=np.linalg.solve(H,G); v-=d*min(1,3/max(np.abs(d).max(),1e-9))
        s.w=v; say('spelling: usable tokens',len(X),'weights',v.round(2).tolist()); return len(sus)
    def __call__(s,c,texts):
        w,_,o=words_of(c.lib,texts); o=o.astype(np.int64); t=np.array([c.sid.get(x,NO) for x in w],np.uint32)
        for r in range(len(texts)):
            sus=[j for j in range(o[r],o[r+1]) if s.rare(w[j])][:4]
            if not sus: continue
            oi,od,on=s.near([w[j] for j in sus]); ws=w[o[r]:o[r+1]]
            for k,j in enumerate(sus):
                if on[k]: f=s.table(ws,j-o[r],oi[k][:on[k]],od[k][:on[k]])@s.w; e=np.exp(f-f.max()); e/=e.sum(); b=int(e.argmax()); t[j]=oi[k][b-1] if b and e[b]>.5 else t[j]
        return o,c.alive(t)
