"""fit: every component learned from the training corpus and its labelled questions, in the order the final program uses them.
The labelled questions are split into folds. Tables and residual blocks are learned once per fold, from the other folds, and once from all questions (the last index).
The decision weights are learned on every question from the evidence it receives from tables and blocks that never saw it; the final program combines them with the tables and blocks of all questions.
A small set of clean questions stays outside of the folds: no fold table, block or decision weight sees them. What the record of a passage is worth can only be learned there; the final tables, the ownership and the final record do contain them."""
from spelling import *
from labels import *
from forms import *
from record import *
import shutil
CFG=dict(folds=4,clean=20000,rank=120000,mine_rounds=5,mine_n=8000,walk_n=90000,wide=1000,deep=5000,serve=20000,gam_first=60000,calib=10000,best=30,rand=20,pat=60000,minc=270,termq=24000,termd=12000,relq=12000,reld=12000,l_pat=(5000.,.1,6,3.),l_term=(40000.,.05,6,6.),l_rel=(5000.,.1,6,10.),l_evi=(240000.,.005,8,10.),mu=30.,pick=(100.,100.),ridge=(1e5,300.,100.),lam0=40.,strata=((0,40,40),(40,1000,25),(1000,1<<30,15)),chunk=4000)
class Trainer:
    def __init__(s,lib,corpus_dir,train,out,seed=0,cfg=None,hold=0,cache=None):
        s.cfg=dict(CFG,**(cfg or {})); s.out=Path(out); s.cache=Path(cache) if cache else None; s.used={}; s.seed=seed; c=s.c=Corpus(lib,corpus_dir); c.postings(); c.idf=idf_of(c.df1,c.nu); c.fu=c.fmt[c.unit]; c.kind=c.sty[c.unit]//12; c.bind(); say('corpus',c.nu,'units',len(c.words),'words',c.nt,'stems')
        L=s.L=Labels(c,train); s.q=Questions(c,L.texts); s.q.key=np.arange(1,len(L.texts)+1,dtype=np.uint64); s.g=L.g; a=L.ok[np.random.RandomState(seed).permutation(len(L.ok))]; s.V=np.sort(a[:hold]); s.A=a=a[hold:]; n=min(s.cfg['clean'],len(a)//10); s.H=np.sort(a[:n]); a=a[n:]; K=s.K=s.cfg['folds']; nr=min(s.cfg['rank'],len(a)//K); s.R=a[:nr]; s.F=[s.R]+[np.sort(a[nr+j::K-1]) for j in range(K-1)]; s.fold=np.full(len(L.texts),-1,np.int8)
        for k,f in enumerate(s.F): s.fold[f]=k
        say('questions',len(L.texts),'labelled',len(L.ok),'folds',[len(f) for f in s.F],'clean',len(s.H),'held out',len(s.V))
    def keep(s,name,fn,twice=False):
        """checkpoint for development runs; twice: needed again later, so it goes to the working directory in any case"""
        d=s.cache or (s.out if twice else None)
        if d is None: return fn()
        f=d/(name+'.npz')
        if not f.exists(): r=fn(); np.savez(str(f)[:-4]+'_tmp.npz',**r); os.replace(str(f)[:-4]+'_tmp.npz',f); return r
        z=np.load(f); return {k:z[k] for k in z.files}
    def obj(s,name,cls,fn):
        if s.cache is None: return fn()
        f=s.cache/(name+'.npz')
        if not f.exists(): fn().save(f)
        return cls.load(f)
    def seen(s,k): """questions behind the tables of index k: all folds but k, or every known question (index K)"""; f=s.fold[s.A]; return s.A if k==s.K else s.A[(f>=0)&(f!=k)]
    def chain(s,k): """folds behind the residual blocks of index k"""; return [x for x in range(s.K) if x!=k]
    # ---- unsupervised maps and supervised tables
    def tables(s):
        c=s.c; q=s.q; d=(s.cache or s.out)/'space'; K=s.K
        if not (d/'wc.npy').exists(): Space.learn(c).save(d)
        s.sp=Space.load(d).bind(c); say('space ready'); s.tr,s.ex,s.ask,s.al=[[None]*(K+1) for _ in range(4)]
        for k in range(K+1): s.table(k)
        r=s.R[:s.cfg['walk_n']]; w=s.keep('walk',lambda:dict(zip(('w','z'),Alignment.walk(c,s.tr[0],q.o,q.t,s.g,r)))); s.used['walk along the passage']=len(r); asked=[s.tokens(k) for k in range(K)]
        for k in range(K+1): s.al[k]=s.obj(f'al{k}',Alignment,lambda:Alignment.learn(c,q.o,q.t,s.g,s.seen(k),asked,np.maximum(s.fold,0),(w['w'],w['z'])))
        s.forms(); say('alignment tables',[len(a.d) for a in s.al]); s.used['tables per fold']=[len(s.seen(k)) for k in range(K)]; s.used['final tables']=len(s.A)
    def forms(s):
        """add the pairs of words related by form to the translation and alignment tables, with a prior counted from the questions behind each table"""
        c=s.c; F=None
        def f():
            nonlocal F
            if F is None: F=Forms(c)
            z=FormPrior.learn(c,F,s.tr[k],*pairs(c,s.q.o,s.q.t,s.g,s.seen(k))); return dict(zip(('w','d','t'),z.entries(F,s.tr[k].bg)),**{x:getattr(z,x) for x in z.FILES})
        for k in range(s.K+1): r=s.keep(f'form{k}',f); new=[r[x] for x in ('w','d','t')]; s.tr[k]=enlarge(s.tr[k],new); s.al[k]=enlarge(s.al[k],new); say('pairs added by form',k,len(r['w']))
        s.prior=FormPrior(); [setattr(s.prior,x,r[x]) for x in FormPrior.FILES]
    def table(s,k):
        """translation table, expected words and askability"""
        c=s.c; q=s.q; ids=s.seen(k); s.tr[k]=s.obj(f'tr{k}',Translation,lambda:Translation.learn(c,q.o,q.t,s.g,ids)); s.ex[k]=s.obj(f'ex{k}',Expected,lambda:Expected.learn(c,q.o,q.t,s.g,ids)); say('translation tables',k,len(s.tr[k].d),len(s.ex[k].d))
        def ask():
            a=Asked.learn(c,s.sp,q.o,q.t,s.g,ids); return dict(w=a.w,idt=a.idt)
        r=s.keep(f'ask{k}',ask); a=Asked.setup(c,s.sp,r['idt']); a.w=r['w']; s.ask[k]=(a.w,a.idt); f=(s.cache or s.out)/f'asked{k}.npy'
        if not f.exists(): np.save(f,a.all(c))
        say('askability',k)
    def tokens(s,k): return np.load((s.cache or s.out)/f'asked{k}.npy')
    def use(s,k):
        """make the tables of index k the current ones"""
        s.tr[k].bind(s.c); s.asked=s.tokens(k); bind_asked(s.c,s.asked); s.first=First(s.c,s.tr[k]); s.active=k
    def reader(s,k,bl=()): assert s.active==k; return Reader(s.c,s.sp,s.tr[k],s.ex[k],s.al[k],s.asked,s.ow,bl,s.pg)
    # ---- first stage
    def first_stage(s):
        s.use(0); c=s.cfg
        def f(): w,n=learn_first(s.c,s.tr[0],s.q.o,s.q.t,s.g,s.R,c['mine_rounds'],c['mine_n'],c['wide'],seed=s.seed); return dict(w=w,n=n)
        r=s.keep('first',f); s.w1=r['w']; s.used['first stage']=int(r['n'])
    def lists(s,name,ids,k,K):
        """first-stage lists for many questions, searched with the tables of index k"""
        def f():
            s.use(k); od=np.empty((len(ids),K),np.uint32); sc=np.empty((len(ids),K),np.float32)
            for a in range(0,len(ids),10000):
                so,st=pick(s.q.o,s.q.t,ids[a:a+10000]); od[a:a+10000],sc[a:a+10000]=s.first.search(so,st,len(so)-1,s.w1,K)
                if a%50000==0: say('  lists',name,a)
            return dict(od=od,sc=sc)
        r=s.keep(name,f); return r['od'],r['sc']
    # ---- additive model
    def columns(s,k,o,bl=()):
        """dense columns of a pool with the tables of index k"""
        s.use(k); rd=s.reader(k,bl); return np.concatenate([rd.columns(s.q.part(o.ids[a:a+10000]),o.co[a:min(o.n,a+10000)+1]-o.co[a],o.cd[o.co[a]:o.co[min(o.n,a+10000)]],o.f[o.co[a]:o.co[min(o.n,a+10000)]]) for a in range(0,o.n,10000)])
    def base(s,ids,od,sc):
        """additive model without blocks"""
        def f():
            o=make_pool(od,sc,s.g,ids,((0,60,60),(60,1<<30,60)),np.random.RandomState(s.seed+1)); A=s.columns(0,o); ed=edges(A); say('base model pool',o.n,'questions',len(o.cd),'rows'); R_=Rows(s.c,s.q.part(o.ids),o.co,o.cd,A,ed); w=newton([(R_,o.y,o.lo)],s.cfg['lam0'],name='base model'); R_.close(); return dict(w=w,ed=ed,n=o.n)
        r=s.keep('base',f); s.used['base model']=int(r['n']); s.w0,s.ed0=r['w'],r['ed']
    def rescore(s,k,ids,od,sc,w,ed,bl=()):
        """scores of the additive model for full candidate lists"""
        s.use(k); rd=s.reader(k,bl); out=np.full(od.shape,-1e9,np.float32)
        for a in range(0,len(ids),s.cfg['chunk']):
            i=ids[a:a+s.cfg['chunk']]; z=od[a:a+len(i)]; co,cd=flat(z); f=(sc[a:a+len(i)]-sc[a:a+len(i)][:,:1])[z!=NO]; q=s.q.part(i); A=rd.columns(q,co,cd,f); x=out[a:a+len(i)]; x[z!=NO]=direct(s.c,q,co,cd,A,ed,w)
            if a%(s.cfg['chunk']*10)==0: say('  rescored',a)
        return out
    def pool(s,name,fn,twice=False):
        """a pool of candidate rows, checkpointed"""
        z=s.keep(name,lambda:dict(zip(('ids','co','cd','y','lo','s','f'),(lambda o:(o.ids,o.co,o.cd,o.y,o.lo,o.s,o.f))(fn()))),twice); return Pool(*[z[a] for a in ('ids','co','cd','y','lo','s','f')])
    def hard_pool(s,k,od,sc):
        """labelled units + the best-scored + sampled others of the first-stage lists of fold k, with the additive score as offset"""
        n=s.cfg['best']; o=s.pool(f'hard{k}',lambda:make_pool(od,sc,s.g,s.F[k],((0,n,n),(n,1<<30,s.cfg['rand'])),np.random.RandomState(s.seed+7+k),s.rescore(k,s.F[k],od,sc,s.w0,s.ed0))); say('  hard pool',k,o.n,'questions',len(o.cd),'rows'); return o
    # ---- residual blocks
    def blocks(s,pools):
        """four residual blocks in sequence, one chain per fold plus the chain of all questions. The pattern block's scores that later blocks build on come from pattern blocks that saw neither the scored fold nor the fold the chain leaves out;
        term and relation block are added with the scores they have on their own training rows"""
        c=s.c; q=s.q; cf=s.cfg; K=s.K; ids=np.concatenate([o.ids for o in pools]); nm=lambda k:'all questions' if k==K else f'without fold {k}'
        def pattern():
            l1,l2,its,mu=cf['l_pat']; _,_,feat,_=wording(c,q.o,q.t,ids,q.fm[ids],minc=cf['minc']); voc=PatternBlock.vocabulary(c,q.o,q.t,pools[0],cf['pat']); b=PatternBlock(voc,feat).bind(c); ks=[b.design(c,q.o,q.t,q.fm,o) for o in pools]; say('pattern block',b.Fq,'x',b.F,'row entries',[len(k.ri) for k in ks]); Wf=covariance(c,ks,l2); r=dict(voc=voc,feat=feat); sol=lambda f,name:solve(c,[ks[x] for x in f],l1,l2,its,Wf,'pattern block, '+name,mu)
            for i in range(K):
                for j in range(i+1,K): M=sol([x for x in range(K) if x not in (i,j)],f'without folds {i} and {j}'); r[f'h{i}_{j}']=design_score(c,ks[j],M); r[f'h{j}_{i}']=design_score(c,ks[i],M)
            for k in range(K+1):
                M=r[f'M{k}']=sol(s.chain(k),nm(k))
                if k<K: r[f'h{K}_{k}']=design_score(c,ks[k],M)
            r['a']=[best_scale([(pools[x],r[f'h0_{x}']) for x in s.chain(0)]),best_scale([(pools[x],r[f'h{K}_{x}']) for x in range(K)])]; return r
        r=s.keep('pattern',pattern); P_=[PatternBlock(r['voc'],r['feat'],r[f'M{k}']) for k in range(K+1)]; P_[0].bind(c); a=np.asarray(r['a']).tolist(); hp={(k,x):(a[k==K]*r[f'h{k}_{x}']).astype(np.float32) for k in range(K+1) for x in s.chain(k)}; off={z:pools[z[1]].s+v for z,v in hp.items()}; del r; s.used['pattern block per fold']=[sum(pools[x].n for x in s.chain(k)) for k in range(K+1)]
        def unit(B,name,Fq,F,lam):
            l1,l2,its,mu=lam; s.use(1); vq,vd=B.vocabulary(c,q.o,q.t,pools[1],Fq,F); b=B(vq,vd).bind(c); ks=[]
            for x,o in enumerate(pools): s.use(x); ks.append(b.design(c,q.o,q.t,q.fm,o))
            say(name,b.Fq,'x',b.F,'row entries',[len(k.ri) for k in ks]); Wf=covariance(c,[moved(ks[x],off[K,x]) for x in range(K)],l2); r=dict(vq=vq,vd=vd)
            for k in range(K+1):
                z=[moved(ks[x],off[k,x]) for x in s.chain(k)]; M=r[f'M{k}']=solve(c,z,l1,l2,its,Wf,f'{name}, {nm(k)}',mu)
                for x,d in zip(s.chain(k),z): r[f'h{k}_{x}']=design_score(c,d,M)
            return r
        U=[]
        for B,key,name,Fq,F,l in ((TermBlock,'term','term block',cf['termq'],cf['termd'],'l_term'),(RelationBlock,'relation','relation block',cf['relq'],cf['reld'],'l_rel')):
            r=s.keep(key,lambda:unit(B,name,Fq,F,cf[l])); U.append([B(r['vq'],r['vd'],r[f'M{k}']) for k in range(K+1)]); U[-1][0].bind(c); off={(k,x):v+r[f'h{k}_{x}'] for (k,x),v in off.items()}; del r
        def evidence():
            l1,l2,its,mu=cf['l_evi']; o=s.cal; A=s.columns(0,o); u=q.part(o.ids); xo,xi,_,_=wording(c,u.o,u.t,np.arange(u.n),u.fm,P_[0].feat); v=mixture(o,np.stack([direct(c,u,o.co,o.cd,A,s.ed0,s.w0),P_[0].score(c,u.o,u.t,u.n,o.co,o.cd,xo,xi)],1)); say('scale of the pattern block on unseen questions',v.round(3))
            ed=np.concatenate([quantiles(np.concatenate([hp[0,x] for x in s.chain(0)])[::7,None]),s.ed0]); b=EvidenceBlock(ed,v[1]/v[0],class_wording(c,q.o,q.t,ids,minc=cf['minc'])); B=[s.columns(x,o) for x,o in enumerate(pools)]; uq=[q.part(o.ids) for o in pools]; w=[b.words(c,u,P_[0].feat) for u in uq]; r=dict(ed=ed,scale=b.scale,qf=b.qf); Wf=None
            for k in (K,*range(K)):
                ks=[]
                for x in s.chain(k): s.use(x); ks.append(moved(b.design(c,uq[x],pools[x],np.ascontiguousarray(np.concatenate([hp[k,x][:,None],B[x]],1),np.float32),w[x]),off[k,x]))
                if Wf is None: say('evidence block',ks[0].Fq,'x',ks[0].F,'row entries',[len(z.ri) for z in ks]); Wf=covariance(c,ks,l2)
                r[f'M{k}']=solve(c,ks,l1,l2,its,Wf,f'evidence block, {nm(k)}',mu)
            return r
        r=s.keep('evidence',evidence); s.sets=[(P_[k],U[0][k],U[1][k],EvidenceBlock(r['ed'],r['scale'],r['qf'],r[f'M{k}'])) for k in range(K+1)]; s.used['term, relation and evidence block per fold']=s.used['pattern block per fold']
    # ---- decision
    def rows(s,k,od,sc):
        """decision rows of fold k: candidates mined by base model + blocks, dense columns from the tables and blocks that never saw the fold"""
        cf=s.cfg; W=cf['wide']; o=s.pool(f'rows{k}',lambda:make_pool(od,sc,s.g,s.F[k],cf['strata'],np.random.RandomState(s.seed+2+k),s.rescore(k,s.F[k],od[:,:W],sc[:,:W],s.wc,s.ed,s.sets[k])),True); A=s.keep(f'cols{k}',lambda:dict(A=s.columns(k,o,s.sets[k])),True)['A']; say('  decision rows',k,o.n,'questions',len(o.cd),'rows'); return o,A
    def ridges(s):
        """one strength per weight. The evidence block has fitted the one-hot weights and bins on every question already, a second free fit would only add their variance: one-hot weights hardly move, dense columns move a little, ownership columns most"""
        hot,dense,own=s.cfg['ridge']; nb=NB+2; r=np.full(len(s.wc),float(dense)); n0=len(r)-len(s.ed)*nb; r[:n0]=hot; r[-OWN*nb:]=own; return r
    def final(s,lists):
        """ridge centred at base model + blocks. Two weight vectors on the same evidence, both tilted toward a smoothed utility d/(d + competitors above): w with d = 100 decides which candidates are among the best hundred, wh with d = 1, the reciprocal rank, orders them. The centre is stretched to the spread the tilted objective wants; w is brought back to the scale of the likelihood"""
        cf=s.cfg; nb=NB+2; n0=len(s.w0)-len(s.ed0)*nb
        def centre():
            o=s.cal; A=s.columns(0,o,s.sets[0]); q=s.q.part(o.ids); v=mixture(o,np.concatenate([direct(s.c,q,o.co,o.cd,A[:,LATE:].copy(order='C'),s.ed0,s.w0)[:,None],A[:,:NBL]],1)); say('scales of base model, pattern, term, relation, evidence block',v.round(3)); lin=np.zeros(LATE*nb); lin[[k*nb+nb-1 for k in range(NBL)]]=v[1:]; return dict(wc=np.concatenate([v[0]*s.w0[:n0],lin,v[0]*s.w0[n0:]]),ed=np.concatenate([quantiles(A[:,:NBL]),sparse_edges(A[:,NBL:LATE]),s.ed0]),v=v)
        r=s.keep('centre',centre); s.wc,s.ed=r['wc'],r['ed']
        def f():
            parts=[]; n=0
            for k in range(s.K): o,A=s.rows(k,*lists[k]); s.use(k); parts.append((Rows(s.c,s.q.part(o.ids),o.co,o.cd,A,s.ed),o.y,o.lo)); n+=o.n; del A
            far=dict(it=40,tol=3e-6,fresh=1); d,m=cf['pick']; s.c.lib.fx_depth(d); b=spread(parts,s.wc,m); w=newton(parts,s.ridges(),b*s.wc,name='final model, best hundred',mu=m,**far)/b; s.c.lib.fx_depth(1.); a=spread(parts,s.wc,cf['mu']); wh=newton(parts,s.ridges(),a*s.wc,name='final model, rank',mu=cf['mu'],**far); r=dict(w=w,wh=wh,n=n,a=a,b=b)
            for k,(R_,_,_) in enumerate(parts): r[f'x{k}'],r[f'h{k}']=R_.score(w),R_.score(wh); R_.close()
            return r
        r=s.keep('final',f); s.used['final model']=int(r['n']); s.w,s.wh=r['w'],r['wh']; s.scores=[(r[f'x{k}'],r[f'h{k}']) for k in range(s.K)]
    def company(s,lists):
        """last step: what a candidate is worth in the company of the other strong candidates. Learned on the complete part of the decision rows, the 40 best candidates of every question"""
        def f():
            parts=[]; c=s.c
            for k in range(s.K):
                o,A=s.rows(k,*lists[k]); x,h=s.scores[k]; r,co=complete(o); X=Company.columns(c,s.ex[k],s.ow,s.q.part(o.ids),co,o.cd[r],x[r],h[r],A[r],c.kind[o.cd[r]]); del A; z,i=usable(o,r,co); parts.append((z,h[r[i]],X[i])); say('  company columns',k,'questions with a labelled passage among the best',z.n); del X
            return dict(a=Company.learn(c,parts,s.cfg['mu']).a,n=sum(o.n for o,_,_ in parts))
        r=s.keep('company',f); s.cm=Company(r['a']); s.used['company step']=int(r['n'])
    def free(s,k,ids,od,sc):
        """likelihood and rank scores of the best first-stage candidates of known questions as if nothing had ever been labelled"""
        s.use(k); rd=s.reader(k,s.sets[k]); rd.ow=Blank(); x=np.full(od.shape,-1e9,np.float32); h=x.copy()
        for a in range(0,len(ids),s.cfg['chunk']):
            i=ids[a:a+s.cfg['chunk']]; z=od[a:a+len(i)]; ok=z!=NO; co,cd=flat(z); f=(sc[a:a+len(i)]-sc[a:a+len(i)][:,:1])[ok]; q=s.q.part(i); A=rd.columns(q,co,cd,f); x[a:a+len(i)][ok]=direct(s.c,q,co,cd,A,s.ed,s.w); h[a:a+len(i)][ok]=direct(s.c,q,co,cd,A,s.ed,s.wh)
            if a%(s.cfg['chunk']*10)==0: say('  scored without ownership',k,a)
        return dict(ids=ids,od=od,x=x,h=h)
    def finished(s,k,ids,od,sc):
        """the best candidates of every question with their finished scores, list step included"""
        c=s.c; s.use(k); rd=s.reader(k,s.sets[k]); O=[np.zeros(1,np.int64)]; D=[]; S=[]
        for a in range(0,len(ids),s.cfg['chunk']):
            i=ids[a:a+s.cfg['chunk']]; z=od[a:a+len(i)]; co,cd=flat(z); f=(sc[a:a+len(i)]-sc[a:a+len(i)][:,:1])[z!=NO]; q=s.q.part(i); A=rd.columns(q,co,cd,f); x=direct(c,q,co,cd,A,s.ed,s.w); o,r=best(co,cd,x,Company.N); A=np.ascontiguousarray(A[r]); O.append(o[1:]+O[-1][-1]); D.append(cd[r]); S.append(s.cm(c,s.ex[k],s.ow,q,o,cd[r],x[r],direct(c,q,o,cd[r],A,s.ed,s.wh),A,c.kind[cd[r]]))
        return dict(co=np.concatenate(O),cd=np.concatenate(D),s=np.concatenate(S))
    def record(s,lists):
        """last evidence: what the lists of all known questions say about a passage. The tables and blocks behind the scores of a list have seen the labelled pairs of the other folds and score those passages higher everywhere, so on questions of the folds this evidence looks worse than it is;
        ownership errs the other way. Hence the lists are scored without ownership, and the weights are learned on the clean questions only. The deployed record then takes in the clean questions as well"""
        c=s.c; T_=Record.TOP; mu=s.cfg['mu']; f=[s.keep(f'free{k}',lambda:s.free(k,s.F[k],lists[k][0][:,:T_],lists[k][1][:,:T_])) for k in range(s.K)]; od,sc=s.lists('lists_h',s.H,0,s.cfg['wide']); f.append(s.keep('free_h',lambda:s.free(0,s.H,od[:,:T_],sc[:,:T_]))); z=s.keep('finished_h',lambda:s.finished(0,s.H,od,sc)); known=lambda n:[np.concatenate([x[a] for x in f[:n]]) for a in ('ids','od','x','h')]
        R_=Record.learn(c,s.q,s.g,*known(s.K),mu,TRAINING[2]); R_.bind(c,R_.locate(R_.h,c),TRAINING[2]); q=s.q.part(s.H); co,cd=z['co'],z['cd']; X=R_.columns(c,q,co,cd); y=np.concatenate([np.isin(cd[co[r]:co[r+1]],s.g[i]) for r,i in enumerate(s.H)]); n=np.diff(co); m=np.bincount(rows_of(co),y,len(n)); ok=(m>0)&(m<n); r=ok[rows_of(co)]; e=np.r_[0,np.cumsum(n[ok])].astype(np.int64); v=z['s'][r].astype(np.float32)
        b=s.weigh(Pool(s.H[ok],e,cd[r],y[r].astype(np.uint8),np.zeros(len(v),np.float32),v,v),X[r]); del R_; s.rec=Record.learn(c,s.q,s.g,*known(s.K+1),mu,TRAINING[2]); s.rec.b=b; s.used['record of the passages']=s.rec.n; s.used['weights of the record (clean questions)']=int(ok.sum())
    def weigh(s,o,X): b=Company.learn(s.c,[(o,o.s,X)],s.cfg['mu'],lam=10.,name='record').a; say('  weights of the memories and claims',b.round(4).tolist()); return b
    def spelling(s):
        def f(): z=Speller().bind(s.c,s.c.cf,s.c.nd); n=z.learn(s.L.texts,s.g,s.seen(0)[:120000]); return dict(w=z.w,n=n)
        r=s.keep('spelling',f); s.used['spelling (rare words)']=int(r['n']); return r['w']
    # ---- everything
    def run(s):
        cf=s.cfg; s.tables(); s.ow=s.obj('owned',Owned,lambda:Owned.learn(s.c,s.q.o,s.q.t,s.g,s.A,s.q.key)); s.ow.bind(s.c,*s.ow.locate(s.c)); s.used['ownership']=len(s.A); s.pg=s.obj('page',Page,lambda:Page.make(s.c)); s.first_stage(); say('first stage weights'); n=s.nbase=min(cf['gam_first'],len(s.R)-min(cf['calib'],len(s.R)//4)); W=cf['wide']
        ls=[s.lists(f'lists_{k}',s.F[k],k,cf['deep']) for k in range(s.K)]; od,sc=ls[0]; s.base(s.R[:n],od[:n,:W],sc[:n,:W]); k=slice(n,n+cf['calib']); s.cal=make_pool(od[k,:W],sc[k,:W],s.g,s.R[k],((0,60,60),(60,1<<30,60)),np.random.RandomState(s.seed+3)); s.used['scales of the finished scores']=s.cal.n
        pools=[s.hard_pool(k,a[:,:W],b[:,:W]) for k,(a,b) in enumerate(ls)]; s.blocks(pools); del pools; s.final(ls); s.company(ls); s.record(ls); s.spw=s.spelling(); return s
    def save(s):
        o=s.out; k=s.K; pb,tb,rb,eb=s.sets[k]; s.sp.save(o/'space'); s.tr[k].save(o/'translation.npz'); s.ex[k].save(o/'expected.npz'); s.al[k].save(o/'alignment.npz'); s.prior.save(o/'forms.npz'); s.ow.save(o/'owned.npz'); s.rec.save(o/'record.npz'); shutil.copy(s.c.dir/'voc.txt',o/'voc.txt'); np.save(o/'cf.npy',s.c.cf); np.save(o/'df.npy',s.c.df1.astype(np.uint32))
        np.savez(o/'model.npz',w1=s.w1,w=s.w,wh=s.wh,ed=s.ed,cm=s.cm.a,spell=s.spw,ask_w=s.ask[k][0],ask_idt=s.ask[k][1],nd=s.c.nd,nu=s.c.nu)
        np.savez(o/'blocks.npz',pv=pb.voc,pf=pb.feat,pm=pb.M.astype(np.float16),tq=tb.vq,td=tb.vd,tm=tb.M.astype(np.float16),rq=rb.vq,rd=rb.vd,rm=rb.M.astype(np.float16),eed=eb.ed,es=eb.scale,eq=eb.qf,em=eb.M.astype(np.float16))
        (o/'used.json').write_text(json.dumps(dict(seed=s.seed,units=s.c.nu,questions=len(s.L.texts),labels=s.L.rows,rows=s.used,config={k:v for k,v in s.cfg.items()}),indent=1))
