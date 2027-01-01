"""Non-neural first-stage retriever: full-collection additive scoring of exact and translated evidence, then one additive decision over role, coverage, askability, alignment, wording and ownership evidence, and two short steps for the best candidates: what they are worth in each other's company, and what is on record about them."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
os.environ.setdefault('OMP_NUM_THREADS','16'); os.environ.setdefault('OPENBLAS_NUM_THREADS','16')
from pipeline import *
CHUNKS=48; MAXTERMS=48; FULLDEPTH=16; NEARBY=300      # questions of up to FULLDEPTH distinct terms get the full second-stage depth, longer ones proportionally less; the pages of the NEARBY best candidates are searched for units the first stage missed
def fit(corpus,train,out,seed):
    compile_native(out); lib=Lib(out/'engine.so'); work=Path('work'); work.mkdir(); analyse(lib,corpus,work/'corpus',TRAINING); (work/'t').mkdir(); t=Trainer(lib,work/'corpus',train,work/'t',seed).run(); t.out=out; t.save(); os.unlink(out/'engine.so'); say('fit done')
def build(corpus,model,index):
    compile_native(index); lib=Lib(index/'engine.so'); analyse(lib,corpus,index,SERVING,open(model/'voc.txt',encoding='utf8',newline='\n').read()); z=np.load(model/'model.npz'); c=Corpus(lib,index); c.postings(); c.idf=blended_idf(c,np.load(model/'df.npy'),int(z['nu'])); c.fu=c.fmt[c.unit]; c.bind(); sp_=Space.load(model/'space').bind(c)
    a=Asked.setup(c,sp_,z['ask_idt']); a.w=z['ask_w']; np.save(index/'asked.npy',a.all(c)); np.save(index/'ptr.npy',c.ptr); np.save(index/'doc.npy',c.doc); np.save(index/'tf.npy',c.tf); np.save(index/'dl.npy',c.dl); np.save(index/'idf.npy',c.idf); np.save(index/'fu.npy',c.fu); uo,uq=Owned.load(model/'owned.npz').locate(c); np.save(index/'uo.npy',uo); np.save(index/'uq.npy',uq); [np.save(index/f'{k}.npy',v) for k,v in zip(('so','sl','sf'),Owned.siblings(c,uo))]
    np.save(index/'kind.npy',c.sty[c.unit]//12); Page.make(c).save(index/'page.npz'); np.save(index/'record.npy',Record.locate(np.load(model/'record.npz')['h'],c)); df0=np.load(model/'df.npy')
    if c.nt>len(df0): tr=Translation.load(model/'translation.npz').grow(c.nt); np.savez(index/'forms.npz',**dict(zip(('w','d','t'),FormPrior.load(model/'forms.npz').entries(Forms(c,df0,np.load(model/'cf.npy')),tr.bg))))
    for f in ('hash.bin','fmt.bin','df.bin','sty.bin'): os.unlink(index/f)
    say('index done')
def load(model,index):
    lib=Lib(index/'engine.so'); c=Corpus(lib,index,search_only=True); c.cf=np.fromfile(index/'cf.bin',np.uint32); [setattr(c,k,np.load(index/f'{k}.npy')) for k in ('ptr','doc','tf','dl','idf','fu','kind')]; c.df1=np.diff(c.ptr); ids=(index/'ids.bin').read_bytes(); io=np.fromfile(index/'idoff.bin',np.int64); c.nd=len(io)-1
    c.bind(); sp_=Space.load(model/'space').bind(c); z=np.load(model/'model.npz'); tr,ex,al=[t.load(model/f'{f}.npz').grow(c.nt) for t,f in ((Translation,'translation'),(Expected,'expected'),(Alignment,'alignment'))]
    if (index/'forms.npz').exists(): f=np.load(index/'forms.npz'); new=[f[x] for x in ('w','d','t')]; tr,al=enlarge(tr,new),enlarge(al,new)
    tr.bind(c); c.dead=(c.df1==0)&(np.diff(tr.ptr)==0); asked=np.load(index/'asked.npy'); bind_asked(c,asked); ow=Owned.load(model/'owned.npz').bind(c,np.load(index/'uo.npy'),np.load(index/'uq.npy'),[np.load(index/f'{k}.npy') for k in ('so','sl','sf')]); f1=First(c,tr); w1,w,wh,ed=z['w1'],z['w'],z['wh'],z['ed']; K1=int(CFG['serve']); b=np.load(model/'blocks.npz'); f=lambda k:b[k].astype(np.float32); bl=(PatternBlock(b['pv'],b['pf'],f('pm')).bind(c),TermBlock(b['tq'],b['td'],f('tm')).bind(c),RelationBlock(b['rq'],b['rd'],f('rm')).bind(c),EvidenceBlock(b['eed'],b['es'],b['eq'],f('em')))
    fix=Speller(z['spell']).bind(c,np.load(model/'cf.npy'),int(z['nd'])); pg=Page.load(index/'page.npz'); rd=Reader(c,sp_,tr,ex,al,asked,ow,bl,pg); T1=c.idf; cm=Company(z['cm']); rec=Record.load(model/'record.npz').bind(c,np.load(index/'record.npy'),SERVING[2])
    def score(q,cd,fs):
        """dense columns and picking scores of candidates, computed in chunks"""
        m=len(cd); r=min(CHUNKS,max(1,m//16)); co=np.linspace(0,m,r+1).astype(np.int64); qs=q.split(r); A=rd.columns(qs,co,cd,fs); return A,direct(c,qs,co,cd,A,ed,w).astype(np.float64)
    def search(text,k):
        q=Questions(c,[text],fix); t=q.t; u=np.unique(c.s1[t[t!=NO]])
        if not len(u): return []
        if len(u)>MAXTERMS: rare=u[np.argsort(-T1[u],kind='stable')[:MAXTERMS]]; q.t=t=np.where((t!=NO)&np.isin(c.s1[np.where(t==NO,0,t)],rare),t,NO).astype(np.uint32)
        n=min(len(u),MAXTERMS); od,sc=f1.search(q.o,q.t,1,w1,max(int(K1*min(1.,FULLDEPTH/n)),2*k),inner=1); m=int((od[0]!=NO).sum()); cd=od[0,:m].copy(); A,s=score(q,cd,(sc[0,:m]-sc[0,0]).astype(np.float32)); o=np.lexsort((cd,-s)); e=pg.around(cd[o[:NEARBY]],cd)
        if len(e): Ae,se=score(q,e,(f1.pair_scores(q.o,q.t,1,np.array([0,len(e)]),e,w1)-sc[0,0]).astype(np.float32)); cd=np.concatenate([cd,e]); A=np.concatenate([A,Ae]); s=np.concatenate([s,se]); o=np.lexsort((cd,-s))
        h=o[:Company.N]; one=np.array([0,len(h)]); Ah=np.ascontiguousarray(A[h]); f=cm(c,ex,ow,q,one,cd[h],s[h],direct(c,q,one,cd[h],Ah,ed,wh),Ah,c.kind[cd[h]])+rec(c,q,one,cd[h]); o=np.concatenate([h[np.lexsort((cd[h],-f))],o[Company.N:]]); d=c.unit[cd[o]]; _,f=np.unique(d,return_index=True); d=d[np.sort(f)[:k]]; return [ids[io[x]:io[x+1]].decode('utf8') for x in d]
    return search
