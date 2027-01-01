"""Native library, corpus arrays and small numeric helpers shared by fit, build and search."""
import ctypes as C, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
SRC=Path(__file__).resolve().parent/'native'; NO=0xffffffff
T=min(16,len(os.sched_getaffinity(0))); P=C.c_void_p; I=C.c_int64; N_=C.c_int; R=C.c_float; U32=C.c_uint32; U64=C.c_uint64; D=C.c_double
_t0=time.time()
def say(*a): print(f'[{time.time()-_t0:7.1f}s]',*a,file=sys.stderr,flush=True)
def p(a): return None if a is None else a.ctypes.data_as(P)
def compile_native(out):
    """every native/*.cpp -> out/engine.so (portable AVX2 build, nothing is written next to the sources)"""
    out=Path(out); objs=[]; cxx=os.getenv('CXX','g++'); fl=['-O3','-std=c++17','-march=x86-64-v3','-fopenmp','-fPIC']
    fast={'firststage','solver','pattern','termblock','expect','soft','relation','align'}      # kernels whose sums may be re-associated
    def one(f): o=out/(f.stem+'.o'); subprocess.run([cxx,*fl,*(['-ffast-math'] if f.stem in fast else []),'-c',str(f),'-o',str(o)],check=True); return str(o)
    with ThreadPoolExecutor(8) as ex: objs=list(ex.map(one,sorted(SRC.glob('*.cpp'))))
    subprocess.run([cxx,'-shared','-fopenmp','-o',str(out/'engine.so'),*objs],check=True)
    for o in objs: os.unlink(o)
SIG={ # name: (restype, argtypes)
 'analyse':(I,[C.c_char_p,C.c_char_p,C.c_char_p,I,N_,N_,N_,N_]),'toks':(I,[C.c_char_p,P,I,P,I,P,P]),'stems':(I,[C.c_char_p,I,N_,P,I]),'fmt_qs':(None,[C.c_char_p,P,I,P]),
 'inv_count':(I,[P,P,I,P,I,P,N_]),'inv_fill':(None,[P,P,I,P,I,P,P,P,P,N_]),
 'em_fit':(P,[P]*6+[I,N_,R,R,N_]),'em_get':(I,[P,R,P,P,P]),'em_free':(None,[P]),
 'rem_fit':(P,[P]*6+[I,P,N_,R,R,N_]),'rem_get':(I,[P,R,P,P,P,P]),'rem_free':(None,[P]),'rem_feat':(None,[P]*7+[I,P,P,I,P,P,P,N_,N_]),
 'al_fit':(P,[P]*8+[I,N_,R,R,N_]),'al_get':(I,[P,R,P,P,P]),'al_free':(None,[P]),'al_walk':(D,[P]*8+[I]+[P]*3+[I,P,P,N_]),'al_feat':(None,[P]*14+[I,P,R]+[P]*2+[I]+[P]*3+[N_]),
 'ask_init':(U32,[P]*7+[U32,P,P,U64,P,N_,I,P,U32,P,U32]),'ask_make':(I,[P,P,P,I,N_,N_]),'ask_newton':(D,[P,P,P,N_]),'ask_all':(None,[P,I,P,N_]),'ask_free':(None,[]),
 'gram':(None,[P,P,I,N_,P,P,I,N_,P,P,N_]),'ctxcount':(None,[P,P,P,I,N_,U32,U32,P,N_]),'bg_make':(P,[P,P,P,I,P,N_,N_]),'bg_n':(I,[P]),'bg_get':(None,[P,P,P,U64]),
 'soft':(None,[P]*9+[I,P,N_,I,P,N_,I,P,P,I,P,P,P,N_]),'own':(None,[P]*9+[I]+[P]*3+[N_,N_]),'own_gap':(None,[P]*9+[I]+[P]*3+[N_,N_,P,N_]),'sib_make':(P,[P,P,I,P,I,D,N_,N_]),'sib_n':(I,[P]),'sib_get':(None,[P]*4),'sib_own':(None,[P]*12+[I]+[P]*3+[N_,N_]),
 'contrast_dim':(N_,[]),'contrast':(None,[P]*7+[I,P,P,I]+[P]*5+[R,R,P,P,N_]),
 'p2_init':(None,[P]*7+[U32]),'p2_fmt':(None,[P]),'p2_wc':(None,[P,U32]),'p2_vocab':(I,[P,P,I,P,P,N_,I,P,N_]),'p2_dict':(None,[P,I]),'p2_score':(None,[P,P,I,P,P,P,P,P,N_,N_,P,N_]),'p2_rows':(None,[P,P,I,P,P,N_,P,P,N_]),
 'p3_init':(None,[P]*7+[U32]+[P]*4+[I]),'p3_dict':(None,[P,I,P,I]),'p3_wc':(None,[P,P,P,U32]),'p3_vec':(None,[P,U32,N_]),'p3_vocab':(None,[P,P,I,I,P,P,I,I,P,I,I,P,P,N_]),'p3_score':(None,[P,P,I,P,P,P,N_,P,N_]),'p3_units':(None,[P,P,I,P,N_]),'p3_qrows':(None,[P,P,I,P,P,P,N_]),'p3_rows':(None,[P,P,I,P,P,P,P,P,N_]),
 'p6_init':(None,[P]*7+[U32,P,U32]),'p6_tr':(None,[P]*4+[I]),'p6_dict':(None,[P,I,P,I]),'p6_vocab':(None,[P,P,I,I,P,P,I,I,P,I,I,P,P,N_]),'p6_score':(None,[P,P,I,P,P,P,N_,P,N_]),'p6_units':(None,[P,P,I,P,N_]),'p6_qrows':(None,[P,P,I,P,P,P,N_]),'p6_rows':(None,[P,P,I,P,P,P,P,P,N_]),
 'b_grad':(None,[I]+[P]*8+[N_,N_,P,N_]),'b_cov':(None,[I]+[P]*7+[N_,N_,P,U64,N_]),'b_score':(None,[I]+[P]*8+[N_,P,N_]),'b_cqq':(None,[I,P,P,N_,P,N_]),'rk_resid':(D,[P,I,P,P,P,D,D,P,N_]),'rk_span':(D,[P,I,P,P,N_,P,P,P,D,D,P,P,N_]),
 'form_make':(I,[P,P,I,P,P,N_,N_]),'form_get':(None,[P]*4+[N_]),'form_joined':(I,[P,P,I,P,P,U64]+[P]*4+[I,N_]),'form_cooc':(None,[P]*7+[I,N_,P,N_]),'form_topic':(None,[P]*6+[I,P,N_,N_,I,P,P,N_]),'form_estep':(D,[P]*6+[I]+[P]*3+[I,P,P,N_]),
 'pg_graph':(P,[P,P,P,I,N_,N_]),'pg_bags':(P,[P]*4+[I,P,P,N_,N_]),'pg_n':(I,[P]),'pg_get':(None,[P]*4),'pg_dim':(N_,[]),'pg_cols':(None,[P]*4+[I]+[P]*8+[I]+[P]*3+[N_]),
 'rec_index':(I,[P,P,I,N_,R,I]+[P]*3),'rec_sum':(None,[N_]+[P]*5+[I,N_]+[P]*4+[I]+[P]*3+[U32,P,P,N_]),'rec_memory':(None,[N_]+[P]*5+[I,N_]+[P]*4+[I]+[P]*3+[U32,P,P,N_,N_]),'rec_claims':(None,[P]*10+[I]+[P]*3+[N_,N_]),
 'fx_init':(None,[P]*6+[I]),'fx_m1':(None,[P]*4+[I]),'fx_ex':(None,[P,P,U64,P,N_,I,P]),'fx_ask':(None,[P]),'fx_fmt':(None,[P,P]),'fx_aux':(None,[P,N_,N_,P]),'fx_dim':(N_,[]),'fx_make':(P,[P,P,I,P,P,P,N_]),'fx_free':(None,[P]),'fx_onehot':(None,[P,N_,P,P,N_]),'fx_evidence':(None,[P,P,I]+[P]*5+[N_,P,N_]),'fx_score':(None,[P,P,P,N_]),'fx_newton':(D,[P,P,P,P,N_,P,P,N_]),'fx_rr':(D,[P,P,P,P,N_,D,P,P,N_]),'fx_depth':(None,[D]),'fx_rrline':(None,[P,P,P,P,P,I,D,P,N_,P,N_]),'fx_line':(None,[P,P,P,P,P,I,P,N_,P,N_]),'fx_direct':(None,[P,P,I,P,P,P,P,N_]),
 'fs_init':(None,[P]*5+[I]+[P]*4+[P]*3+[I,R,N_]),'fs_dim':(N_,[]),'fs_rows':(None,[P,P,I,P,P,P,P,N_]),'fs_search':(None,[P,P,I,P,N_,P,P,N_,N_]),'cl_newton':(D,[I]+[P]*6+[N_,P,P,N_]),'cl_score':(None,[I,P,P,P,P,N_]),
 'sp_near':(I,[P,P,P,I,P,P,I,N_,P,P,P,N_]),'sp_cooc':(None,[P,P,P,N_,P,N_,I,P,N_])}
class Lib:
    def __init__(s,path):
        s.dll=C.CDLL(str(path))
        for k,(r,a) in SIG.items(): f=getattr(s.dll,k); f.restype=r; f.argtypes=a; setattr(s,k,f)
        s.hold={}       # arrays whose addresses the library keeps
def words_of(lib,texts):
    """tokens of several texts: (list of words, flags, offsets)"""
    b=[t.encode('utf8','replace') for t in texts]; off=np.zeros(len(b)+1,np.int64); np.cumsum([len(x) for x in b],out=off[1:]); buf=b''.join(b); cap=len(buf)*3+64; out=np.empty(cap,np.uint8); fl=np.empty(cap,np.uint8); cnt=np.empty(max(len(b),1),np.uint32)
    n=lib.toks(buf,p(off),len(b),p(out),cap,p(fl),p(cnt)); w=out[:n].tobytes().decode('utf8','replace').split('\n')[:-1]; return w,fl[:len(w)].copy(),np.concatenate([[0],np.cumsum(cnt[:len(b)],dtype=np.int64)])
def stem_words(lib,words,level):
    if not len(words): return []
    s=('\n'.join(words)+'\n').encode('utf8','replace'); cap=len(s)+len(words)*2+16; out=np.empty(cap,np.uint8); n=lib.stems(s,len(s),level,p(out),cap); assert n>0; return out[:n].tobytes().decode('utf8','replace').split('\n')[:-1]
def idmap(words):
    d={}; return np.array([d.setdefault(x,len(d)) for x in words],np.uint32),d
def csr(lists,dt=np.uint32):
    o=np.zeros(len(lists)+1,np.int64); np.cumsum([len(x) for x in lists],out=o[1:]); return o,(np.concatenate(lists).astype(dt) if len(lists) and o[-1] else np.zeros(0,dt))
def pick(qo,qt,ids):
    """rows ids of a CSR table"""
    n=np.diff(qo)[ids]; o=np.zeros(len(ids)+1,np.int64); np.cumsum(n,out=o[1:]); st=np.repeat(qo[ids]-o[:-1],n); return o,qt[st+np.arange(o[-1])]
def flat(od):
    """candidate matrix padded with NO -> offsets, ids"""
    ok=od!=NO; o=np.zeros(len(od)+1,np.int64); np.cumsum(ok.sum(1),out=o[1:]); return o,od[ok].astype(np.uint32).copy()
def jsonl(path):
    with open(path,encoding='utf8') as f:
        for l in f:
            if l.strip(): yield json.loads(l)
