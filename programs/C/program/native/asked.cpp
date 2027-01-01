// Askability: P(term of a passage is asked about | its context in the passage). Logistic regression by Newton/IRLS on sparse one-hots.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <vector>
namespace ask{
using namespace std; typedef uint32_t u32; typedef int64_t i64; typedef uint8_t u8; typedef uint64_t u64;
static const u32 NO=0xffffffffu;
struct GA{const u32*tok;const i64*off;const u8*flg;const u32*s1;const u8*cls;const float*idf;const uint16_t*wc;u32 nw;const u64*hk;const float*hv;u64 mask;const float*E;int dim;i64 nE;const u8*verb;u32 topw;const u32*tid;u32 nT;}g;
// feature layout
enum{NC=1000,A_ID=0};
static u32 O_CL,O_IT,O_PL,O_SS,O_NX,O_PV,O_RK,O_CE,O_FL,O_BD,O_VB,O_UN,O_B0,DIM;
extern "C" u32 ask_init(const u32*tok,const i64*off,const u8*flg,const u32*s1,const u8*cls,const float*idf,const uint16_t*wc,u32 nw,const u64*hk,const float*hv,u64 cap,const float*E,int dim,i64 nE,const u8*verb,u32 topw,const u32*tid,u32 nT){
    g={tok,off,flg,s1,cls,idf,wc,nw,hk,hv,cap-1,E,dim,nE,verb,topw,tid,nT};u32 o=nT;O_CL=o;o+=NC+1;O_IT=o;o+=12*6;O_PL=o;o+=10*6;O_SS=o;o+=5*4;O_NX=o;o+=topw+16;O_PV=o;o+=topw+16;O_RK=o;o+=10*3;O_CE=o;o+=10*8;O_FL=o;o+=6*3;O_BD=o;o+=36;O_VB=o;o+=21;O_UN=o;o+=10;O_B0=o;o+=1;DIM=o;return DIM;}
static inline int bin(float x,const float*t,int n){int i=0;while(i<n&&x>=t[i])++i;return i;}
static inline float pmi(u32 a,u32 b){u64 k=(u64)a<<32|b,x=k;x^=x>>31;x*=0x9E3779B97F4A7C15ull;x^=x>>29;x&=g.mask;while(g.hk[x]!=~0ull){if(g.hk[x]==k)return g.hv[x];x=(x+1)&g.mask;}return 0;}
struct Sc{vector<pair<u32,u32>> o;vector<float> c;vector<u32> sid;vector<float> w;vector<vector<u32>> f;vector<u32> t;};
static const float T_i[]={1.f,1.8f,2.6f,3.4f,4.2f,5.f,6.f,7.f,8.f,9.5f,11.f},T_l[]={25,40,60,85,120},T_p[]={1,2,3,5,9,17,33,65,100},T_c[]={0.f,.08f,.16f,.24f,.32f,.4f,.5f,.6f,.72f},T_b[]={1.f,3.f,5.f,7.f,9.f},T_i8[]={1.2f,2.2f,3.2f,4.5f,6.f,8.f,10.f};
// unique stems of passage d (S.t) with feature lists (S.f)
static void doc(u32 d,Sc&S){i64 a=g.off[d];int m=g.off[d+1]-a;S.o.clear();S.sid.resize(m);int si=-1;for(int j=0;j<m;++j){if((g.flg[a+j]&1)||si<0)++si;S.sid[j]=si;S.o.push_back({g.s1[g.tok[a+j]],(u32)j});}sort(S.o.begin(),S.o.end());int D=g.dim;S.c.assign(D,0.f);S.t.clear();S.w.clear();vector<pair<int,int>> R;
    for(size_t i=0;i<S.o.size();){size_t e=i;while(e<S.o.size()&&S.o[e].first==S.o[i].first)++e;u32 x=S.o[i].first;float w=(1+log((float)(e-i)))*g.idf[x];S.t.push_back(x);S.w.push_back(w);R.push_back({(int)i,(int)e});if(x<g.nE){const float*v=g.E+(size_t)x*D;for(int k=0;k<D;++k)S.c[k]+=w*v[k];}i=e;}
    int n=S.t.size();S.f.resize(max<size_t>(S.f.size(),n));int lb=bin(m,T_l,5);vector<float> sw(S.w);sort(sw.begin(),sw.end(),greater<float>());
    for(int i=0;i<n;++i){auto&f=S.f[i];f.clear();u32 x=S.t[i];auto[b,e]=R[i];int tf=e-b,p0=S.o[b].second;u32 t0=g.tok[a+p0];if(g.tid[x]<g.nT)f.push_back(g.tid[x]);f.push_back(O_CL+(t0<g.nw&&g.wc[t0]<NC?g.wc[t0]:NC));int ib=bin(g.idf[x],T_i,11),i8=bin(g.idf[x],T_i8,7),ic=i8<=1?0:i8<=3?1:2;f.push_back(O_IT+ib*6+min(tf,6)-1);f.push_back(O_PL+bin(p0,T_p,9)*6+lb);
        int ns=1;for(int k=b+1;k<e;++k)ns+=S.sid[S.o[k].second]!=S.sid[S.o[k-1].second];f.push_back(O_SS+min((int)S.sid[p0],4)*4+min(ns,4)-1);int rk=lower_bound(sw.begin(),sw.end(),S.w[i],greater<float>())-sw.begin();f.push_back(O_RK+(rk<6?rk:rk<9?6:rk<14?7:rk<22?8:9)*3+(lb<=1?0:lb<=3?1:2));
        if(x<g.nE){const float*v=g.E+(size_t)x*D;float dt=0,nn=0;for(int k=0;k<D;++k){float y=S.c[k]-S.w[i]*v[k];dt+=y*v[k];nn+=y*y;}f.push_back(O_CE+bin(dt/sqrt(nn+1e-9f),T_c,9)*8+i8);}
        u8 z=0;float bl=99,br=99;int vd=99;for(int k=b;k<e;++k){int j=S.o[k].second;u8 F=g.flg[a+j];if((F&2)&&!(F&1))z|=1;if(F&4)z|=2;if(F&8)z|=4;if(F&16)z|=8;if(F&32)z|=16;if(F&1)z|=32;auto sym=[&](u32 t)->u32{return g.cls[t]?g.cls[t]:t<g.topw?16+t:6;};
            u32 pv=(j==0)?8u:(F&1)?9u:sym(g.tok[a+j-1]),nx=j+1>=m?8u:(g.flg[a+j+1]&1)?9u:sym(g.tok[a+j+1]);if(k<b+4){f.push_back(O_PV+pv);f.push_back(O_NX+nx);}bl=min(bl,(j>0&&!(F&1))?pmi(g.tok[a+j-1],g.tok[a+j]):0.f);br=min(br,(j+1<m&&!(g.flg[a+j+1]&1))?pmi(g.tok[a+j],g.tok[a+j+1]):0.f);for(int q=j+1;q<m&&q<j+12&&!(g.flg[a+q]&1);++q)if(g.verb[g.tok[a+q]]){vd=min(vd,q-j);break;}}
        for(int k=0;k<6;++k)if(z>>k&1)f.push_back(O_FL+k*3+ic);f.push_back(O_BD+bin(bl,T_b,5)*6+bin(br,T_b,5));f.push_back(O_VB+(vd==99?0:vd<=3?vd:vd<=5?4:vd<=8?5:6)*3+min((int)S.sid[p0],2));f.push_back(O_UN+min(9,n/8));sort(f.begin(),f.end());f.erase(unique(f.begin(),f.end()),f.end());}}
struct Inst{vector<i64> ptr;vector<u32> idx;vector<float> w;vector<u8> y;}I_;
// pairs (query i -> positive doc pd[i]); negatives (y=0) subsampled 1/ns
extern "C" i64 ask_make(const i64*qo,const u32*qt,const u32*pd,i64 np,int ns,int T){vector<Inst> P(T);
    #pragma omp parallel num_threads(T)
    {auto&I=P[omp_get_thread_num()];Sc S;vector<u32> q;
    #pragma omp for schedule(dynamic,128)
    for(i64 i=0;i<np;++i){q.clear();for(i64 j=qo[i];j<qo[i+1];++j)if(qt[j]!=NO)q.push_back(g.s1[qt[j]]);doc(pd[i],S);u64 h=i*0x9E3779B97F4A7C15ull+99;for(size_t k=0;k<S.t.size();++k){bool y=find(q.begin(),q.end(),S.t[k])!=q.end();h^=h<<13;h^=h>>7;h^=h<<17;if(!y&&(h>>20)%ns)continue;I.ptr.push_back(S.f[k].size());I.idx.insert(I.idx.end(),S.f[k].begin(),S.f[k].end());I.y.push_back(y);I.w.push_back(y?1.f:ns);}}}
    I_=Inst();I_.ptr.push_back(0);for(auto&p:P){for(i64 x:p.ptr)I_.ptr.push_back(I_.ptr.back()+x);I_.idx.insert(I_.idx.end(),p.idx.begin(),p.idx.end());I_.w.insert(I_.w.end(),p.w.begin(),p.w.end());I_.y.insert(I_.y.end(),p.y.begin(),p.y.end());p=Inst();}return I_.y.size();}
extern "C" double ask_newton(const double*w,double*grad,double*H,int T){i64 n=I_.y.size();vector<float> p(n);double L=0;
    #pragma omp parallel for reduction(+:L) num_threads(T)
    for(i64 i=0;i<n;++i){double s=0;for(i64 k=I_.ptr[i];k<I_.ptr[i+1];++k)s+=w[I_.idx[k]];double q=1/(1+exp(-s));p[i]=q;L-=I_.w[i]*log(max(1e-12,I_.y[i]?q:1-q));}
    memset(grad,0,DIM*8);if(H){memset(H,0,(size_t)DIM*DIM*8);}const int BL=T*8;
    #pragma omp parallel for schedule(dynamic,1) num_threads(T)
    for(int b=0;b<BL;++b)for(i64 i=0;i<n;++i){float r=I_.w[i]*(p[i]-I_.y[i]),h=I_.w[i]*p[i]*(1-p[i]);for(i64 k=I_.ptr[i];k<I_.ptr[i+1];++k){u32 x=I_.idx[k];if((int)(x%BL)!=b)continue;grad[x]+=r;if(H){double*z=H+(size_t)x*DIM;for(i64 q=I_.ptr[i];q<I_.ptr[i+1];++q)z[I_.idx[q]]+=h;}}}
    return L;}
extern "C" void ask_free(){I_=Inst();}
// per-token askability log-odds for all passages, stored per token position as int8 (16 steps per nat)
extern "C" void ask_all(const float*w,i64 nd,int8_t*out,int T){
    #pragma omp parallel num_threads(T)
    {Sc S;
    #pragma omp for schedule(dynamic,2048)
    for(i64 d=0;d<nd;++d){doc(d,S);size_t k=0;vector<float> v(S.t.size());for(size_t i=0;i<S.t.size();++i){float s=0;for(u32 x:S.f[i])s+=w[x];v[i]=s;}for(size_t i=0,o=0;i<S.t.size();++i)for(;o<S.o.size()&&S.o[o].first==S.t[i];++o)out[g.off[d]+S.o[o].second]=(int8_t)max(-127.f,min(127.f,roundf(v[i]*16)));(void)k;}}}
}
