// near-duplicate siblings of labelled passages: units that share a good part of their 6-grams with a unit some question was labelled with.
// For (q,d): how similar q is to the questions that own the siblings of d, leaving q itself (and identical texts) out.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <vector>
namespace sib_{
using namespace std; typedef uint32_t u32; typedef int64_t i64; typedef uint64_t u64;
static const int G=6,MAXT=120,MAXDF=40;
template<class F> static inline int shingles(const u32*t,i64 n,F f){int k=0;n=min<i64>(n,MAXT);for(i64 i=0;i+G<=n;++i,++k){u64 h=0;for(int g=0;g<G;++g){h=(h^t[i+g])*0x9E3779B97F4A7C15ull;h^=h>>29;}f(h);}return k;}
struct E{u64 h;u32 r;};
struct S{vector<i64> o;vector<u32> l;vector<float> f;};
// lab: labelled units, ascending. A pair (u,l) is kept when at least `share` of the 6-grams of u occur in l; the `cap` closest per unit
extern "C" void* sib_make(const u32*tok,const i64*off,i64 nu,const u32*lab,i64 nl,double share,int cap,int T){
    const int B=1024;vector<vector<vector<E>>> part(T,vector<vector<E>>(B));vector<vector<E>> P(B);vector<u64> bits((size_t)1<<24,0);const int SH=64-30;      // 2^30 bits
    #pragma omp parallel for schedule(static) num_threads(T)
    for(i64 r=0;r<nl;++r){auto&V=part[omp_get_thread_num()];u32 u=lab[r];shingles(tok+off[u],off[u+1]-off[u],[&](u64 h){V[h>>54].push_back({h,(u32)r});u64 b=h>>SH;__atomic_fetch_or(&bits[b>>6],1ull<<(b&63),__ATOMIC_RELAXED);});}
    #pragma omp parallel for schedule(dynamic,4) num_threads(T)
    for(int b=0;b<B;++b){for(auto&V:part){P[b].insert(P[b].end(),V[b].begin(),V[b].end());vector<E>().swap(V[b]);}sort(P[b].begin(),P[b].end(),[](const E&x,const E&y){return x.h!=y.h?x.h<y.h:x.r<y.r;});}
    S*s=new S();vector<vector<u32>> L(T),N(T);vector<vector<float>> F(T);vector<vector<i64>> W(T);const int C=T*16;vector<int> who(C);vector<i64> at(C),cnt(C);
    #pragma omp parallel for schedule(dynamic,1) num_threads(T)
    for(int c=0;c<C;++c){int t=omp_get_thread_num();who[c]=t;at[c]=N[t].size();cnt[c]=L[t].size();vector<u32> hit;vector<pair<float,u32>> z;
        for(i64 u=nu*c/C;u<nu*(c+1)/C;++u){hit.clear();int k=shingles(tok+off[u],off[u+1]-off[u],[&](u64 h){u64 b=h>>SH;if(!(bits[b>>6]>>(b&63)&1))return;auto&V=P[h>>54];auto i=lower_bound(V.begin(),V.end(),h,[](const E&x,u64 y){return x.h<y;});auto j=i;while(j!=V.end()&&j->h==h)++j;if(j-i>MAXDF)return;for(;i!=j;++i)hit.push_back(i->r);});
            z.clear();if(k&&!hit.empty()){sort(hit.begin(),hit.end());for(size_t i=0;i<hit.size();){size_t j=i;while(j<hit.size()&&hit[j]==hit[i])++j;float f=min(1.f,(float)(j-i)/k);if(f>=share&&lab[hit[i]]!=u)z.push_back({-f,hit[i]});i=j;}sort(z.begin(),z.end());if((int)z.size()>cap)z.resize(cap);}
            N[t].push_back(z.size());for(auto&x:z){L[t].push_back(x.second);F[t].push_back(-x.first);}}}
    s->o.assign(nu+1,0);for(int c=0;c<C;++c){i64 a=nu*c/C,b=nu*(c+1)/C;for(i64 u=a;u<b;++u)s->o[u+1]=N[who[c]][at[c]+u-a];}for(i64 u=0;u<nu;++u)s->o[u+1]+=s->o[u];s->l.resize(s->o[nu]);s->f.resize(s->o[nu]);
    for(int c=0;c<C;++c){i64 a=nu*c/C,b=nu*(c+1)/C;copy(L[who[c]].begin()+cnt[c],L[who[c]].begin()+cnt[c]+s->o[b]-s->o[a],s->l.begin()+s->o[a]);copy(F[who[c]].begin()+cnt[c],F[who[c]].begin()+cnt[c]+s->o[b]-s->o[a],s->f.begin()+s->o[a]);}
    return s;}
extern "C" i64 sib_n(void*h){return ((S*)h)->l.size();}
extern "C" void sib_get(void*h,i64*o,u32*l,float*f){S*s=(S*)h;memcpy(o,s->o.data(),s->o.size()*8);memcpy(l,s->l.data(),s->l.size()*4);memcpy(f,s->f.data(),s->f.size()*4);delete s;}
// so/sl/sf: unit -> labelled siblings (rows of lab) and overlap; lo/lq: labelled row -> owning questions; the rest as in own()
extern "C" void sib_own(const i64*so,const u32*sl,const float*sf,const i64*lo,const u32*lq,const i64*qo,const u32*qt,const float*w,const u64*key,const i64*uo,const u32*ut,const u64*uk,i64 n,const i64*co,const u32*cd,float*out,int C,int T){
    #pragma omp parallel for schedule(dynamic,64) num_threads(T)
    for(i64 q=0;q<n;++q){const u32*a=ut+uo[q],*ae=ut+uo[q+1];float A=0;for(auto p=a;p<ae;++p)A+=w[*p];
        for(i64 r=co[q];r<co[q+1];++r){float*o=out+r*C;for(int c=0;c<C;++c)o[c]=0;u32 d=cd[r];float bj=-1,mf=0,zm=-9;int m=0;
            for(i64 y=so[d];y<so[d+1];++y){bool used=false;for(i64 z=lo[sl[y]];z<lo[sl[y]+1];++z){u32 x=lq[z];if(key[x]==uk[q])continue;used=true;++m;const u32*b=qt+qo[x],*be=qt+qo[x+1];float I=0,B=0;for(auto p=b;p<be;++p)B+=w[*p];auto p=a;auto s=b;while(p<ae&&s<be){if(*p<*s)++p;else if(*s<*p)++s;else{I+=w[*p];++p;++s;}}
                float j=I/max(A+B-I,1e-6f),g=min(1.f,max(0.f,(sf[y]-.15f)/.6f)),v=g*(j-.4f);zm=max(zm,v);bj=max(bj,j);}if(used)mf=max(mf,sf[y]);}
            if(m){o[0]=1+zm;o[1]=1+bj;o[2]=1+mf;o[3]=m;}}}}
}
