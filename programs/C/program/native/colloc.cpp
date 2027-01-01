// surface bigram PMI table (count >= minc) as an open-addressing hash
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <omp.h>
#include <vector>
namespace bg{
using namespace std; typedef uint32_t u32; typedef uint64_t u64; typedef int64_t i64;
static u64 hx(u64 x){x^=x>>31;x*=0x9E3779B97F4A7C15ull;x^=x>>29;return x;}
struct Out{vector<u64> k;vector<float> v;};
extern "C" void* bg_make(const u32*tok,const i64*off,const uint8_t*flg,i64 nd,const u32*cf,int minc,int T){const int S=256;vector<vector<vector<u64>>> P(T,vector<vector<u64>>(S));i64 N=off[nd];
    #pragma omp parallel num_threads(T)
    {auto&p=P[omp_get_thread_num()];
    #pragma omp for schedule(static)
    for(i64 d=0;d<nd;++d)for(i64 j=off[d];j+1<off[d+1];++j)if(!(flg[j+1]&1)){u32 a=tok[j],b=tok[j+1];if(cf[a]>=(u32)minc&&cf[b]>=(u32)minc){u64 k=(u64)a<<32|b;p[hx(k)>>56].push_back(k);}}}
    vector<Out> O(S);
    #pragma omp parallel for schedule(dynamic,1) num_threads(T)
    for(int s=0;s<S;++s){vector<u64> a;for(auto&p:P){a.insert(a.end(),p[s].begin(),p[s].end());vector<u64>().swap(p[s]);}sort(a.begin(),a.end());for(size_t i=0;i<a.size();){size_t e=i;while(e<a.size()&&a[e]==a[i])++e;double n=e-i;if((i64)n>=minc){double pm=log((n-.5)*(double)N/((double)cf[a[i]>>32]*cf[(u32)a[i]]));if(pm>1){O[s].k.push_back(a[i]);O[s].v.push_back(pm);}}i=e;}}
    Out*R=new Out;for(auto&o:O){R->k.insert(R->k.end(),o.k.begin(),o.k.end());R->v.insert(R->v.end(),o.v.begin(),o.v.end());}return R;}
extern "C" i64 bg_n(void*h){return ((Out*)h)->k.size();}
extern "C" void bg_get(void*h,u64*k,float*v,u64 cap){Out*o=(Out*)h;for(u64 i=0;i<cap;++i)k[i]=~0ull;for(size_t i=0;i<o->k.size();++i){u64 z=hx(o->k[i])&(cap-1);while(k[z]!=~0ull)z=(z+1)&(cap-1);k[z]=o->k[i];v[z]=o->v[i];}delete o;}
}
