// Products with the Gram matrix of the normalised tf-idf passage matrix, the only large operation behind the topical directions.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <vector>
namespace lsa{
using namespace std;
typedef uint32_t u32; typedef int64_t i64;
static const u32 NO=0xffffffffu;
struct TW{u32 t;float w;};
static inline void bag(const u32*tok,i64 a,i64 b,const u32*map,const float*wt,vector<u32>&s,vector<TW>&o){s.clear();o.clear();for(i64 j=a;j<b;++j){u32 x=tok[j]==NO?NO:map[tok[j]];if(x!=NO)s.push_back(x);}sort(s.begin(),s.end());float n=0;for(size_t i=0;i<s.size();){size_t e=i;while(e<s.size()&&s[e]==s[i])++e;float w=wt[s[i]]*(1+log((float)(e-i)));o.push_back({s[i],w});n+=w*w;i=e;}n=n>0?1/sqrt(n):0;for(auto&x:o)x.w*=n;}
// Z = X'X Q over every step-th passage
extern "C" void gram(const u32*tok,const i64*off,i64 nd,int step,const u32*map,const float*wt,i64 V,int k,const float*Q,float*Z,int T){
    vector<vector<float>> loc(T);
    #pragma omp parallel num_threads(T)
    {int t=omp_get_thread_num();auto&L=loc[t];L.assign((size_t)V*k,0.f);vector<u32> s;vector<TW> o;vector<float> y(k);
        #pragma omp for schedule(dynamic,2048)
        for(i64 d=0;d<nd;d+=step){bag(tok,off[d],off[d+1],map,wt,s,o);fill(y.begin(),y.end(),0.f);for(auto&x:o){const float*q=Q+(size_t)x.t*k;for(int i=0;i<k;++i)y[i]+=x.w*q[i];}for(auto&x:o){float*z=&L[(size_t)x.t*k];for(int i=0;i<k;++i)z[i]+=x.w*y[i];}}
        #pragma omp for schedule(static)
        for(i64 v=0;v<V;++v){float*z=Z+(size_t)v*k;memset(z,0,k*4);for(int q=0;q<T;++q){float*l=&loc[q][(size_t)v*k];for(int i=0;i<k;++i)z[i]+=l[i];}}
    }}
}
