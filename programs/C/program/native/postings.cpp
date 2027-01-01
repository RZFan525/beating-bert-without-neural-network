// Inverted index by inflection stem: unique (term,unit) postings with capped frequency.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <vector>
namespace ix{
using namespace std;
typedef uint32_t u32; typedef int64_t i64;
// count unique (term,doc) postings. map: surface id -> term id (0xffffffff = skip)
extern "C" i64 inv_count(const u32*tok,const i64*off,i64 nd,const u32*map,i64 nt,i64*ptr,int T){
    vector<vector<u32>> cnt(T);
    #pragma omp parallel num_threads(T)
    {int t=omp_get_thread_num();auto&c=cnt[t];c.assign(nt,0);i64 a=nd*t/T,b=nd*(t+1)/T;vector<u32> s;
        for(i64 d=a;d<b;++d){s.clear();for(i64 j=off[d];j<off[d+1];++j){u32 x=map[tok[j]];if(x!=0xffffffffu)s.push_back(x);}sort(s.begin(),s.end());s.erase(unique(s.begin(),s.end()),s.end());for(u32 x:s)++c[x];}}
    ptr[0]=0;for(i64 x=0;x<nt;++x){i64 z=0;for(int t=0;t<T;++t)z+=cnt[t][x];ptr[x+1]=ptr[x]+z;}return ptr[nt];}
extern "C" void inv_fill(const u32*tok,const i64*off,i64 nd,const u32*map,i64 nt,const i64*ptr,u32*doc,uint8_t*tf,u32*dl,int T){
    vector<vector<u32>> cnt(T);
    #pragma omp parallel num_threads(T)
    {int t=omp_get_thread_num();auto&c=cnt[t];c.assign(nt,0);i64 a=nd*t/T,b=nd*(t+1)/T;vector<u32> s;
        for(i64 d=a;d<b;++d){s.clear();for(i64 j=off[d];j<off[d+1];++j){u32 x=map[tok[j]];if(x!=0xffffffffu)s.push_back(x);}sort(s.begin(),s.end());s.erase(unique(s.begin(),s.end()),s.end());for(u32 x:s)++c[x];}
        #pragma omp barrier
        #pragma omp for schedule(static)
        for(i64 x=0;x<nt;++x){u32 z=0;for(int q=0;q<T;++q){u32 k=cnt[q][x];cnt[q][x]=z;z+=k;}}
        for(i64 d=a;d<b;++d){s.clear();for(i64 j=off[d];j<off[d+1];++j){u32 x=map[tok[j]];if(x!=0xffffffffu)s.push_back(x);}dl[d]=s.size();sort(s.begin(),s.end());
            for(size_t i=0;i<s.size();){size_t e=i;while(e<s.size()&&s[e]==s[i])++e;i64 p=ptr[s[i]]+c[s[i]]++;doc[p]=d;tf[p]=min<size_t>(255,e-i);i=e;}}
    }}
}
