// IBM Model 1 by EM over (query, positive passage) pairs. Sparse exact tables, no gradients.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <parallel/algorithm>
#include <vector>
namespace em{
using namespace std;
typedef uint32_t u32; typedef uint64_t u64; typedef int64_t i64;
struct Tab { vector<u64> key; vector<float> t; };          // key = q<<32 | d, sorted
// pairs: np pairs, each with query terms (qo,qt: unique ids) and passage doc id; map: surface->term id
extern "C" void* em_fit(const u32*tok,const i64*off,const u32*map,const i64*qo,const u32*qt,const u32*pd,i64 np,int iters,float kappa,float selfp,int T){
    vector<i64> st(np+1,0);vector<vector<u32>> D(np);
    #pragma omp parallel for schedule(dynamic,256) num_threads(T)
    for(i64 i=0;i<np;++i){auto&v=D[i];u32 d=pd[i];for(i64 j=off[d];j<off[d+1];++j)v.push_back(map[tok[j]]);sort(v.begin(),v.end());v.erase(unique(v.begin(),v.end()),v.end());}
    for(i64 i=0;i<np;++i)st[i+1]=st[i]+(qo[i+1]-qo[i])*D[i].size();
    vector<u64> occ(st[np]);
    #pragma omp parallel for schedule(dynamic,256) num_threads(T)
    for(i64 i=0;i<np;++i){i64 z=st[i];for(i64 a=qo[i];a<qo[i+1];++a)for(u32 x:D[i])occ[z++]=(u64)qt[a]<<32|x;}
    Tab*B=new Tab;B->key=occ;omp_set_num_threads(T);__gnu_parallel::sort(B->key.begin(),B->key.end());B->key.erase(unique(B->key.begin(),B->key.end()),B->key.end());size_t K=B->key.size();
    vector<u32> ix(occ.size());
    #pragma omp parallel for schedule(static) num_threads(T)
    for(size_t i=0;i<occ.size();++i)ix[i]=lower_bound(B->key.begin(),B->key.end(),occ[i])-B->key.begin();
    vector<u64>().swap(occ);u32 nd=0;for(u64 k:B->key)nd=max(nd,(u32)k);++nd;
    B->t.assign(K,1.f);vector<float> c(K);
    for(int it=0;it<iters;++it){
        memset(c.data(),0,K*4);
        #pragma omp parallel for schedule(dynamic,256) num_threads(T)
        for(i64 i=0;i<np;++i){size_t m=D[i].size();i64 z=st[i];for(i64 a=qo[i];a<qo[i+1];++a,z+=m){float s=1e-9f;for(size_t j=0;j<m;++j)s+=B->t[ix[z+j]];float v=1.f/s;for(size_t j=0;j<m;++j){u32 k=ix[z+j];float add=B->t[k]*v;
            #pragma omp atomic
            c[k]+=add;}}}
        vector<double> sd(nd,0);for(size_t k=0;k<K;++k)sd[(u32)B->key[k]]+=c[k];
        #pragma omp parallel for num_threads(T)
        for(size_t k=0;k<K;++k){u32 d=B->key[k],q=B->key[k]>>32;B->t[k]=(c[k]+(q==d?kappa*selfp:0.f))/(sd[d]+kappa);}
    }
    return B;}
extern "C" i64 em_get(void*h,float minp,u32*q,u32*d,float*t){Tab*B=(Tab*)h;i64 n=0;for(size_t k=0;k<B->key.size();++k)if(B->t[k]>=minp){if(q){q[n]=B->key[k]>>32;d[n]=(u32)B->key[k];t[n]=B->t[k];}++n;}return n;}
extern "C" void em_free(void*h){delete (Tab*)h;}
}
