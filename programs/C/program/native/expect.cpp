// Reversed Model 1: which passage words does a question term predict in its answers? Every distinct passage word is explained by one question term or by the background.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <parallel/algorithm>
#include <vector>
namespace rem{
using namespace std; typedef uint32_t u32; typedef uint64_t u64; typedef int64_t i64;
struct Tab{vector<u64> key;vector<float> t;};
extern "C" void* rem_fit(const u32*tok,const i64*off,const u32*map,const i64*qo,const u32*qt,const u32*pd,i64 np,const float*pbg,int iters,float kappa,float nullw,int T){
    vector<i64> st(np+1,0);vector<vector<u32>> D(np);
    #pragma omp parallel for schedule(dynamic,256) num_threads(T)
    for(i64 i=0;i<np;++i){auto&v=D[i];u32 d=pd[i];for(i64 j=off[d];j<off[d+1];++j)v.push_back(map[tok[j]]);sort(v.begin(),v.end());v.erase(unique(v.begin(),v.end()),v.end());}
    for(i64 i=0;i<np;++i)st[i+1]=st[i]+(qo[i+1]-qo[i])*D[i].size();vector<u64> occ(st[np]);
    #pragma omp parallel for schedule(dynamic,256) num_threads(T)
    for(i64 i=0;i<np;++i){i64 z=st[i];for(i64 a=qo[i];a<qo[i+1];++a)for(u32 x:D[i])occ[z++]=(u64)qt[a]<<32|x;}
    Tab*B=new Tab;B->key=occ;omp_set_num_threads(T);__gnu_parallel::sort(B->key.begin(),B->key.end());B->key.erase(unique(B->key.begin(),B->key.end()),B->key.end());size_t K=B->key.size();vector<u32> ix(occ.size());
    #pragma omp parallel for schedule(static) num_threads(T)
    for(size_t i=0;i<occ.size();++i)ix[i]=lower_bound(B->key.begin(),B->key.end(),occ[i])-B->key.begin();
    vector<u64>().swap(occ);u32 nq=0;for(u64 k:B->key)nq=max(nq,(u32)(k>>32));++nq;B->t.resize(K);
    #pragma omp parallel for num_threads(T)
    for(size_t k=0;k<K;++k)B->t[k]=pbg[(u32)B->key[k]];
    vector<float> c(K);
    for(int it=0;it<iters;++it){memset(c.data(),0,K*4);
        #pragma omp parallel for schedule(dynamic,256) num_threads(T)
        for(i64 i=0;i<np;++i){size_t m=D[i].size();int n=qo[i+1]-qo[i];for(size_t j=0;j<m;++j){float s=nullw*pbg[D[i][j]]*n+1e-12f;for(int a=0;a<n;++a)s+=B->t[ix[st[i]+a*m+j]];float v=1.f/s;for(int a=0;a<n;++a){u32 k=ix[st[i]+a*m+j];float add=B->t[k]*v;
            #pragma omp atomic
            c[k]+=add;}}}
        vector<double> sq(nq,0);for(size_t k=0;k<K;++k)sq[B->key[k]>>32]+=c[k];
        #pragma omp parallel for num_threads(T)
        for(size_t k=0;k<K;++k)B->t[k]=c[k]/(sq[B->key[k]>>32]+kappa);}
    return B;}
extern "C" i64 rem_get(void*h,float minlift,const float*pbg,u32*q,u32*d,float*t){Tab*B=(Tab*)h;i64 n=0;for(size_t k=0;k<B->key.size();++k)if(B->t[k]>=minlift*pbg[(u32)B->key[k]]){if(q){q[n]=B->key[k]>>32;d[n]=(u32)B->key[k];t[n]=B->t[k]/pbg[(u32)B->key[k]];}++n;}return n;}
extern "C" void rem_free(void*h){delete (Tab*)h;}
// features from lift table (CSR by question stem, sorted passage stems): how expected are the passage's words given the question?
extern "C" void rem_feat(const u32*tok,const i64*off,const u32*s1,const float*idf,const i64*rp,const u32*rd,const float*rv,i64 nt,const i64*qo,const u32*qt,i64 nq,const i64*co,const u32*cd,float*out,int C,int T){
    bool one=nq>1&&nq<=4096;for(i64 q=1;q<nq&&one;++q)one=qo[q+1]-qo[q]==qo[1]-qo[0]&&!memcmp(qt+qo[q],qt+qo[0],(qo[1]-qo[0])*4);
    static vector<float> E0,X0;vector<u32> used0;if(one){if((i64)E0.size()<nt){E0.assign(nt,0.f);X0.assign(nt,0.f);}vector<u32> Q;for(i64 j=qo[0];j<qo[1];++j)if(qt[j]!=0xffffffffu)Q.push_back(s1[qt[j]]);sort(Q.begin(),Q.end());Q.erase(unique(Q.begin(),Q.end()),Q.end());int n=max<int>(1,Q.size());for(u32 t:Q)for(i64 z=rp[t];z<rp[t+1];++z){u32 x=rd[z];if(E0[x]==0)used0.push_back(x);E0[x]+=rv[z]/n;X0[x]=max(X0[x],rv[z]);}}
    #pragma omp parallel num_threads(T)
    {static thread_local vector<float> e_,mxl_;if(!one&&(i64)e_.size()<nt){e_.assign(nt,0.f);mxl_.assign(nt,0.f);}float*e=one?E0.data():e_.data(),*mxl=one?X0.data():mxl_.data();vector<u32> used,U;vector<u32> Q;
    #pragma omp for schedule(dynamic,1)
    for(i64 q=0;q<nq;++q){Q.clear();float W=0;for(i64 j=qo[q];j<qo[q+1];++j)if(qt[j]!=0xffffffffu)Q.push_back(s1[qt[j]]);sort(Q.begin(),Q.end());Q.erase(unique(Q.begin(),Q.end()),Q.end());int n=max<int>(1,Q.size());for(u32 t:Q)W+=idf[t];
        if(!one)for(u32 t:Q)for(i64 z=rp[t];z<rp[t+1];++z){u32 x=rd[z];if(e[x]==0)used.push_back(x);e[x]+=rv[z]/n;mxl[x]=max(mxl[x],rv[z]);}
        for(i64 r=co[q];r<co[q+1];++r){U.clear();u32 d=cd[r];for(i64 j=off[d];j<off[d+1];++j)U.push_back(s1[tok[j]]);sort(U.begin(),U.end());U.erase(unique(U.begin(),U.end()),U.end());double a=0,b=0,c=0,mw=0,g=0;int m=0,h=0;for(u32 x:U){bool q_=binary_search(Q.begin(),Q.end(),x);if(q_)continue;++m;float v=e[x];a+=log(.5f+.5f*v);b+=log(.9f+.1f*v);if(v>3)++h;float w=idf[x];mw+=w;c+=w*(v>2?1:0);g+=min(3.f,(float)log(1+mxl[x]));}
            float*o=out+r*C;m=max(m,1);o[0]=a/m;o[1]=b;o[2]=b/m;o[3]=(float)h/m;o[4]=c/max(mw,1e-6);o[5]=g/m;}
        for(u32 x:used){e[x]=0;mxl[x]=0;}used.clear();}}
    for(u32 x:used0){E0[x]=0;X0[x]=0;}}
}
