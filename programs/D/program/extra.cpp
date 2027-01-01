// Answer-form statistics by question kind, content fingerprints, small helpers.
#include "text.hpp"
#include <omp.h>
#include <cmath>
using namespace nr;
using namespace std;
extern "C" {
  // expected unit frequencies per question group g (< G): o[g*NU+u] += w * tf/len over listed documents. grp: per question.
  void form_counts(const u64*fp,const u32*ent,const float*len,const u64*cq,const u32*cd,const float*w,const u32*grp,long n,int G,u32 NU,float*o,int T){
#pragma omp parallel num_threads(T)
    {
      int t=omp_get_thread_num(),P=omp_get_num_threads();
      u32 a=(u64)NU*t/P,b=(u64)NU*(t+1)/P;  // each thread owns a unit range: deterministic, no reduction
      for(long q=0;q<n;q++){
        float*r=o+(size_t)grp[q]*NU;
        for(u64 i=cq[q];i<cq[q+1];i++){
          if(!(w[i]>1e-4f))continue;
          u32 d=cd[i];
          float v=w[i]/len[d];
          const u32*x=ent+fp[d],*y=ent+fp[d+1];
          x=lower_bound(x,y,a,[](u32 e,u32 k){
            return (e&VMASK)<k;
          });
          for(;x<y&&(*x&VMASK)<b;x++)r[*x&VMASK]+=v*(*x>>24);
        }
      }
    }
  }
  // order-sensitive content fingerprint from surface strings
  void doc_prints(const u32*tok,const u64*off,long N,const char*vb,const u64*vo,u32 V,u64*o,int T){
    vector<u64> h(V+1,1469598103934665603ull);
#pragma omp parallel for num_threads(T) schedule(static)
    for(long v=0;v<(long)V;v++){
      u64 x=1469598103934665603ull;
      for(u64 i=vo[v];i<vo[v+1];i++){
        x^=(u8)vb[i];
        x*=1099511628211ull;
      }
      x^=x>>29;
      x*=0xBF58476D1CE4E5B9ull;
      x^=x>>32;
      h[v]=x;
    }
#pragma omp parallel for num_threads(T) schedule(static)
    for(long d=0;d<N;d++){
      u64 x=0x9E3779B97F4A7C15ull;
      for(u64 i=off[d];i<off[d+1];i++){
        x=(x^h[min(tok[i]&VMASK,V)])*0x94D049BB133111EBull;
        x^=x>>31;
      }
      o[d]=x;
    }
  }
  // relevance flags: y[i]=1 if (question,doc) in sorted key array
  void mark(const u64*keys,long nk,const u64*cq,const u32*cd,const u32*qid,long n,u8*y,int T){
#pragma omp parallel for num_threads(T) schedule(static)
    for(long q=0;q<n;q++) for(u64 i=cq[q];i<cq[q+1];i++) y[i]=binary_search(keys,keys+nk,(u64)qid[q]<<32|cd[i]);
  }
}
