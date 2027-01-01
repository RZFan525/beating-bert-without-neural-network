// Multi-channel retrieval: s(q,d)=sum_j w_j*log(1+sum_u pi_u(d)*val_j(u)).  pi is an 8-bit log-quantised doc weight.
#include "text.hpp"
#include <omp.h>
#include <cmath>
#include <immintrin.h>
using namespace nr;
using namespace std;
struct Cand {
  float s;
  u32 d;
};
static inline bool better(const Cand&a,const Cand&b){
  return a.s!=b.s?a.s>b.s:a.d<b.d;
}
static float QT[256];
static struct QI{
  QI(){
    QT[0]=0;
    for(int i=1;i<256;i++)QT[i]=exp(4.0f-13.0f*(255-i)/254.f);
  }
}
qi_;
static inline u8 quant(float x){
  if(x<=0)return 0;
  float r=255+(log(x)-4.0f)*(254.f/13.0f);
  return r<1?1:r>255?255:(u8)(r+0.5f);
}
static inline __m256 vlog1p(__m256 x){
  x=_mm256_add_ps(x,_mm256_set1_ps(1.f));
  __m256i i=_mm256_castps_si256(x);
  __m256 e=_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(i,23),_mm256_set1_epi32(127)));
  __m256 m=_mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(i,_mm256_set1_epi32(0x7FFFFF)),_mm256_set1_epi32(0x3F800000)));
  __m256 p=_mm256_set1_ps(-0.056570851f);
  p=_mm256_fmadd_ps(p,m,_mm256_set1_ps(0.44717955f));
  p=_mm256_fmadd_ps(p,m,_mm256_set1_ps(-1.4699568f));
  p=_mm256_fmadd_ps(p,m,_mm256_set1_ps(2.8212026f));
  p=_mm256_fmadd_ps(p,m,_mm256_set1_ps(-1.7417939f));
  return _mm256_fmadd_ps(e,_mm256_set1_ps(0.69314718f),p);
}
extern "C" {
  void unit_mean(const u64*ptr,const u32*post,u32 NU,float*o,int T){
#pragma omp parallel for schedule(dynamic,4096) num_threads(T)
    for(long u=0;u<(long)NU;u++){
      double s=0;
      for(u64 i=ptr[u];i<ptr[u+1];i++)s+=QT[post[i]&255];
      o[u]=ptr[u+1]>ptr[u]?s/(ptr[u+1]-ptr[u]):0;
    }
  }
  // invert forward entries (unit | quantised weight << 24) into postings (document << 8 | weight)
  void fwd_invert(const u64*fp,const u32*ent,long N,u32 NU,u64*ptr,u32*post,int T){
    vector<vector<u64>> c(T);
    vector<long> cut(T+1);
    for(int t=0;t<=T;t++)cut[t]=N*t/T;
#pragma omp parallel num_threads(T)
    {
      int t=omp_get_thread_num();
      c[t].assign(NU,0);
      for(u64 i=fp[cut[t]];i<fp[cut[t+1]];i++)c[t][ent[i]&VMASK]++;
    }
    ptr[0]=0;
    for(u32 u=0;u<NU;u++){
      u64 z=ptr[u];
      for(int t=0;t<T;t++){
        u64 x=c[t][u];
        c[t][u]=z;
        z+=x;
      }
      ptr[u+1]=z;
    }
#pragma omp parallel num_threads(T)
    {
      int t=omp_get_thread_num();
      auto&p=c[t];
      for(long d=cut[t];d<cut[t+1];d++)for(u64 i=fp[d];i<fp[d+1];i++){
        u64 z=p[ent[i]&VMASK]++;
        post[z]=(u32)d<<8|ent[i]>>24;
      }
    }
  }
  // cp[n+1]: channel ranges per query; sp[nc+1]: source ranges per channel; su/sv: source unit and value; cw: channel weight.
  // inner=1: parallelise inside a query (latency mode), else across queries.
  void chan_search(const u64*ptr,const u32*post,long N,const u64*cp,const u64*sp,const u32*su,const float*sv,const float*cw,long n,int k,u32*oid,float*osc,int inner,int T,u64*npost,const u8*lb,const float*dg){
    const long BL=1<<15;
    const float PB=lb?20.f:0.f;
    /* keeps matched docs positive;
    removed on output */ long nb=(N+BL-1)/BL;
    u64 tot=0;
    auto run=[&](long q,long b0,long b1,vector<Cand>&heap,vector<float>&acc,vector<float>&sum,vector<u64>&cur){
      u64 c0=cp[q],c1=cp[q+1],s0=sp[c0],s1=sp[c1];
      long C=c1-c0,B=b1-b0;
      cur.resize(s1-s0);
      u64 np=0;
      long lo0=b0*BL;
      if(!C)return np;
      // bucket queue: sources wait in the block that contains their next posting
      static thread_local vector<int> head,nxt;
      head.assign(B*C,-1);
      nxt.resize(s1-s0);
      for(u64 c=c0;c<c1;c++) for(u64 s=sp[c+1];s-->sp[c];){
        u64 st=ptr[su[s]],en=ptr[su[s]+1];
        if(b0) st=lower_bound(post+st,post+en,(u32)lo0<<8)-post;
        cur[s-s0]=st;
        if(st<en){
          long b=(post[st]>>23)-b0;
          if(b<B){
            int&h=head[b*C+(c-c0)];
            nxt[s-s0]=h;
            h=s-s0;
          }
        }
      }
      float th=1e-6f;
      if((int)heap.size()==k)th=heap.front().s;
      for(long b=0;b<B;b++){
        long lo=(b0+b)*BL,hi=min(N,lo+BL);
        bool any=false;
        int*hb=&head[b*C];
        for(long c=0;c<C;c++){
          int h=hb[c];
          if(h<0)continue;
          fill(acc.begin(),acc.end(),0.f);
          float*A=acc.data()-lo;
          while(h>=0){
            int nx=nxt[h];
            u64 s=s0+h,x=cur[h],e=ptr[su[s]+1];
            float v=sv[s];
            u64 x0=x;
            u32 lim=b0+b+1;
            while(x<e&&(post[x]>>23)<lim){
              u32 y=post[x];
              A[y>>8]+=v*QT[y&255];
              ++x;
            }
            np+=x-x0;
            cur[h]=x;
            if(x<e){
              long nb_=(post[x]>>23)-b0;
              if(nb_<B){
                int&g=head[nb_*C+c];
                nxt[h]=g;
                g=h;
              }
            }
            h=nx;
          }
          if(!any){
            fill(sum.begin(),sum.end(),0.f);
            any=true;
          }
          __m256 w=_mm256_set1_ps(cw[c0+c]);
          for(long i=0;i<BL;i+=8) _mm256_storeu_ps(&sum[i],_mm256_fmadd_ps(w,vlog1p(_mm256_loadu_ps(&acc[i])),_mm256_loadu_ps(&sum[i])));
        }
        if(!any)continue;
        long m=hi-lo;
        if(lb){
          const float*g=dg+q*16;
          const u8*b8=lb+lo;
          float*S=sum.data();
          for(long i=0;i<m;i++)S[i]=S[i]>0?S[i]+g[b8[i]]+PB:0;
        }
        for(long i=0;i<m;i+=8){
          int msk=_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(&sum[i]),_mm256_set1_ps(th),_CMP_GT_OQ));
          while(msk){
            int z=__builtin_ctz(msk);
            msk&=msk-1;
            if(i+z>=m)break;
            float s=sum[i+z];
            if(s<=th)continue;
            Cand x{
              s,(u32)(lo+i+z)
            };
            if((int)heap.size()<k){
              heap.push_back(x);
              push_heap(heap.begin(),heap.end(),better);
          } else {
              pop_heap(heap.begin(),heap.end(),better);
              heap.back()=x;
              push_heap(heap.begin(),heap.end(),better);
            }
            if((int)heap.size()==k)th=heap.front().s;
          }
        }
      }
      return np;
    };
    if(!inner){
#pragma omp parallel num_threads(T) reduction(+:tot)
      {
        vector<Cand> h;
        vector<float> a(BL),s(BL);
        vector<u64> cur;
#pragma omp for schedule(dynamic,4)
        for(long q=0;q<n;q++){
          h.clear();
          tot+=run(q,0,nb,h,a,s,cur);
          sort_heap(h.begin(),h.end(),better);
          for(int i=0;i<k;i++){
            bool g=i<(int)h.size();
            oid[q*k+i]=g?h[i].d:0xFFFFFFFFu;
            osc[q*k+i]=g?h[i].s-PB:0;
          }
        }
      }
  } else for(long q=0;q<n;q++){
      int P=T*4;
      vector<vector<Cand>> hs(T);
#pragma omp parallel num_threads(T) reduction(+:tot)
      {
        int t=omp_get_thread_num();
        vector<float> a(BL),s(BL);
        vector<u64> cur;
#pragma omp for schedule(dynamic,1)
        for(int p=0;p<P;p++) tot+=run(q,nb*p/P,nb*(p+1)/P,hs[t],a,s,cur);
      }
      vector<Cand> h;
      for(auto&x:hs)h.insert(h.end(),x.begin(),x.end());
      int m=min<size_t>(k,h.size());
      partial_sort(h.begin(),h.begin()+m,h.end(),better);
      for(int i=0;i<k;i++){
        oid[q*k+i]=i<m?h[i].d:0xFFFFFFFFu;
        osc[q*k+i]=i<m?h[i].s-PB:0;
      }
    }
    if(npost)*npost=tot;
  }
}
