// Windowed co-occurrence counts for the V most frequent (mapped) terms; row-sharded so threads never contend.
#pragma once
#include <omp.h>
#include "text.hpp"
struct Tab {  // open-addressing counter
  vector<u64> k;
  vector<float> v;
  size_t n=0;
  Tab():k(1<<20,~0ull),v(1<<20,0.f){} void grow(){
    vector<u64> k2(k.size()*2,~0ull);
    vector<float> v2(k2.size(),0.f);
    size_t m=k2.size()-1;
    for(size_t i=0;i<k.size();i++) if(k[i]!=~0ull){
      size_t h=mix64(k[i])&m;
      while(k2[h]!=~0ull) h=(h+1)&m;
      k2[h]=k[i];
      v2[h]=v[i];
    }
    k.swap(k2);
    v.swap(v2);
  }
  inline void add(u64 x,float y){
    size_t m=k.size()-1,h=mix64(x)&m;
    while(k[h]!=~0ull&&k[h]!=x) h=(h+1)&m;
    if(k[h]==~0ull){
      k[h]=x;
      v[h]=y;
      if(++n*10>k.size()*7) grow();
    } else v[h]+=y;
  }
};
struct Co { vector<vector<u64>> k; vector<vector<float>> v; };
// map: surface id -> row id (~0 = ignore). win = max distance, weight 1/dist if harmonic. minv: drop weights below.
extern "C" void* nr_cooc(const u32* tok,const u64* off,u64 N,const u32* map,int win,int harmonic,float minv,u64 step,int P){
  auto* C=new Co;
  C->k.resize(P);
  C->v.resize(P);
  #pragma omp parallel num_threads(P)
  {
    int t=omp_get_thread_num();
    Tab T;
    vector<u32> b;
    for(u64 d=0;d<N;d+=step){
      b.clear();
      for(u64 i=off[d];i<off[d+1];i++) b.push_back(map[tok[i]]);
      int n=b.size();
      for(int i=0;i<n;i++){
        u32 a=b[i];
        if(a==~0u||(int)(a%P)!=t) continue;
        int lo=std::max(0,i-win),hi=std::min(n-1,i+win);
        for(int j=lo;j<=hi;j++) if(j!=i&&b[j]!=~0u) T.add(u64(a)<<32|b[j],harmonic?1.f/std::abs(i-j):1.f);
      }
    }
    auto& k=C->k[t];
    auto& v=C->v[t];
    for(size_t i=0;i<T.k.size();i++) if(T.k[i]!=~0ull&&T.v[i]>=minv){ k.push_back(T.k[i]); v.push_back(T.v[i]); }
  }
  return C;
}
extern "C" u64 nr_cooc_size(void* h){
  auto* C=(Co*)h;
  u64 n=0;
  for(auto& x:C->k) n+=x.size();
  return n;
}
extern "C" void nr_cooc_get(void* h,u32* r,u32* c,float* v){
  auto* C=(Co*)h;
  u64 n=0;
  for(size_t t=0;t<C->k.size();t++) for(size_t i=0;i<C->k[t].size();i++){
    r[n]=C->k[t][i]>>32;
    c[n]=(u32)C->k[t][i];
    v[n++]=C->v[t][i];
  }
  delete C;
}
// y = A x for CSR A (nr rows) and row-major dense x with k columns
extern "C" void nr_spmm(const u64* ptr,const u32* col,const float* val,u64 nr,const float* x,float* y,int k,int P){
  #pragma omp parallel for num_threads(P) schedule(dynamic,256)
  for(u64 r=0;r<nr;r++){
    float* o=y+r*k;
    for(int j=0;j<k;j++) o[j]=0;
    for(u64 i=ptr[r];i<ptr[r+1];i++){
      const float* a=x+(u64)col[i]*k;
      const float v=val[i];
      for(int j=0;j<k;j++) o[j]+=v*a[j];
    }
  }
}
