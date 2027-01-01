// Forward index of doc units, EM word translation (IBM Model 1), exhaustive translation scan.
#include "text.hpp"
#include <omp.h>
#include <cmath>
#include <immintrin.h>
using namespace nr;
using namespace std;
extern "C" {
  // Pseudo units for numbers: S+0 currency, +1 percent, +2 degree, +3 year-like, +4 other integer/decimal
  static inline int numclass(u32 tok,const u8*isnum){
    u32 v=tok&VMASK;
    u8 k=isnum[v];
    if(!k)return -1;
    int sym=tok>>29;
    if(sym==CUR)return 0;
    if(sym==PCT)return 1;
    if(sym==DEG)return 2;
    return k==2?3:4;
  }
  // entries: unit | min(tf,255)<<24, sorted by unit. First pass counts only when ent==null.
  long fwd_build(const u32*tok,const u64*off,long N,const u32*stem,u32 V,u32 S,const u8*isnum,u64*fp,u32*ent,int T){
    auto one=[&](long d,vector<u32>&b){
      b.clear();
      for(u64 i=off[d];i<off[d+1];i++){
        u32 v=tok[i]&VMASK;
        if(v>=V)continue;
        b.push_back(stem[v]);
        if(isnum){
          int c=numclass(tok[i],isnum);
          if(c>=0)b.push_back(S+c);
        }
      }
      sort(b.begin(),b.end());
    };
    if(!ent){
      vector<u32> n(N);
#pragma omp parallel num_threads(T)
      {
        vector<u32> b;
#pragma omp for schedule(static)
        for(long d=0;d<N;d++){
          one(d,b);
          u32 c=0;
          for(size_t i=0;i<b.size();i++) if(!i||b[i]!=b[i-1])c++;
          n[d]=c;
        }
      }
      fp[0]=0;
      for(long d=0;d<N;d++)fp[d+1]=fp[d]+n[d];
      return fp[N];
    }
#pragma omp parallel num_threads(T)
    {
      vector<u32> b;
#pragma omp for schedule(static)
      for(long d=0;d<N;d++){
        one(d,b);
        u64 z=fp[d];
        for(size_t i=0;i<b.size();){
          size_t j=i;
          while(j<b.size()&&b[j]==b[i])j++;
          ent[z++]=b[i]|(u32)min<size_t>(255,j-i)<<24;
          i=j;
        }
      }
    }
    return fp[N];
  }
  // EM. pairs n: query units qp/qt (target ids < NT), docs dd. Source units < NS, NULL = NS. Output CSR by target: caller passes capacity.
  struct TT {
    vector<u64> ptr;
    vector<u32> tgt;
    vector<float> p;
    vector<double> tot;
  };
  void* m1_train(const u64*fp,const u32*ent,u32 NS,const u64*qp,const u32*qt,const u32*dd,long n,u32 NT,int iters,double null0,double addn,int minpair,double*ll,int T){
    // enumerate (source,target) pairs
    TT*tt=new TT;
    vector<u64> cnt(NS+2,0);
    for(long i=0;i<n;i++){
      u32 m=qp[i+1]-qp[i];
      for(u64 e=fp[dd[i]];e<fp[dd[i]+1];e++)cnt[ent[e]&VMASK]+=m;
      cnt[NS]+=m;
    }
    vector<u64> pos(NS+2);
    pos[0]=0;
    for(u32 s=0;s<=NS;s++)pos[s+1]=pos[s]+cnt[s];
    vector<u32> all(pos[NS+1]);
    {
      vector<u64> c(pos.begin(),pos.end()-1);
      for(long i=0;i<n;i++) for(u64 j=qp[i];j<qp[i+1];j++){
        for(u64 e=fp[dd[i]];e<fp[dd[i]+1];e++)all[c[ent[e]&VMASK]++]=qt[j];
        all[c[NS]++]=qt[j];
      }
    }
    vector<u64> np(NS+2,0);
    vector<u32> keep(NS+1);
#pragma omp parallel for schedule(dynamic,1024) num_threads(T)
    for(long s=0;s<=(long)NS;s++){
      u32*a=all.data()+pos[s],*b=all.data()+pos[s+1];
      sort(a,b);
      u32*o=a;
      for(u32*x=a;x<b;){
        u32*y=x;
        while(y<b&&*y==*x)y++;
        if(y-x>=minpair||s==(long)NS)*o++=*x;
        x=y;
      }
      keep[s]=o-a;
    }
    tt->ptr.assign(NS+2,0);
    for(u32 s=0;s<=NS;s++)tt->ptr[s+1]=tt->ptr[s]+keep[s];
    tt->tgt.resize(tt->ptr[NS+1]);
    for(u32 s=0;s<=NS;s++)copy(all.begin()+pos[s],all.begin()+pos[s]+keep[s],tt->tgt.begin()+tt->ptr[s]);
    vector<u32>().swap(all);
    size_t P=tt->tgt.size();
    tt->p.assign(P,0);
    tt->tot.assign(NS+1,0);
    for(u32 s=0;s<=NS;s++){
      u64 a=tt->ptr[s],b=tt->ptr[s+1];
      for(u64 x=a;x<b;x++)tt->p[x]=1.f/(b-a);
    }
    const int LK=4096;
    vector<omp_lock_t> lk(LK);
    for(auto&l:lk)omp_init_lock(&l);
    vector<double> c(P);
    for(int it=0;it<iters;it++){
      fill(c.begin(),c.end(),0.0);
      double L=0;
      long nt=0;
#pragma omp parallel for schedule(dynamic,512) num_threads(T) reduction(+:L,nt)
      for(long i=0;i<n;i++){
        u64 a=fp[dd[i]],b=fp[dd[i]+1];
        double len=null0;
        for(u64 e=a;e<b;e++)len+=ent[e]>>24;
        static thread_local vector<u64> ix;
        static thread_local vector<float> v;
        for(u64 j=qp[i];j<qp[i+1];j++){
          u32 t=qt[j];
          ix.clear();
          v.clear();
          double z=0;
          for(u64 e=a;e<=b;e++){
            u32 s=e<b?ent[e]&VMASK:NS;
            float w=e<b?float(ent[e]>>24):float(null0);
            const u32*x=tt->tgt.data()+tt->ptr[s],*y=tt->tgt.data()+tt->ptr[s+1];
            const u32*r=lower_bound(x,y,t);
            if(r<y&&*r==t){
              u64 k=r-tt->tgt.data();
              float q=w*tt->p[k];
              ix.push_back(k);
              v.push_back(q);
              z+=q;
            }
          }
          if(z<=0)continue;
          L+=log(z/len);
          nt++;
          for(size_t k=0;k<ix.size();k++){
            double q=v[k]/z;
#pragma omp atomic
            c[ix[k]]+=q;
          }
        }
      }
#pragma omp parallel for schedule(dynamic,1024) num_threads(T)
      for(long s=0;s<=(long)NS;s++){
        u64 a=tt->ptr[s],b=tt->ptr[s+1];
        double z=0;
        for(u64 x=a;x<b;x++)z+=c[x];
        tt->tot[s]=z;
        double den=z+addn;
        for(u64 x=a;x<b;x++)tt->p[x]=den>0?c[x]/den:0;
      }
      if(ll)ll[it]=L/max(1L,nt);
    }
    return tt;
  }
  long m1_size(void*h){
    return ((TT*)h)->tgt.size();
  }
  // export transposed: by target: tptr[NT+1], src[], p[] (sorted by source); drops p<minp
  long m1_export(void*h,u32 NS,u32 NT,double minp,u64*tp,u32*src,float*p,float*nullp,double*tot){
    TT*t=(TT*)h;
    vector<u64> c(NT+1,0);
    for(u32 s=0;s<NS;s++)for(u64 x=t->ptr[s];x<t->ptr[s+1];x++)if(t->p[x]>=minp)c[t->tgt[x]+1]++;
    for(u32 i=0;i<NT;i++)c[i+1]+=c[i];
    if(!src)return c[NT];
    copy(c.begin(),c.end(),tp);
    vector<u64> q(c.begin(),c.end()-1);
    for(u32 s=0;s<NS;s++)for(u64 x=t->ptr[s];x<t->ptr[s+1];x++)if(t->p[x]>=minp){
      u64 z=q[t->tgt[x]]++;
      src[z]=s;
      p[z]=t->p[x];
    }
    for(u32 i=0;i<NT;i++)nullp[i]=0;
    for(u64 x=t->ptr[NS];x<t->ptr[NS+1];x++)nullp[t->tgt[x]]=t->p[x];
    for(u32 s=0;s<=NS;s++)tot[s]=t->tot[s];
    return c[NT];
  }
  void m1_free(void*h){
    delete (TT*)h;
  }
}
