// corpus association: for each target stem, units over-represented in a random sample of the documents containing it
#include "text.hpp"
#include <omp.h>
#include <cmath>
using namespace nr;
using namespace std;
extern "C" {
  // ptr/post: unit postings (doc<<8|w); fp/ent: forward units. df: per unit doc freq. out arrays n*K
  void assoc(const u64*ptr,const u32*post,const u64*fp,const u32*ent,const double*df,double N,u32 NU,const u32*bs,u32 base_b,const u32*tg,long n,int smp,int minc,float minlift,int K,u32*ou,float*ol,float*oc,int T){
#pragma omp parallel num_threads(T)
    {
      vector<u32> C(NU,0),tc;
      vector<pair<float,u32>> v;
#pragma omp for schedule(dynamic,64)
      for(long i=0;i<n;i++){
        u32 t=tg[i];
        u64 a=ptr[t],e=min<u64>(ptr[t+1],a+smp);
        double m=e-a;
        tc.clear();
        v.clear();
        for(u64 x=a;x<e;x++){
          u32 d=post[x]>>8;
          for(u64 y=fp[d];y<fp[d+1];y++){
            u32 u=ent[y]&VMASK;
            if(!C[u]++)tc.push_back(u);
          }
        }
        for(u32 u:tc){
          double c=C[u];
          C[u]=0;
          if(u==t||c<minc)continue;
          if(u>=base_b&&(bs[2*(u-base_b)]==t||bs[2*(u-base_b)+1]==t))continue;
          double l=(c/m)/(df[u]/N);
          if(l<minlift)continue;
          v.push_back({-(float)(c*log(l)),u});
          if(0)(void)l;
        }
        int k=min<int>(K,v.size());
        partial_sort(v.begin(),v.begin()+k,v.end());
        for(int j=0;j<K;j++){
          if(j<k){
            u32 u=v[j].second;
            ou[i*K+j]=u;
            ol[i*K+j]=0;
            oc[i*K+j]=-v[j].first;
        } else {
            ou[i*K+j]=0xFFFFFFFFu;
            ol[i*K+j]=0;
            oc[i*K+j]=0;
          }
        }
        // recompute lift for the kept ones
        for(u64 x=a;x<e&&k;x++){
          u32 d=post[x]>>8;
          for(u64 y=fp[d];y<fp[d+1];y++)C[ent[y]&VMASK]++;
        }
        for(int j=0;j<k;j++){
          u32 u=ou[i*K+j];
          ol[i*K+j]=(C[u]/m)/(df[u]/N);
          oc[i*K+j]=C[u];
        }
        if(k)for(u32 u:tc)C[u]=0;
      }
    }
  }
}
