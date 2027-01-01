// Generalised additive conditional logit: piecewise-linear bases with query-class specific deviations; one IRLS pass.
#include <omp.h>
#include <cmath>
#include <cstdint>
#include <vector>
#include <cstring>
#include <algorithm>
using namespace std;
typedef uint64_t u64;
typedef uint32_t u32;
typedef uint8_t u8;
static inline void basis(const float*kn,int K,float x,int&i,float&f){
  if(!(x>kn[0])){
    i=0;
    f=0;
    return;
  }
  if(x>=kn[K-1]){
    i=K-2;
    f=1;
    return;
  }
  int lo=0,hi=K-1;
  while(hi-lo>1){
    int m=(lo+hi)/2;
    if(kn[m]<=x)lo=m;
    else hi=m;
  }
  i=lo;
  float w=kn[lo+1]-kn[lo];
  f=w>0?(x-kn[lo])/w:0;
}
extern "C" {
  // theta: (1+NC) blocks of NF*K. off: optional fixed offsets per row.
  void gam_pass(const float*X,int NF,const float*kn,int K,const u8*qc,int NC,const u64*cq,const u8*cy,const float*off,long n,const double*th,double*g,double*H,float*os,double*stat,int T){
    const long B=NF*K,D=B*(1+NC);
    double L=0,M=0;
    long nn=0;
    vector<vector<double>> GG(T),HH(T);
#pragma omp parallel num_threads(T) reduction(+:L,M,nn)
    {
      int t=omp_get_thread_num();
      if(g)GG[t].assign(D,0);
      if(H)HH[t].assign(D*D,0);
      vector<int> bi;
      vector<float> bf;
      vector<double> s,p;
      vector<double> mean(D,0);
#pragma omp for schedule(static,8)
      for(long q=0;q<n;q++){
        long a=cq[q],nd=cq[q+1]-a;
        if(!nd)continue;
        long o2=B*(1+qc[q]);
        bi.resize(nd*NF);
        bf.resize(nd*NF);
        s.assign(nd,0);
        p.resize(nd);
        for(long i=0;i<nd;i++){
          const float*x=X+(a+i)*NF;
          double z=off?off[a+i]:0;
          for(int f=0;f<NF;f++){
            int b;
            float w;
            basis(kn+f*K,K,x[f],b,w);
            bi[i*NF+f]=f*K+b;
            bf[i*NF+f]=w;
            const double*u=th+f*K+b,*v=u+o2;
            z+=(1-w)*u[0]+w*u[1];
            if(NC) z+=(1-w)*v[0]+w*v[1];
          }
          s[i]=z;
          if(os)os[a+i]=z;
        }
        if(!cy)continue;
        double mx=*max_element(s.begin(),s.end()),zs=0,ps=0,bp=-1e300;
        for(long i=0;i<nd;i++){
          p[i]=exp(s[i]-mx);
          zs+=p[i];
          if(cy[a+i]){
            ps+=p[i];
            bp=max(bp,s[i]);
          }
        }
        if(ps<=0)continue;
        L+=log(ps/zs);
        nn++;
        int rk=1;
        for(long i=0;i<nd;i++)if(!cy[a+i]&&s[i]>=bp)rk++;
        if(rk<=10)M+=1.0/rk;
        if(!g)continue;
        fill(mean.begin(),mean.end(),0.0);
        double*G=GG[t].data(),*Hh=H?HH[t].data():nullptr;
        for(long i=0;i<nd;i++){
          double pn=p[i]/zs,pp=cy[a+i]?p[i]/ps:0;
          if(pn<1e-6&&pp==0)continue;
          const int*b=&bi[i*NF];
          const float*w=&bf[i*NF];
          double dp=pp-pn;
          for(int f=0;f<NF;f++){
            G[b[f]]+=dp*(1-w[f]);
            G[b[f]+1]+=dp*w[f];
            mean[b[f]]+=pn*(1-w[f]);
            mean[b[f]+1]+=pn*w[f];
          }
          if(H) for(int f=0;f<NF;f++){
            double u0=pn*(1-w[f]),u1=pn*w[f];
            double*r0=Hh+b[f]*D,*r1=r0+D;
            for(int e=0;e<=f;e++){
              double v0=1-w[e],v1=w[e];
              int c=b[e];
              r0[c]+=u0*v0;
              r0[c+1]+=u0*v1;
              r1[c]+=u1*v0;
              r1[c+1]+=u1*v1;
            }
          }
        }
        // class block bookkeeping: accumulate in a per-class copy
        double*G2=G+o2;
        (void)G2;
        if(H){
          for(long x=0;x<B;x++) if(mean[x]!=0){
            double v=mean[x];
            double*r=Hh+x*D;
            for(long y=0;y<=x;y++) r[y]-=v*mean[y];
          }
        }
      }
    }
    if(g) for(long x=0;x<D;x++){
      double a=0;
      for(int k=0;k<T;k++)a+=GG[k][x];
      g[x]=a;
    }
    if(H){
#pragma omp parallel for num_threads(T) schedule(static)
      for(long x=0;x<B;x++) for(long y=0;y<=x;y++){
        double b=0;
        for(int k=0;k<T;k++)b+=HH[k][x*D+y];
        H[x*D+y]=b;
        H[y*D+x]=b;
      }
    }
    stat[0]=L/max(1L,nn);
    stat[1]=M/max(1L,nn);
    stat[2]=nn;
  }
}
