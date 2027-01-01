// Evidence from stored questions: their judged passages, and competition for the same document.
#include "text.hpp"
#include <omp.h>
#include <cmath>
using namespace nr;
using namespace std;
extern "C" {
  void doc_norms(const u64*fp,const u32*ent,const float*idf,u32 S,long N,float*nrm,int T){
#pragma omp parallel for num_threads(T) schedule(static)
    for(long d=0;d<N;d++){
      double z=0;
      for(u64 e=fp[d];e<fp[d+1];e++){
        u32 u=ent[e]&VMASK;
        if(u>=S)continue;
        float w=(1+log((float)(ent[e]>>24)))*idf[u];
        z+=w*w;
      }
      nrm[d]=z>0?1/sqrt(z):0;
    }
  }
  // How well each candidate agrees with the passages judged for similar stored questions. np/nid/nsim: neighbour questions per query (CSR) with similarities; pp: judged passages per stored question; mfp/ment/mnrm: their bags; mdoc: their place in this corpus; krow: candidate is a judged passage of some other question.
  // out: mean similarity to those passages with and without query words, the same two times the similarity of the closest question, similarity of the closest question that has exactly this passage, and whether only dissimilar questions have it.
  void memory_feats(const u64*fp,const u32*ent,const float*idf,u32 S,const float*nrm,const u64*qp,const u32*qt,const u64*cq,const u32*cd,long n,const u64*np_,const u32*nid,const float*nsim,const u64*pp,const u64*mfp,const u32*ment,const float*mnrm,const u32*mdoc,const u8*krow,float*out,int T){
#pragma omp parallel num_threads(T)
    {
      static thread_local vector<float> MM;
      static thread_local vector<u8> isq;
      if(MM.size()<S){
        MM.assign(S,0);
        isq.assign(S,0);
      }
      vector<u32> tm;
#pragma omp for schedule(dynamic,16)
      for(long q=0;q<n;q++){
        long a=cq[q],nd=cq[q+1]-a;
        if(!nd)continue;
        for(u64 j=qp[q];j<qp[q+1];j++)isq[qt[j]]=1;
        tm.clear();
        double msum=0;
        float smax=0;
        for(u64 j=np_[q];j<np_[q+1];j++){
          u32 r=nid[j];
          float s=nsim[j];
          smax=max(smax,s);
          for(u64 x=pp[r];x<pp[r+1];x++){
            msum+=s;
            for(u64 e=mfp[x];e<mfp[x+1];e++){
              u32 u=ment[e]&VMASK;
              if(u>=S)continue;
              float v=s*mnrm[x]*(1+log((float)(ment[e]>>24)))*idf[u];
              if(MM[u]==0)tm.push_back(u);
              MM[u]+=v;
            }
          }
        }
        for(long i=0;i<nd;i++){
          u32 d=cd[a+i];
          float*f=out+(a+i)*6;
          double mm=0,mn=0;
          if(msum>0)for(u64 e=fp[d];e<fp[d+1];e++){
            u32 u=ent[e]&VMASK;
            if(u>=S)continue;
            float tf=ent[e]>>24,v=(1+log(tf))*idf[u]*nrm[d];
            mm+=v*MM[u];
            if(!isq[u])mn+=v*MM[u];
          }
          float ex=0;
          int hit=0;
          for(u64 j=np_[q];j<np_[q+1];j++){
            u32 r=nid[j];
            for(u64 x=pp[r];x<pp[r+1];x++) if(mdoc[x]==d){
              hit=1;
              ex=max(ex,nsim[j]);
            }
          }
          f[0]=msum>0?mm/msum:0;
          f[1]=msum>0?mn/msum:0;
          f[2]=hit?ex:0;
          f[3]=(krow&&krow[a+i]&&!hit)?1:0;
          f[4]=smax*f[0];
          f[5]=smax*f[1];
        }
        for(u32 u:tm)MM[u]=0;
        for(u64 j=qp[q];j<qp[q+1];j++)isq[qt[j]]=0;
      }
    }
  }
  // Agreement of every candidate with the head of its own list. The M candidates with the most evidence vote with weight exp(evidence/tau).
  // out: similarity to the voters (own vote removed), the same without query words, density and number of terms that are over-represented among the voters.
  void peer_feats(const u64*fp,const u32*ent,const float*len,const float*idf,const float*pu,u32 S,const float*nrm,const u64*qp,const u32*qt,const u64*cq,const u32*cd,const float*X,int NF,int rc,const u8*skip,long n,int M,float tau,float*out,int NO,int T){
#pragma omp parallel num_threads(T)
    {
      static thread_local vector<float> C,CN,FV;
      static thread_local vector<u8> isq;
      if(C.size()<S){
        C.assign(S,0);
        CN.assign(S,0);
        FV.assign(S,0);
        isq.assign(S,0);
      }
      vector<u32> tc;
      vector<int> o;
      vector<double> p;
      vector<pair<u32,float>> top;
#pragma omp for schedule(dynamic,4)
      for(long q=0;q<n;q++){
        long a=cq[q],nd=cq[q+1]-a;
        if(!nd)continue;
        auto base=[&](int i){
          return X[(size_t)(a+i)*NF];
        };
        o.clear();
        for(long i=0;i<nd;i++)if(!skip[q]||!verbatim(X+(size_t)(a+i)*NF+rc))o.push_back(i);
        if(o.empty())for(long i=0;i<nd;i++)o.push_back(i);
        int m=min<long>(M,o.size());
        partial_sort(o.begin(),o.begin()+m,o.end(),[&](int x,int y){
          float u=base(x),v=base(y);
          return u!=v?u>v:x<y;
        });
        double mx=base(o[0]),z=0;
        p.assign(nd,0);
        for(int i=0;i<m;i++){
          p[o[i]]=exp((base(o[i])-mx)/tau);
          z+=p[o[i]];
        }
        for(int i=0;i<m;i++)p[o[i]]/=z;
        for(u64 j=qp[q];j<qp[q+1];j++)isq[qt[j]]=1;
        tc.clear();
        for(int i=0;i<m;i++){
          u32 d=cd[a+o[i]];
          float w0=p[o[i]]*nrm[d],w1=p[o[i]]/len[d];
          for(u64 e=fp[d];e<fp[d+1];e++){
            u32 u=ent[e]&VMASK;
            if(u>=S)continue;
            float tf=ent[e]>>24;
            if(C[u]==0)tc.push_back(u);
            C[u]+=w0*(1+log(tf))*idf[u];
            CN[u]+=w1*tf;
          }
        }
        top.clear();
        for(u32 u:tc){
          float l=CN[u]/(pu[u]+1e-9f);
          if(CN[u]>0.0015f&&l>4)top.push_back({u,CN[u]*log(l)});
        }
        int K=min<int>(60,top.size());
        partial_sort(top.begin(),top.begin()+K,top.end(),[](auto&x,auto&y){
          return x.second!=y.second?x.second>y.second:x.first<y.first;
        });
        for(int i=0;i<K;i++)FV[top[i].first]=log(CN[top[i].first]/(pu[top[i].first]+1e-9f));
        for(long i=0;i<nd;i++){
          u32 d=cd[a+i];
          float*f=out+(a+i)*NO;
          double c=0,cn=0,fb=0;
          int fbn=0;
          for(u64 e=fp[d];e<fp[d+1];e++){
            u32 u=ent[e]&VMASK;
            if(u>=S)continue;
            float tf=ent[e]>>24,v=(1+log(tf))*idf[u]*nrm[d];
            c+=v*C[u];
            if(!isq[u])cn+=v*C[u];
            if(FV[u]>0){
              fb+=FV[u]*tf;
              fbn++;
            }
          }
          f[0]=c-p[i];
          f[1]=cn;
          f[2]=fb/len[d];
          f[3]=fbn;
        }
        for(int i=0;i<K;i++)FV[top[i].first]=0;
        for(u32 u:tc)C[u]=CN[u]=0;
        for(u64 j=qp[q];j<qp[q+1];j++)isq[qt[j]]=0;
      }
    }
  }
  // Similar stored questions by idf-weighted cosine over stems. qn: norms. Inverted lists over stored questions.
  void sim_questions(const u64*ip,const u32*iq,const float*idf,const float*sn,long NQ,const u64*qp,const u32*qt,long n,int k,const u32*rgrp,const u32*qgrp,float mins,u32*oid,float*osc,int T){
#pragma omp parallel num_threads(T)
    {
      static thread_local vector<float> A;
      if((long)A.size()<NQ)A.assign(NQ,0);
      vector<u32> tc;
      vector<pair<float,u32>> v;
#pragma omp for schedule(dynamic,64)
      for(long q=0;q<n;q++){
        tc.clear();
        double z=0;
        vector<u32> u(qt+qp[q],qt+qp[q+1]);
        sort(u.begin(),u.end());
        u.erase(unique(u.begin(),u.end()),u.end());
        for(u32 t:u)z+=idf[t]*idf[t];
        float nq=z>0?1/sqrt(z):0;
        for(u32 t:u){
          if(ip[t+1]-ip[t]>NQ/20&&u.size()>1)continue;
          float w=idf[t]*idf[t]*nq;
          for(u64 x=ip[t];x<ip[t+1];x++){
            u32 r=iq[x];
            if(A[r]==0)tc.push_back(r);
            A[r]+=w*sn[r];
          }
        }
        v.clear();
        for(u32 r:tc){
          if(A[r]>=mins&&!(qgrp&&qgrp[q]==rgrp[r]))v.push_back({-A[r],r});
          A[r]=0;
        }
        int m=min<int>(k,v.size());
        partial_sort(v.begin(),v.begin()+m,v.end());
        for(int i=0;i<k;i++){
          oid[q*k+i]=i<m?v[i].second:0xFFFFFFFFu;
          osc[q*k+i]=i<m?-v[i].first:0;
        }
      }
    }
  }
  // keep the K strongest (question, prob) claims per document
  void invert_claims(const u32*ids,const float*lp,long NQ,int k,long N,int K,u32*cq_,float*cp_){
    for(long i=0;i<N*K;i++){
      cq_[i]=0xFFFFFFFFu;
      cp_[i]=-1e9f;
    }
    for(long q=0;q<NQ;q++)for(int i=0;i<k;i++){
      u32 d=ids[q*k+i];
      if(d==0xFFFFFFFFu)break;
      float p=lp[q*k+i];
      u32*c=cq_+(size_t)d*K;
      float*v=cp_+(size_t)d*K;
      if(p<=v[K-1])continue;
      int j=K-1;
      while(j>0&&v[j-1]<p){
        v[j]=v[j-1];
        c[j]=c[j-1];
        j--;
      }
      v[j]=p;
      c[j]=q;
    }
  }
  // competition features per candidate: sums/max of claim probability split by similarity of the claiming question to the current one
  void claim_feats(const u64*qp,const u32*qt,const u64*cq,const u32*cd,long n,const u64*sp,const u32*st,const float*sn,const float*idf,u32 S,const u32*cq_,const float*cp_,int K,const u32*rgrp,const u32*qgrp,float*out,int T){
#pragma omp parallel num_threads(T)
    {
      static thread_local vector<u8> is;
      if(is.size()<S)is.assign(S,0);
#pragma omp for schedule(dynamic,32)
      for(long q=0;q<n;q++){
        vector<u32> u(qt+qp[q],qt+qp[q+1]);
        sort(u.begin(),u.end());
        u.erase(unique(u.begin(),u.end()),u.end());
        double z=0;
        for(u32 t:u){
          is[t]=1;
          z+=idf[t]*idf[t];
        }
        double nq=z>0?1/sqrt(z):0;
        for(u64 r=cq[q];r<cq[q+1];r++){
          u32 d=cd[r];
          float*f=out+r*6;
          double far=0,near=0,mxf=0,mxn=0,sm=0;
          int c=0;
          for(int j=0;j<K;j++){
            u32 g=cq_[(size_t)d*K+j];
            if(g==0xFFFFFFFFu)break;
            if(qgrp&&qgrp[q]==rgrp[g])continue;
            c++;
            double x=0;
            u32 pv=0xFFFFFFFFu;
            (void)pv;
            for(u64 e=sp[g];e<sp[g+1];e++) if(is[st[e]])x+=idf[st[e]]*idf[st[e]];
            x*=nq*sn[g];
            double p=exp(cp_[(size_t)d*K+j]);
            far+=p*(1-x);
            near+=p*x;
            if(x<0.6)mxf=max(mxf,p);
            else mxn=max(mxn,p);
            sm=max(sm,x);
          }
          f[0]=far;
          f[1]=near;
          f[2]=mxf;
          f[3]=mxn;
          f[4]=c;
          f[5]=sm;
        }
        for(u32 t:u)is[t]=0;
      }
    }
  }
  // topic posterior terms: r(u)=lam*Pf(u)/(lam*Pf(u)+pbg(u)) from weighted documents; keeps the K strongest by Pf*log-lift. weights dw per list row (0 = ignored)
  void topic_terms(const u64*fp,const u32*ent,const float*len,const float*pbg,u32 S,const u64*cq,const u32*cd,const float*dw,long n,int K,float lam,float minlift,u32*ou,float*ov,int T){
#pragma omp parallel num_threads(T)
    {
      static thread_local vector<float> C;
      if(C.size()<S)C.assign(S,0);
      vector<u32> tc;
      vector<pair<float,u32>> top;
#pragma omp for schedule(dynamic,16)
      for(long q=0;q<n;q++){
        tc.clear();
        double z=0;
        for(u64 r=cq[q];r<cq[q+1];r++)z+=dw[r];
        if(z>0) for(u64 r=cq[q];r<cq[q+1];r++){
          float w=dw[r]/z;
          if(w<1e-4f)continue;
          u32 d=cd[r];
          w/=len[d];
          for(u64 e=fp[d];e<fp[d+1];e++){
            u32 u=ent[e]&VMASK;
            if(u>=S)continue;
            if(C[u]==0)tc.push_back(u);
            C[u]+=w*(ent[e]>>24);
          }
        }
        top.clear();
        for(u32 u:tc){
          float l=C[u]/(pbg[u]+1e-9f);
          if(l>minlift)top.push_back({-C[u]*log(l),u});
        }
        int m=min<int>(K,top.size());
        partial_sort(top.begin(),top.begin()+m,top.end());
        for(int i=0;i<K;i++){
          if(i<m){
            u32 u=top[i].second;
            ou[q*K+i]=u;
            ov[q*K+i]=lam*C[u]/(lam*C[u]+pbg[u]+1e-9f);
        } else {
            ou[q*K+i]=0xFFFFFFFFu;
            ov[q*K+i]=0;
          }
        }
        for(u32 u:tc)C[u]=0;
      }
    }
  }
}
