#include "doc.hpp"
#include <omp.h>
using namespace nr;
using namespace std;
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
static int RKMAX=0;
extern "C" {
  void set_rkmax(int k){
    RKMAX=k;
  }
  void layout(int*o){
    int x[]={
      F_POS,F_SENT,F_NEXT,F_PREV,F_CASE,F_TF,F_LEN,F_KIND,F_BPOS,F_BLEN,NALPHA
    };
    memcpy(o,x,sizeof x);
  }
  // Aggregate doc weights into forward entries (unit | q8<<24), sorted by unit.
  long ctx_fwd(const Corpus*c,const float*al,u64*fp,u32*ent,int T){
    vector<u32> n(c->N);
    auto one=[&](long d,DocBuf&z,vector<pair<u32,float>>&v){
      v.clear();
      doc_occ(*c,d,z,[](u32){
        return true;
    },[&](u32 u,const int*b,int nb,float len){
        float p=1;
        if(al){
          p=1.f/len;
          for(int k=0;k<nb;k++)p*=al[b[k]];
        }
        v.push_back({u,p});
      });
      sort(v.begin(),v.end());
      size_t o=0;
      for(size_t i=0;i<v.size();){
        float s=0;
        size_t j=i;
        while(j<v.size()&&v[j].first==v[i].first)s+=v[j++].second;
        v[o++]={
          v[i].first,s
        };
        i=j;
      }
      v.resize(o);
    };
#pragma omp parallel num_threads(T)
    {
      DocBuf z;
      vector<pair<u32,float>> v;
      if(!ent){
#pragma omp for schedule(dynamic,4096)
        for(long d=0;d<c->N;d++){
          one(d,z,v);
          n[d]=v.size();
        }
      }
      else {
#pragma omp for schedule(dynamic,4096)
        for(long d=0;d<c->N;d++){
          one(d,z,v);
          u64 x=fp[d];
          for(auto&p:v)ent[x++]=p.first|(u32)(al?quant(p.second):(u8)min(255.f,p.second))<<24;
        }
      }
    }
    if(!ent){
      fp[0]=0;
      for(long d=0;d<c->N;d++)fp[d+1]=fp[d]+n[d];
    }
    return fp[c->N];
  }
  // corpus-wide unit occurrence counts
  void unit_counts(const Corpus*c,u32 NU,double*o,int T){
    vector<vector<double>> A(T);
#pragma omp parallel num_threads(T)
    {
      auto&a=A[omp_get_thread_num()];
      a.assign(NU,0);
      DocBuf z;
#pragma omp for schedule(dynamic,4096)
      for(long d=0;d<c->N;d++) doc_occ(*c,d,z,[](u32){
        return true;
    },[&](u32 u,const int*,int,int){
        a[u]++;
      });
    }
    for(u32 u=0;u<NU;u++){
      double s=0;
      for(auto&a:A)if(!a.empty())s+=a[u];
      o[u]=s;
    }
  }
  // qw: per query-token weight factor bins: up to QB bins per token (index into beta)
  void disc_pass2(const Corpus*c,u32 NU,const u64*qp,const u32*qt,const int*qb,int QB,const u64*cq,const u32*cd,const u8*cy,long n,const u64*tp,const u32*src,const float*V,const float*sup,const float*pri,const float*w,u32 NT,const float*al,const float*be,int NB, float*os,double*gp,double*gn,double*wp,double*wn,double*ap,double*an,double*bp_,double*bn_,double*stat,int T){
    size_t P=tp[NT];
    bool acc=gp!=nullptr;
    double L=0,M=0;
    long nn=0;
    vector<vector<float>> GP(T),GN(T);
    vector<vector<double>> WP(T),WN(T),AP(T),AN(T),BP(T),BN(T);
#pragma omp parallel num_threads(T) reduction(+:L,M,nn)
    {
      int th=omp_get_thread_num();
      if(acc){
        GP[th].assign(P,0);
        GN[th].assign(P,0);
        WP[th].assign(NT,0);
        WN[th].assign(NT,0);
        AP[th].assign(NALPHA,0);
        AN[th].assign(NALPHA,0);
        BP[th].assign(NB,0);
        BN[th].assign(NB,0);
      }
      vector<u32> slot(NU,0),used;
      struct Row{
        u32 c,p;
        int nx;
        float v;
      };
      vector<float> rsp;
      vector<double> tot0;
      vector<Row> rows;
      vector<int> head;
      vector<double> s,pr;
      struct Hit{
        u32 c,p;
        float a;
        u32 o;
      };
      vector<Hit> hits;
      vector<size_t> hp;
      vector<float> A,qw;
      struct OB{
        int b[8];
        int nb;
      };
      vector<OB> occ;
      DocBuf z;
#pragma omp for schedule(static,8)
      for(long q=0;q<n;q++){
        int m=qp[q+1]-qp[q];
        const u32*t=qt+qp[q];
        const int*qbb=qb?qb+qp[q]*QB:nullptr;
        used.clear();
        rows.clear();
        head.assign(1,-1);
        qw.resize(m);
        for(int j=0;j<m;j++){
          float x=w[t[j]];
          if(qbb)for(int k=0;k<QB;k++)if(qbb[j*QB+k]>=0)x*=be[qbb[j*QB+k]];
          qw[j]=x;
        }
        for(int j=0;j<m;j++) for(u64 x=tp[t[j]];x<tp[t[j]+1];x++){
          u32 u=src[x];
          if(!slot[u]){
            slot[u]=head.size();
            head.push_back(-1);
            used.push_back(u);
          }
          rows.push_back({(u32)j,(u32)x,head[slot[u]],V[x]});
          head[slot[u]]=rows.size()-1;
        }
        long fp_=-1;
        if(sup&&cy) for(u64 x=cq[q];x<cq[q+1];x++) if(cy[x]==2||(cy[x]&&fp_<0)){
          fp_=x;
          if(cy[x]==2)break;
        }
        if(fp_>=0){
          // leave-one-out: remove this pair's own expected counts from its translation evidence
          rsp.assign(rows.size(),0);
          tot0.assign(m,0);
          u32 d=cd[fp_];
          for(int ps=0;ps<2;ps++) doc_occ(*c,d,z,[&](u32 u){
            return u<NU&&slot[u]!=0;
        },[&](u32 u,const int*b,int nb,float len){
            float p=1.f/len;
            for(int k=0;k<nb;k++)p*=al[b[k]];
            for(int r=head[slot[u]];r>=0;r=rows[r].nx){
              float x=p*rows[r].v;
              if(!ps)tot0[rows[r].c]+=x;
              else if(tot0[rows[r].c]>0) rsp[r]+=x/tot0[rows[r].c];
            }
          });
          for(size_t r=0;r<rows.size();r++) if(rsp[r]>0){
            u32 p=rows[r].p;
            float f=sup[p]>0?1-rsp[r]/sup[p]:0;
            if(f<0)f=0;
            rows[r].v*=pri[p]+(1-pri[p])*f;
          }
        }
        long nd=cq[q+1]-cq[q];
        s.assign(nd,0);
        hits.clear();
        occ.clear();
        hp.assign(1,0);
        A.assign(nd*m,0);
        for(long i=0;i<nd;i++){
          float*a=&A[i*m];
          doc_occ(*c,cd[cq[q]+i],z,[&](u32 u){
            return u<NU&&slot[u]!=0;
        },[&](u32 u,const int*b,int nb,float len){
            float p=1.f/len;
            for(int k=0;k<nb;k++)p*=al[b[k]];
            if(acc){
              OB o;
              o.nb=nb;
              memcpy(o.b,b,nb*sizeof(int));
              occ.push_back(o);
            }
            for(int r=head[slot[u]];r>=0;r=rows[r].nx){
              float x=p*rows[r].v;
              a[rows[r].c]+=x;
              if(acc)hits.push_back({rows[r].c,rows[r].p,x,(u32)occ.size()-1});
            }
          });
          hp.push_back(hits.size());
          double y=0;
          for(int j=0;j<m;j++)y+=qw[j]*log1p(a[j]);
          s[i]=y;
          if(os)os[cq[q]+i]=y;
        }
        for(u32 u:used)slot[u]=0;
        if(!cy)continue;
        double mx=-1e30,ps=0,zs=0,bp=-1e30;
        for(double x:s)mx=max(mx,x);
        pr.resize(nd);
        for(long i=0;i<nd;i++){
          pr[i]=exp(s[i]-mx);
          zs+=pr[i];
          if(cy[cq[q]+i]){
            ps+=pr[i];
            bp=max(bp,s[i]);
          }
        }
        if(ps<=0)continue;
        int rk=1;
        for(long i=0;i<nd;i++)if(!cy[cq[q]+i]&&s[i]>=bp)rk++;
        if(RKMAX&&rk>RKMAX)continue;
        L+=log(ps/zs);
        nn++;
        if(rk<=10)M+=1.0/rk;
        if(!acc)continue;
        for(long i=0;i<nd;i++){
          double pn=pr[i]/zs, pp=cy[cq[q]+i]?pr[i]/ps:0;
          if(pn<1e-5&&pp==0)continue;
          float*a=&A[i*m];
          for(int j=0;j<m;j++){
            double f=qw[j]*log1p(a[j]);
            WP[th][t[j]]+=pp*f;
            WN[th][t[j]]+=pn*f;
            if(qbb)for(int k=0;k<QB;k++)if(qbb[j*QB+k]>=0){
              BP[th][qbb[j*QB+k]]+=pp*f;
              BN[th][qbb[j*QB+k]]+=pn*f;
            }
          }
          u32 lo=0xFFFFFFFFu;
          double go=0;
          auto fl=[&](){
            if(lo!=0xFFFFFFFFu){
              const OB&o=occ[lo];
              for(int k=0;k<o.nb;k++){
                AP[th][o.b[k]]+=pp*go;
                AN[th][o.b[k]]+=pn*go;
              }
            }
            go=0;
          };
          for(size_t h=hp[i];h<hp[i+1];h++){
            const Hit&x=hits[h];
            float g=qw[x.c]*x.a/(1+a[x.c]);
            GP[th][x.p]+=pp*g;
            GN[th][x.p]+=pn*g;
            if(x.o!=lo){
              fl();
              lo=x.o;
            }
            go+=g;
          }
          fl();
        }
      }
      if(acc){
#pragma omp for schedule(static)
        for(long x=0;x<(long)P;x++){
          double a=0,b=0;
          for(int k=0;k<T;k++){
            a+=GP[k][x];
            b+=GN[k][x];
          }
          gp[x]=a;
          gn[x]=b;
        }
#pragma omp single
        {
          auto R=[&](vector<vector<double>>&X,double*o,size_t m){
            for(size_t x=0;x<m;x++){
              double a=0;
              for(int k=0;k<T;k++)a+=X[k][x];
              o[x]=a;
            }
          };
          R(WP,wp,NT);
          R(WN,wn,NT);
          R(AP,ap,NALPHA);
          R(AN,an,NALPHA);
          if(NB){
            R(BP,bp_,NB);
            R(BN,bn_,NB);
          }
        }
      }
    }
    stat[0]=L/max(1L,nn);
    stat[1]=M/max(1L,nn);
    stat[2]=nn;
  }
}
