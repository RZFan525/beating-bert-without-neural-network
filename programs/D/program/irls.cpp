// Structural IRLS: conditional-logit normal equations over log context factors, log query factors, log pair-class and weight-class multipliers, and additive document bins.
#include "doc.hpp"
#include <omp.h>
using namespace nr;
using namespace std;
static const int NA2=NALPHA+NX;
extern "C" {
  // theta layout: [0,NALPHA) alpha | NX occurrence-context factors (second stage only) | NB beta | NC pair classes | NW weight classes | 32 additive doc bins (16 length, 16 misc)
  long irls_dim(int NB,int NC,int NW){
    return NA2+NB+NC+NW+32;
  }
  void irls_pass(const Corpus*c,u32 NU,const u64*qp,const u32*qt,const int*qb,int QB,const u64*cq,const u32*cd,const u8*cy,long n,const u64*tp,const u32*src,const float*V,const float*sup,const float*pri,const u16*cls,const float*w,const u8*wcls,u32 NT, const float*al,const float*be,int NB,int NC,int NW,const float*dg,double*g,double*H,double*stat,int T,const float*ax,float*os){
    // ax: NX occurrence-context factors or null
    const long D=irls_dim(NB,NC,NW);
    double L=0,M=0;
    long nn=0;
    vector<vector<double>> GG(T),HH(T);
#pragma omp parallel num_threads(T) reduction(+:L,M,nn)
    {
      int th=omp_get_thread_num();
      GG[th].assign(D,0);
      if(H)HH[th].assign(D*D,0);
      vector<u32> slot(NU,0),used;
      struct Row{
        u32 c,p;
        int nx;
        float v;
      };
      vector<Row> rows;
      vector<int> head;
      vector<double> s,pr;
      vector<float> A,qw,rsp;
      vector<double> tot0;
      struct Hit{
        u32 c,p;
        float a;
        u32 o;
      };
      vector<Hit> hits;
      vector<size_t> hp;
      struct OB{
        int b[12];
        int nb,pos,fl;
        float p;
      };
      vector<OB> occ;
      DocBuf z;
      Near nr_;
      vector<int> ln;
      vector<double> buf(D,0),mean(D,0);
      vector<int> ix,mx_;
      vector<vector<pair<int,double>>> rowsG;
#pragma omp for schedule(static,8)
      for(long q=0;q<n;q++){
        int m=qp[q+1]-qp[q];
        long nd=cq[q+1]-cq[q];
        if(!nd)continue;
        const u32*t=qt+qp[q];
        const int*qbb=qb+qp[q]*QB;
        used.clear();
        rows.clear();
        head.assign(1,-1);
        qw.resize(m);
        for(int j=0;j<m;j++){
          float x=w[t[j]];
          for(int k=0;k<QB;k++)if(qbb[j*QB+k]>=0)x*=be[qbb[j*QB+k]];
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
        if(sup&&cy&&cy[cq[q]]){
          rsp.assign(rows.size(),0);
          tot0.assign(m,0);
          u32 d=cd[cq[q]];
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
        s.assign(nd,0);
        hits.clear();
        occ.clear();
        hp.assign(1,0);
        A.assign(nd*m,0);
        ln.assign(nd,0);
        if(ax)nr_.query(*c,t,qw.data(),m);
        for(long i=0;i<nd;i++){
          float*a=&A[i*m];
          u32 dd=cd[cq[q]+i];
          ln[i]=lenbin(c->off[dd+1]-c->off[dd]);
          size_t h0=hits.size(),o0=occ.size();
          if(ax)nr_.doc(c->tok+c->off[dd],c->off[dd+1]-c->off[dd]);
          doc_occ(*c,dd,z,[&](u32 u){
            return u<NU&&slot[u]!=0;
        },[&](u32 u,const int*b,int nb,float len){
            float p=1.f/len;
            for(int k=0;k<nb;k++)p*=al[b[k]];
            OB o;
            o.nb=nb;
            o.pos=z.cur;
            o.fl=0;
            o.p=1;
            memcpy(o.b,b,nb*sizeof(int));
            for(int r=head[slot[u]];r>=0;r=rows[r].nx){
              float x=p*rows[r].v;
              if(ax)o.fl|=nr_.strong(z.cur,rows[r].c,u,x);
              hits.push_back({rows[r].c,rows[r].p,x,(u32)occ.size()});
            }
            occ.push_back(o);
          });
          if(ax){
            nr_.close();
            for(size_t o=o0;o<occ.size();o++){
              OB&x=occ[o];
              int e[4];
              nr_.bins(x.pos,x.fl,e);
              for(int k:e){
                x.b[x.nb++]=NALPHA+k;
                x.p*=ax[k];
              }
            }
          }
          for(size_t h=h0;h<hits.size();h++){
            hits[h].a*=occ[hits[h].o].p;
            a[hits[h].c]+=hits[h].a;
          }
          hp.push_back(hits.size());
          double y=dg[ln[i]];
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
        L+=log(ps/zs);
        nn++;
        int rk=1;
        for(long i=0;i<nd;i++)if(!cy[cq[q]+i]&&s[i]>=bp)rk++;
        if(rk<=10)M+=1.0/rk;
        if(!g)continue;
        mx_.clear();
        for(long i=0;i<nd;i++){
          double pn=pr[i]/zs, pp=cy[cq[q]+i]?pr[i]/ps:0;
          if(pn<1e-4&&pp==0)continue;
          float*a=&A[i*m];
          ix.clear();
          auto add=[&](int k,double v){
            if(v==0)return;
            if(buf[k]==0)ix.push_back(k);
            buf[k]+=v;
          };
          for(int j=0;j<m;j++){
            double f=qw[j]*log1p(a[j]);
            if(f==0)continue;
            for(int k=0;k<QB;k++)if(qbb[j*QB+k]>=0)add(NA2+qbb[j*QB+k],f);
            add(NA2+NB+NC+wcls[t[j]],f);
          }
          for(size_t h=hp[i];h<hp[i+1];h++){
            const Hit&x=hits[h];
            double gg=qw[x.c]*x.a/(1+a[x.c]);
            if(gg<1e-6)continue;
            const OB&o=occ[x.o];
            for(int k=0;k<o.nb;k++)add(o.b[k],gg);
            add(NA2+NB+cls[x.p],gg);
          }
          add(NA2+NB+NC+NW+ln[i],1.0);
          double dp=pp-pn;
          for(int k:ix)GG[th][k]+=dp*buf[k];
          if(H){
            sort(ix.begin(),ix.end());
            double*Hh=HH[th].data();
            for(size_t x=0;x<ix.size();x++){
              double v=pn*buf[ix[x]];
              double*r=Hh+(size_t)ix[x]*D;
              for(size_t y=0;y<=x;y++)r[ix[y]]+=v*buf[ix[y]];
              if(mean[ix[x]]==0)mx_.push_back(ix[x]);
              mean[ix[x]]+=v;
            }
          }
          for(int k:ix)buf[k]=0;
        }
        if(H){
          sort(mx_.begin(),mx_.end());
          double*Hh=HH[th].data();
          for(size_t x=0;x<mx_.size();x++){
            double v=mean[mx_[x]];
            double*r=Hh+(size_t)mx_[x]*D;
            for(size_t y=0;y<=x;y++)r[mx_[y]]-=v*mean[mx_[y]];
          }
          for(int k:mx_)mean[k]=0;
        }
      }
      if(g)
#pragma omp for schedule(static)
      for(long x=0;x<D;x++){
        double a=0;
        for(int k=0;k<T;k++)a+=GG[k][x];
        g[x]=a;
        if(H)for(long y=0;y<=x;y++){
          double b=0;
          for(int k=0;k<T;k++)b+=HH[k][x*D+y];
          H[x*D+y]=b;
          H[y*D+x]=b;
        }
      }
    }
    stat[0]=L/max(1L,nn);
    stat[1]=M/max(1L,nn);
    stat[2]=nn;
  }
}
