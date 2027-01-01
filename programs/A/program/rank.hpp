// Linear scoring model over phi plus a bilinear form between query and passage mean vectors.
// Fitted as a conditional logit (soft choice among the candidates of one group) by block coordinate ascent on the DUAL problem:
// every inner step maximises the concave dual exactly along one line; there is no learning rate and no gradient descent.
#pragma once
#include "trans.hpp"
template<class T> struct Big {
  T* p=nullptr;
  size_t n=0,by=0;
  void alloc(size_t k){
    free();
    n=k;
    by=(k*sizeof(T)+(2<<20)-1)&~size_t((2<<20)-1);
    p=(T*)mmap(nullptr,by,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if(p==MAP_FAILED) die("out of memory");
    madvise(p,by,MADV_HUGEPAGE);
  }
  void free(){
    if(p) munmap(p,by);
    p=nullptr;
    n=0;
  }
  ~Big(){ free(); }
  T& operator[](size_t i){ return p[i]; }
  const T& operator[](size_t i) const { return p[i]; }
};
static const int NB=2;  // bilinear maps: 0 = content words x passage, 1 = first three words x passage
struct Model {
  u32 on=0;
  int mincount=8;
  float s[NG]={0};
  float sm[NB]={0};
  int dim=0;
  bool bil=false;
  Big<Cell> w;
  Table t;
  vector<float> M;
  float safe=2;
  u64 admitted=0,lost=0;
};
static inline void axpy(float* y,const float* x,float a,int n){
  for(int i=0;i<n;i++) y[i]+=a*x[i];
}
static inline void axpyq(float* y,const int8_t* x,float a,int n){
  a*=1/254.f;
  for(int i=0;i<n;i++) y[i]+=a*x[i];
}
static inline void unit(float* x,int n){
  float s=0;
  for(int i=0;i<n;i++) s+=x[i]*x[i];
  if(s>0){
    s=1/std::sqrt(s);
    for(int i=0;i<n;i++) x[i]*=s;
  }
}
static void qvecs(const Data& D,const Query& Q,float* u){
  const int dm=D.dim;
  std::fill(u,u+NB*dm,0.f);
  for(int i=0;i<Q.m;i++){
    if(Q.er[i]<0) continue;
    const float* e=D.emb+(u64)Q.er[i]*dm;
    if(!Q.st[i]) axpy(u,e,Q.idf[i],dm);
    if(i<3) axpy(u+dm,e,1,dm);
  }
  unit(u,dm);
  unit(u+dm,dm);
}
// Which features get a weight: those present in at least `mincount` groups. Two independent 2^30 counter tables (count-min) make chance collisions rare;
// a second pass gives every admitted feature its own cell.
static void admit(Model& M,const Data& D,const QText& X,const i32* gq,const i32* gp,const i32* nq,const i32* neg,i64 G,int B,int P,int verbose){
  const double t0=omp_get_wtime();
  const int CB=30;
  Big<u8> c1,c2;
  c1.alloc(1ull<<CB);
  c2.alloc(1ull<<CB);
  const int need=std::min(255,M.mincount);
  auto i1=[](u64 h){ return (h*0xD6E8FEB86659FD93ull)>>(64-30); };
  auto i2=[](u64 h){ return ((h^(h>>29))*0xBF58476D1CE4E5B9ull)>>(64-30); };
  auto pass=[&](auto&& use){
    #pragma omp parallel num_threads(P)
    {
      F f;
      Work W;
      Query Q;
      vector<u64> all;
      #pragma omp for schedule(dynamic,64)
      for(i64 g=0;g<G;g++){
        i32 lq=-1;
        all.clear();
        for(int j=-1;j<std::min(B,5);j++){
          i32 d=j<0?gp[g]:neg[g*B+j],q=j<0||!nq?gq[g]:nq[g*B+j];
          if(d<0) continue;
          if(q!=lq){ prep(X,q,Q); lq=q; }
          extract(D,M.on,M.s,Q,view(D,d),f,W,false);
          all.insert(all.end(),f.h.begin(),f.h.begin()+f.n);
        }
        std::sort(all.begin(),all.end());
        all.erase(std::unique(all.begin(),all.end()),all.end());
        use(all);
      }
    }
  };
  pass([&](vector<u64>& a){
    const size_t n=a.size();
    for(size_t i=0;i<n;i++){
      if(i+16<n){
        __builtin_prefetch(&c1[i1(a[i+16])],1);
        __builtin_prefetch(&c2[i2(a[i+16])],1);
      }
      u8 &x=c1[i1(a[i])],&y=c2[i2(a[i])];
      if(x<255) x++;
      if(y<255) y++;
    }
  });
  // size of the table from the number of admitted features (estimated on the first counter table), at most ~60% full
  u64 est=0;
  #pragma omp parallel for num_threads(P) reduction(+:est) schedule(static)
  for(u64 i=0;i<(1ull<<CB);i++) est+=c1[i]>=need;
  int bb=10;
  while((8ull<<bb)*0.6<est&&bb<27) bb++;
  M.w.alloc(8ull<<bb);
  M.t.c=M.w.p;
  M.t.bb=bb;
  vector<u32> sh;
  Big<u32> cnt;
  cnt.alloc(8ull<<bb);
  u64 lost=0;
  Cell* w=M.w.p;
  const Table& T=M.t;
  pass([&](vector<u64>& a){
    u64 miss=0;
    const size_t n=a.size();
    for(size_t i=0;i<n;i++){
      if(i+16<n){
        __builtin_prefetch(&c1[i1(a[i+16])]);
        __builtin_prefetch(&c2[i2(a[i+16])]);
        __builtin_prefetch(w+T.bucket(a[i+16]));
      }
      const u64 h=a[i];
      if(c1[i1(h)]<need||c2[i2(h)]<need) continue;
      const u64 b=T.bucket(h);
      const u16 f=Table::print(h);
      int k=0;
      for(;k<8;k++){
        u16 o=__atomic_load_n(&w[b+k].fp,__ATOMIC_RELAXED);
        if(o==f) break;
        if(o==0){
          u16 z=0;
          if(__atomic_compare_exchange_n(&w[b+k].fp,&z,f,false,__ATOMIC_RELAXED,__ATOMIC_RELAXED)||z==f) break;
        }
      }
      if(k==8) miss++;
      else __atomic_fetch_add(&cnt[b+k],1,__ATOMIC_RELAXED);
    }
    if(miss) __atomic_fetch_add(&lost,miss,__ATOMIC_RELAXED);
  });
  u64 na=0,nd=0;
  for(u64 i=0;i<(8ull<<bb);i++) if(w[i].fp){
    na++;
    const double s=1+(P-1)*std::min(1.0,double(M.safe)*cnt[i]/G);
    if(s>1.05){ w[i].sg=u16(std::min(65535.0,s*1024)); nd++; }
  }
  M.admitted=na;
  M.lost=lost;
  if(verbose) fprintf(stderr,"admitted %.2fM features (at least %d groups), shared %.2fM, table 2^%d cells, %.4f%% uses without a cell, %.0fs\n",
      na/1e6,M.mincount,nd/1e6,bb+3,100.0*lost/std::max<double>(1,double(G)*3000),omp_get_wtime()-t0);
}
// groups: labelled pair (gq,gp) against B alternatives (nq,neg); nq=null means "same query". noff = log(1/sampling rate) of an alternative. alpha is carried between calls.
static double train(Model& M,const Data& D,const QText& X,const i32* gq,const i32* gp,const i32* nq,const i32* neg,const float* gw,const float* noff,
    i64 G,int B,float C0,int ep0,int ep1,float* alpha,int P,int verbose){
  if(!M.w.p) admit(M,D,X,gq,gp,nq,neg,G,B,P,verbose);
  Cell* w=M.w.p;
  const int dm=M.bil?D.dim:0;
  double last=0;
  for(int ep=ep0;ep<ep1;ep++){
    double loss=0,top=0,ng=0,t0=omp_get_wtime();
    #pragma omp parallel num_threads(P) reduction(+:loss,top,ng)
    {
      F f;
      f.t=&M.t;
      Work W;
      Query Q;
      const int N=B+1;
      vector<u32> key(1<<14,~0u),val(1<<14),ids,eu,cnt,tp,raw;
      vector<float> ev,sig,ww,tv,dw,K(N*N),s(N),al(N),d(N),g(N),uv(N*NB*dm+1),mq(dm+1);
      vector<u16> tj;
      vector<int> eo;
      vector<const int8_t*> pv(N);
      #pragma omp for schedule(dynamic,16)
      for(i64 r=0;r<G;r++){
        const i64 z=(r*(i64)1000003+ep*7919)%G;
        const float C=C0*(gw?gw[z]:1.f);
        if(C<=0) continue;
        ids.clear();
        ev.clear();
        eo.assign(1,0);
        raw.clear();
        int n=0;
        i32 lq=-1;
        // 1. features of every alternative, indexed in the union of the block
        for(int j=-1;j<B;j++){
          const i32 doc=j<0?gp[z]:neg[z*B+j],q=j<0||!nq?gq[z]:nq[z*B+j];
          if(doc<0) break;
          if(q!=lq){
            prep(X,q,Q);
            if(dm) qvecs(D,Q,&uv[n*NB*dm]);
            lq=q;
          } else if(dm) std::copy_n(&uv[(n-1)*NB*dm],NB*dm,&uv[n*NB*dm]);
          extract(D,M.on,M.s,Q,view(D,doc),f,W,true);
          if(dm) pv[n]=D.dv+(u64)doc*dm;
          for(int i=0;i<f.n;i++){ raw.push_back(f.id[i]); ev.push_back(f.v[i]); }
          eo.push_back(raw.size());
          n++;
        }
        if(n<2) continue;
        int lg=14;
        while((size_t(1)<<lg)<raw.size()*2) lg++;
        if(key.size()<(size_t(1)<<lg)){ key.assign(size_t(1)<<lg,~0u); val.assign(size_t(1)<<lg,0); }
        const u32 hm=(1u<<lg)-1;
        const int hs=32-lg;
        auto H0=[&](u32 x){ return (x*2654435761u)>>hs; };
        eu.resize(raw.size());
        for(size_t i=0;i<raw.size();i++){
          u32 x=raw[i],h=H0(x);
          while(key[h]!=~0u&&key[h]!=x) h=(h+1)&hm;
          if(key[h]==~0u){
            key[h]=x;
            val[h]=ids.size();
            ids.push_back(x);
          }
          eu[i]=val[h];
        }
        const size_t U=ids.size();
        ww.resize(U);
        sig.resize(U);
        cnt.assign(U+1,0);
        for(size_t k=0;k<U;k++){
          ww[k]=w[ids[k]].w;
          const u16 g0=w[ids[k]].sg;
          sig[k]=g0?g0*(1/1024.f):1.f;
        }
        for(u32 k:eu) cnt[k+1]++;
        for(size_t k=0;k<U;k++) cnt[k+1]+=cnt[k];
        tj.resize(eu.size());
        tv.resize(eu.size());
        tp.assign(cnt.begin(),cnt.end()-1);
        for(int j=0;j<n;j++){
          float x=0;
          for(int e=eo[j];e<eo[j+1];e++){
            x+=ww[eu[e]]*ev[e];
            u32 p=tp[eu[e]]++;
            tj[p]=j;
            tv[p]=ev[e];
          }
          s[j]=x+(noff&&j?noff[z*B+j-1]:0.f);
        }
        // 2. Gram matrix (with the safety factor for weights that several threads touch at once); what is equal for all alternatives cancels and is skipped
        std::fill(K.begin(),K.end(),0.f);
        for(size_t k=0;k<U;k++){
          const int a=cnt[k],b=cnt[k+1];
          if(b-a==n){
            bool same=true;
            for(int i=a+1;i<b;i++) if(tv[i]!=tv[a]){ same=false; break; }
            if(same) continue;
          }
          const float sg=sig[k];
          for(int i=a;i<b;i++){
            const float x=sg*tv[i];
            float* row=&K[tj[i]*N];
            for(int q=a;q<=i;q++) row[tj[q]]+=x*tv[q];
          }
        }
        for(int i=0;i<n;i++) for(int k=i+1;k<n;k++) K[i*N+k]=K[k*N+i];
        const bool sameq=!nq||nq[z*B]==gq[z];  // a block varies either the passage (one query) or the query (one passage)
        if(dm){
          for(int a=0;a<NB;a++) if(M.sm[a]>0){
            const float* A=&M.M[(size_t)a*dm*dm];
            std::fill(mq.begin(),mq.end(),0.f);
            if(sameq){
              const float* q=&uv[a*dm];
              for(int x=0;x<dm;x++) if(q[x]!=0) axpy(mq.data(),A+(size_t)x*dm,q[x]*M.sm[a],dm);
              for(int j=0;j<n;j++) s[j]+=dotq(mq.data(),pv[j],dm);
            } else {
              for(int x=0;x<dm;x++) mq[x]=M.sm[a]*dotq(A+(size_t)x*dm,pv[0],dm);
              for(int j=0;j<n;j++) s[j]+=dotf(mq.data(),&uv[(j*NB+a)*dm],dm);
            }
          }
          for(int i=0;i<n;i++) for(int k=0;k<=i;k++){
            i32 c=0;
            for(int x=0;x<dm;x++) c+=i32(pv[i][x])*pv[k][x];
            float y=0;
            for(int a=0;a<NB;a++) y+=M.sm[a]*M.sm[a]*(!sameq?dotf(&uv[(i*NB+a)*dm],&uv[(k*NB+a)*dm],dm):1.f);
            y*=P*float(c)*(1/(254.f*254.f));
            K[i*N+k]+=y;
            if(k!=i) K[k*N+i]+=y;
          }
        }
        // 3. dual variables al[j]: probability mass (times C) on alternative j, al[0] the rest; moving mass changes w by -sum_j d[j] x_j, sum d = 0
        float A=0;
        const float eps=1e-6f*C;
        for(int j=1;j<n;j++){ al[j]=alpha[z*B+j-1]; A+=al[j]; }
        al[0]=std::max(eps,C-A);
        for(int j=1;j<n;j++) al[j]=std::max(eps,al[j]);
        std::fill(d.begin(),d.end(),0.f);
        float mx=-1e30f,Z=0;
        for(int j=1;j<n;j++){ mx=std::max(mx,s[j]); Z+=std::exp(std::min(50.f,s[j]-s[0])); }
        loss+=std::log1p(Z);
        top+=s[0]>mx;
        ng++;
        for(int j=0;j<n;j++) g[j]=s[j];
        for(int it=0;it<3;it++) for(int k=0;k<n;k++){
          int hi=0,lo=k;
          float bg=-1e30f;
          for(int j=0;j<n;j++){
            float x=g[j]-std::log(al[j]/C);
            if(x>bg){ bg=x; hi=j; }
          }
          if(it>0){
            float wg=1e30f;
            for(int j=0;j<n;j++){
              float x=g[j]-std::log(al[j]/C);
              if(x<wg&&al[j]>2*eps){ wg=x; lo=j; }
            }
          }
          if(hi==lo) continue;
          const float zz=std::max(1e-3f,K[hi*N+hi]+K[lo*N+lo]-2*K[hi*N+lo]),gd=g[hi]-g[lo];
          float t=0,L=-(al[hi]-eps),Rr=al[lo]-eps;
          if(Rr<=L) continue;
          for(int q=0;q<12;q++){
            const float dv=gd-t*zz-std::log((al[hi]+t)/(al[lo]-t));
            if(dv>0) L=t;
            else Rr=t;
            float t2=t+dv/(zz+1/(al[hi]+t)+1/(al[lo]-t));
            if(!(t2>L&&t2<Rr)) t2=(L+Rr)/2;
            if(std::fabs(t2-t)<1e-4f*C){ t=t2; break; }
            t=t2;
          }
          al[lo]-=t;
          al[hi]+=t;
          d[lo]-=t;
          d[hi]+=t;
          for(int q=0;q<n;q++) g[q]+=t*(K[q*N+lo]-K[q*N+hi]);
        }
        // 4. publish the net change once
        for(int j=1;j<n;j++) alpha[z*B+j-1]=al[j];
        dw.assign(U,0.f);
        for(int j=0;j<n;j++) if(d[j]!=0) for(int e=eo[j];e<eo[j+1];e++) dw[eu[e]]-=d[j]*ev[e];
        if(dm) for(int a=0;a<NB;a++) if(M.sm[a]>0){
          float* A2=&M.M[(size_t)a*dm*dm];
          std::fill(mq.begin(),mq.end(),0.f);
          if(sameq){
            for(int j=0;j<n;j++) if(d[j]!=0) axpyq(mq.data(),pv[j],-d[j]*M.sm[a],dm);
            const float* q=&uv[a*dm];
            for(int x=0;x<dm;x++) if(q[x]!=0) axpy(A2+(size_t)x*dm,mq.data(),q[x],dm);
          } else {
            for(int j=0;j<n;j++) if(d[j]!=0) axpy(mq.data(),&uv[(j*NB+a)*dm],-d[j]*M.sm[a],dm);
            for(int x=0;x<dm;x++) if(mq[x]!=0) axpyq(A2+(size_t)x*dm,pv[0],mq[x],dm);
          }
        }
        for(size_t k=0;k<U;k++){
          const u32 x=ids[k];
          if(std::fabs(dw[k])<1e-12f) continue;
          if(sig[k]>1.05f){
            float* t=&w[x].w;
            float o,v;
            do { o=*(volatile float*)t; v=o+dw[k]; } while(!__atomic_compare_exchange(t,&o,&v,true,__ATOMIC_RELAXED,__ATOMIC_RELAXED));
          } else w[x].w+=dw[k];
        }
        for(size_t k=0;k<U;k++){
          u32 h=H0(ids[k]);
          while(key[h]!=~0u){ key[h]=~0u; h=(h+1)&hm; }
        }
      }
    }
    last=ng>0?loss/ng:0;
    if(verbose) fprintf(stderr,"epoch %d loss %.4f top1 %.4f %.1fs\n",ep,last,top/std::max(1.0,ng),omp_get_wtime()-t0);
  }
  return last;
}
// one query against a list of passages. parts: [n, NC] sums per feature template, bilinear scores, translation readings, BM25; total = sum of columns times a (a=null: first level alone)
static const int NC=NCOL+NB+NT+1, NGC=NG+NB+NT+1;  // columns; groups of columns
static inline int group_of(int c){ return c<NCOL?COLS.group[c]:NG+c-NCOL; }
static void score_view(const Model& M,const Data& D,const Query& Q,const Soft& Y,const float* qm,const View& X,float* c,F& f,Work& W){
  const Cell* w=M.w.p;
  const int dm=D.dim;
  f.t=&M.t;
  for(int k=0;k<NC;k++) c[k]=0;
  c[NC-1]=extract(D,M.on,M.s,Q,X,f,W,false);
  for(int i=0;i<f.n;i++) c[f.tag[i]]+=w[f.id[i]].w*f.v[i];
  if(M.bil) for(int b=0;b<NB;b++) if(M.sm[b]>0) c[NCOL+b]=dotq(qm+b*dm,X.dv,dm);
  readings(D,Y,X,c+NCOL+NB);
}
static void score_list(const Model& M,const Data& D,const Query& Q,const Soft& Y,const float* qm,const i32* docs,int n,const float* a,float* parts,
    float* total,F& f,Work& W){
  for(int j=0;j<n;j++){
    if(docs[j]<0){
      if(total) total[j]=-1e30f;
      if(parts) std::fill(parts+j*NC,parts+(j+1)*NC,0.f);
      continue;
    }
    float c[NC];
    score_view(M,D,Q,Y,qm,view(D,docs[j]),c,f,W);
    if(parts) std::copy_n(c,NC,parts+j*NC);
    if(total){
      float t=0;
      if(a) for(int k=0;k<NC;k++) t+=a[k]*c[k];
      else for(int k=0;k<NCOL+NB;k++) t+=c[k];
      total[j]=t;
    }
  }
}
static void qmap(const Model& M,const Data& D,const Query& Q,vector<float>& uv,vector<float>& qm){
  const int dm=D.dim;
  uv.assign(NB*dm+1,0.f);
  qm.assign(NB*dm+1,0.f);
  if(!M.bil) return;
  qvecs(D,Q,uv.data());
  for(int a=0;a<NB;a++) if(M.sm[a]>0) for(int x=0;x<dm;x++) axpy(&qm[a*dm],&M.M[((size_t)a*dm+x)*dm],uv[a*dm+x]*M.sm[a],dm);
}
