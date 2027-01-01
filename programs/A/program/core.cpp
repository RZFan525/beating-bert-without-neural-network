// Native part of the retriever: collection store, BM25 candidate generation, feature-based scoring model, its fitting, and the online search.
#include "store.hpp"
#include "rank.hpp"
#include "cooc.hpp"
struct Coll {
  Store s;
  const float* idfb=nullptr;
  vector<float> evo,evb;
  std::unordered_map<u32,float> hits;
  float hitb[17]={0};
  // What a hit of a word is worth: log odds of finding it in the judged passage (learned, by word; by rarity class for words without enough queries) minus those of finding it in any passage.
  static float odds(float idf){ return idf+std::log(std::max(1e-6f,1-std::exp(-idf))); }  // -log(rate) -> log((1-rate)/rate)
  float worth(u32 h,float idfb,float idf) const {
    auto it=hits.find(h);
    return std::max(0.f,(it!=hits.end()?it->second:hitb[std::min(16,(int)idfb)])+odds(idf));
  }
  const i32* er=nullptr;
  const float* emb=nullptr;
  const int8_t* dv=nullptr;
  int dim=0;
  float unseen=16.7f;
  std::unordered_map<u32,u32> cls,req;
  const u32* mh=nullptr;
  std::unordered_map<u32,i32> mrow;
  Trans tr;
  const u32* bh=nullptr;
  const float* bi=nullptr;
  i64 nbg=0;
  float idf_of(u32 h) const {
    const u32* p=std::lower_bound(bh,bh+nbg,h);
    return p<bh+nbg&&*p==h?bi[p-bh]:unseen;
  }
  Data data() const {
    return {s.T,s.F,s.O,s.N,s.avg,s.S,s.HS,s.Z,s.HT,idfb,er,emb,dim,dv};
  }
};
struct QSet {
  vector<u32> s,t,hs,ht,qf;
  vector<u8> st;
  vector<float> idf,ev;
  vector<i32> er;
  vector<u64> off{0};
  QText x() const {
    return {s.data(),t.data(),hs.data(),ht.data(),qf.data(),st.data(),idf.data(),ev.data(),er.data(),off.data()};
  }
};
static void encode(const Coll& C,string_view text,QSet& q){
  static thread_local Tokenizer tk;
  static thread_local Stemmer S;
  const Store& X=C.s;
  tk.run(text,0,[&](const string& w,u8){
    const u32 v=X.find(w);
    u32 t=UNK,h=raw_hash(w),g;
    bool sp;
    if(v!=UNK){
      t=X.S[v];
      g=X.HT[t];
      sp=X.Z[v];
    } else {
      g=raw_hash(S(w));
      sp=X.fun.count(h);
      auto it=C.cls.find(g);
      if(it!=C.cls.end()) t=it->second;
    }  // an unseen form of a known stem still finds its class
    q.s.push_back(v);
    q.t.push_back(t);
    q.hs.push_back(h);
    q.ht.push_back(g);
    q.st.push_back(sp);
    q.idf.push_back(t!=UNK?C.idfb[t]:C.idf_of(g));
    q.ev.push_back(t!=UNK?C.evb[t]:C.worth(g,q.idf.back(),q.idf.back()));
    i32 e=-1;
    if(t!=UNK) e=C.er[t];
    else { auto it=C.mrow.find(g); if(it!=C.mrow.end()) e=it->second; }
    q.er.push_back(e);
    auto r=C.req.find(h);
    q.qf.push_back(r==C.req.end()?0:r->second);
  });
  q.off.push_back(q.s.size());
}
// stems with their summed evidence weights; if no word carries evidence, all count the same
static void bmquery(const Coll& C,const QSet& q,i64 i,vector<TW>& o){
  o.clear();
  vector<u32> b;
  for(int pass=0;pass<2&&b.empty();pass++) for(u64 k=q.off[i];k<q.off[i+1];k++) if(q.t[k]!=UNK&&(pass||C.evo[q.t[k]]>0)) b.push_back(q.t[k]);
  std::sort(b.begin(),b.end());
  for(size_t x=0;x<b.size();){
    size_t y=x;
    while(y<b.size()&&b[y]==b[x]) y++;
    o.push_back({b[x],float(y-x)*(C.evo[b[x]]>0?C.evo[b[x]]:1.f)});
    x=y;
  }
}
extern "C" i64 nr_ingest(const char* corpus,const char* dir,int P){ return ingest(corpus,dir,P); }
extern "C" void* nr_open(const char* dir,int P){
  auto* c=new Coll;
  c->s.open(dir,P);
  c->s.function_words(nullptr,0);
  const Store& s=c->s;
  c->cls.reserve(s.V);
  for(u64 v=0;v<s.V;v++) if(s.S[v]==v) c->cls.emplace(s.HT[v],(u32)v);
  return c;
}
extern "C" void nr_dims(void* h,u64* o){
  auto& c=*(Coll*)h;
  o[0]=c.s.N;
  o[1]=c.s.V;
  o[2]=c.s.L;
}
extern "C" void nr_function_words(void* h,const u32* w,i64 n){ ((Coll*)h)->s.function_words(w,n); }
// How often does a judged passage contain a word of its query? Counts per surface word of the query; a passage contains it if it has any word of the same stem class.
extern "C" void nr_evidence(void* h,const u32* w,const float* lo,i64 n,const float* bins,int P){
  auto& c=*(Coll*)h;
  const Store& S=c.s;
  c.hits.clear();
  c.hits.reserve(2*n);
  for(i64 i=0;i<n;i++) c.hits.emplace(w[i],lo[i]);
  std::copy_n(bins,17,c.hitb);
  c.evo.assign(S.V,0.f);
  c.evb.assign(S.V,0.f);
  #pragma omp parallel for num_threads(P) schedule(static)
  for(u64 v=0;v<S.V;v++) if(S.S[v]==v){
    c.evb[v]=c.worth(S.HT[v],c.idfb[v],c.idfb[v]);
    c.evo[v]=c.worth(S.HT[v],c.idfb[v],-std::log((S.df(v)+.5f)/(S.N+1.f)));
  }
}
extern "C" void nr_word_use(void* ch,void* qh,const i32* qi,const i32* pd,i64 n,u32* seen,u32* hit){
  const Store& S=((Coll*)ch)->s;
  const QText X=((QSet*)qh)->x();
  vector<i64> at(S.V,-1);
  vector<u32> w;
  for(i64 i=0;i<n;i++){
    for(u64 k=S.O[pd[i]];k<S.O[pd[i]+1];k++) at[S.S[S.T[k]]]=i;
    w.assign(X.s+X.off[qi[i]],X.s+X.off[qi[i]+1]);
    std::sort(w.begin(),w.end());
    w.erase(std::unique(w.begin(),w.end()),w.end());
    for(u32 v:w) if(v!=UNK){ seen[v]++; hit[v]+=at[S.S[v]]==i; }
  }
}
extern "C" void nr_bind(void* h,const float* idfb,const i32* er,const float* emb,int dim,const int8_t* dv,float unseen){
  auto& c=*(Coll*)h;
  c.idfb=idfb;
  c.er=er;
  c.emb=emb;
  c.dim=dim;
  c.dv=dv;
  c.unseen=unseen;
}
extern "C" void nr_tables(void* h,const u32* rows,i64 nr,const u32* reqh,const u32* reqc,i64 nq){
  auto& c=*(Coll*)h;
  c.mrow.clear();
  c.req.clear();
  for(i64 i=0;i<nr;i++) c.mrow.emplace(rows[i],(i32)i);
  for(i64 i=0;i<nq;i++) c.req.emplace(reqh[i],reqc[i]);
}
// background rates by word hash (ascending), for query words that this collection does not contain
extern "C" void nr_background(void* h,const u32* hash,const float* idf,i64 n){
  auto& c=*(Coll*)h;
  c.bh=hash;
  c.bi=idf;
  c.nbg=n;
}
extern "C" void nr_translate(void* h,void* qh,const i32* qi,const i32* pd,i64 n,i64 sentences,float weight,int iters,float prune,u64 seed,
    const char* out,int P){
  auto& c=*(Coll*)h;
  Pairs X;
  judged_pairs(c.s,((QSet*)qh)->x(),qi,pd,n,X);
  const size_t j=X.w.size();
  sentence_pairs(c.s,sentences,weight,seed,X,P);
  fprintf(stderr,"translation pairs: %zu judged, %zu from sentences\n",j,X.w.size()-j);
  Trans R;
  em(c.s,X,iters,prune,R,P);
  save_trans(R,out);
  fprintf(stderr,"translation table: %.2fM cells for %zu query words\n",R.w.size()/1e6,R.q.size());
}
extern "C" void nr_own_table(void* h,const char* frozen,const char* out,int per,int iters,float prune,float weight,float kappa,float novel,u64 seed,
    int P){
  auto& c=*(Coll*)h;
  Pairs X;
  own_pairs(c.s,per,seed,X,P);
  Trans A,B,R;
  load_trans(frozen,A);
  fprintf(stderr,"own sentence pairs: %zu\n",X.w.size());
  if(X.w.size()&&weight>0) em(c.s,X,iters,prune,B,P);
  pool_trans(c.s,c.cls,A,B,weight,kappa,novel,prune,R);
  save_trans(R,out);
  fprintf(stderr,"pooled table: %.2fM cells, %zu query words (frozen %.2fM, %zu)\n",R.w.size()/1e6,R.q.size(),A.w.size()/1e6,A.q.size());
}
extern "C" void nr_bind_trans(void* h,const char* f){ auto& c=*(Coll*)h; bind_trans(f,c.cls,c.tr); }
extern "C" void nr_vectors(void* h,int8_t* out,int P){
  auto& c=*(Coll*)h;
  const Store& s=c.s;
  const int dim=c.dim;
  #pragma omp parallel num_threads(P)
  {
    vector<float> b(dim);
    #pragma omp for schedule(static)
    for(u64 d=0;d<s.N;d++){
      std::fill(b.begin(),b.end(),0.f);
      for(u64 i=s.O[d];i<s.O[d+1];i++){
        const u32 v=s.T[i],t=s.S[v];
        if(s.Z[v]||c.er[t]<0) continue;
        axpy(b.data(),c.emb+(u64)c.er[t]*dim,c.idfb[t],dim);
      }
      unit(b.data(),dim);
      for(int k=0;k<dim;k++) out[d*dim+k]=(int8_t)std::max(-127.f,std::min(127.f,std::round(b[k]*254.f)));
    }
  }
}
extern "C" void* nr_queries(void* h,const char* blob,const u64* off,i64 n){
  auto& c=*(Coll*)h;
  auto* q=new QSet;
  for(i64 i=0;i<n;i++) encode(c,string_view(blob+off[i],off[i+1]-off[i]),*q);
  return q;
}
extern "C" void nr_queries_free(void* h){ delete (QSet*)h; }
// Properties of a query on which the second-level weights may depend: its opening word (one of the `no` commonest openings of the training queries, or another word),
// the number of content words (1, 2, 3, 4, more), the rarity of its rarest and of its commonest content word, and whether the collection lacks one of its words.
static const int NPROP=9;  // besides the openings
static void properties(const QText& X,i64 q,const u32* open,int no,float* z){
  const u64 a=X.off[q],b=X.off[q+1];
  std::fill(z,z+no+NPROP,0.f);
  int k=no;
  if(b>a) for(int i=0;i<no;i++) if(open[i]==X.hs[a]){ k=i; break; }
  z[k]=1;
  int n=0;
  float hi=0,lo=0;
  bool miss=false;
  for(u64 i=a;i<b;i++){
    miss|=X.s[i]==UNK;
    if(X.stop[i]) continue;
    hi=n?std::max(hi,X.idf[i]):X.idf[i];
    lo=n?std::min(lo,X.idf[i]):X.idf[i];
    n++;
  }
  z[no+std::min(5,std::max(1,n))]=1;
  z[no+6]=(hi-9)/3;
  z[no+7]=(lo-6)/3;
  z[no+8]=miss;
}
extern "C" int nr_properties(void* h,const i32* qi,i64 n,const u32* open,int no,float* out){
  if(out){
    const QText X=((QSet*)h)->x();
    for(i64 i=0;i<n;i++) properties(X,qi[i],open,no,out+i*(no+NPROP));
  }
  return no+NPROP;
}
extern "C" void nr_openings(void* h,const i32* qi,i64 n,u32* out){
  const QText X=((QSet*)h)->x();
  for(i64 i=0;i<n;i++) out[i]=X.off[qi[i]+1]>X.off[qi[i]]?X.hs[X.off[qi[i]]]:UNK;
}
extern "C" i64 nr_query_words(void* h,u32* hs,u8* stop){
  auto& q=*(QSet*)h;
  if(hs){
    std::copy(q.hs.begin(),q.hs.end(),hs);
    std::copy(q.st.begin(),q.st.end(),stop);
  }
  return q.hs.size();
}
// the k best passages of every query
extern "C" void nr_bm25(void* h,void* qh,const i32* qi,i64 n,int k,i32* out,int P){
  auto& c=*(Coll*)h;
  auto& q=*(QSet*)qh;
  const u64 nb=(c.s.N+BLK-1)/BLK;
  #pragma omp parallel num_threads(P)
  {
    vector<TW> w;
    vector<float> acc;
    #pragma omp for schedule(dynamic,8)
    for(i64 i=0;i<n;i++){
      bmquery(c,q,qi[i],w);
      TopK top(k);
      scan(c.s,w,0,nb,top,acc);
      top.finish();
      for(int j=0;j<k;j++){
        const bool ok=j<(int)top.h.size();
        out[i*k+j]=ok?(i32)top.h[j].second:-1;
      }
    }
  }
}
// Choice sets: every judged passage found in the pool against alternatives drawn from rank bands; off = log(band size / drawn).
extern "C" i64 nr_groups(const i32* cand,int K,const i32* qi,i64 nq,const u64* roff,const i32* rdoc,const int* edge,const int* cnt,int nb,u64 seed,
    i32* gq,i32* gp,i32* neg,float* noff){
  i64 G=0;
  int B=0;
  for(int b=0;b<nb;b++) B+=cnt[b];
  vector<vector<i32>> pool(nb);
  vector<i32> out;
  vector<float> oo;
  for(i64 i=0;i<nq;i++){
    const int q=qi[i];
    const i32* c=cand+(u64)i*K;
    for(auto& p:pool) p.clear();
    const u64 r0=roff[q],r1=roff[q+1];
    int tot=0;
    for(int j=0;j<K&&c[j]>=0;j++){
      bool p=false;
      for(u64 r=r0;r<r1;r++) if(rdoc[r]==c[j]) p=true;
      if(p) continue;
      int b=0;
      while(b<nb&&j>=edge[b]) b++;
      if(b<nb){ pool[b].push_back(c[j]); tot++; }
    }
    if(tot<2) continue;
    u64 h=mix64(seed*1000003+q);
    out.clear();
    oo.clear();
    int carry=0;
    for(int b=0;b<nb;b++){
      auto& x=pool[b];
      const int want=cnt[b]+carry,n=std::min<int>(want,x.size());
      for(int j=0;j<n;j++){
        h=mix64(h+0x9E3779B97F4A7C15ull);
        std::swap(x[j],x[j+h%(x.size()-j)]);
        out.push_back(x[j]);
        oo.push_back(std::log(float(x.size())/n));
      }
      carry=want-n;
    }
    for(u64 r=r0;r<r1;r++){
      bool in=false;
      for(int j=0;j<K&&c[j]>=0;j++) if(c[j]==rdoc[r]) in=true;
      if(!in) continue;
      if(gq){
        gq[G]=q;
        gp[G]=rdoc[r];
        for(int j=0;j<B;j++){
          neg[G*B+j]=j<(int)out.size()?out[j]:-1;
          noff[G*B+j]=j<(int)out.size()?oo[j]:0;
        }
      }
      G++;
    }
  }
  return G;
}
extern "C" int nr_columns(i32* group){
  for(int c=0;group&&c<NC;c++) group[c]=group_of(c);
  return NC;
}
extern "C" void* nr_model(u32 on,int mincount,const float* s,const float* sm,int dim){
  auto* m=new Model;
  m->on=on;
  m->mincount=mincount;
  std::copy_n(s,NG,m->s);
  std::copy_n(sm,NB,m->sm);
  for(int a=0;a<NB;a++) if(sm[a]>0) m->bil=true;
  m->dim=dim;
  if(m->bil) m->M.assign((size_t)NB*dim*dim,0.f);
  return m;
}
extern "C" void nr_model_free(void* h){ delete (Model*)h; }
extern "C" u64 nr_admitted(void* h){ return ((Model*)h)->admitted; }
extern "C" double nr_train(void* m,void* h,void* q,const i32* gq,const i32* gp,const i32* neg,const float* noff,i64 G,int B,float C,int e0,int e1,
    float* alpha,int P){
  const Data D=((Coll*)h)->data();
  const QText X=((QSet*)q)->x();
  return train(*(Model*)m,D,X,gq,gp,nullptr,neg,nullptr,noff,G,B,C,e0,e1,alpha,P,1);
}
extern "C" void nr_parts(void* m,void* h,void* q,const i32* qi,i64 nq,const i32* cand,int K,float* parts,int P){
  auto& M=*(Model*)m;
  const Data D=((Coll*)h)->data();
  const QText X=((QSet*)q)->x();
  #pragma omp parallel num_threads(P)
  {
    F f;
    Work W;
    Query Q;
    Soft Y;
    vector<float> uv,qm;
    #pragma omp for schedule(dynamic,2)
    for(i64 i=0;i<nq;i++){
      prep(X,qi[i],Q);
      Y.load(((Coll*)h)->tr,D,((Coll*)h)->s.V,Q);
      qmap(M,D,Q,uv,qm);
      score_list(M,D,Q,Y,qm.data(),cand+i*K,K,nullptr,parts+i*K*NC,nullptr,f,W);
    }
  }
}
// Stronger alternatives for every choice set (query gq[g], pool cand[row[g]]): the `most` passages of the pool that the present model ranks highest. They are members for certain (offset 0), and the
// passages drawn before now stand only for the rest of their band. neg, off: [G, B + most], the first B columns filled.
extern "C" void nr_rivals(void* m,void* h,void* qh,const i32* cand,int K,const i32* row,const i32* gq,i64 G,const u64* roff,const i32* rdoc,
    const int* edge,int nb,int B,int most,i32* neg,float* off,int P){
  auto& M=*(Model*)m;
  const Data D=((Coll*)h)->data();
  const QText X=((QSet*)qh)->x();
  #pragma omp parallel num_threads(P)
  {
    F f;
    f.t=&M.t;
    Work W;
    Query Q;
    vector<float> uv,qm;
    vector<Hit> r;
    vector<int> left(nb),drawn(nb),at;
    vector<char> top(K);
    auto band=[&](int j){
      int b=0;
      while(b<nb&&j>=edge[b]) b++;
      return b;
    };
    #pragma omp for schedule(dynamic,8)
    for(i64 g=0;g<G;g++){
      const int q=gq[g];
      const i32* c=cand+(u64)row[g]*K;
      i32* o=neg+g*(B+most);
      float* w=off+g*(B+most);
      prep(X,q,Q);
      qmap(M,D,Q,uv,qm);
      r.clear();
      std::fill(left.begin(),left.end(),0);
      std::fill(drawn.begin(),drawn.end(),0);
      std::fill(top.begin(),top.end(),0);
      for(int j=0;j<K&&c[j]>=0&&band(j)<nb;j++){
        bool judged=false;
        for(u64 k=roff[q];k<roff[q+1];k++) judged|=rdoc[k]==c[j];
        if(judged) continue;
        const View V=view(D,c[j]);
        extract(D,M.on,M.s,Q,V,f,W,false);
        float s=0;
        for(int i=0;i<f.n;i++) s+=M.w.p[f.id[i]].w*f.v[i];
        if(M.bil) for(int b=0;b<NB;b++) if(M.sm[b]>0) s+=dotq(&qm[b*D.dim],V.dv,D.dim);
        left[band(j)]++;
        r.push_back({s,(u32)j});
      }
      const int n=std::min<int>(most,r.size());
      std::partial_sort(r.begin(),r.begin()+n,r.end(),better);
      for(int i=0;i<n;i++){ top[r[i].second]=1; left[band(r[i].second)]--; }
      int e=0;
      at.clear();
      while(e<B&&o[e]>=0){
        int j=0;
        while(c[j]!=o[e]) j++;
        at.push_back(j);
        if(!top[j]) drawn[band(j)]++;
        e++;
      }
      for(int i=0;i<e;i++){
        const int j=at[i],b=band(j);
        w[i]=top[j]?0.f:std::log(float(left[b])/drawn[b]);
        if(top[j]) top[j]=2;
      }
      for(int i=0;i<n;i++) if(top[r[i].second]==1){ o[e]=c[r[i].second]; w[e++]=0; }
      for(;e<B+most;e++){ o[e]=-1; w[e]=0; }
    }
  }
}
// model file: header, scales, bilinear maps, then the weight table reduced to (fingerprint, half-precision weight)
static inline u16 half(float x){
  u32 b;
  memcpy(&b,&x,4);
  const u32 s=(b>>16)&0x8000;
  i32 e=((b>>23)&255)-112;
  u32 m=b&0x7FFFFF;
  if(e<=0){
    if(e<-10) return s;
    m|=0x800000;
    const int k=14-e;
    return s|u16((m+(1u<<(k-1)))>>k);
  }
  if(e>=31) return s|0x7BFF;
  const u32 r=(u32(e)<<10|m>>13)+((m>>12)&1);
  return s|u16(std::min<u32>(r,0x7BFF));
}
static inline float unhalf(u16 h){
  const float s=h&0x8000?-1.f:1.f;
  const int e=(h>>10)&31,m=h&1023;
  return e?s*std::ldexp(1.f+m/1024.f,e-15):s*std::ldexp(m/1024.f,-14);
}
extern "C" void nr_model_save(void* h,const char* path){
  auto& M=*(Model*)h;
  FILE* f=fopen(path,"wb");
  if(!f) die("write model");
  int b[4]={M.t.bb,(int)M.on,M.dim,M.bil};
  fwrite(b,4,4,f);
  fwrite(M.s,4,NG,f);
  fwrite(M.sm,4,NB,f);
  fwrite(M.M.data(),4,M.M.size(),f);
  const size_t n=8ull<<M.t.bb;
  vector<u16> o;
  for(size_t i=0;i<n;){
    o.clear();
    for(size_t k=0;k<(1<<20)&&i<n;k++,i++){ o.push_back(M.w[i].fp); o.push_back(half(M.w[i].w)); }
    if(fwrite(o.data(),2,o.size(),f)!=o.size()) die("short write");
  }
  if(fclose(f)) die("close model");
}
extern "C" void* nr_model_load(const char* path){
  auto* M=new Model;
  FILE* f=fopen(path,"rb");
  int b[4];
  if(!f||fread(b,4,4,f)!=4) die("read model");
  M->on=b[1];
  M->dim=b[2];
  M->bil=b[3];
  if(fread(M->s,4,NG,f)!=NG||fread(M->sm,4,NB,f)!=(size_t)NB) die("read model");
  M->M.resize(M->bil?(size_t)NB*M->dim*M->dim:0);
  if(fread(M->M.data(),4,M->M.size(),f)!=M->M.size()) die("read model");
  const size_t n=8ull<<b[0];
  M->w.alloc(n);
  M->t.c=M->w.p;
  M->t.bb=b[0];
  vector<u16> o(2<<20);
  for(size_t i=0;i<n;){
    const size_t k=std::min<size_t>(1<<20,n-i);
    if(fread(o.data(),2,2*k,f)!=2*k) die("read model");
    for(size_t j=0;j<k;j++){ M->w[i+j].fp=o[2*j]; M->w[i+j].w=unhalf(o[2*j+1]); }
    i+=k;
  }
  fclose(f);
  return M;
}
// A long document is read through windows of at most WLEN words that start at sentence beginnings; every window after the first carries the title.
static const int WMIN=160,WLEN=100,WSTEP=50,WMAX=40;
struct Win {
  u32 R[DM];
  u8 fl[DM];
  int8_t dv[1024];
};
static int windows(const Store& X,u32 d,std::pair<int,int>* w,int& title){
  const u64 o=X.O[d];
  const int n=X.O[d+1]-o;
  const u8* f=X.F+o;
  title=0;
  while(title<n&&title<24&&(f[title]&F_TITLE)) title++;
  int k=0,s=0;
  while(s<n&&k<WMAX){
    int e=std::min(n,s+WLEN);
    if(e<n) for(int j=e;j>s+WLEN/2;j--) if(f[j]&F_SENT){ e=j; break; }
    w[k++]={s,e};
    if(e>=n) break;
    int t=std::min(n,s+WSTEP);
    while(t<e&&!(f[t]&F_SENT)) t++;
    s=t;
  }
  return k;
}
// Column scores c[NC] of one document; its score is their product with the weights. A long document gets the mean of its best window (under the weights a) and of the whole.
static void score_doc(const Coll& C,const Model& M,const Data& D,const Query& Q,const Soft& Y,const float* qm,u32 d,float bm,const float* a,
    float avg0,int mode,float* c,F& f,Work& W){
  const Store& X=C.s;
  const int n=X.O[d+1]-X.O[d];
  if(n<=WMIN||mode==0){
    score_view(M,D,Q,Y,qm,view(D,d),c,f,W);
    c[NC-1]=bm;
    return;
  }
  std::pair<int,int> w[WMAX];
  int title;
  const int k=windows(X,d,w,title);
  static thread_local Win V;
  static thread_local vector<float> v;
  const u64 o=X.O[d];
  float best=-1e30f,x[NC];
  for(int i=0;i<k;i++){
    int m=0;
    if(w[i].first>=title) for(int j=0;j<title;j++){ V.R[m]=X.T[o+j]; V.fl[m++]=X.F[o+j]; }
    for(int j=w[i].first;j<w[i].second;j++){ V.R[m]=X.T[o+j]; V.fl[m++]=X.F[o+j]; }
    if(M.bil){
      v.assign(C.dim,0.f);
      for(int j=0;j<m;j++){
        const u32 x=V.R[j],t=X.S[x];
        if(!X.Z[x]&&C.er[t]>=0) axpy(v.data(),C.emb+(u64)C.er[t]*C.dim,C.idfb[t],C.dim);
      }
      unit(v.data(),C.dim);
      for(int j=0;j<C.dim;j++) V.dv[j]=(int8_t)std::max(-127.f,std::min(127.f,std::round(v[j]*254.f)));
    }
    score_view(M,D,Q,Y,qm,View{V.R,V.fl,m,m,avg0,V.dv},x,f,W);
    x[NC-1]=bm;
    const float t=dotf(a,x,NC);
    if(t>best){ best=t; std::copy_n(x,NC,c); }
  }
  if(mode==2){
    score_view(M,D,Q,Y,qm,view(D,d),x,f,W);
    x[NC-1]=bm;
    for(int g=0;g<NC;g++) c[g]=.5f*(c[g]+x[g]);
  }
}
// ---- second look. The best passages of the first ranking name further words of the subject; passages that contain them are fetched in addition,
// and below the first `keep` ranks the score also counts agreement with those words.
struct Look {
  int keep,tops,terms,extra;
  float agree,gamma;
  int soft;
  float tau;
  int most;
};
static void subject_words(const Coll& C,const QSet& q,const vector<Hit>& top,int m,int n,vector<Hit>& out){
  const Store& S=C.s;
  m=std::min<int>(m,top.size());
  std::unordered_map<u32,float> wt;
  vector<float> p(m);
  float z=0;
  for(int j=0;j<m;j++) z+=p[j]=std::exp(top[j].first-top[0].first);
  vector<u32> t;
  vector<Hit> x;
  for(int j=0;j<m;j++){
    const u64 a=S.O[top[j].second],b=std::min<u64>(S.O[top[j].second+1],a+DM);
    t.clear();
    for(u64 i=a;i<b;i++) if(!S.Z[S.T[i]]) t.push_back(S.S[S.T[i]]);
    std::sort(t.begin(),t.end());
    x.clear();
    float s=0;
    for(size_t i=0;i<t.size();){
      size_t e=i;
      while(e<t.size()&&t[e]==t[i]) e++;
      const float y=(e-i)*C.idfb[t[i]];
      x.push_back({y,t[i]});
      s+=y*y;
      i=e;
    }
    s=p[j]/z/std::sqrt(s+1e-9f);
    for(auto& y:x) wt[y.second]+=y.first*s;
  }
  for(u32 t:q.t) wt.erase(t);
  out.clear();
  for(auto& y:wt) out.push_back({y.second,y.first});
  std::sort(out.begin(),out.end(),better);
  if((int)out.size()>n) out.resize(n);
}
struct Words {
  u32 key[256];
  float w[256];
  u8 at[256];
  int n=0;
  Words(){ std::fill(key,key+256,UNK); }
  void add(u32 t,float x){
    if(n==64) return;
    u32 h=(t*2654435761u)>>24;
    while(key[h]!=UNK) h=(h+1)&255;
    key[h]=t;
    w[h]=x;
    at[h]=n++;
  }
  int find(u32 t) const {
    u32 h=(t*2654435761u)>>24;
    while(key[h]!=UNK){ if(key[h]==t) return h; h=(h+1)&255; }
    return -1;
  }
};
static float agreement(const Store& S,const Words& W,u32 d){
  const u64 a=S.O[d],b=S.O[d+1];
  u64 seen=0;
  float s=0;
  for(u64 i=a;i<b;i++){
    const int h=W.find(S.S[S.T[i]]);
    if(h>=0&&!(seen>>W.at[h]&1)){ seen|=1ull<<W.at[h]; s+=W.w[h]; }
  }
  return s/std::sqrt(20.f+float(b-a));
}
static float bm25_of(const Store& S,const vector<TW>& w,u32 d){
  float s=0;
  for(auto& t:w){
    const u32* a=S.D+S.PO[t.t];
    const u32* e=S.D+S.PO[t.t+1];
    const u32* p=std::lower_bound(a,e,d);
    if(p<e&&*p==d){ const float f=S.C[p-S.D]; s+=t.w*1.6f*f/(f+S.norm[d]); }
  }
  return s;
}
// the k best documents for weighted terms, all blocks of the collection in parallel
static void retrieve(const Store& S,const vector<TW>& w,size_t k,vector<Hit>& all,int P){
  const u64 nb=(S.N+BLK-1)/BLK;
  all.clear();
  #pragma omp parallel num_threads(P)
  {
    static thread_local vector<float> acc;
    TopK mine(k);
    #pragma omp for schedule(dynamic,1)
    for(u64 b=0;b<nb;b++) scan(S,w,b,b+1,mine,acc);
    mine.shrink();
    #pragma omp critical
    all.insert(all.end(),mine.h.begin(),mine.h.end());
  }
  if(all.size()>k){
    std::nth_element(all.begin(),all.begin()+k-1,all.end(),better);
    all.resize(k);
  }
  std::sort(all.begin(),all.end(),better);
}
// Soft retrieval over the whole collection, for passages that share few or no words with the query: for every query word the postings of the word itself and of its strongest
// translations are pooled first (a soft or), then the logarithm is taken, then the query words are summed. At most `most` translations for all words together.
static void soft_retrieve(const Coll& C,const Query& Q,float tau,int most,size_t k,vector<Hit>& all,int P){
  const Store& S=C.s;
  struct Src { u32 w; float t; };
  vector<vector<Src>> R;
  vector<float> inv;
  int words=0;
  for(int i=0;i<Q.m;i++) words+=!Q.st[i]&&!Q.dup[i];
  const size_t lim=std::max(4,std::min(64,most/std::max(1,words)));
  for(int i=0;i<Q.m;i++){
    if(Q.st[i]||Q.dup[i]) continue;
    vector<Src> r;
    float own=SELF;
    auto it=C.tr.row.find(Q.ht[i]);
    if(it!=C.tr.row.end()) for(u64 e=C.tr.off[it->second];e<C.tr.off[it->second+1];e++){
      if(C.tr.w[e]==Q.t[i]) own+=(1-SELF)*C.tr.t[e];
      else if(C.tr.t[e]>=tau) r.push_back({C.tr.w[e],(1-SELF)*C.tr.t[e]});
    }
    if(r.size()>lim){
      auto worth=[&](const Src& x){ return x.t*std::sqrt((float)S.df(x.w)); };
      std::nth_element(r.begin(),r.begin()+lim,r.end(),[&](const Src& a,const Src& b){ const float x=worth(a),y=worth(b); return x!=y?x>y:a.w<b.w; });
      r.resize(lim);
    }
    if(Q.t[i]!=UNK) r.push_back({Q.t[i],own});
    if(r.empty()) continue;
    R.push_back(r);
    inv.push_back(30*std::exp(Q.idf[i]));
  }
  const u64 nb=(S.N+BLK-1)/BLK;
  all.clear();
  if(R.empty()) return;
  #pragma omp parallel num_threads(P)
  {
    static thread_local vector<float> acc,tot;
    acc.resize(BLK);
    tot.resize(BLK);
    TopK mine(k);
    #pragma omp for schedule(dynamic,1)
    for(u64 b=0;b<nb;b++){
      const u64 lo=b*BLK,hi=std::min<u64>(S.N,lo+BLK);
      const u32 n=hi-lo;
      std::fill(tot.begin(),tot.end(),0.f);
      for(size_t a=0;a<R.size();a++){
        std::fill(acc.begin(),acc.end(),0.f);
        for(auto& x:R[a]){
          const u32* e=S.D+S.PO[x.w+1];
          const u32* p=std::lower_bound(S.D+S.PO[x.w],e,(u32)lo);
          for(;p<e&&*p<hi;p++) acc[*p-lo]+=x.t*S.C[p-S.D];
        }
        const float c=inv[a];
        const u64* o=S.O+lo;
        for(u32 j=0;j<n;j++) if(acc[j]>0) tot[j]+=std::log1p(c*acc[j]/std::max(10.f,.55f*float(o[j+1]-o[j])));
      }
      for(u32 j=0;j<n;j++) if(tot[j]>0&&tot[j]>=mine.cut) mine.add(tot[j],lo+j);
    }
    mine.shrink();
    #pragma omp critical
    all.insert(all.end(),mine.h.begin(),mine.h.end());
  }
  if(all.size()>k){
    std::nth_element(all.begin(),all.begin()+k-1,all.end(),better);
    all.resize(k);
  }
  std::sort(all.begin(),all.end(),better);
}
// online search: BM25 candidates over all documents -> scoring model on the best `depth` of them -> second look.
// `work` bounds the number of feature evaluations per query: long queries on long documents are re-scored less deep.
extern "C" int nr_search(void* ch,void* mh,const float* second,const u32* open,int no,int depth,double work,float avg0,int mode,const float* lk,
    const char* text,int n,int k,u32* ids,float* score,int P){
  auto& C=*(Coll*)ch;
  auto& M=*(Model*)mh;
  const Store& S=C.s;
  const Data D=C.data();
  const Look L{(int)lk[0],(int)lk[1],(int)lk[2],(int)lk[3],lk[4],lk[5],(int)lk[6],lk[7],(int)lk[8]};
  QSet q;
  encode(C,string_view(text,n),q);
  vector<TW> w;
  bmquery(C,q,0,w);
  if(k<=0||!S.N) return 0;
  const QText X=q.x();
  Query Q;
  prep(X,0,Q);
  vector<float> uv,qm;
  qmap(M,D,Q,uv,qm);
  static Soft Y;
  Y.load(C.tr,D,S.V,Q);
  const int np=no+NPROP;
  vector<float> z(np);
  properties(X,0,open,no,z.data());
  float a[NC];
  for(int c=0;c<NC;c++){
    const float* w2=second+c*(1+np);
    a[c]=w2[0];
    for(int i=0;i<np;i++) a[c]+=w2[1+i]*z[i];
  }
  double spent=0;
  const double g=Q.g.size()+8;
  auto price=[&](u32 d){
    const double l=S.O[d+1]-S.O[d];
    return g*3*(l<=WMIN||!mode?std::min<double>(DM,l):2.2*l);
  };
  auto rate=[&](vector<Hit>& h){  // replaces the retrieval score of every hit by the score of the model
    #pragma omp parallel num_threads(P)
    {
      static thread_local F f;
      static thread_local Work W;
      #pragma omp for schedule(dynamic,8)
      for(size_t i=0;i<h.size();i++){
        float c[NC];
        score_doc(C,M,D,Q,Y,qm.data(),h[i].second,bm25_of(S,w,h[i].second),a,avg0,mode,c,f,W);
        h[i].first=dotf(a,c,NC);
      }
    }
  };
  vector<Hit> all,rest;
  retrieve(S,w,std::max(depth,k),all,P);
  size_t deep=0;
  while(deep<all.size()&&(int)deep<depth&&spent<work) spent+=price(all[deep++].second);
  rest.assign(all.begin()+deep,all.end());
  all.resize(deep);
  // adds passages found by another query over the whole collection (`h`, best first) that are not candidates yet
  auto fetch=[&](int most,auto&& run,vector<Hit>& into){
    vector<u32> have;
    for(auto& x:all) have.push_back(x.second);
    for(auto& x:rest) have.push_back(x.second);
    std::sort(have.begin(),have.end());
    vector<Hit> h;
    run(have.size()+most,h);
    int got=0;
    for(auto& x:h){
      if(got>=most||spent>=work) break;
      if(std::binary_search(have.begin(),have.end(),x.second)) continue;
      into.push_back({bm25_of(S,w,x.second),x.second});
      spent+=price(x.second);
      got++;
    }
  };
  if(L.soft>0&&spent<work) fetch(L.soft,[&](size_t n,vector<Hit>& h){ soft_retrieve(C,Q,L.tau,L.most,n,h,P); },all);
  rate(all);
  std::sort(all.begin(),all.end(),better);
  Words E;
  if(L.terms>0){
    vector<Hit> e;
    subject_words(C,q,all,L.tops,std::min(64,L.terms),e);
    if(L.extra>0&&!e.empty()&&spent<work){
      float so=0,se=0;
      for(auto& t:w) so+=t.w;
      for(auto& x:e) se+=x.first;
      vector<TW> w2;
      for(auto& t:w) w2.push_back({t.t,(1-L.gamma)*t.w/so});
      for(auto& x:e) w2.push_back({x.second,L.gamma*x.first/se});
      vector<Hit> more;
      fetch(L.extra,[&](size_t n,vector<Hit>& h){ retrieve(S,w2,n,h,P); },more);
      rate(more);
      all.insert(all.end(),more.begin(),more.end());
      std::sort(all.begin(),all.end(),better);
      subject_words(C,q,all,L.tops,std::min(64,L.terms),e);
    }
    for(auto& x:e) E.add(x.second,x.first);
  }
  const size_t keep=std::min<size_t>(L.keep,all.size());
  if(E.n&&L.agree>0){
    #pragma omp parallel for num_threads(P) schedule(static)
    for(size_t i=keep;i<all.size();i++) all[i].first+=L.agree*agreement(S,E,all[i].second);
    std::sort(all.begin()+keep,all.end(),better);
  }
  all.insert(all.end(),rest.begin(),rest.end());  // candidates beyond the re-scored depth keep their BM25 order behind all others
  const int m=std::min<size_t>(k,all.size());
  for(int i=0;i<m;i++){ ids[i]=all[i].second; if(score) score[i]=all[i].first; }
  return m;
}
