// Feature map phi(query, passage). Everything that is hashed is a hash of the STRING of a word, never a corpus-local id,
// so weights learned on one collection keep their meaning on another one.
#pragma once
#include <omp.h>
#include "text.hpp"
enum { G_CROSS,G_MATCH,G_CTX,G_PAIR,G_BASE,G_CROSSBI,G_QCTX,G_WIN,G_SENT,G_SOFT,G_XSENT,NG };
static const int QM=48, DM=512;
static const u32 NONE=~1u, UNK=~0u;
static const u64 MIX=0xd6e8feb86659fd93ull;
struct Data {  // one collection plus its query set (training) or plus nothing (search)
  const u32* tok;
  const u8* flag;
  const u64* off;
  u64 N;
  float avg;  // passages as local surface ids
  const u32* stem;
  const u32* hs;
  const u8* stop;  // by surface id: local stem id, string hash (numbers -> shapes), function word
  const u32* ht;
  const float* idf;
  const i32* er;
  const float* emb;
  int dim;
  const int8_t* dv;  // by stem id: string hash, idf, row in emb; by passage: vector
};
struct QText {
  const u32 *s,*t,*hs,*ht,*qf;
  const u8* stop;
  const float *idf,*ev;
  const i32* er;
  const u64* off;
};  // tokenised queries: ids are UNK for words missing from the collection
static inline u64 H(u64 a,u64 b){ return mix64(a*0x9E3779B97F4A7C15ull+b+0x1234567); }
static inline u64 H3(u64 a,u64 b,u64 c){ return mix64(H(a,b)*0x9E3779B97F4A7C15ull+c); }
// Weight table: 8 cells per cache line, each cell carries a 16-bit fingerprint, so a feature that was never admitted reads 0 instead of a stranger's weight.
struct Cell {
  float w;
  u16 fp;
  u16 sg;
};  // sg: safety factor in 1/1024 for weights that many blocks touch at once (0 = one)
struct Table {
  Cell* c=nullptr;
  int bb=0;  // 2^bb buckets
  static inline u16 print(u64 h){ const u16 f=u16((h*0x9E3779B97F4A7C15ull)>>48); return f?f:1; }
  inline u64 bucket(u64 h) const { return (h>>(64-bb))<<3; }
  inline i64 find(u64 h) const {
    const Cell* x=c+bucket(h);
    const u16 f=print(h);
    for(int i=0;i<8;i++) if(x[i].fp==f) return x+i-c;
    return -1;
  }
};
// Every template of features reports its own column to the second level. Columns 0-3, 4-7, 8-11: crosses of the query pieces (word, two words, opening word, opening three words) with the words, the word
// pairs and the best sentence of the passage; 12: words of the best sentence by question pattern; then the numbered templates below. COLG: feature group of a column.
static const int TEMPLATES[]={1,2,3,4,5,6,7,8, 20,21,22,23,24,25,26,27,28,29,30,31, 40,41,42,43,44,45,46, 50,51, 60,61,62,63,64,65, 70,71, 80,81,82,
    83,84,85,86, 90,91,92,93,94}, NTP=sizeof(TEMPLATES)/sizeof(int), NCOL=13+NTP;
struct Columns {
  u8 at[100]={0};
  int group[NCOL];
  Columns(){
    for(int i=0;i<13;i++) group[i]=i<4?G_CROSS:i<8?G_CROSSBI:i<12?G_XSENT:G_SENT;
    for(int i=0;i<NTP;i++){
      const int t=TEMPLATES[i];
      at[t]=13+i;
      group[13+i]=t<9?G_MATCH:t<32?G_CTX:t<47?G_PAIR:t<52?G_BASE:t<66?G_QCTX:t<72?G_WIN:t<87?G_SOFT:G_SENT;
    }
  }
};
static const Columns COLS;
struct F {
  vector<u64> h;
  vector<u32> id;
  vector<float> v;
  vector<u8> tag;
  int n=0;
  u8 cur=0;
  const Table* t=nullptr;
  void need(size_t k){
    if(n+k>h.size()){
      size_t m=std::max<size_t>(1<<14,2*(n+k));
      h.resize(m);
      id.resize(m);
      v.resize(m);
      tag.resize(m);
    }
  }
  inline F& at(int t){ cur=COLS.at[t]; return *this; }
  inline void add(u64 x,float y){
    if(t) __builtin_prefetch(t->c+t->bucket(x));
    h[n]=x;
    v[n]=y;
    tag[n]=cur;
    n++;
  }
};
struct Query {
  int m;
  u32 s[QM],t[QM],hs[QM],ht[QM];
  i32 er[QM];
  bool st[QM],dup[QM],firstc[QM];
  float idf[QM],ev[QM];
  int bin[QM];
  vector<u64> g,ty;
  vector<u8> gt;
  int ncont,last;
  float tot;
};
static void prep(const QText& X,i64 qi,Query& Q){
  const u64 a=X.off[qi];
  const int len=X.off[qi+1]-a,m=std::min(QM,len);
  Q.m=m;
  Q.ncont=0;
  Q.last=-1;
  Q.tot=0;
  bool seen=false;
  int at[QM];
  // a very long query is represented by its most informative distinct words, kept in their original order
  if(len<=QM) for(int i=0;i<m;i++) at[i]=i;
  else {
    vector<std::pair<float,int>> r;
    for(int i=0;i<len;i++){
      bool dup=false;
      for(int j=0;j<i&&!dup;j++) dup=X.ht[a+j]==X.ht[a+i];
      r.push_back({X.stop[a+i]?0.f:dup?.01f:X.idf[a+i],i});
    }
    std::sort(r.begin(),r.end(),[](auto& x,auto& y){ return x.first!=y.first?x.first>y.first:x.second<y.second; });
    for(int i=0;i<m;i++) at[i]=r[i].second;
    std::sort(at,at+m);
  }
  for(int i=0;i<m;i++){
    const u64 k=a+at[i];
    Q.s[i]=X.s[k];
    Q.t[i]=X.t[k];
    Q.hs[i]=X.hs[k];
    Q.ht[i]=X.ht[k];
    Q.er[i]=X.er[k];
    Q.st[i]=X.stop[k];
    Q.idf[i]=X.idf[k];
    Q.ev[i]=X.ev[k];
    Q.bin[i]=Q.st[i]?15:std::min(14,(int)Q.idf[i]);
    Q.dup[i]=false;
    for(int j=0;j<i;j++) if(Q.ht[j]==Q.ht[i]) Q.dup[i]=true;
    Q.firstc[i]=!Q.st[i]&&!seen;
    if(!Q.st[i]){
      seen=true;
      Q.ncont++;
      Q.last=i;
      Q.tot+=Q.idf[i];
    }
  }
  auto& g=Q.g;
  g.clear();
  for(int i=0;i<m;i++) g.push_back(H(101,Q.ht[i]));
  for(int i=0;i+1<m;i++) g.push_back(H3(102,Q.hs[i],Q.hs[i+1]));
  if(m) g.push_back(H(103,Q.hs[0]));
  if(m>2) g.push_back(H3(104,H(Q.hs[0],Q.hs[1]),Q.hs[2]));
  std::sort(g.begin(),g.end());
  g.erase(std::unique(g.begin(),g.end()),g.end());
  auto& gt=Q.gt;
  gt.assign(g.size(),0);
  auto kind=[&](u64 h,int t){ gt[std::lower_bound(g.begin(),g.end(),h)-g.begin()]=t; };
  for(int i=0;i+1<m;i++) kind(H3(102,Q.hs[i],Q.hs[i+1]),1);
  if(m) kind(H(103,Q.hs[0]),2);
  if(m>2) kind(H3(104,H(Q.hs[0],Q.hs[1]),Q.hs[2]),3);
  // question patterns: a function word and the next word if that one is common in training queries, else the opening word if common, else one pattern for all other openings; closing word, and very common request words (cost, definition, average ...) counted on training queries
  auto& y=Q.ty;
  y.clear();
  auto known=[&](int i){ return i<m&&(Q.st[i]||X.qf[a+at[i]]>=700); };
  if(m) y.push_back(Q.st[0]&&known(1)?H3(105,Q.hs[0],Q.hs[1]):H(106,known(0)?Q.hs[0]:NONE));
  if(m>1&&!Q.st[m-1]&&X.qf[a+at[m-1]]>=700) y.push_back(H(107,Q.hs[m-1]));
  int k=0;
  for(int i=1;i<m&&k<2;i++) if(!Q.st[i]&&X.qf[a+at[i]]>=3400){ y.push_back(H(108,Q.hs[i])); k++; }
}
static inline int lbin(int x){
  return x<4?x:x<6?4:x<9?5:x<13?6:x<20?7:x<30?8:x<45?9:x<70?10:x<110?11:x<200?12:13;
}
static inline float dotf(const float* a,const float* b,int n){
  float s=0;
  for(int i=0;i<n;i++) s+=a[i]*b[i];
  return s;
}
static inline float dotq(const float* a,const int8_t* b,int n){
  float s=0;
  for(int i=0;i<n;i++) s+=a[i]*b[i];
  return s*(1/254.f);
}
struct Work {
  vector<u64> u,b,e;
  vector<int> occ[QM];
  vector<std::pair<int,int>> ev;
  vector<std::pair<u32,float>> z;
  vector<int> sb;
  vector<float> tw;
};
static void uniq(vector<u64>& x){
  std::sort(x.begin(),x.end());
  x.erase(std::unique(x.begin(),x.end()),x.end());
}
// returns the BM25 score of the pair; features go to f. on = bit set of enabled groups, s = prior scale per group.
// A passage as the feature map sees it. Long documents are shown one window at a time.
struct View {
  const u32* R;
  const u8* fl;
  int n,full;
  float avg;
  const int8_t* dv;
};
static inline View view(const Data& D,u32 d){
  const u64 o=D.off[d];
  const int full=D.off[d+1]-o;
  return {D.tok+o,D.flag+o,std::min(DM,full),full,D.avg,D.dv?D.dv+(u64)d*D.dim:nullptr};
}
static float extract(const Data& D,u32 on,const float* s,const Query& Q,const View& X,F& f,Work& W,bool merge){
  f.n=0;
  const int full=X.full,n=X.n;
  const u32* R=X.R;
  const u8* fl=X.fl;
  u32 S[DM],T[DM];
  bool Z[DM];
  for(int i=0;i<n;i++){
    const u32 v=R[i];
    T[i]=D.stem[v];
    S[i]=D.hs[v];
    Z[i]=D.stop[v];
  }
#define ON(g) (on>>(g)&1)
  const float K=.6f*(.4f+.6f*full/X.avg);
  float bm=0;
  const int ng=Q.g.size(),nt=Q.ty.size();
  f.need(size_t(ng+nt+4)*(4*n+8)+size_t(Q.m)*(64+2*n+3*(20+8*nt)+3*17*(1+nt))+1024);
  auto& u=W.u;
  auto& b=W.b;
  if(ON(G_CROSS)||ON(G_CROSSBI)){
    u.clear();
    b.clear();
    for(int i=0;i<n;i++){
      u.push_back(H(201,S[i]));
      if(i+1<n&&!(fl[i+1]&F_SENT)) b.push_back(H3(202,S[i],S[i+1]));
    }
    uniq(u);
    uniq(b);
    if(n){ u.push_back(H(203,S[0])); if(n>1) u.push_back(H3(204,S[0],S[1])); }
    const float nu=1/std::sqrt(std::max<float>(16,u.size())),nb=1/std::sqrt(std::max<float>(16,b.size()));
    if(ON(G_CROSS)) for(int k=0;k<ng;k++){ f.cur=Q.gt[k]; for(u64 x:u) f.add((Q.g[k]^x)*MIX,s[G_CROSS]*nu); }
    if(ON(G_CROSSBI)) for(int k=0;k<ng;k++){
      f.cur=4+Q.gt[k];
      for(u64 x:b) f.add((Q.g[k]^x)*MIX,s[G_CROSSBI]*nb);
    }
  }
  float cov=0;
  int miss=0;
  for(int i=0;i<Q.m;i++){
    auto& o=W.occ[i];
    o.clear();
    const u32 t=Q.t[i];
    if(t!=UNK) for(int j=0;j<n;j++) if(T[j]==t) o.push_back(j);
  }
  for(int i=0;i<Q.m;i++){
    auto& o=W.occ[i];
    const bool hit=!o.empty();
    if(hit) bm+=Q.ev[i]*o.size()*1.6f/(o.size()+K);
    const int bi=Q.bin[i];
    if(!Q.st[i]){ if(hit) cov+=Q.idf[i]; else miss++; }
    if(Q.dup[i]) continue;
    if(ON(G_MATCH)){
      const float x=s[G_MATCH];
      f.at(1).add(H3(1,hit,Q.ht[i]),x*.5f);
      f.at(2).add(H3(2,hit,bi),x);
      f.at(3).add(H3(3,hit*4+(i==Q.last)*2+Q.firstc[i],H(bi/3,std::min(5,Q.ncont))),x);
      if(hit){
        bool ex=false;
        for(int j:o) if(R[j]==Q.s[i]) ex=true;
        f.at(4).add(H3(4,std::min<int>(6,o.size()),bi),x);
        f.at(5).add(H3(5,lbin(o[0]),bi/2),x);
        f.at(6).add(H3(6,ex,bi),x);
        f.at(7).add(H3(7,std::min(9,int(10*std::sqrt(float(o.size())/n))),bi/2),x);
        f.at(8).add(H3(8,H(lbin(o[0]),std::min<int>(3,o.size())),H(Q.ty[0],bi/5)),x*.5f);
      }
    }
    if(ON(G_QCTX)){
      const float y=s[G_QCTX]*.6f;
      const u32 l=i?Q.hs[i-1]:NONE,r=i+1<Q.m?Q.hs[i+1]:NONE;
      f.at(60).add(H3(60,H(hit,Q.ht[i]),l),y);
      f.at(61).add(H3(61,H(hit,Q.ht[i]),r),y);
      for(u64 t:Q.ty){
        f.at(62).add(H3(62,H(hit,Q.ht[i]),t),y);
        f.at(63).add(H3(63,H(hit,bi),t),y);
      }
      f.at(64).add(H3(64,H(hit,bi/2),H(l,1)),y);
      f.at(65).add(H3(65,H(hit,bi/2),H(r,2)),y);
    }
    if(!hit||Q.st[i]) continue;
    const int lim=std::min<int>(3,o.size());
    const float nl=1/std::sqrt((float)lim);
    if(ON(G_CTX)){
      const float x=s[G_CTX]*nl;
      for(int k=0;k<lim;k++){
        int j=o[k];
        u32 r=j+1<n?S[j+1]:NONE,r2=j+2<n?S[j+2]:NONE,l=j?S[j-1]:NONE,l2=j>1?S[j-2]:NONE;
        int fr=j+1<n?(fl[j+1]&(F_SENT|F_PAREN|F_PUNCT)):F_SENT,fj=fl[j]&(F_SENT|F_PAREN|F_PUNCT|F_CAP|F_UPPER),z=(k==0);
        f.at(20).add(H3(20,r,z),x);
        f.at(21).add(H3(21,l,z),x);
        f.at(22).add(H3(22,H(r,r2),z),x);
        f.at(23).add(H3(23,H(l2,l),z),x);
        f.at(24).add(H3(24,H(fj,fr),bi/3),x);
        for(u64 t:Q.ty){
          f.at(25).add(H3(25,t,r),x);
          f.at(26).add(H3(26,t,l),x);
          f.at(27).add(H3(27,t,H(r,r2)),x);
          f.at(28).add(H3(28,t,H(fj,fr)),x);
        }
        f.at(29).add(H3(29,Q.ht[i],r),x*.7f);
        f.at(30).add(H3(30,Q.ht[i],l),x*.7f);
        f.at(31).add(H3(31,H(l,r),0),x);
      }
    }
    if(ON(G_WIN)){
      const float x=s[G_WIN]*nl*.4f;
      for(int k=0;k<lim;k++){
        int j=o[k];
        for(int e=-7;e<=9;e++){
          if(e>=-1&&e<=1) continue;
          int p=j+e;
          if(p<0||p>=n) continue;
          int eb=e<-3?0:e<0?1:e<4?2:3;
          f.at(70).add(H3(70,S[p],eb),x);
          for(u64 t:Q.ty) f.at(71).add(H3(71,H(S[p],eb),t),x);
        }
      }
    }
  }
  // soft match: the closest other word of the passage in the co-occurrence space
  if(ON(G_SOFT)){
    float sc=0;
    for(int i=0;i<Q.m;i++){
      if(Q.st[i]||Q.dup[i]) continue;
      const bool hit=!W.occ[i].empty();
      if(Q.er[i]<0){ f.at(80).add(H3(80,hit,Q.bin[i]),s[G_SOFT]); continue; }
      const float* q=D.emb+(u64)Q.er[i]*D.dim;
      float best=-1;
      int at=-1;
      for(int j=0;j<n;j++){
        if(Z[j]||T[j]==Q.t[i]) continue;
        const i32 e=D.er[T[j]];
        if(e<0) continue;
        const float y=dotf(q,D.emb+(u64)e*D.dim,D.dim);
        if(y>best){ best=y; at=j; }
      }
      const int cb=at<0?-1:std::max(0,int(best*20));
      f.at(81).add(H3(81,hit,H(cb,Q.bin[i]/3)),s[G_SOFT]);
      f.at(82).add(H3(82,hit,cb),s[G_SOFT]);
      if(at>=0&&best>.3f){
        f.at(83).add(H3(83,hit,H(Q.ht[i],D.ht[T[at]])),s[G_SOFT]);
        f.at(84).add(H3(84,hit,H(cb/2,lbin(at))),s[G_SOFT]*.5f);
      }
      sc+=Q.idf[i]*(hit?1:std::max(0.f,best));
    }
    f.at(85).add(H3(85,Q.tot>0?int(20*sc/Q.tot):21,std::min(6,Q.ncont)),s[G_SOFT]);
    f.at(86).add(H(86,0),s[G_SOFT]*2*(Q.tot>0?sc/Q.tot:0));
  }
  if(ON(G_PAIR)){
    const float x=s[G_PAIR];
    for(int i=0;i+1<Q.m;i++){
      if(Q.st[i]&&Q.st[i+1]) continue;
      auto &a=W.occ[i],&c=W.occ[i+1];
      int st;
      if(!a.empty()&&!c.empty()){
        int best=999;
        for(int p:a) for(int q:c){ int g=q-p; best=std::min(best,g>0?g-1:-g+1); }
        st=best==0?1:best<=2?2:best<=6?3:best<=15?4:5;
      } else st=a.empty()?(c.empty()?6:7):8;
      f.at(40).add(H3(40,st,H(Q.bin[i]/2,Q.bin[i+1]/2)),x);
      f.at(41).add(H3(41,st,H(Q.hs[i],Q.hs[i+1])),x*.5f);
    }
    int p=-1;
    for(int i=0;i<Q.m;i++) if(!Q.st[i]){
      if(p>=0&&i>p+1&&!W.occ[i].empty()&&!W.occ[p].empty()){
        int best=999;
        for(int a:W.occ[p]) for(int c:W.occ[i]) best=std::min(best,std::abs(c-a));
        f.at(42).add(H3(42,lbin(best),H(Q.bin[p]/3,Q.bin[i]/3)),x);
      }
      p=i;
    }
    f.at(43).add(H3(43,std::min(4,miss),std::min(6,Q.ncont)),x);
    f.at(44).add(H3(44,Q.tot>0?int(10*cov/Q.tot):11,std::min(6,Q.ncont)),x);
    int need=0,have=0,cnt[QM]={0};
    auto& ev=W.ev;
    ev.clear();
    for(int i=0;i<Q.m;i++) if(!Q.st[i]&&!Q.dup[i]&&!W.occ[i].empty()){
      for(int p:W.occ[i]) ev.push_back({p,need});
      need++;
    }
    if(need>1){
      std::sort(ev.begin(),ev.end());
      size_t l=0;
      int best=999;
      for(size_t r=0;r<ev.size();r++){
        if(!cnt[ev[r].second]++) have++;
        while(have==need){
          best=std::min(best,ev[r].first-ev[l].first+1);
          if(!--cnt[ev[l].second]) have--;
          l++;
        }
      }
      f.at(45).add(H3(45,lbin(best-need),H(need,miss>0)),x);
      f.at(46).add(H3(46,lbin(ev[0].first),need),x);
    }
  }
  if(ON(G_SENT)||ON(G_XSENT)){
    auto& B=W.sb;
    B.clear();
    for(int i=0;i<n;i++) if(i==0||(fl[i]&F_SENT)) B.push_back(i);
    B.push_back(n);
    float bs=-1;
    int bi=0;
    for(size_t k=0;k+1<B.size();k++){
      float x=0;
      for(int i=0;i<Q.m;i++) if(!Q.st[i]&&!Q.dup[i]) for(int p:W.occ[i]) if(p>=B[k]&&p<B[k+1]){ x+=Q.idf[i]; break; }
      if(x>bs+1e-4f){ bs=x; bi=k; }
    }
    if(n){
      const int a=B[bi],e=B[bi+1];
      const float r=Q.tot>0?bs/Q.tot:0,x=s[G_SENT];
      auto& w=W.e;
      w.clear();
      for(int i=a;i<e;i++){
        w.push_back(H(210,S[i]));
        if(i+1<e) w.push_back(H3(211,S[i],S[i+1]));
      }
      uniq(w);
      if(ON(G_SENT)){
        f.at(90).add(H3(90,int(10*r),std::min(6,Q.ncont)),x);
        f.at(91).add(H3(91,std::min(5,bi),int(5*r)),x);
        f.at(92).add(H3(92,lbin(e-a),int(5*r)),x);
        f.at(93).add(H3(93,int(10*(Q.tot>0?(cov-bs)/Q.tot:0)),int(5*r)),x);
        const float y=x*.5f*3/std::sqrt(std::max(9.f,float(e-a)));
        f.cur=12;
        for(u64 v:w) for(u64 t:Q.ty) f.add((v^t)*MIX,y);
        f.at(94).add(H3(94,Q.ty[0],std::min(5,bi)),x*.5f);
      }
      if(ON(G_XSENT)){
        const float y=s[G_XSENT]/std::sqrt(std::max(9.f,float(e-a)));
        w.clear();
        for(int i=a;i<e;i++) w.push_back(H(212,S[i]));
        uniq(w);
        for(int k=0;k<ng;k++){ f.cur=8+Q.gt[k]; for(u64 v:w) f.add((v^Q.g[k])*MIX,y); }
      }
    }
  }
  if(ON(G_BASE)){
    f.at(50).add(H(50,0),s[G_BASE]*bm/10);
    f.at(51).add(H(51,std::min(40,int(.75f*bm))),s[G_MATCH]*.5f);
  }
  if(f.t){
    int k=0;
    for(int i=0;i<f.n;i++){
      const i64 x=f.t->find(f.h[i]);
      if(x<0) continue;
      f.id[k]=u32(x);
      f.v[k]=f.v[i];
      f.tag[k]=f.tag[i];
      k++;
    }
    f.n=k;
  }
  // equal ids inside one instance must be summed, otherwise |phi|^2 is wrong and the closed-form step overshoots
  if(merge){
    auto& z=W.z;
    z.clear();
    for(int i=0;i<f.n;i++) z.push_back({f.id[i],f.v[i]});
    std::sort(z.begin(),z.end(),[](auto& a,auto& b){ return a.first<b.first; });
    f.n=0;
    for(size_t i=0;i<z.size();){
      float x=0;
      size_t j=i;
      while(j<z.size()&&z[j].first==z[i].first) x+=z[j++].second;
      f.id[f.n]=z[i].first;
      f.v[f.n++]=x;
      i=j;
    }
  }
  return bm;
}
