// One collection on disk: integer token streams with layout flags, vocabulary with string hashes, stem classes, positional-free postings with tf.
#pragma once
#include <omp.h>
#include <unordered_map>
#include <unordered_set>
#include "phi.hpp"
static u32 raw_hash(string_view w){
  u32 h=u32(hash_str(w)>>32);
  if(h>=0xF0000000u) h&=0x7FFFFFFFu;
  return h;
}
// numbers share a few shape classes inside features: 1, 2, 3 digits, a plausible year, longer, with a decimal point
static u32 shape_hash(string_view w){
  bool d=!w.empty(),dot=false;
  for(char c:w){
    if(c=='.'){ dot=true; continue; }
    if(c<'0'||c>'9'){ d=false; break; }
  }
  if(!d) return raw_hash(w);
  const size_t n=w.size();
  return 0xF0000000u+(dot?6:n==1?1:n==2?2:n==3?3:n==4&&(w[0]=='1'||(w[0]=='2'&&w[1]=='0'))?4:5);
}
struct Part {
  vector<string> words;
  vector<u32> df,tok;
  vector<u8> flag;
  vector<u32> len;
  string ids;
  vector<u32> idlen;
};
static i64 ingest(const char* corpus,const string& dir,int P){
  init_text();
  Map f;
  f.open(corpus);
  vector<Part> part(P);
  vector<size_t> cut(P+1,f.n);
  cut[0]=0;
  for(int i=1;i<P;i++){
    size_t x=std::max(cut[i-1],f.n/P*i);
    while(x<f.n&&x>0&&f.p[x-1]!='\n') x++;
    cut[i]=x;
  }
  #pragma omp parallel for num_threads(P) schedule(static,1)
  for(int i=0;i<P;i++){
    Part& a=part[i];
    std::unordered_map<string,u32> voc;
    voc.reserve(1<<20);
    vector<u32> seen;
    string id,title,text;
    Tokenizer tk;
    const char* p=f.p+cut[i];
    const char* e=f.p+cut[i+1];
    while(p<e){
      const char* q=(const char*)memchr(p,'\n',e-p);
      if(!q) q=e;
      if(q>p+1){
        json_record(p,q,id,title,text);
        const u32 d=a.len.size()+1;
        const size_t before=a.tok.size();
        auto add=[&](const string& t,u8 fl){
          auto r=voc.emplace(t,(u32)voc.size());
          const u32 v=r.first->second;
          if(r.second){
            a.words.push_back(t);
            a.df.push_back(0);
            seen.push_back(0);
          }
          if(seen[v]!=d){ seen[v]=d; a.df[v]++; }
          a.tok.push_back(v);
          a.flag.push_back(fl);
        };
        if(!title.empty()) tk.run(title,F_TITLE,add);
        tk.run(text,0,add);
        a.len.push_back(a.tok.size()-before);
        a.ids+=id;
        a.idlen.push_back(id.size());
      }
      p=q+1;
    }
  }
  std::unordered_map<string_view,u32> voc;
  vector<string_view> words;
  vector<u64> df;
  vector<vector<u32>> remap(P);
  for(int i=0;i<P;i++){
    remap[i].resize(part[i].words.size());
    for(size_t j=0;j<part[i].words.size();j++){
      auto r=voc.emplace(part[i].words[j],(u32)words.size());
      if(r.second){ words.push_back(part[i].words[j]); df.push_back(0); }
      const u32 v=r.first->second;
      remap[i][j]=v;
      df[v]+=part[i].df[j];
    }
  }
  const size_t V=words.size();
  vector<u32> ord(V),rank(V);
  for(size_t v=0;v<V;v++) ord[v]=v;
  std::sort(ord.begin(),ord.end(),[&](u32 a,u32 b){ return df[a]!=df[b]?df[a]>df[b]:words[a]<words[b]; });
  for(size_t v=0;v<V;v++) rank[ord[v]]=v;
  #pragma omp parallel for num_threads(P) schedule(static,1)
  for(int i=0;i<P;i++) for(u32& t:part[i].tok) t=rank[remap[i][t]];
  vector<u64> off{0},ido{0};
  string ids;
  {
    FILE* a=fopen((dir+"/tok.u32").c_str(),"wb");
    FILE* b=fopen((dir+"/flag.u8").c_str(),"wb");
    if(!a||!b) die("write store");
    for(auto& x:part){
      if(fwrite(x.tok.data(),4,x.tok.size(),a)!=x.tok.size()||fwrite(x.flag.data(),1,x.flag.size(),b)!=x.flag.size()) die("short write");
      for(u32 n:x.len) off.push_back(off.back()+n);
      for(u32 n:x.idlen) ido.push_back(ido.back()+n);
      ids+=x.ids;
    }
    if(fclose(a)||fclose(b)) die("close store");
  }
  dump(dir+"/off.u64",off.data(),off.size());
  dump(dir+"/idoff.u64",ido.data(),ido.size());
  dump(dir+"/ids.txt",ids.data(),ids.size());
  string blob;
  vector<u64> wo{0};
  for(size_t v=0;v<V;v++){ blob+=words[ord[v]]; wo.push_back(blob.size()); }
  size_t H=16;
  while(H<V*2) H*=2;
  vector<u32> slot(H,UNK);
  for(size_t v=0;v<V;v++){
    size_t h=hash_str(words[ord[v]])&(H-1);
    while(slot[h]!=UNK) h=(h+1)&(H-1);
    slot[h]=v;
  }
  dump(dir+"/words.txt",blob.data(),blob.size());
  dump(dir+"/woff.u64",wo.data(),wo.size());
  dump(dir+"/slot.u32",slot.data(),slot.size());
  // stem classes: every surface form maps to the most frequent surface form with the same stem; the class is hashed by its stem string
  vector<u32> st(V),hr(V),hs(V),ht(V);
  vector<string> sv(V);
  #pragma omp parallel num_threads(P)
  {
    Stemmer S;
    #pragma omp for schedule(static)
    for(size_t v=0;v<V;v++){
      const string w(words[ord[v]]);
      sv[v]=S(w);
      hr[v]=raw_hash(w);
      hs[v]=shape_hash(w);
      ht[v]=raw_hash(sv[v]);
    }
  }
  std::unordered_map<string_view,u32> first;
  first.reserve(V);
  for(size_t v=0;v<V;v++) st[v]=first.emplace(sv[v],(u32)v).first->second;
  dump(dir+"/stem.u32",st.data(),V);
  dump(dir+"/hr.u32",hr.data(),V);
  dump(dir+"/hs.u32",hs.data(),V);
  dump(dir+"/ht.u32",ht.data(),V);
  // postings by stem class: document numbers ascending, term frequency capped at 255
  const u64 N=off.size()-1;
  vector<const u32*> base(P);
  vector<u64> d0(P+1,0);
  for(int i=0;i<P;i++) d0[i+1]=d0[i]+part[i].len.size();
  vector<vector<u64>> cnt(P);
  auto each=[&](int i,auto&& use){
    vector<u32> b;
    const u32* t=part[i].tok.data();
    for(size_t d=0;d<part[i].len.size();d++){
      const u32 n=part[i].len[d];
      b.resize(n);
      for(u32 k=0;k<n;k++) b[k]=st[t[k]];
      t+=n;
      std::sort(b.begin(),b.end());
      for(size_t x=0;x<b.size();){
        size_t y=x;
        while(y<b.size()&&b[y]==b[x]) y++;
        use(b[x],u32(d0[i]+d),u32(std::min<size_t>(255,y-x)));
        x=y;
      }
    }
  };
  #pragma omp parallel for num_threads(P) schedule(static,1)
  for(int i=0;i<P;i++){
    cnt[i].assign(V,0);
    each(i,[&](u32 t,u32,u32){ cnt[i][t]++; });
  }
  vector<u64> po(V+1,0);
  {
    u64 s=0;
    for(size_t v=0;v<V;v++){
      po[v]=s;
      for(int i=0;i<P;i++){
        const u64 c=cnt[i][v];
        cnt[i][v]=s;
        s+=c;
      }
    }
    po[V]=s;
  }
  vector<u32> pd(po[V]);
  vector<u8> pt(po[V]);
  #pragma omp parallel for num_threads(P) schedule(static,1)
  for(int i=0;i<P;i++) each(i,[&](u32 t,u32 d,u32 c){
    const u64 x=cnt[i][t]++;
    pd[x]=d;
    pt[x]=c;
  });
  dump(dir+"/poff.u64",po.data(),po.size());
  dump(dir+"/pdoc.u32",pd.data(),pd.size());
  dump(dir+"/ptf.u8",pt.data(),pt.size());
  return N;
}

struct Store {
  Map tok,flag,off,ids,idoff,words,woff,slot,stem,hr,hs,ht,poff,pdoc,ptf;
  u64 N=0,V=0,H=0,L=0;
  float avg=1;
  const u32 *T,*S,*HR,*HS,*HT,*D;
  const u8 *F,*Z,*C;
  const u64 *O,*PO;
  vector<float> norm;
  std::unordered_set<u32> fun;
  vector<u8> mark;
  void open(const string& d,int P){
    init_text();
    struct { Map* m; const char* f; }
    a[]={{&tok,"tok.u32"},{&flag,"flag.u8"},{&off,"off.u64"},{&ids,"ids.txt"},{&idoff,"idoff.u64"},{&words,"words.txt"},{&woff,"woff.u64"},{&slot,
        "slot.u32"},{&stem,"stem.u32"},{&hr,"hr.u32"},{&hs,"hs.u32"},{&ht,"ht.u32"},{&poff,"poff.u64"},{&pdoc,"pdoc.u32"},{&ptf,"ptf.u8"}};
    for(auto& x:a) x.m->open(d+"/"+x.f);
    T=(const u32*)tok.p;
    F=(const u8*)flag.p;
    O=(const u64*)off.p;
    S=(const u32*)stem.p;
    HR=(const u32*)hr.p;
    HS=(const u32*)hs.p;
    HT=(const u32*)ht.p;
    PO=(const u64*)poff.p;
    D=(const u32*)pdoc.p;
    C=(const u8*)ptf.p;
    N=off.n/8-1;
    V=stem.n/4;
    H=slot.n/4;
    L=O[N];
    avg=N?std::max(1.f,float(double(L)/N)):1;
    norm.resize(N);
    #pragma omp parallel for num_threads(P) schedule(static)
    for(u64 i=0;i<N;i++) norm[i]=.6f*(.4f+.6f*(O[i+1]-O[i])/avg);
  }
  // Function words are not listed in the program: the model names them, as hashes of surface words. Until then no word counts as one.
  void function_words(const u32* h,i64 n){
    fun.clear();
    fun.insert(h,h+n);
    mark.assign(V,0);
    for(u64 v=0;v<V;v++) mark[v]=fun.count(HR[v]);
    Z=mark.data();
  }
  u32 df(u32 t) const { return PO[t+1]-PO[t]; }
  u32 find(string_view w) const {
    const u32* s=(const u32*)slot.p;
    const u64* o=(const u64*)woff.p;
    for(size_t h=hash_str(w)&(H-1);s[h]!=UNK;h=(h+1)&(H-1)){
      const u32 v=s[h];
      if(o[v+1]-o[v]==w.size()&&!memcmp(words.p+o[v],w.data(),w.size())) return v;
    }
    return UNK;
  }
};

// ---- BM25 (k1=.6, b=.6) over stem classes, exhaustive over the documents that share a term
typedef std::pair<float,u32> Hit;
static inline bool better(const Hit& a,const Hit& b){ return a.first!=b.first?a.first>b.first:a.second<b.second; }
struct TopK {
  size_t k;
  vector<Hit> h;
  float cut=0;
  explicit TopK(size_t k):k(std::max<size_t>(1,k)){ h.reserve(4*this->k+256); }
  inline void add(float s,u32 d){
    if(s>=cut){
      h.push_back({s,d});
      if(h.size()>=4*k+200) shrink();
    }
  }
  void shrink(){
    if(h.size()>k){
      std::nth_element(h.begin(),h.begin()+k-1,h.end(),better);
      h.resize(k);
      cut=h[k-1].first;
    }
  }
  void finish(){ shrink(); std::sort(h.begin(),h.end(),better); }
};
struct TW { u32 t; float w; };
static const u32 BLK=1<<16;
static void scan(const Store& X,const vector<TW>& q,u64 b0,u64 b1,TopK& top,vector<float>& acc){
  acc.resize(BLK);
  const int m=q.size();
  vector<u64> cur(m),end(m);
  const u64 lo0=b0*BLK;
  for(int i=0;i<m;i++){
    const u64 a=X.PO[q[i].t],e=X.PO[q[i].t+1];
    end[i]=e;
    cur[i]=lo0?std::lower_bound(X.D+a,X.D+e,(u32)lo0)-X.D:a;
  }
  for(u64 b=b0;b<b1;b++){
    const u64 lo=b*BLK,hi=std::min<u64>(X.N,lo+BLK);
    if(lo>=hi) break;
    bool any=false;
    for(int i=0;i<m;i++) if(cur[i]<end[i]&&X.D[cur[i]]<hi) any=true;
    if(!any) continue;
    std::fill(acc.begin(),acc.begin()+(hi-lo),0.f);
    const float* nm=X.norm.data();
    for(int i=0;i<m;i++){
      u64 c=cur[i];
      const u64 e=end[i];
      const float w=q[i].w*1.6f;
      while(c<e&&X.D[c]<hi){
        const u32 d=X.D[c];
        const float f=X.C[c];
        acc[d-lo]+=w*f/(f+nm[d]);
        c++;
      }
      cur[i]=c;
    }
    const float* a=acc.data();
    const u32 n=hi-lo;
    for(u32 j=0;j<n;j++) if(a[j]>0&&a[j]>=top.cut) top.add(a[j],lo+j);
  }
}
